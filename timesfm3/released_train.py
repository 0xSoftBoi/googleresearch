"""Training for the "released" architecture (:mod:`timesfm3.released`).

Google has not published how TimesFM-3 was trained: its released code is
inference only. **Everything in this module is our own design.** The only
hints used are that the released head emits quantiles alone, which suggests
a pinball objective, and that each token forecasts the next patches, which
makes every visible patch a usable training example.

What it does differently from :mod:`timesfm3.train`:

- **Loss everywhere.** Pinball loss on the two patches after every visible
  token, plus on the masked horizon, instead of the masked patches only.
- **Bounded, unbiased loss.** Errors are measured in units of the std of the
  history each token has seen. The starter's validation loss of 45.1 came
  from windows whose history is constant and then moves: their std sat on a
  tiny floor and errors reached tens of thousands of "standard deviations".
  (Replayed on the same corpus with the context mean as the forecast, 2% of
  the series windows make up over 90% of that loss.) Here:

  * a token whose own history is flat or shorter than one patch is not
    scored. That decision uses the past only, so it does not bias the
    forecast distribution;
  * actuals are clipped at ``LABEL_CLIP`` units. Quantiles commute with
    monotone maps, so the best forecast of the clipped value is the clipped
    quantile: anything inside the bound is learned without bias.

- **Varied masks.** Each step draws a horizon length and a context length,
  and hides random points and runs so missing values are familiar.
- **Validation as used.** The best checkpoint is chosen by the pinball loss
  of the stitched horizon forecast of targets, at three horizon lengths.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .configuration import TimesFM3Config
from .data.synthetic import SyntheticMultivariateCorpus, collate
from .embedding import ROLE_FUTURE_COVARIATE, ROLE_TARGET, patchify
from .loss import quantile_loss
from .released import OUTPUT_PATCHES, ReleasedStyleModel, TokenForecasts

#: Bound on actuals, in units of the history's std.
LABEL_CLIP = 10.0
#: Steps timed before ``max_minutes`` fixes the number of training steps.
_TIMED_FROM, _TIMED_TO = 10, 50


def _next_patches(x: torch.Tensor) -> torch.Tensor:
    """(B, N, P, L) -> (B, N, P, OUTPUT_PATCHES, L): the patches after each
    token, zero (or False) past the end."""
    ahead = [
        torch.cat([x[:, :, j:], torch.zeros_like(x[:, :, :j])], dim=2)
        for j in range(1, OUTPUT_PATCHES + 1)
    ]
    return torch.stack(ahead, dim=3)


def _scorable(config: TimesFM3Config, tokens: TokenForecasts) -> torch.Tensor:
    """(B, N, P) bool: tokens whose own history gives a unit of measure."""
    return (tokens.stats.count >= config.patch_len) & ~tokens.flat


def released_loss(
    config: TimesFM3Config,
    tokens: TokenForecasts,
    actuals: torch.Tensor,
    observed: torch.Tensor,
    roles: torch.Tensor,
    num_horizon_patches: int,
    variate_mask: torch.Tensor | None = None,
    covariate_weight: float = 0.5,
) -> torch.Tensor:
    """Mean pinball loss of visible tokens and of horizon tokens, averaged.

    Args:
        config: model configuration.
        tokens: output of ``ReleasedStyleModel.forecast_tokens``.
        actuals: (B, N, T) true values over context and horizon.
        observed: (B, N, T) bool, True where ``actuals`` is real. Points that
            were hidden from the model on purpose should be True: they are
            fair questions.
        roles: (B, N). Known-future covariates are never scored, because
            their lookahead shows the answer.
        num_horizon_patches: H.
        variate_mask: optional (B, N) bool, True for real series.
        covariate_weight: weight of past-only covariates (targets: 1).
    """
    length = config.patch_len
    stats, scale = tokens.stats, tokens.scale
    real = _next_patches(patchify(observed, length))  # (B, N, P, 2, L)
    truth = patchify(torch.where(observed, actuals, torch.zeros_like(actuals)), length)
    truth = _next_patches(truth).to(scale.dtype)
    truth = (truth - stats.mean[..., None, None]) / scale[..., None, None]
    truth = truth.clamp(-LABEL_CLIP, LABEL_CLIP).float()

    # Horizon tokens speak in refined units; restate them in the units of the
    # visible history. The refined statistics carry no gradient, so the model
    # cannot lower its loss by shrinking its own unit.
    stretch = (tokens.out_scale / scale).float()  # (B, N, P)
    offset = ((tokens.out_mean - stats.mean) / scale).float()
    guess = (
        tokens.normalized * stretch[..., None, None, None]
        + offset[..., None, None, None]
    )
    loss = quantile_loss(guess, truth, config.quantiles).mean(dim=-1)  # (B, N, P, 2, L)

    weight = torch.where(roles == ROLE_TARGET, 1.0, covariate_weight)  # (B, N)
    weight = torch.where(roles == ROLE_FUTURE_COVARIATE, 0.0, weight)
    if variate_mask is not None:
        weight = weight * variate_mask.float()
    weight = weight[:, :, None] * _scorable(config, tokens).float()  # (B, N, P)
    weight = (weight[..., None, None] * real.float()).to(loss.dtype)

    # Average the two kinds of token separately: a long context would
    # otherwise drown the horizon.
    c = actuals.shape[-1] // length - num_horizon_patches
    parts = []
    for block in (slice(0, c), slice(c, None)):
        total = weight[:, :, block].sum()
        if total > 0:
            parts.append((loss[:, :, block] * weight[:, :, block]).sum() / total)
    if not parts:  # every history flat: a zero that still has a graph
        return tokens.normalized.sum() * 0.0
    return sum(parts) / len(parts)


@torch.no_grad()
def horizon_pinball(
    model: ReleasedStyleModel, batch: dict[str, torch.Tensor], num_horizon_patches: int
) -> tuple[float, float]:
    """Summed pinball loss and point count of the stitched target forecasts.

    Same units, label bound and exclusions as :func:`released_loss`.
    """
    cfg = model.config
    values, observed, roles = batch["values"], batch["observed"], batch["roles"]
    tokens = model.forecast_tokens(
        values, observed, roles, num_horizon_patches, batch["variate_mask"]
    )
    out = model.assemble(tokens, num_horizon_patches)
    h = num_horizon_patches * cfg.patch_len
    last = values.shape[-1] // cfg.patch_len - num_horizon_patches - 1
    mean = tokens.stats.mean[:, :, last, None]  # (B, N, 1)
    scale = tokens.scale[:, :, last, None]
    truth = torch.where(observed, values, torch.zeros_like(values))[..., -h:]
    truth = ((truth.to(mean.dtype) - mean) / scale).clamp(-LABEL_CLIP, LABEL_CLIP)
    guess = (out.quantiles[:, :, -h:].to(mean.dtype) - mean[..., None]) / scale[..., None]
    loss = quantile_loss(guess, truth, cfg.quantiles).mean(dim=-1)  # (B, N, h)
    use = (roles == ROLE_TARGET) & batch["variate_mask"]
    use = use & _scorable(cfg, tokens)[:, :, last]
    use = use[..., None] & observed[..., -h:]
    return float((loss * use).sum()), float(use.sum())


def hide_random_gaps(
    observed: torch.Tensor,
    generator: torch.Generator | None = None,
    prob: float = 0.5,
    max_rate: float = 0.3,
    max_run: int = 64,
) -> torch.Tensor:
    """Hides values of a random half of the series: scattered points in one
    quarter, one run of up to ``max_run`` steps in another.

    Independent of the values, so what is missing says nothing about them.
    """
    b, n, t = observed.shape

    def draw(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator).to(observed.device)

    kind = draw(b, n, 1)
    points = draw(b, n, t) < draw(b, n, 1) * max_rate
    start = draw(b, n, 1) * t
    end = start + 1 + draw(b, n, 1) * (max_run - 1)
    time_index = torch.arange(t, device=observed.device)
    run = (time_index >= start) & (time_index < end)
    drop = torch.where(kind < prob / 2, points, run) & (kind < prob)
    return observed & ~drop


def train_released(
    config: TimesFM3Config,
    steps: int = 6000,
    batch_size: int = 16,
    peak_lr: float = 3e-4,
    warmup_steps: int = 300,
    horizon_patches: int = 8,
    context_patches: int = 12,
    device: str | None = None,
    log_every: int = 50,
    val_every: int = 250,
    val_batches: int = 4,
    num_workers: int = 0,
    checkpoint_path: str = "timesfm3_checkpoint.pt",
    dataset: torch.utils.data.IterableDataset | None = None,
    val_dataset: torch.utils.data.IterableDataset | None = None,
    history: list | None = None,
    init_state: dict | None = None,
    verbose: bool = True,
    max_minutes: float | None = None,
    seed: int = 0,
) -> ReleasedStyleModel:
    """Counterpart of :func:`timesfm3.train.train`; same files and history.

    Windows hold ``context_patches + horizon_patches`` patches. ``max_minutes``
    times the first steps on this machine and lowers ``steps`` to what fits,
    so the learning-rate schedule still completes. The number actually run is
    the last ``step`` in ``history``.
    """
    from .train import cosine_lr  # train.py hands released configs to us

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = ReleasedStyleModel(config)
    if init_state is not None:
        model.load_state_dict(init_state)
    model = model.to(dev)
    model.train()
    log = print if verbose else (lambda *a, **k: None)
    log(
        f"TimesFM-3 (released layout) with "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {dev}."
    )

    def synthetic(stream_seed: int | None) -> SyntheticMultivariateCorpus:
        return SyntheticMultivariateCorpus(
            config, context_patches=context_patches, horizon_patches=horizon_patches,
            seed=stream_seed,
        )

    loader = torch.utils.data.DataLoader(
        dataset if dataset is not None else synthetic(None),
        batch_size=batch_size, collate_fn=collate, num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    val_stream = iter(val_dataset if val_dataset is not None else synthetic(987_654_321))
    val_set = [
        {k: v.to(dev) for k, v in collate([next(val_stream) for _ in range(batch_size)]).items()}
        for _ in range(val_batches)
    ]
    val_horizons = sorted({1, (horizon_patches + 1) // 2, horizon_patches})

    def validate() -> float:
        model.eval()
        per_horizon = []
        for h in val_horizons:
            scored = [horizon_pinball(model, b, h) for b in val_set]
            count = sum(c for _, c in scored)
            if count > 0:
                per_horizon.append(sum(s for s, _ in scored) / count)
        model.train()
        return float(np.mean(per_horizon))

    # Norm gains, query scales and the head bias are not decayed.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
        lr=peak_lr, betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(seed)
    gaps = torch.Generator().manual_seed(seed)
    window = context_patches + horizon_patches
    begun = timed_from = time.monotonic()
    # What can be scored depends on the windows, not the weights: fail now
    # rather than at the first validation.
    if not any(horizon_pinball(model, b, h)[1] > 0 for h in val_horizons for b in val_set):
        raise ValueError(
            "Every validation window has a flat or too short history; nothing was trained."
        )
    running, best_val = 0.0, float("inf")
    for step, batch in enumerate(loader, start=1):
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(step, warmup_steps, steps, peak_lr)

        # Any horizon up to the maximum; the rest of the window is context.
        # Half the time the context is also shortened from the left.
        h = int(rng.integers(1, horizon_patches + 1))
        c = window - h
        if rng.uniform() < 0.5:
            c = int(rng.integers(min(2, c), c + 1))
        keep = (c + h) * config.patch_len
        values = batch["values"][..., -keep:].to(dev)
        observed = batch["observed"][..., -keep:].to(dev)
        roles, variate_mask = batch["roles"].to(dev), batch["variate_mask"].to(dev)

        tokens = model.forecast_tokens(
            values, hide_random_gaps(observed, gaps), roles, h, variate_mask
        )
        loss = released_loss(config, tokens, values, observed, roles, h, variate_mask)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss became {loss.item()} at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == _TIMED_FROM:
            timed_from = time.monotonic()
        if max_minutes is not None and step == _TIMED_TO and steps > _TIMED_TO:
            now = time.monotonic()
            per_step = (now - timed_from) / (_TIMED_TO - _TIMED_FROM)
            # Validation runs len(val_set) * len(val_horizons) forward passes,
            # each about a third of a training step.
            per_step *= 1 + len(val_set) * len(val_horizons) / 3 / val_every
            fits = step + int((max_minutes * 60 - (now - begun)) / per_step)
            if fits < steps:
                log(f"{per_step:.2f} s/step: running {max(fits, step + 1)} of {steps} "
                    f"steps to stay within {max_minutes:g} minutes.")
                steps = max(fits, step + 1)
                warmup_steps = min(warmup_steps, max(1, steps // 10))

        running += loss.item()
        if step % log_every == 0:
            log(f"step {step:>7d}  loss {running / log_every:.4f}")
            if history is not None:
                history.append({"step": step, "train_loss": running / log_every})
            running = 0.0
        if step % val_every == 0 or step >= steps:
            val = validate()
            if history is not None:
                history.append({"step": step, "val_loss": val})
            marker = ""
            if val < best_val:
                best_val = val
                torch.save({"config": config, "model": model.state_dict()}, checkpoint_path)
                marker = "  (best, checkpoint saved)"
            log(f"step {step:>7d}  val loss {val:.4f}{marker}")
        if step >= steps:
            break

    log(f"Best validation loss {best_val:.4f}; checkpoint at {checkpoint_path}.")
    return model
