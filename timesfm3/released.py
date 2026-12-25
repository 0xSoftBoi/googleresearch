"""A second, opt-in TimesFM-3 layout that follows Google's released model.

Selected with ``TimesFM3Config.architecture = "released"``. The original
model in :mod:`timesfm3.model` is untouched and stays the default.

**Released behaviour**, read off Google's published inference code
(google-research/timesfm, ``src/timesfm3/torch``) and reimplemented here:

- every layer applies causal attention over time, then attention over
  variates, then one feed-forward block, each with an RMSNorm before *and*
  after it inside the residual branch;
- queries and keys are RMS-normalized after the rotary embedding and queries
  carry a learned scale per dimension, in place of the 1/sqrt(d) factor;
- one embedding network serves every series. It reads the current patch, the
  next two patches and a "hidden" flag per value. For targets and past-only
  covariates the two next patches are always zeroed and flagged. There is no
  role embedding and no mask embedding;
- the token at patch ``i`` forecasts patches ``i+1`` and ``i+2`` (64 steps),
  quantiles only. The median is the point forecast. Consecutive forecasts
  overlap by one patch and are cross-faded linearly;
- patch ``i`` is normalized with the mean and standard deviation of
  everything observed in patches ``0..i``. Over the horizon those statistics
  also absorb the model's own median forecasts, patch by patch;
- fully hidden patches at the start of a series are invisible to attention;
- any horizon is decoded in one pass.

**Our choices**, not Google's: the fallback scale of a flat history
(:func:`usable_scale`), the input clip, the small output-head initialization,
and everything about training (:mod:`timesfm3.released_train`), because
Google has not published its training objective.

Shapes: B batch, N series, P patches, L ``patch_len``, D ``model_dim``,
Q quantile levels, C visible patches, H masked horizon patches (P = C + H).
"""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import RotaryEmbedding, apply_rotary
from .configuration import TimesFM3Config
from .embedding import ROLE_FUTURE_COVARIATE, patchify
from .model import TimesFM3Output

#: Patches forecast by each token: the next 64 steps for 32-step patches.
OUTPUT_PATCHES = 2
#: A history whose std is below this fraction of its level is treated as
#: constant: float32 rounding alone reaches about 1e-7 of the level.
FLAT_RATIO = 1e-6
#: Scale given to a flat history of a series we forecast, relative to level.
FLAT_SCALE = 1e-3
#: Bound on normalized inputs. Seen values are within sqrt(count) of the mean
#: by construction; only a known-future jump can be larger.
INPUT_CLIP = 100.0


def median_index(quantiles: tuple[float, ...]) -> int:
    """Position of the 0.5 level, which doubles as the point forecast."""
    for i, q in enumerate(quantiles):
        if abs(q - 0.5) < 1e-9:
            return i
    raise ValueError(f"The released layout needs a 0.5 quantile, got {quantiles}.")


# --------------------------------------------------------------------------
# Running statistics
# --------------------------------------------------------------------------


@dataclasses.dataclass
class RunningStats:
    """Per-patch cumulative statistics, each (B, N, P). ``std`` is raw: it is
    zero for a flat history and must go through :func:`usable_scale`."""

    count: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


def _widen(x: torch.Tensor) -> torch.Tensor:
    # Double precision keeps small moves on a large level (10,000 +/- 1e-2).
    return x if x.device.type == "mps" else x.double()


def running_stats(values: torch.Tensor, seen: torch.Tensor) -> RunningStats:
    """Statistics of patches ``0..i`` for every ``i``, never of later ones.

    Args:
        values: (B, N, P, L), zero wherever ``seen`` is False.
        seen: (B, N, P, L) bool, True where the model may read the value.
    """
    b, n = values.shape[:2]
    x = _widen(values)
    weight = seen.to(x.dtype)
    # Measure from the first seen value: a constant series then gives exactly
    # zero variance and a large level costs no precision. The first seen value
    # is in the past of every patch with a non-zero count, so this is causal.
    first = seen.reshape(b, n, -1).to(torch.int64).argmax(dim=-1, keepdim=True)
    origin = x.reshape(b, n, -1).gather(-1, first)  # (B, N, 1)
    delta = (x - origin[..., None]) * weight  # (B, N, P, L)

    count = weight.sum(dim=-1).cumsum(dim=-1)  # (B, N, P)
    divisor = count.clamp(min=1.0)
    shift = delta.sum(dim=-1).cumsum(dim=-1) / divisor
    power = (delta * delta).sum(dim=-1).cumsum(dim=-1) / divisor
    std = (power - shift * shift).clamp(min=0.0).sqrt()
    mean = torch.where(count > 0, origin + shift, torch.zeros_like(shift))
    return RunningStats(count, mean, std)


def usable_scale(
    mean: torch.Tensor, std: torch.Tensor, known_ahead: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(scale, flat)``: a divisor that is never (near) zero.

    Any real spread is used as it is, so rescaling a series rescales its
    scale. Only a numerically constant history has no spread to use:

    - known-future covariates get their own level (or 1 at level 0), so a
      holiday flag that was 0 so far enters the lookahead as 1, not as 1000;
    - series we forecast get a thousandth of that, so a flat series keeps
      narrow bands. (The released code uses 1.0 whenever std < 1e-6, which
      depends on the units and gives a flat series unit-wide bands.)

    ``known_ahead`` must broadcast against ``mean``.
    """
    level = mean.abs()
    flat = std <= FLAT_RATIO * level  # also True at level 0 with zero spread
    unit = torch.where(level > 0, level, torch.ones_like(level))
    fallback = torch.where(known_ahead, unit, FLAT_SCALE * unit)
    return torch.where(flat, fallback, std), flat


@torch.no_grad()
def refine_horizon_stats(
    stats: RunningStats,
    medians: torch.Tensor,
    num_horizon_patches: int,
    known_ahead: torch.Tensor,
) -> RunningStats:
    """Lets the statistics of the horizon absorb the model's own medians.

    The horizon is cut into blocks of ``OUTPUT_PATCHES`` patches. Each block
    is filled with the medians of the token just before it, mapped back to
    data units with that token's (already refined) statistics. Horizon patch
    ``k`` ends up with the statistics of the visible history plus the
    estimates for horizon patches ``0..k``. No actual value is involved.

    Args:
        stats: statistics of the visible values.
        medians: (B, N, P, OUTPUT_PATCHES, L) medians in normalized units.
        num_horizon_patches: H.
        known_ahead: (B, N) bool.
    """
    counts = list(stats.count.unbind(dim=-1))  # P tensors of shape (B, N)
    means = list(stats.mean.unbind(dim=-1))
    stds = list(stats.std.unbind(dim=-1))
    first = len(means) - num_horizon_patches
    for k in range(num_horizon_patches):
        offset = k % OUTPUT_PATCHES
        anchor = first + k - offset - 1  # C-1, C+1, C+3, ...
        scale, _ = usable_scale(means[anchor], stds[anchor], known_ahead)
        guess = medians[:, :, anchor, offset].to(scale.dtype)  # (B, N, L)
        guess = guess * scale[..., None] + means[anchor][..., None]

        # Pool the block's mean and variance into the running ones.
        size = guess.shape[-1]
        here = first + k
        total = counts[here - 1] + size
        block_mean = guess.mean(dim=-1)
        block_var = ((guess - block_mean[..., None]) ** 2).mean(dim=-1)
        gap = block_mean - means[here - 1]
        old = counts[here - 1] / total
        variance = old * stds[here - 1] ** 2 + (1 - old) * block_var
        variance = variance + old * (1 - old) * gap**2
        counts[here] = total
        means[here] = means[here - 1] + (1 - old) * gap
        stds[here] = variance.sqrt()
    return RunningStats(
        torch.stack(counts, dim=-1),
        torch.stack(means, dim=-1),
        torch.stack(stds, dim=-1),
    )


# --------------------------------------------------------------------------
# Token inputs and output stitching
# --------------------------------------------------------------------------


def token_inputs(
    values: torch.Tensor,
    seen: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    known_ahead: torch.Tensor,
    lookahead: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds ``[current, next 1, ..., next K values, then K+1 hidden flags]``.

    Lookahead patches are zeroed and flagged for every series that is not
    known ahead, and past the end of the grid. Everything in token ``i`` is
    normalized with the statistics of patch ``i``, the lookahead included.

    Args:
        values, seen: (B, N, P, L).
        mean, scale: (B, N, P).
        known_ahead: (B, N) bool.
        lookahead: K.

    Returns:
        inputs: (B, N, P, 2 * (K + 1) * L) float32.
        hidden: (B, N, P) bool, True where a token carries no value at all.
    """
    parts, visible = [values], [seen]
    for step in range(1, lookahead + 1):
        pad = torch.zeros_like(values[:, :, :step])
        blank = torch.zeros_like(seen[:, :, :step])
        parts.append(torch.cat([values[:, :, step:], pad], dim=2))
        ahead = torch.cat([seen[:, :, step:], blank], dim=2)
        visible.append(ahead & known_ahead[:, :, None, None])
    raw = _widen(torch.cat(parts, dim=-1))  # (B, N, P, (K+1)*L)
    can_see = torch.cat(visible, dim=-1)
    normal = (raw - mean[..., None]) / scale[..., None]
    normal = normal.clamp(-INPUT_CLIP, INPUT_CLIP)
    normal = torch.where(can_see, normal, torch.zeros_like(normal)).float()
    inputs = torch.cat([normal, (~can_see).float()], dim=-1)
    return inputs, ~can_see.any(dim=-1)


def stitch(forecasts: torch.Tensor) -> torch.Tensor:
    """Cross-fades F consecutive two-patch forecasts into one path.

    Args:
        forecasts: (B, N, F, 2, L, Q); forecast ``f`` covers patches f, f+1.

    Returns:
        (B, N, (F + 1) * L, Q). Patch 0 comes from forecast 0 alone, the last
        patch from the last forecast alone; between them the weight moves
        linearly from the earlier forecast (1 at the first step) to the later
        one (1 at the last step).
    """
    near, far = forecasts[:, :, :, 0], forecasts[:, :, :, 1]  # (B, N, F, L, Q)
    fade = torch.linspace(
        1.0, 0.0, near.shape[3], device=near.device, dtype=near.dtype
    )[:, None]
    inner = fade * far[:, :, :-1] + (1.0 - fade) * near[:, :, 1:]
    path = torch.cat([near[:, :, :1], inner, far[:, :, -1:]], dim=2)
    return path.flatten(2, 3)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------


class ReleasedAttention(nn.Module):
    """Attention with normalized queries/keys and a learned query scale."""

    def __init__(self, model_dim: int, num_heads: int, rotary: bool):
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.query = nn.Linear(model_dim, model_dim, bias=False)
        self.key = nn.Linear(model_dim, model_dim, bias=False)
        self.value = nn.Linear(model_dim, model_dim, bias=False)
        self.proj = nn.Linear(model_dim, model_dim, bias=False)
        self.query_norm = nn.RMSNorm(self.head_dim)
        self.key_norm = nn.RMSNorm(self.head_dim)
        # softplus(0) = ln 2, so dividing by ln 2 starts every scale at 1.
        self.query_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.rope = RotaryEmbedding(self.head_dim) if rotary else None

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        return x.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor | None) -> torch.Tensor:
        """Attends over the middle axis of (B', S, D).

        ``allowed``: (B', S, S) bool, True where a query (row) may read a key
        (column). Every row needs at least one True. None allows everything.
        """
        b, s, d = x.shape
        q, k, v = (
            self._heads(self.query(x)),
            self._heads(self.key(x)),
            self._heads(self.value(x)),
        )  # each (B', heads, S, head_dim)
        if self.rope is not None:
            cos, sin = self.rope(s, x.device)
            cos, sin = cos.to(x.dtype)[None, None], sin.to(x.dtype)[None, None]
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        q = self.query_norm(q) * (F.softplus(self.query_scale) / math.log(2.0))
        k = self.key_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None if allowed is None else allowed[:, None],
            scale=1.0,
        )
        return self.proj(out.transpose(1, 2).reshape(b, s, d))


class ReleasedLayer(nn.Module):
    """Causal temporal attention, then variate attention, then one FFN."""

    def __init__(self, config: TimesFM3Config):
        super().__init__()
        d = config.model_dim
        self.time_pre, self.time_post = nn.RMSNorm(d), nn.RMSNorm(d)
        self.time_attn = ReleasedAttention(d, config.num_heads, rotary=True)
        self.variate_pre, self.variate_post = nn.RMSNorm(d), nn.RMSNorm(d)
        self.variate_attn = ReleasedAttention(d, config.num_heads, rotary=False)
        self.ff_pre, self.ff_post = nn.RMSNorm(d), nn.RMSNorm(d)
        self.ff_in = nn.Linear(d, config.ff_dim, bias=False)
        self.ff_out = nn.Linear(config.ff_dim, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        time_allowed: torch.Tensor,
        variate_allowed: torch.Tensor | None,
    ) -> torch.Tensor:
        """Args: tokens (B, N, P, D), time_allowed (B*N, P, P),
        variate_allowed (B*P, N, N) or None."""
        b, n, p, d = tokens.shape

        x = self.time_pre(tokens).reshape(b * n, p, d)
        x = self.time_attn(x, time_allowed).reshape(b, n, p, d)
        tokens = tokens + self.dropout(self.time_post(x))

        x = self.variate_pre(tokens).transpose(1, 2).reshape(b * p, n, d)
        x = self.variate_attn(x, variate_allowed)
        x = x.reshape(b, p, n, d).transpose(1, 2)
        tokens = tokens + self.dropout(self.variate_post(x))

        x = self.ff_out(F.relu(self.ff_in(self.ff_pre(tokens))))
        return tokens + self.dropout(self.ff_post(x))


class _InputBlock(nn.Module):
    """Bias-free residual MLP shared by all series."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.hidden = nn.Linear(in_dim, out_dim, bias=False)
        self.out = nn.Linear(out_dim, out_dim, bias=False)
        self.residual = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.relu(self.hidden(x))) + self.residual(x)


@dataclasses.dataclass
class TokenForecasts:
    """What every token says, before stitching.

    Attributes:
        normalized: (B, N, P, 2, L, Q) quantiles in the token's own units;
            entry ``[:, :, i, j]`` is about patch ``i + 1 + j``.
        stats: running statistics of the *visible* values at each token. Over
            the horizon of a hidden series they stay at their last visible
            value, so they never contain anything the model could not know.
        scale: (B, N, P) usable scale for ``stats``.
        flat: (B, N, P) bool, True where that history is constant.
        out_mean, out_scale: (B, N, P) what maps ``normalized`` back to data
            units: ``stats`` over the context, refined over the horizon.
        masked: (B, N, P) float, 1 where the patch was hidden as horizon.
    """

    normalized: torch.Tensor
    stats: RunningStats
    scale: torch.Tensor
    flat: torch.Tensor
    out_mean: torch.Tensor
    out_scale: torch.Tensor
    masked: torch.Tensor


class ReleasedStyleModel(nn.Module):
    """Drop-in alternative to :class:`timesfm3.model.TimesFM3Model`."""

    def __init__(self, config: TimesFM3Config):
        super().__init__()
        if config.architecture != "released":
            raise ValueError(f"Expected a released config, got {config.architecture!r}.")
        self.config = config
        self.median = median_index(config.quantiles)
        d, length = config.model_dim, config.patch_len
        self.embed = _InputBlock(2 * (1 + config.lookahead_patches) * length, d)
        self.layers = nn.ModuleList(
            ReleasedLayer(config) for _ in range(config.num_layers)
        )
        self.head = nn.Linear(d, OUTPUT_PATCHES * length * config.num_quantiles)
        # Start near "the running mean": the refinement loop feeds outputs
        # back into the statistics, so large random ones would compound.
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forecast_tokens(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        roles: torch.Tensor,
        num_horizon_patches: int,
        variate_mask: torch.Tensor | None = None,
    ) -> TokenForecasts:
        """Runs the network; arguments as in :meth:`forward`.

        No token can depend on a value it forecasts. Token ``i`` of a hidden
        (target or past-only) series forecasts patches i+1 and i+2, and:

        1. its input holds patch ``i`` of its own series; the lookahead slots
           are zeroed before the embedding for every hidden series;
        2. that input is normalized with sums over patches 0..i only;
        3. temporal attention reads tokens 0..i, and variate attention only
           tokens at the same ``i``, for which 1 and 2 hold too, so by
           induction over layers nothing later than patch ``i`` of any hidden
           series enters;
        4. the mask of leading empty patches is a cumulative product over
           patches 0..i;
        5. over the horizon the output statistics are updated with the
           model's own medians, never with actual values, and horizon values
           are zeroed before anything else happens.

        Known-future covariates are the one exception, by definition: their
        next two patches are inputs. They are therefore never scored.
        ``tests/test_checkpoint.py`` checks this by changing the future.
        """
        cfg = self.config
        length = cfg.patch_len
        b, n, t = values.shape
        p = t // length
        if num_horizon_patches <= 0 or num_horizon_patches >= p:
            raise ValueError("num_horizon_patches must be in [1, num_patches).")

        known = roles == ROLE_FUTURE_COVARIATE  # (B, N)
        in_horizon = torch.arange(p, device=values.device) >= p - num_horizon_patches
        masked = ~known[:, :, None] & in_horizon  # (B, N, P)
        seen = patchify(observed, length) & ~masked[..., None]  # (B, N, P, L)
        patches = patchify(values, length)
        # Unseen positions may hold NaN, padding or the answer: zero them first.
        patches = torch.where(seen, patches, torch.zeros_like(patches))

        stats = running_stats(patches, seen)
        scale, flat = usable_scale(stats.mean, stats.std, known[:, :, None])
        inputs, hidden = token_inputs(
            patches, seen, stats.mean, scale, known, cfg.lookahead_patches
        )

        # Tokens nobody may read: leading empty patches and padding series.
        dead = hidden.to(torch.int64).cumprod(dim=-1).bool()  # (B, N, P)
        if variate_mask is not None:
            dead = dead | ~variate_mask[:, :, None]
        # Every token may read itself, so no attention row is ever empty.
        alive = ~dead
        eye_p = torch.eye(p, dtype=torch.bool, device=values.device)
        causal = torch.ones_like(eye_p).tril()
        time_allowed = (causal & alive.reshape(b * n, 1, p)) | eye_p
        variate_allowed = None
        if bool(dead.any()):
            eye_n = torch.eye(n, dtype=torch.bool, device=values.device)
            keys = alive.transpose(1, 2).reshape(b * p, 1, n)
            variate_allowed = keys.expand(b * p, n, n) | eye_n

        tokens = self.embed(inputs)  # (B, N, P, D)
        for layer in self.layers:
            tokens = layer(tokens, time_allowed, variate_allowed)
        normalized = self.head(tokens).reshape(
            b, n, p, OUTPUT_PATCHES, length, cfg.num_quantiles
        )

        refined = refine_horizon_stats(
            stats, normalized[..., self.median].detach(), num_horizon_patches, known
        )
        out_scale, _ = usable_scale(refined.mean, refined.std, known[:, :, None])
        return TokenForecasts(
            normalized=normalized,
            stats=stats,
            scale=scale,
            flat=flat,
            out_mean=refined.mean,
            out_scale=out_scale,
            masked=masked.to(normalized.dtype),
        )

    def assemble(self, tokens: TokenForecasts, num_horizon_patches: int) -> TimesFM3Output:
        """Maps token forecasts to data units on the original time grid."""
        b, n, p, _, length, q = tokens.normalized.shape
        c = p - num_horizon_patches
        paths = (
            tokens.normalized.to(tokens.out_scale.dtype)
            * tokens.out_scale[..., None, None, None]
            + tokens.out_mean[..., None, None, None]
        )  # (B, N, P, 2, L, Q)

        # H horizon patches take H - 1 overlapping forecasts starting at the
        # last visible token (one forecast covers up to two patches).
        used = max(num_horizon_patches - 1, 1)
        horizon = stitch(paths[:, :, c - 1 : c - 1 + used])
        horizon = horizon[:, :, : num_horizon_patches * length]
        # Context patches 1..C-1: the forecast made one patch earlier.
        context = paths[:, :, : c - 1, 0].reshape(b, n, (c - 1) * length, q)
        # Nothing forecasts patch 0; hold its mean as a finite placeholder.
        start = tokens.stats.mean[:, :, :1, None].expand(b, n, length, q)
        quantiles = torch.cat([start, context, horizon], dim=2).float()  # (B, N, T, Q)
        return TimesFM3Output(
            point=quantiles[..., self.median : self.median + 1],
            quantiles=quantiles,
            masked=tokens.masked,
            mean=tokens.stats.mean[:, :, c - 1 : c].float(),
            std=tokens.scale[:, :, c - 1 : c].float(),
        )

    def forward(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        roles: torch.Tensor,
        num_horizon_patches: int,
        variate_mask: torch.Tensor | None = None,
    ) -> TimesFM3Output:
        """Same contract as :meth:`timesfm3.model.TimesFM3Model.forward`.

        ``point`` is the median. Over the context, patch ``i`` holds the
        forecast made after patch ``i - 1`` (not a reconstruction) and patch 0
        a placeholder. ``mean`` and ``std`` are those of the last visible
        patch.
        """
        tokens = self.forecast_tokens(
            values, observed, roles, num_horizon_patches, variate_mask
        )
        return self.assemble(tokens, num_horizon_patches)
