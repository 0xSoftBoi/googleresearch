"""Adapters that let the registry serve someone else's foundation model.

``ModelRegistry.add_forecaster`` only requires two things of a forecaster:
a ``.model`` (a ``torch.nn.Module``, so the registry can report a parameter
count) and a ``.forecast(targets, horizon, past_covariates, future_covariates)
-> ForecastResult`` method. TimesFM-3 checkpoints meet that contract; nothing
about it is TimesFM-3-specific. ``ChronosAdapter`` below is the reference
proof: a genuine, tested integration against Amazon's own
``chronos-forecasting`` package (an open-weight competitor named in
``docs/BUSINESS.md``), not a stub. Wrapping one more vendor's weights is an
adapter of a few dozen lines, not a rewrite of the serving stack.

Requires the optional ``chronos-forecasting`` package
(``pip install "timesfm3[chronos]"``); nothing else in this package depends
on it, and the registry works exactly as before if it is absent.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..forecaster import ForecastResult
from .registry import DEFAULT_QUANTILES, ModelEntry, ModelRegistry


class ChronosAdapter:
    """Wraps an Amazon Chronos / Chronos-Bolt / Chronos-2 pipeline as a registry forecaster.

    Works with Chronos, Chronos-Bolt and Chronos-2 checkpoints. Each target is
    forecast as its own task. Covariates are passed through only when the
    wrapped pipeline is a ``Chronos2Pipeline`` (the only Chronos family with a
    covariate input); for Chronos and Chronos-Bolt the adapter raises on
    covariates rather than silently ignoring inputs a caller expected it to use.

    Covariate semantics follow :meth:`TimesFM3Forecaster.forecast`: every
    target shares one context length; ``past_covariates`` cover the context
    only; ``future_covariates`` cover context + horizon. Each target becomes
    one Chronos-2 task conditioned on *all* covariates of the request::

        {"target": y[:C],
         "past_covariates":   {"past_i": p_i[:C], "future_j": f_j[:C]},
         "future_covariates": {"future_j": f_j[C:C + H]}}

    i.e. a known-future covariate's context segment goes into Chronos-2's
    ``past_covariates`` and its horizon segment into ``future_covariates``
    (Chronos-2 requires the future keys to be a subset of the past keys).
    """

    def __init__(self, model_id: str = "amazon/chronos-bolt-tiny", device: str = "cpu"):
        try:
            from chronos import BaseChronosPipeline
        except ImportError as exc:  # pragma: no cover - exercised via skip
            raise ImportError(
                "ChronosAdapter needs the optional 'chronos-forecasting' package: "
                "pip install chronos-forecasting"
            ) from exc
        self.model_id = model_id
        self.pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
        # torch.nn.Module: the registry sums its parameters for GET /v1/models.
        self.model = self.pipeline.model

    @property
    def supports_covariates(self) -> bool:
        """True only for Chronos-2, whose pipeline takes covariate inputs."""
        return _is_chronos2(self.pipeline)

    def forecast(
        self,
        targets: Sequence[np.ndarray],
        horizon: int,
        past_covariates: Sequence[np.ndarray] = (),
        future_covariates: Sequence[np.ndarray] = (),
    ) -> ForecastResult:
        if not len(targets):
            raise ValueError("At least one target series is required.")
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        has_covariates = bool(len(past_covariates) or len(future_covariates))
        if has_covariates and not self.supports_covariates:
            raise ValueError(
                f"{self.model_id}: this pipeline forecasts each target univariately "
                "and has no covariate input (Chronos and Chronos-Bolt); only "
                "Chronos-2 checkpoints accept covariates."
            )
        import torch

        if has_covariates:
            inputs = _chronos2_inputs(targets, horizon, past_covariates, future_covariates)
        else:
            inputs = [torch.as_tensor(np.asarray(t, dtype=np.float32)) for t in targets]
        levels = list(DEFAULT_QUANTILES)
        quantiles, mean = self.pipeline.predict_quantiles(
            inputs=inputs, prediction_length=horizon, quantile_levels=levels,
        )
        # Chronos/Chronos-Bolt return stacked (C, H, Q) / (C, H) tensors;
        # Chronos-2 returns one (variates, H, Q) / (variates, H) tensor per input.
        if isinstance(quantiles, (list, tuple)):
            quantiles = torch.cat([q.reshape(-1, horizon, len(levels)) for q in quantiles])
            mean = torch.cat([m.reshape(-1, horizon) for m in mean])
        # Sort along the quantile axis: the model's heads can cross, and the
        # TimesFM-3 and classical paths both return non-crossing bands.
        q = np.sort(quantiles.float().numpy().astype(np.float64), axis=-1)
        return ForecastResult(
            point=mean.float().numpy().astype(np.float64),
            quantiles=q,
            quantile_levels=DEFAULT_QUANTILES,
        )


def _is_chronos2(pipeline) -> bool:
    """Whether ``pipeline`` is a ``Chronos2Pipeline`` (covariate-capable).

    Checks the class hierarchy by name as well as by ``isinstance`` so the
    decision does not depend on which import path loaded the class (and so
    offline tests can stand in a stub with the same class name).
    """
    try:
        from chronos import Chronos2Pipeline
    except ImportError:
        Chronos2Pipeline = None
    if Chronos2Pipeline is not None and isinstance(pipeline, Chronos2Pipeline):
        return True
    return any(cls.__name__ == "Chronos2Pipeline" for cls in type(pipeline).__mro__)


def _chronos2_inputs(
    targets: Sequence[np.ndarray],
    horizon: int,
    past_covariates: Sequence[np.ndarray],
    future_covariates: Sequence[np.ndarray],
) -> list[dict]:
    """Maps this repo's covariate convention onto Chronos-2's dict inputs.

    Lengths are validated exactly as :meth:`TimesFM3Forecaster.forecast` does,
    so a request that one covariate-capable model accepts is accepted (or
    rejected with the same reason) by the other. NaN stays NaN: Chronos-2
    treats it as missing, in the context and in the known future alike.
    """
    context = len(targets[0])
    for series in list(targets) + list(past_covariates):
        if len(series) != context:
            raise ValueError(
                "All targets and past covariates must share one context "
                f"length, got {len(series)} vs {context}."
            )
    for series in future_covariates:
        if len(series) != context + horizon:
            raise ValueError(
                "Future covariates must cover context + horizon "
                f"({context + horizon} steps), got {len(series)}."
            )
    past = {f"past_{i}": np.asarray(c, dtype=np.float32) for i, c in enumerate(past_covariates)}
    known = [np.asarray(c, dtype=np.float32) for c in future_covariates]
    past.update({f"future_{j}": c[:context] for j, c in enumerate(known)})
    future = {f"future_{j}": c[context:] for j, c in enumerate(known)}
    inputs = []
    for t in targets:
        item: dict = {"target": np.asarray(t, dtype=np.float32), "past_covariates": dict(past)}
        if future:
            item["future_covariates"] = dict(future)
        inputs.append(item)
    return inputs


def add_chronos(
    registry: ModelRegistry,
    model_id: str = "amazon/chronos-bolt-tiny",
    name: str | None = None,
    device: str = "cpu",
    make_default: bool = False,
) -> ModelEntry:
    """Registers a Chronos / Chronos-Bolt / Chronos-2 checkpoint in ``registry``.

    The entry reports ``supports_covariates=True`` only for Chronos-2
    checkpoints; Chronos and Chronos-Bolt have no covariate input.

    ``timesfm3 serve --checkpoint ...`` and ``TIMESFM3_CHECKPOINTS`` load this
    repo's own weights; ``TIMESFM3_CHRONOS_MODELS`` (see
    :meth:`ModelRegistry.from_env`) calls this for each listed model ID, so a
    deployment can serve TimesFM-3 and Chronos side by side and let
    ``/v1/backtest`` say which one actually wins on the customer's data.
    """
    adapter = ChronosAdapter(model_id, device=device)
    entry_name = name or model_id.rsplit("/", 1)[-1]
    entry = registry.add_forecaster(
        entry_name, adapter, kind="chronos",
        supports_covariates=adapter.supports_covariates,
        description=f"Amazon Chronos ({model_id}), served through this registry's "
        "adapter contract — not a TimesFM-3 checkpoint.",
    )
    if make_default:
        registry.default = entry_name
    return entry
