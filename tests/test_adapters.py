"""Proves the registry's adapter claim: a competitor's real weights, not a stub.

Runs the actual Amazon Chronos-Bolt pipeline (the smallest public checkpoint,
~9M parameters) through ``ChronosAdapter`` and the registry, end to end, and
Chronos-2 (~120M) with covariates passed through.
The real-weight tests skip if ``chronos-forecasting`` is not installed or the
checkpoint cannot be fetched (no network); the output-shape tests use stub
pipelines and always run -- the point is to be honest when it runs, not to
require network access for the rest of the suite.
"""

import numpy as np
import pytest

from timesfm3.serving.adapters import ChronosAdapter, add_chronos
from timesfm3.serving.registry import DEFAULT_QUANTILES, ModelRegistry

needs_chronos = pytest.mark.skipif(
    __import__("importlib").util.find_spec("chronos") is None,
    reason="optional 'chronos-forecasting' package not installed",
)

MODEL_ID = "amazon/chronos-bolt-tiny"

# Only a failed download skips; package, API or forecast errors must fail.
# Hugging Face Hub errors subclass OSError; httpx transport errors do not.
try:
    import httpx

    NETWORK_ERRORS: tuple[type[BaseException], ...] = (OSError, httpx.HTTPError)
except ImportError:  # pragma: no cover
    NETWORK_ERRORS = (OSError,)


@pytest.fixture(scope="module")
def chronos_adapter():
    pytest.importorskip("chronos")
    try:
        return ChronosAdapter(MODEL_ID, device="cpu")
    except NETWORK_ERRORS as exc:  # pragma: no cover - environment without network
        pytest.skip(f"could not fetch {MODEL_ID}: {exc}")


def test_chronos_adapter_forecasts_real_weights(chronos_adapter, seasonal):
    result = chronos_adapter.forecast([seasonal[:200], seasonal[:150] * 2.0], horizon=12)
    assert result.point.shape == (2, 12)
    assert result.quantiles.shape == (2, 12, 9)
    assert result.quantile_levels == DEFAULT_QUANTILES
    # a real forecast on a real model: finite, and quantiles are sorted.
    assert np.all(np.isfinite(result.point)) and np.all(np.isfinite(result.quantiles))
    assert np.all(np.diff(result.quantiles, axis=-1) >= 0)


def test_chronos_adapter_rejects_covariates(chronos_adapter, seasonal):
    with pytest.raises(ValueError, match="univariate"):
        chronos_adapter.forecast([seasonal[:100]], horizon=5, past_covariates=[seasonal[:100]])


@needs_chronos
def test_add_chronos_registers_a_real_forecaster_alongside_timesfm3():
    reg = ModelRegistry()
    try:
        entry = add_chronos(reg, MODEL_ID, name="chronos-tiny", device="cpu")
    except NETWORK_ERRORS as exc:  # pragma: no cover - environment without network
        pytest.skip(f"could not fetch {MODEL_ID}: {exc}")
    assert entry.kind == "chronos"
    assert entry.supports_covariates is False
    assert entry.parameters > 0
    assert "chronos-tiny" in reg
    # a foreign model becomes the registry's default over the classical baselines,
    # exactly like a TimesFM-3 checkpoint would (ModelRegistry.add_checkpoint).
    assert reg.default == "chronos-tiny"
    r = reg.get("chronos-tiny").forecast([np.sin(np.linspace(0, 10, 120))], horizon=6)
    assert r.point.shape == (1, 6)


class _StubPipeline:
    """Mimics the two predict_quantiles return conventions without weights."""

    def __init__(self, listwise: bool, crossed: bool = False):
        import torch

        self.listwise, self.crossed = listwise, crossed
        self.model = torch.nn.Linear(2, 2)

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        import torch

        q = torch.stack([
            torch.stack([torch.full((prediction_length,), float(i) + lv) for lv in quantile_levels], -1)
            for i in range(len(inputs))
        ])  # (C, H, Q)
        m = q[..., len(quantile_levels) // 2]
        if self.crossed:  # swap two heads, as an uncalibrated model can
            q[..., [1, 2]] = q[..., [2, 1]]
        if self.listwise:  # Chronos-2: one (1, H, Q) / (1, H) tensor per input
            return [q[i : i + 1] for i in range(len(inputs))], [m[i : i + 1] for i in range(len(inputs))]
        return q, m  # Chronos / Chronos-Bolt: stacked tensors


@pytest.mark.parametrize("listwise", [False, True], ids=["bolt-stacked", "chronos2-listwise"])
def test_adapter_normalizes_both_pipeline_output_shapes(listwise):
    adapter = ChronosAdapter.__new__(ChronosAdapter)
    adapter.model_id, adapter.pipeline = "stub", _StubPipeline(listwise)
    adapter.model = adapter.pipeline.model
    r = adapter.forecast([np.zeros(50), np.ones(40), np.ones(30)], horizon=7)
    assert r.point.shape == (3, 7) and r.quantiles.shape == (3, 7, 9)
    assert np.allclose(r.point[:, 0], [0.5, 1.5, 2.5])  # series order preserved
    assert np.all(np.diff(r.quantiles, axis=-1) > 0)


def test_adapter_returns_non_crossing_quantiles():
    adapter = ChronosAdapter.__new__(ChronosAdapter)
    adapter.model_id, adapter.pipeline = "stub", _StubPipeline(False, crossed=True)
    adapter.model = adapter.pipeline.model
    r = adapter.forecast([np.zeros(50), np.ones(40)], horizon=5)
    assert np.all(np.diff(r.quantiles, axis=-1) >= 0)


# -- Chronos-2 covariates -------------------------------------------------------


class Chronos2Pipeline(_StubPipeline):
    """Named like chronos' class: the adapter keys covariate support off it.

    Records the inputs it was given and forecasts the last known value of the
    first known-future covariate's horizon (or the target's last value), so a
    test can see exactly what reached the pipeline and in which order.
    """

    def __init__(self):
        super().__init__(listwise=True)
        self.calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        import torch

        self.calls.append(inputs)
        qs, ms = [], []
        for item in inputs:
            if isinstance(item, dict) and item.get("future_covariates"):
                path = np.asarray(next(iter(item["future_covariates"].values())), dtype=np.float32)
            else:
                target = item["target"] if isinstance(item, dict) else np.asarray(item)
                path = np.full(prediction_length, float(np.asarray(target)[-1]), dtype=np.float32)
            m = torch.as_tensor(path)[None]  # (1, H)
            qs.append(torch.stack([m + (lv - 0.5) for lv in quantile_levels], -1))  # (1, H, Q)
            ms.append(m)
        return qs, ms


def _stub_adapter(pipeline):
    adapter = ChronosAdapter.__new__(ChronosAdapter)
    adapter.model_id, adapter.pipeline = "stub", pipeline
    adapter.model = pipeline.model
    return adapter


def test_chronos2_adapter_maps_covariates_onto_pipeline_inputs():
    pipe = Chronos2Pipeline()
    adapter = _stub_adapter(pipe)
    assert adapter.supports_covariates
    C, H = 30, 6
    y1, y2 = np.arange(C, dtype=float), np.arange(C, dtype=float) * 2
    temp = np.linspace(0, 1, C)  # past-only: context length
    promo = (np.arange(C + H) % 5 == 0).astype(float) * 10  # known ahead: C + H
    price = np.arange(C + H, dtype=float) + 100
    r = adapter.forecast([y1, y2], H, past_covariates=[temp], future_covariates=[promo, price])

    (inputs,) = pipe.calls
    assert len(inputs) == 2  # one Chronos-2 task per target, same covariates each
    for item, y in zip(inputs, [y1, y2]):
        np.testing.assert_array_equal(item["target"], y.astype(np.float32))
        past, fut = item["past_covariates"], item["future_covariates"]
        assert set(past) == {"past_0", "future_0", "future_1"}
        assert set(fut) == {"future_0", "future_1"}  # past-only covariates stay out
        assert all(len(v) == C for v in past.values())  # == history_length
        assert all(len(v) == H for v in fut.values())  # == prediction_length
        np.testing.assert_array_equal(past["past_0"], temp.astype(np.float32))
        # a known-future covariate is split at the forecast origin, not shifted
        np.testing.assert_array_equal(past["future_0"], promo[:C].astype(np.float32))
        np.testing.assert_array_equal(fut["future_0"], promo[C:].astype(np.float32))
        np.testing.assert_array_equal(past["future_1"], price[:C].astype(np.float32))
        np.testing.assert_array_equal(fut["future_1"], price[C:].astype(np.float32))
    # the listwise output is normalized as before: (targets, H) and (targets, H, Q)
    assert r.point.shape == (2, H) and r.quantiles.shape == (2, H, 9)
    np.testing.assert_allclose(r.point, np.stack([promo[C:], promo[C:]]))
    assert np.all(np.diff(r.quantiles, axis=-1) > 0)


def test_chronos2_adapter_past_covariates_only_sends_no_future_dict():
    pipe = Chronos2Pipeline()
    adapter = _stub_adapter(pipe)
    adapter.forecast([np.ones(20)], 4, past_covariates=[np.zeros(20)])
    (item,) = pipe.calls[0]
    assert set(item) == {"target", "past_covariates"}


def test_chronos2_adapter_without_covariates_stays_univariate():
    pipe = Chronos2Pipeline()
    adapter = _stub_adapter(pipe)
    r = adapter.forecast([np.zeros(50), np.ones(40)], horizon=3)  # unequal lengths are fine
    assert not any(isinstance(x, dict) for x in pipe.calls[0])
    assert r.point.shape == (2, 3)


@pytest.mark.parametrize(
    "past, future, match",
    [
        ([np.zeros(19)], [], "share one context length"),
        ([], [np.zeros(20)], "context \\+ horizon"),  # context only: horizon missing
        ([], [np.zeros(25)], "context \\+ horizon"),
    ],
)
def test_chronos2_adapter_validates_covariate_lengths(past, future, match):
    adapter = _stub_adapter(Chronos2Pipeline())
    with pytest.raises(ValueError, match=match):
        adapter.forecast([np.zeros(20)], 4, past_covariates=past, future_covariates=future)


def test_chronos2_adapter_rejects_unequal_targets_with_covariates():
    adapter = _stub_adapter(Chronos2Pipeline())
    with pytest.raises(ValueError, match="share one context length"):
        adapter.forecast([np.zeros(20), np.zeros(18)], 4, future_covariates=[np.zeros(24)])


def test_bolt_stub_still_rejects_covariates():
    adapter = _stub_adapter(_StubPipeline(listwise=False))
    assert not adapter.supports_covariates
    with pytest.raises(ValueError, match="only Chronos-2"):
        adapter.forecast([np.zeros(20)], 4, future_covariates=[np.zeros(24)])


@pytest.mark.parametrize("pipeline, expected", [
    (Chronos2Pipeline, True),
    (lambda: _StubPipeline(listwise=False), False),
], ids=["chronos2", "bolt"])
def test_add_chronos_flags_covariates_only_for_chronos2(monkeypatch, pipeline, expected):
    from timesfm3.serving import adapters

    monkeypatch.setattr(adapters, "ChronosAdapter", lambda model_id, device: _stub_adapter(pipeline()))
    reg = ModelRegistry()
    entry = add_chronos(reg, "amazon/whatever", name="c")
    assert entry.supports_covariates is expected
    assert reg.describe()[-1]["supports_covariates"] is expected


def test_forecast_endpoint_passes_covariates_to_chronos2(monkeypatch):
    from fastapi.testclient import TestClient

    from timesfm3.serving import adapters
    from timesfm3.serving.app import create_app

    pipe = Chronos2Pipeline()
    monkeypatch.setattr(adapters, "ChronosAdapter", lambda model_id, device: _stub_adapter(pipe))
    reg = ModelRegistry()
    add_chronos(reg, "amazon/chronos-2", name="chronos-2")
    client = TestClient(create_app(registry=reg))
    promo = [0, 0, 1, 0, 1, 1, 0, 7, 9]
    r = client.post("/v1/forecast", json={
        "model": "chronos-2", "horizon": 3,
        "targets": [{"values": [1, 2, 3, 4, 5, 6]}],
        "past_covariates": [{"values": [3, 4, 2, 5, 5, 1]}],
        "future_covariates": [{"values": promo}],
    })
    assert r.status_code == 200, r.text
    assert r.json()["forecasts"][0]["point"] == [0, 7, 9]
    item = pipe.calls[-1][0]
    assert list(item["future_covariates"]["future_0"]) == [0, 7, 9]
    # Bolt-style entries are still refused at the API boundary.
    monkeypatch.setattr(adapters, "ChronosAdapter",
                        lambda model_id, device: _stub_adapter(_StubPipeline(False)))
    add_chronos(reg, "amazon/chronos-bolt-tiny", name="bolt")
    r = client.post("/v1/forecast", json={
        "model": "bolt", "horizon": 3, "targets": [{"values": [1, 2, 3, 4, 5, 6]}],
        "future_covariates": [{"values": promo}],
    })
    assert r.status_code == 400 and "does not accept covariates" in r.json()["detail"]


# -- real Chronos-2 weights -----------------------------------------------------

CHRONOS2_ID = "amazon/chronos-2"


@pytest.fixture(scope="module")
def chronos2_adapter():
    pytest.importorskip("chronos")
    try:
        return ChronosAdapter(CHRONOS2_ID, device="cpu")
    except NETWORK_ERRORS as exc:  # pragma: no cover - environment without network
        pytest.skip(f"could not fetch {CHRONOS2_ID}: {exc}")


def _promo_panel(seed: int, n: int = 6, C: int = 192, H: int = 24):
    """Targets driven by a random known-ahead promo flag the history can't predict."""
    rng = np.random.default_rng(seed)
    t = np.arange(C + H)
    promo = (rng.random(C + H) < 0.2).astype(float)
    ys = [10 + 2 * np.sin(2 * np.pi * (t + 3 * k) / 24) + 6 * promo + rng.normal(0, 0.3, C + H)
          for k in range(n)]
    return ys, promo, C, H


def test_chronos2_real_weights_use_aligned_future_covariates(chronos2_adapter):
    assert chronos2_adapter.supports_covariates
    ys, promo, C, H = _promo_panel(0)
    ctx = [y[:C] for y in ys]
    truth = np.stack([y[C:] for y in ys])
    with_cov = chronos2_adapter.forecast(ctx, H, future_covariates=[promo])
    without = chronos2_adapter.forecast(ctx, H)
    # Control: identical context, but the horizon segment is an independent
    # draw of the flag -- right shape, wrong future. (A one-step shift is not
    # a clean null: Chronos-2 can learn a lead/lag relation in context and
    # still recover most of the signal.)
    wrong = promo.copy()
    wrong[C:] = np.random.default_rng(100).random(H) < 0.2
    wrong_cov = chronos2_adapter.forecast(ctx, H, future_covariates=[wrong])
    mae = {k: float(np.mean(np.abs(r.point - truth)))
           for k, r in {"with": with_cov, "without": without, "wrong": wrong_cov}.items()}
    assert with_cov.point.shape == (len(ys), H) and with_cov.quantiles.shape == (len(ys), H, 9)
    assert np.all(np.isfinite(with_cov.quantiles))
    assert np.all(np.diff(with_cov.quantiles, axis=-1) >= 0)
    # promo moves the target by 6 on ~20% of steps; the true future flag must
    # explain most of that (measured: 0.54 vs 2.18 without, 2.19 wrong-future).
    assert mae["with"] < 0.5 * mae["without"], mae
    assert mae["with"] < 0.5 * mae["wrong"], mae


def test_chronos2_real_weights_accept_past_covariates(chronos2_adapter, seasonal):
    r = chronos2_adapter.forecast([seasonal[:200]], 12, past_covariates=[np.roll(seasonal, 1)[:200]])
    assert r.point.shape == (1, 12) and np.all(np.isfinite(r.point))
