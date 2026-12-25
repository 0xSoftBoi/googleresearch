import os

import numpy as np
import pytest
import torch

from timesfm3 import TimesFM3Config, TimesFM3Model
from timesfm3.checkpoint import package_checkpoint
from timesfm3.scaling import SeriesScale
from timesfm3.serving.registry import CLASSICAL, ModelRegistry, empirical_quantiles


def test_classical_entries_shape_and_monotone_quantiles(registry, seasonal):
    for name in CLASSICAL:
        r = registry.get(name).forecast([seasonal, seasonal * 2], 12)
        assert r.point.shape == (2, 12)
        assert r.quantiles.shape == (2, 12, 9)
        assert np.all(np.diff(r.quantiles, axis=-1) >= 0)
        # the median band should straddle the point forecast reasonably
        assert np.all(r.quantiles[..., 0] <= r.point + 1e-9)
        assert np.all(r.quantiles[..., -1] >= r.point - 1e-9)


def test_bands_widen_with_horizon(registry, seasonal):
    r = registry.get("last-value").forecast([np.cumsum(np.random.default_rng(1).normal(size=300))], 24)
    width = r.quantiles[0, :, -1] - r.quantiles[0, :, 0]
    assert width[-1] > width[0]


def test_short_context_falls_back_to_gaussian_band():
    from timesfm3.baselines import LastValue

    ctx = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    q = empirical_quantiles(LastValue(), ctx, 3, np.full(3, 5.0))
    assert q.shape == (3, 9)
    assert np.all(np.diff(q, axis=-1) > 0)
    assert q[2, -1] - q[2, 0] > q[0, -1] - q[0, 0]


def test_nan_handling_classical(registry):
    x = np.arange(100, dtype=float)
    x[[0, 10, 50, 99]] = np.nan
    r = registry.get("drift").forecast([x], 5)
    assert np.all(np.isfinite(r.point)) and np.all(np.isfinite(r.quantiles))


def test_timesfm3_entry_with_covariates(registry, seasonal):
    e = registry.get("tiny")
    assert e.kind == "timesfm3" and e.supports_covariates and e.parameters > 0
    r = e.forecast([seasonal[:256]], 40, past_covariates=[seasonal[:256] * 0.5],
                   future_covariates=[np.ones(296)])
    assert r.point.shape == (1, 40) and r.quantiles.shape == (1, 40, 9)
    assert np.all(np.diff(r.quantiles, axis=-1) >= 0)


def test_default_selection_and_lookup(registry):
    assert registry.default == "tiny"
    assert "ewma" in registry and len(registry) == 7
    with pytest.raises(KeyError):
        registry.get("nope")
    info = {d["name"]: d for d in registry.describe()}
    assert info["tiny"]["default"] and not info["ewma"]["default"]


def test_from_env_named_checkpoints(tmp_path, monkeypatch):
    cfg = TimesFM3Config.tiny()
    torch.manual_seed(0)
    raw = tmp_path / "raw.pt"
    torch.save({"config": cfg, "model": TimesFM3Model(cfg).state_dict()}, raw)
    package_checkpoint(str(raw), str(tmp_path / "alpha.pt"), meta={"name": "alpha"})
    package_checkpoint(str(raw), str(tmp_path / "beta.pt"))

    monkeypatch.setenv("TIMESFM3_CHECKPOINTS", f"{tmp_path / 'alpha.pt'}")
    monkeypatch.setenv("TIMESFM3_DEFAULT_MODEL", "ewma")
    reg = ModelRegistry.from_env(checkpoints=[f"custom={tmp_path / 'beta.pt'}"],
                                 include_bundled=False, device="cpu")
    assert set(reg.names()) >= {"alpha", "custom", "ewma"}
    assert reg.default == "ewma"
    assert reg.get("custom").meta["path"].endswith("beta.pt")

    monkeypatch.setenv("TIMESFM3_DEFAULT_MODEL", "missing")
    with pytest.raises(KeyError):
        ModelRegistry.from_env(include_bundled=False)
    monkeypatch.delenv("TIMESFM3_DEFAULT_MODEL")
    monkeypatch.delenv("TIMESFM3_CHECKPOINTS")

    monkeypatch.setenv("TIMESFM3_MODEL_DIR", str(tmp_path))
    reg = ModelRegistry.from_env(include_bundled=False, device="cpu")
    assert "alpha" in reg and "beta" in reg
    assert reg.get().kind == "timesfm3"


def test_add_checkpoint_keeps_a_foreign_forecaster_default(tmp_path):
    """A non-TimesFM forecaster (e.g. Chronos) that is the default stays the default."""
    from timesfm3 import TimesFM3Forecaster

    cfg = TimesFM3Config.tiny()
    raw = tmp_path / "raw.pt"
    torch.save({"config": cfg, "model": TimesFM3Model(cfg).state_dict()}, raw)
    package_checkpoint(str(raw), str(tmp_path / "ckpt.pt"))
    reg = ModelRegistry()
    reg.add_forecaster("foreign", TimesFM3Forecaster(cfg, device="cpu"), kind="chronos")
    assert reg.default == "foreign"
    reg.add_checkpoint(str(tmp_path / "ckpt.pt"), name="ckpt", device="cpu", make_default=False)
    assert reg.default == "foreign"
    reg.add_checkpoint(str(tmp_path / "ckpt.pt"), name="ckpt2", device="cpu", make_default=True)
    assert reg.default == "ckpt2"


@pytest.fixture(scope="module")
def panel():
    """Targets with a gap, a past and a known-future covariate; 150 steps roll once."""
    rng = np.random.default_rng(3)
    t = np.arange(350)
    a = 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(t))
    b = np.cumsum(rng.normal(size=len(t)))
    known = np.cos(2 * np.pi * t / 24)
    a[40:45] = np.nan
    known[[20, 210]] = np.nan
    return [a[:200], b[:200]], [b[:200] ** 2], [known]


def _run(f, panel, scale=1.0, shift=0.0, **options):
    targets, past, future = [[x * scale + shift for x in group] for group in panel]
    r = f.forecast(targets, 150, past, future, **options)
    return np.concatenate([r.point[..., None], r.quantiles], axis=-1)


@pytest.mark.parametrize("options", [{}, {"detrend": True, "symmetric": True, "interpolate": True}])
@pytest.mark.parametrize("scale, shift", [(1e-3, 0), (1e-5, 0), (1e-12, 0), (1, 1e5), (1e6, -1e9)])
def test_forecast_follows_a_change_of_units(tiny_forecaster, panel, scale, shift, options):
    base = _run(tiny_forecaster, panel, **options)
    moved = _run(tiny_forecaster, panel, scale, shift, **options)
    np.testing.assert_allclose((moved - shift) / scale, base, rtol=0, atol=1e-3)


def test_scaling_leaves_ordinary_and_constant_series_alone(tiny_forecaster, seasonal):
    """One pass on the raw values is what the forecaster returned before it scaled."""
    noise = 5 + 1e-15 * np.random.default_rng(0).integers(-1, 2, 96)
    for x, atol in ((seasonal[:96], 1e-4), (np.full(96, 5.0), 1e-5), (noise, 1e-5)):
        point, quantiles = tiny_forecaster._forecast_chunk([x], 1, [], 24)
        r = tiny_forecaster.forecast([x], 24)
        np.testing.assert_allclose(r.point, point, rtol=0, atol=atol)
        np.testing.assert_allclose(r.quantiles, np.sort(quantiles, axis=-1), rtol=0, atol=atol)


def test_noisy_constant_reaches_the_network_as_a_constant(tiny_forecaster):
    rng = np.random.default_rng(0)
    for dtype in (np.float64, np.float32):
        x = (7.0 * (1 + np.finfo(dtype).eps * rng.integers(-2, 3, 200))).astype(dtype)
        x[50] = 7.0 * (1 + 40 * np.finfo(dtype).eps)  # past 16 eps, still a constant context
        assert len(np.unique(x)) > 2
        m = SeriesScale.fit(x)
        assert not m.apply(x, -199).any()
        assert m.apply(np.array([7.0, 7.5]), 1).tolist() == [0, pytest.approx(0.5 / 8, rel=1e-4)]


def test_values_beyond_float32_count_as_missing(tiny_forecaster, seasonal):
    bad, gap = seasonal.copy(), seasonal.copy()
    bad[[50, 60]], gap[[50, 60]] = (1.79e308, -1e39), np.nan
    np.testing.assert_array_equal(
        tiny_forecaster.forecast([bad], 24).quantiles, tiny_forecaster.forecast([gap], 24).quantiles
    )


def test_options_and_foreign_forecasters(tiny_forecaster, seasonal):
    class Foreign:
        model = tiny_forecaster.model

        def forecast(self, targets, horizon, past_covariates=(), future_covariates=()):
            return tiny_forecaster.forecast(targets, horizon)

    entry = ModelRegistry().add_forecaster("foreign", Foreign())
    assert entry.forecast([seasonal], 4, detrend=False).point.shape == (1, 4)
    with pytest.raises(ValueError, match="detrend: only for TimesFM-3 models, not foreign"):
        entry.forecast([seasonal], 4, detrend=True, symmetric=False)


def test_forecast_options(tiny_forecaster, registry, panel, seasonal):
    f, default = tiny_forecaster, _run(tiny_forecaster, panel)
    names = ("detrend", "symmetric", "nonnegative", "interpolate")
    np.testing.assert_array_equal(_run(f, panel, **dict.fromkeys(names, False)), default)
    # Nothing to detrend, no gap, negative history: still the same numbers.
    x = [seasonal - 10]
    same = f.forecast(x, 24, detrend=True, nonnegative=True, interpolate=True)
    np.testing.assert_array_equal(same.quantiles, f.forecast(x, 24).quantiles)

    line = f.forecast([5 + 2.0 * np.arange(200)], 150, detrend=True)
    np.testing.assert_allclose(line.point[0], 5 + 2.0 * np.arange(200, 350), atol=2.0)
    up, down = (f.forecast([s * seasonal], 150, symmetric=True) for s in (1, -1))
    np.testing.assert_allclose(up.quantiles, -down.quantiles[..., ::-1], atol=1e-3)
    counts = [np.maximum(seasonal - 12, 0)]
    clamped = f.forecast(counts, 150, nonnegative=True)
    np.testing.assert_array_equal(clamped.quantiles, np.maximum(f.forecast(counts, 150).quantiles, 0))
    assert not np.array_equal(_run(f, panel, interpolate=True), default)
    with pytest.raises(ValueError, match="only for TimesFM-3"):
        registry.get("ewma").forecast([seasonal], 4, detrend=True)
