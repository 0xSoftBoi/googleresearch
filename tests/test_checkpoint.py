import os

import numpy as np
import pytest
import torch

import timesfm3
from timesfm3 import TimesFM3Config, TimesFM3Forecaster, TimesFM3Model, build_model
from timesfm3.checkpoint import load_checkpoint, package_checkpoint
from timesfm3.embedding import ROLE_FUTURE_COVARIATE, ROLE_PAST_COVARIATE, ROLE_TARGET
from timesfm3.serving.registry import ModelRegistry

STARTER = os.path.join(os.path.dirname(timesfm3.__file__), "assets", "starter-small.pt")


def test_package_halves_and_loads(tmp_path):
    cfg = TimesFM3Config.tiny()
    torch.manual_seed(1)
    model = TimesFM3Model(cfg)
    raw = tmp_path / "train.pt"
    torch.save({"config": cfg, "model": model.state_dict()}, raw)
    packed = tmp_path / "packed.pt"
    meta = package_checkpoint(str(raw), str(packed), meta={"name": "unit", "steps": 3})
    assert meta["dtype"] == "float16" and meta["name"] == "unit"
    assert packed.stat().st_size < 0.6 * raw.stat().st_size

    state = load_checkpoint(str(packed))
    assert state["meta"]["steps"] == 3
    assert all(v.dtype == torch.float32 for v in state["model"].values()
               if torch.is_floating_point(v))

    a = TimesFM3Forecaster(cfg, model=model, device="cpu")
    b = TimesFM3Forecaster.from_checkpoint(str(packed), device="cpu")
    assert b.meta["name"] == "unit"
    x = np.sin(np.arange(96) / 5.0).astype(np.float32)
    fa, fb = a.forecast([x], 16), b.forecast([x], 16)
    assert np.allclose(fa.point, fb.point, atol=2e-2, rtol=2e-2)


def test_legacy_checkpoint_has_empty_meta(tmp_path):
    cfg = TimesFM3Config.tiny()
    path = tmp_path / "legacy.pt"
    torch.save({"config": cfg, "model": TimesFM3Model(cfg).state_dict()}, path)
    f = TimesFM3Forecaster.from_checkpoint(str(path), device="cpu")
    assert f.meta == {}


def test_bundled_starter_predates_the_architecture_field_and_is_unchanged():
    state = load_checkpoint(STARTER)
    assert "architecture" not in vars(state["config"])  # an older pickle
    f = TimesFM3Forecaster.from_checkpoint(STARTER, device="cpu")
    assert type(f.model) is TimesFM3Model
    t = np.arange(200)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24) + 0.01 * t
    y[50:55] = np.nan
    cov = np.cos(2 * np.pi * np.arange(240) / 24)
    r = f.forecast([y], 40, future_covariates=[cov])
    # Reference values from the ONNX export made before the field existed.
    np.testing.assert_allclose(
        r.point[0, [0, 10, 20, 39]], [14.0325, 8.3353, 12.9309, 9.9107], atol=5e-3)
    np.testing.assert_allclose(
        r.quantiles[0][[0, 39]][:, [0, 4, 8]],
        [[12.4163, 14.4364, 16.2509], [6.4231, 9.8834, 13.4584]], atol=5e-3)


# ---- the opt-in "released" architecture ----


def _released_model(seed: int = 0):
    torch.manual_seed(seed)
    model = build_model(TimesFM3Config.released_tiny()).eval()
    # The output layer starts near zero; enlarge it so that outputs move.
    with torch.no_grad():
        model.head.weight.mul_(300.0)
    return model


def _released_batch(patches: int = 7):
    """One target, one past-only and one known-future series, with gaps."""
    rng = np.random.default_rng(0)
    t = patches * 32
    values = np.cumsum(rng.normal(size=(1, 3, t)), axis=-1) * [[[1.0], [50.0], [0.01]]] + 5
    observed = rng.random(values.shape) > 0.1
    roles = [[ROLE_TARGET, ROLE_PAST_COVARIATE, ROLE_FUTURE_COVARIATE]]
    return (torch.tensor(values, dtype=torch.float32), torch.tensor(observed),
            torch.tensor(roles, dtype=torch.int64))


def test_released_layout_matches_the_published_parameter_count():
    with torch.device("meta"):
        base = build_model(TimesFM3Config.released_base())
    assert sum(p.numel() for p in base.parameters()) == 330_710_976
    small = build_model(TimesFM3Config.released_small())
    assert 4.5e6 < sum(p.numel() for p in small.parameters()) < 5.5e6
    with pytest.raises(ValueError):
        TimesFM3Model(TimesFM3Config.released_tiny())


def test_released_forward_shapes_and_scale_equivariance():
    model = _released_model()
    values, observed, roles = _released_batch()
    with torch.no_grad():
        out = model(values, observed, roles, num_horizon_patches=3)
        scaled = model(values * 1024.0, observed, roles, num_horizon_patches=3)
        short = model(values[..., :64], observed[..., :64], roles, num_horizon_patches=1)
    assert out.quantiles.shape == (1, 3, 224, 9) and out.point.shape == (1, 3, 224, 1)
    assert out.masked[0].tolist() == [[0, 0, 0, 0, 1, 1, 1]] * 2 + [[0] * 7]
    assert out.mean.shape == out.std.shape == (1, 3, 1)
    assert torch.equal(out.point[..., 0], out.quantiles[..., 4])
    assert torch.isfinite(out.quantiles).all() and short.quantiles.shape == (1, 3, 64, 9)
    assert torch.allclose(scaled.quantiles, out.quantiles * 1024.0, rtol=1e-3, atol=1e-2)


def test_released_model_never_sees_a_value_it_forecasts():
    """Rewrite the future from patch k on: tokens before k must not move."""
    model = _released_model()
    values, observed, roles = _released_batch()
    hidden = roles[0] != ROLE_FUTURE_COVARIATE

    def run(v, o):
        with torch.no_grad():
            tokens = model.forecast_tokens(v, o, roles, 2)
            return tokens, model.assemble(tokens, 2).quantiles

    def same(a, b):  # rounding only; a real leak moves these by orders more
        return torch.allclose(a, b, rtol=1e-6, atol=1e-6)

    before, path = run(values, observed)
    for k in range(1, 7):
        v, o = values.clone(), observed.clone()
        v[:, hidden, k * 32:] = v[:, hidden, k * 32:] * -7.0 + 1000.0
        o[:, hidden, k * 32:] = ~o[:, hidden, k * 32:]
        after, new_path = run(v, o)
        assert same(after.normalized[:, :, :k], before.normalized[:, :, :k])
        assert same(after.out_mean[:, :, :k], before.out_mean[:, :, :k])
        assert same(after.out_scale[:, :, :k], before.out_scale[:, :, :k])
        if k < 5:  # sanity: a change in the visible part does show up after it
            assert not same(after.normalized[:, hidden, k:], before.normalized[:, hidden, k:])
        else:  # patches 5 and 6 are the horizon: nothing at all may change
            assert same(new_path, path)
    # Known-future covariates are read two patches ahead, and no further.
    v = values.clone()
    v[:, ~hidden, 5 * 32:] += 3.0
    after, _ = run(v, observed)
    assert same(after.normalized[:, :, :3], before.normalized[:, :, :3])
    assert not same(after.normalized[:, :, 3], before.normalized[:, :, 3])


def test_released_forecaster_round_trip(tmp_path):
    model = _released_model()
    raw, packed = tmp_path / "raw.pt", tmp_path / "packed.pt"
    torch.save({"config": model.config, "model": model.state_dict()}, raw)
    package_checkpoint(str(raw), str(packed), meta={"name": "released"}, half=False)
    f = TimesFM3Forecaster.from_checkpoint(str(packed), device="cpu")
    direct = TimesFM3Forecaster(model.config, model=model, device="cpu")
    entry = ModelRegistry().add_checkpoint(str(packed), device="cpu")
    assert entry.meta["max_horizon_single_pass"] is None  # any horizon

    t = np.arange(400)
    y = 50 + 5 * np.sin(2 * np.pi * t / 24)
    past = np.where(t % 7 == 0, np.nan, y * 3)
    y_gaps = y.copy()
    y_gaps[:70] = np.nan  # two empty leading patches
    y_gaps[200:210] = np.nan
    horizon = 300  # longer than max_horizon_len: still a single pass
    flag = np.zeros(400 + horizon)
    flag[450] = 1.0  # a known event, never seen before
    kwargs = dict(past_covariates=[past], future_covariates=[flag])
    r = f.forecast([y_gaps, y], horizon, **kwargs)
    assert r.point.shape == (2, horizon) and r.quantiles.shape == (2, horizon, 9)
    assert np.isfinite(r.quantiles).all() and (np.diff(r.quantiles, axis=-1) >= 0).all()
    assert np.array_equal(r.point, r.quantiles[..., 4])
    again = direct.forecast([y_gaps, y], horizon, **kwargs)
    np.testing.assert_allclose(r.quantiles, again.quantiles, rtol=1e-5)
    # Degenerate histories: constant, all zero, shorter than one patch.
    for history in (np.full(100, 7.0), np.zeros(100), np.arange(5.0)):
        flat = f.forecast([history], 40)
        assert np.isfinite(flat.quantiles).all()
