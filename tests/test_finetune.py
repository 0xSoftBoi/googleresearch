import os
import runpy

import numpy as np
import pytest
import torch

from timesfm3 import TimesFM3Config, TimesFM3Forecaster, TimesFM3Model, build_model
from timesfm3.checkpoint import package_checkpoint
from timesfm3.cli import main
from timesfm3.data.real import RealSource, RealWindowDataset, load_csv_dataset
from timesfm3.finetune import finetune
from timesfm3.released_train import LABEL_CLIP, released_loss
from timesfm3.train import train


COMPARE = os.path.join(os.path.dirname(__file__), "..", "scripts", "compare_starters.py")


@pytest.fixture(scope="module")
def base_ckpt(tmp_path_factory):
    cfg = TimesFM3Config.tiny()
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("ft")
    raw = d / "raw.pt"
    torch.save({"config": cfg, "model": TimesFM3Model(cfg).state_dict()}, raw)
    packed = d / "base.pt"
    package_checkpoint(str(raw), str(packed), meta={
        "name": "tiny-base", "corpus": ["ETTh1"], "holdout": ["italy-day-ahead"],
    })
    return str(packed)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    t = np.arange(1200)
    a = 10 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(t))
    b = 5 + 2 * np.cos(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(t))
    return np.stack([a, b])


def test_tail_windows_never_touch_training_region(panel):
    cfg = TimesFM3Config.tiny()
    src = RealSource("p", panel.astype(np.float32), periods=())
    tail = RealWindowDataset(cfg, [src], context_patches=2, horizon_patches=1,
                             train_fraction=0.8, tail=True, seed=1, strides=(1,))
    head = RealWindowDataset(cfg, [src], context_patches=2, horizon_patches=1,
                             train_fraction=0.8, seed=1, strides=(1,))
    split = int(1200 * 0.8)
    tail_vals = panel[:, split:]
    it = iter(tail)
    for _ in range(20):
        v = next(it)["values"][0].numpy()
        # every tail window must be found verbatim in the tail region
        assert any(np.allclose(tail_vals[c, i:i + len(v)], v)
                   for c in range(2) for i in range(tail_vals.shape[1] - len(v) + 1))
    with pytest.raises(ValueError):
        next(iter(RealWindowDataset(cfg, [src], context_patches=40, horizon_patches=1,
                                    train_fraction=0.99, tail=True, strides=(1,))))


def test_csv_cache_notices_changes_and_weight_power(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("1,2\n3,4\n5,6\n")
    os.utime(p, (1, 1))
    load = lambda: load_csv_dataset(str(p), "s", (), skip_first_col=False, cache=True)
    first = load()
    p.write_text("9,9\n9,9\n9,9\n")  # same size and time: served from the cache
    os.utime(p, (1, 1))
    assert np.array_equal(load().values, first.values)
    os.utime(p, (2, 2))
    assert (load().values == 9).all()

    sources = [RealSource(n, np.zeros((c, 100), np.float32), ()) for n, c in (("a", 1), ("b", 9))]
    cfg = TimesFM3Config.tiny()
    assert np.allclose(RealWindowDataset(cfg, sources).source_probs, [0.1, 0.9])
    assert np.allclose(RealWindowDataset(cfg, sources, weight_power=0.5).source_probs, [0.25, 0.75])


def test_finetune_writes_package_and_evaluates(base_ckpt, panel, tmp_path):
    out = tmp_path / "ft.pt"
    rep = finetune(panel, base_ckpt, str(out), name="ft", steps=4, batch_size=4,
                   context_patches=2, horizon_patches=1, eval_windows=3, device="cpu",
                   verbose=False, periods=(24,))
    assert out.exists() and not (tmp_path / "ft.pt.train.pt").exists()
    assert rep.steps == 4 and np.isfinite(rep.best_val_loss)
    f = TimesFM3Forecaster.from_checkpoint(str(out), device="cpu")
    assert f.meta["name"] == "ft" and f.meta["base_checkpoint"] == base_ckpt
    assert f.meta["finetune_series"] == 2
    assert f.meta["corpus"] == ["ETTh1", "fine-tuning data: ft"]
    assert "holdout" not in f.meta and f.meta["base_holdout"] == ["italy-day-ahead"]
    check = runpy.run_path(COMPARE)["check_provenance"]
    clean = {"corpus": ["ETTh1"], "holdout": ["italy-day-ahead"]}
    check("candidate", clean)
    # Also refused: fine-tuned files written before the metadata was corrected.
    for meta in (f.meta, {**clean, "base_checkpoint": base_ckpt}):
        with pytest.raises(SystemExit, match="fine-tuned"):
            check("candidate", meta)
    ev = rep.evaluation
    assert "error" not in ev
    assert {s["model"] for s in ev["scores"]} == {"base", "ft", "ewma", "ar4", "last-value"}
    assert ev["context"] == 64 and ev["horizon"] == 32

    with pytest.raises(ValueError):
        finetune(panel[:, :100], base_ckpt, str(tmp_path / "short.pt"), steps=1,
                 context_patches=2, horizon_patches=1, device="cpu", verbose=False)


def test_finetune_follows_a_change_of_units(base_ckpt, panel, tmp_path):
    """Same held-out scores in any units, and no weight depends on the tail."""
    def run(values, evaluate=True):
        out = str(tmp_path / "units.pt")
        rep = finetune(values, base_ckpt, out, name="ft", steps=4, batch_size=4, lr=1e-3,
                       context_patches=2, horizon_patches=1, eval_windows=3, device="cpu",
                       verbose=False, evaluate=evaluate)
        return rep, torch.load(out, weights_only=False)["model"]

    ref, weights = run(panel)
    loss = {s["model"]: s["mean_loss"] for s in ref.evaluation["scores"]}
    assert loss["ft"] != loss["base"]
    for scale, shift in ((1e-5, 0), (1, 1e4)):
        rep, _ = run(panel * scale + shift)
        moved = {s["model"]: s["mean_loss"] / scale for s in rep.evaluation["scores"]}
        assert moved["ft"] == pytest.approx(loss["ft"], rel=1e-3)
        assert rep.best_val_loss == pytest.approx(ref.best_val_loss, rel=1e-3)

    # Rescaling only the held-out tail must leave the validation loss, which
    # is unit-free, and hence the chosen weights as they were.
    tail = panel.copy()
    tail[:, 960:] = tail[:, 960:] * 3 + 7
    _, other = run(tail, evaluate=False)
    assert all(torch.allclose(weights[k].float(), other[k].float(), atol=1e-3) for k in weights)


def test_finetune_cli(base_ckpt, panel, tmp_path, capsys):
    p = tmp_path / "panel.csv"
    p.write_text("a,b\n" + "\n".join(f"{x:.4f},{y:.4f}" for x, y in panel.T) + "\n")
    out = tmp_path / "cli.pt"
    assert main(["finetune", str(p), "--out", str(out), "--from", base_ckpt, "--name", "mine",
                 "--steps", "3", "--batch-size", "4", "--context-patches", "2",
                 "--horizon-patches", "1", "--windows", "3", "--device", "cpu"]) == 0
    text = capsys.readouterr().out
    assert "fine-tuned vs base" in text and "serve it:" in text and out.exists()
    assert main(["models", "--no-bundled", "-c", f"mine={out}", "--device", "cpu"]) == 0
    assert "* mine" in capsys.readouterr().out


def test_anomalies_cli(tmp_path, capsys):
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 0.1, 200)) + 20
    x[150] += 5
    p = tmp_path / "s.csv"
    p.write_text("t,x\n" + "\n".join(
        f"{np.datetime64('2024-01-01') + np.timedelta64(i, 'D')},{v:.4f}" for i, v in enumerate(x)
    ) + "\n")
    assert main(["anomalies", str(p), "--model", "last-value", "--context", "32", "--block", "8",
                 "--no-bundled"]) == 0
    text = capsys.readouterr().out
    assert "anomalies in" in text and "2024-05-30" in text  # index 150 as a date
    assert main(["anomalies", str(p), "--model", "last-value", "--context", "32", "--block", "8",
                 "--no-bundled", "--json"]) == 0
    import json
    j = json.loads(capsys.readouterr().out)
    assert j["series"][0]["name"] == "x" and any(a["index"] == 150 for a in j["series"][0]["anomalies"])


def test_released_training_lowers_the_loss_and_finetunes(panel, tmp_path):
    cfg = TimesFM3Config.released_tiny()
    src = RealSource("p", panel.astype(np.float32), periods=(24,))
    shape = dict(context_patches=4, horizon_patches=2)
    raw = tmp_path / "raw.pt"
    history: list = []
    torch.manual_seed(0)
    train(  # train() hands released configs to train_released()
        cfg, steps=60, batch_size=8, peak_lr=1e-3, warmup_steps=5, device="cpu",
        dataset=RealWindowDataset(cfg, [src], strides=(1,), seed=1, **shape),
        val_dataset=RealWindowDataset(cfg, [src], strides=(1,), seed=2, tail=True, **shape),
        val_every=1_000, val_batches=2, log_every=10, checkpoint_path=str(raw),
        history=history, verbose=False, **shape,
    )
    losses = [h["train_loss"] for h in history if "train_loss" in h]
    assert losses[-1] < 0.8 * losses[0]

    base, out = tmp_path / "base.pt", tmp_path / "ft.pt"
    package_checkpoint(str(raw), str(base), meta={"name": "released-tiny"})
    rep = finetune(panel, str(base), str(out), name="ft", steps=3, batch_size=4,
                   context_patches=2, horizon_patches=1, eval_windows=2, device="cpu",
                   verbose=False)
    assert np.isfinite(rep.best_val_loss) and "error" not in rep.evaluation

    flat_tail = panel.copy()
    flat_tail[:, int(1200 * 0.8):] = 7.0  # nothing to validate on: refuse before training
    never = tmp_path / "never.pt"
    with pytest.raises(ValueError, match="nothing was trained"):
        finetune(flat_tail, str(base), str(never), steps=3, context_patches=2,
                 horizon_patches=1, device="cpu", verbose=False)
    assert not never.exists()


def test_released_loss_is_bounded_on_flat_histories():
    """The windows that dominated the starter's validation loss: constant, then not."""
    cfg = TimesFM3Config.released_tiny()
    torch.manual_seed(0)
    model = build_model(cfg)
    values = torch.zeros(1, 3, 192)
    values[0, 0, 96:] = 30.0 * torch.sin(torch.arange(96.0))  # flat for three patches
    values[0, 1] = torch.sin(torch.arange(192.0))
    values[0, 2] = 1.0 + 1e-3 * torch.sin(torch.arange(192.0))
    values[0, 2, 160:] = 500.0  # nearly flat, then a jump of 700,000 std
    observed = torch.ones(1, 3, 192, dtype=torch.bool)
    roles = torch.zeros(1, 3, dtype=torch.int64)
    tokens = model.forecast_tokens(values, observed, roles, 2)
    assert tokens.flat[0].tolist() == [[True] * 3 + [False] * 3, [False] * 6, [False] * 6]
    loss = released_loss(cfg, tokens, values, observed, roles, 2)
    loss.backward()
    assert 0 < loss.item() < LABEL_CLIP
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_holdout_blocks_resampled_copies():
    from timesfm3.data.holdout import HOLDOUT_NAME, training_conflicts

    assert training_conflicts(["ETTh1", "ETTm1", "ETTm2", "exchange"]) == ["ETTm2"]
    assert training_conflicts(["ETTh1", "ETTm2"], [HOLDOUT_NAME]) == []
