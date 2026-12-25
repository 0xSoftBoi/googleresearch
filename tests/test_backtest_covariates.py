"""Covariate-aware walk-forward backtests (``run_backtest``, CLI, ``/v1/backtest``).

Offline: a covariate "oracle" stands in for Chronos-2 / TimesFM-3 so the
window slicing itself is checked -- if the backtest handed a model its
covariates one step off, the oracle's zero error would not be zero.
"""

import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from timesfm3.cli import main
from timesfm3.forecaster import ForecastResult
from timesfm3.serving.app import create_app, run_backtest
from timesfm3.serving.registry import DEFAULT_QUANTILES, ModelRegistry


class CovariateOracle:
    """Forecasts ``10 + 5 * f`` from the horizon segment of the first future
    covariate ``f`` (the panel's generating rule), else the last value."""

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.seen: list[tuple[int, list[int], list[int]]] = []

    def forecast(self, targets, horizon, past_covariates=(), future_covariates=()):
        C = len(targets[0])
        self.seen.append((C, [len(p) for p in past_covariates], [len(f) for f in future_covariates]))
        if future_covariates:
            path = 10 + 5 * np.asarray(future_covariates[0][C:], dtype=np.float64)
        else:
            path = np.full(horizon, float(targets[0][-1]))
        point = path[None]
        q = point[..., None] + np.linspace(-0.4, 0.4, len(DEFAULT_QUANTILES))
        return ForecastResult(point=point, quantiles=q, quantile_levels=DEFAULT_QUANTILES)


@pytest.fixture()
def panel():
    rng = np.random.default_rng(0)
    n = 400
    promo = (rng.random(n) < 0.3).astype(float)
    temp = rng.normal(size=n)
    y = 10 + 5 * promo  # fully determined by the known-ahead flag
    return y, promo, temp


@pytest.fixture()
def oracle_registry():
    reg = ModelRegistry()
    oracle = CovariateOracle()
    reg.add_forecaster("oracle", oracle, kind="test", supports_covariates=True)
    return reg, oracle


def test_backtest_aligns_covariate_windows(oracle_registry, panel):
    reg, oracle = oracle_registry
    y, promo, temp = panel
    rep = run_backtest(reg, [y], 64, 8, ["oracle", "ewma"], "last-value", 10,
                       past_covariates=[temp], future_covariates=[promo],
                       ablate_covariates=True)
    scores = {s["model"]: s for s in rep["scores"]}
    assert set(scores) == {"oracle", "oracle-nocov", "ewma", "last-value"}
    assert scores["oracle"]["mean_loss"] == 0.0  # exact: aligned to the step
    assert scores["oracle"]["used_covariates"] is True
    assert scores["oracle-nocov"]["used_covariates"] is False
    assert scores["oracle-nocov"]["mean_loss"] > 0
    assert not scores["ewma"]["used_covariates"]  # classical: univariate on the same windows
    # the covariate run saw context-length past and context+horizon future
    with_cov = [s for s in oracle.seen if s[2]]
    assert with_cov and all(s == (64, [64], [72]) for s in with_cov)
    assert all(s == (64, [], []) for s in oracle.seen if not s[2])
    assert scores["oracle"]["n"] == scores["oracle-nocov"]["n"] == scores["ewma"]["n"]


def test_backtest_nocov_name_works_as_reference(oracle_registry, panel):
    reg, _ = oracle_registry
    y, promo, _ = panel
    rep = run_backtest(reg, [y], 64, 8, ["oracle"], "oracle-nocov", 10,
                       future_covariates=[promo])
    s = {r["model"]: r for r in rep["scores"]}
    assert s["oracle-nocov"]["verdict"] == "reference"
    assert s["oracle"]["ratio"] == 0.0 and s["oracle"]["verdict"] == "better"


def test_backtest_ablation_name_collision(oracle_registry, panel):
    reg, _ = oracle_registry
    reg.add_forecaster("oracle-nocov", CovariateOracle(), kind="test")
    y, promo, _ = panel
    with pytest.raises(ValueError, match="'oracle-nocov' is itself a registered model"):
        run_backtest(reg, [y], 64, 8, ["oracle"], "last-value", 5,
                     future_covariates=[promo], ablate_covariates=True)
    r = TestClient(create_app(registry=reg)).post("/v1/backtest", json={
        "series": [{"values": y.tolist()}], "future_covariates": [{"values": promo.tolist()}],
        "context": 64, "horizon": 8, "windows": 5, "models": ["oracle"], "ablate_covariates": True,
    })
    assert r.status_code == 400 and "oracle-nocov" in r.json()["detail"]


def test_backtest_covariates_must_match_series_length(oracle_registry, panel):
    reg, _ = oracle_registry
    y, promo, _ = panel
    with pytest.raises(ValueError, match="same number of steps"):
        run_backtest(reg, [y], 64, 8, ["oracle"], "last-value", 5, future_covariates=[promo[:-1]])


def test_backtest_without_covariates_is_unchanged(oracle_registry, panel):
    reg, _ = oracle_registry
    y, _, _ = panel
    rep = run_backtest(reg, [y], 64, 8, ["oracle"], "last-value", 5, ablate_covariates=True)
    assert {s["model"] for s in rep["scores"]} == {"oracle", "last-value"}
    assert not any(s["used_covariates"] for s in rep["scores"])


def _write_csv(path, y, promo, temp):
    lines = ["t,sales,promo,temp"] + [
        f"{i},{a:.4f},{b:.0f},{c:.4f}" for i, (a, b, c) in enumerate(zip(y, promo, temp))
    ]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_cli_backtest_with_covariates_and_ablation(tmp_path, panel, capsys):
    y, promo, temp = panel
    y = y + np.random.default_rng(1).normal(0, 0.2, len(y))
    csv = _write_csv(tmp_path / "d.csv", y, promo, temp)
    # bundled starter: a covariate-capable TimesFM-3 checkpoint, offline
    assert main(["backtest", csv, "--context", "96", "-H", "12", "--windows", "4",
                 "--models", "starter-small,ewma", "--future-covariates", "promo",
                 "--past-covariates", "temp", "--ablate-covariates", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    # targets default to every column that is not a covariate: t (an index) and sales
    used = {s["model"]: s["used_covariates"] for s in j["scores"]}
    assert used == {"starter-small": True, "starter-small-nocov": False,
                    "ewma": False, "last-value": False}
    # the table marks covariate runs with '*'
    assert main(["backtest", csv, "--context", "96", "-H", "12", "--windows", "4",
                 "--models", "starter-small", "--future-covariates", "promo",
                 "--targets", "sales", "--ablate-covariates"]) == 0
    out = capsys.readouterr().out
    assert "1 target series" in out and "starter-small*" in out and "starter-small-nocov " in out


def test_cli_backtest_unknown_covariate_column(tmp_path, panel, capsys):
    csv = _write_csv(tmp_path / "d.csv", *panel)
    assert main(["backtest", csv, "--context", "96", "-H", "12", "--no-bundled",
                 "--future-covariates", "ghost"]) == 1
    assert "ghost" in capsys.readouterr().err


@pytest.mark.parametrize("flags, message", [
    (["--targets", "sales", "--future-covariates", "sales,promo"], "['sales'] listed more than once"),
    (["--targets", "sales", "--past-covariates", "sales"], "['sales'] listed more than once"),
    (["--past-covariates", "promo", "--future-covariates", "promo"], "['promo'] listed more than once"),
    (["--future-covariates", "promo,promo"], "['promo'] listed more than once"),
    (["--future-covariates", "t,sales,promo,temp"], "no target columns left"),
])
def test_cli_backtest_rejects_bad_column_roles(tmp_path, panel, capsys, flags, message):
    csv = _write_csv(tmp_path / "d.csv", *panel)
    assert main(["backtest", csv, "--context", "96", "-H", "12", "--no-bundled", *flags]) == 1
    assert message in capsys.readouterr().err


def test_api_backtest_with_covariates(oracle_registry, panel):
    reg, _ = oracle_registry
    y, promo, _ = panel
    client = TestClient(create_app(registry=reg))
    vals = lambda x: {"values": [float(v) for v in x]}
    r = client.post("/v1/backtest", json={
        "series": [vals(y)], "future_covariates": [vals(promo)], "context": 64,
        "horizon": 8, "windows": 5, "models": ["oracle"], "reference": "oracle-nocov",
    })
    assert r.status_code == 200, r.text
    s = {x["model"]: x for x in r.json()["scores"]}
    assert s["oracle"]["mean_loss"] == 0.0 and s["oracle"]["used_covariates"]
    assert s["oracle-nocov"]["verdict"] == "reference"
    # billed per row: naming oracle-nocov and asking for the ablation is one run, not two
    r = client.post("/v1/backtest", json={
        "series": [vals(y)], "future_covariates": [vals(promo)], "context": 64, "horizon": 8,
        "windows": 5, "models": ["oracle", "oracle-nocov"], "ablate_covariates": True,
    })
    assert r.status_code == 200 and len(r.json()["scores"]) == 3  # + the last-value reference
    assert r.headers["x-usage-points"] == str(1 * 5 * 8 * 3)
    r = client.post("/v1/backtest", json={
        "series": [vals(y)], "context": 64, "horizon": 8, "windows": 5,
        "models": ["ghost-nocov"],
    })
    assert r.status_code == 404
