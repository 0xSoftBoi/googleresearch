"""The Cloudflare Worker's JS port must reproduce the Python numbers.

Runs cloudflare/public/js/forecast.js under Node on the same inputs the
Python registry / backtest see and compares point forecasts, quantile bands,
and the backtest report, and cloudflare/public/js/timesfm3-onnx.js against
TimesFM3Forecaster on the bundled starter.  Skipped when Node is not installed.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest

from timesfm3.serving.app import run_backtest
from timesfm3.serving.registry import CLASSICAL, ModelRegistry

JS = "cloudflare/public/js/forecast.js"
node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="node not installed")


def _run_js(script: str, payload: dict) -> dict:
    out = subprocess.run(
        [node, "--input-type=module", "-e", script], input=json.dumps(payload),
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(5)
    t = np.arange(700)
    a = 10 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.4, len(t))
    b = np.cumsum(rng.normal(0, 0.2, len(t))) + 50
    b[[10, 300]] = np.nan
    return [a, b]


def test_baselines_and_bands_match(panel):
    reg = ModelRegistry.from_env(include_bundled=False)
    horizon = 12
    expected = {}
    for name in CLASSICAL:
        r = reg.get(name).forecast(panel, horizon)
        expected[name] = {"point": r.point.tolist(), "quantiles": r.quantiles.tolist()}
    payload = {"series": [[None if not np.isfinite(v) else float(v) for v in s] for s in panel],
               "horizon": horizon, "models": list(CLASSICAL)}
    got = _run_js(f"""
import * as F from './{JS}';
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',()=>{{
  const p=JSON.parse(input); const out={{}};
  for (const m of p.models) out[m]=F.forecastClassical(m, p.series, p.horizon);
  console.log(JSON.stringify(out));
}});""", payload)
    for name in CLASSICAL:
        np.testing.assert_allclose(got[name]["point"], expected[name]["point"], rtol=1e-6, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(got[name]["quantiles"], expected[name]["quantiles"], rtol=1e-5, atol=1e-5, err_msg=name)


def test_backtest_report_matches(panel):
    reg = ModelRegistry.from_env(include_bundled=False)
    models = ["ewma", "ar4", "drift", "ctx-mean"]
    ref = run_backtest(reg, panel, 96, 24, models, "last-value", 8)
    payload = {"series": [[None if not np.isfinite(v) else float(v) for v in s] for s in panel],
               "models": models}
    got = _run_js(f"""
import * as F from './{JS}';
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',async()=>{{
  const p=JSON.parse(input);
  const fn=async(m,ctx,h)=>F.forecastClassical(m,[ctx],h,false).point[0];
  console.log(JSON.stringify(await F.runBacktest(fn, p.series, 96, 24, p.models, 'last-value', 8)));
}});""", payload)
    assert got["windows_per_series"] == ref["windows_per_series"]
    assert got["reference_loss"] == pytest.approx(ref["reference_loss"], rel=1e-6)
    by_py = {s["model"]: s for s in ref["scores"]}
    by_js = {s["model"]: s for s in got["scores"]}
    assert set(by_js) == set(by_py)
    for m, s in by_py.items():
        j = by_js[m]
        assert j["mean_loss"] == pytest.approx(s["mean_loss"], rel=1e-6)
        assert j["ratio"] == pytest.approx(s["ratio"], rel=1e-6)
        assert j["n"] == s["n"] and j["n_effective"] == pytest.approx(s["n_effective"], rel=1e-6)
        if s["p_value"] is not None:
            assert j["p_value"] == pytest.approx(s["p_value"], abs=2e-6)   # erfc approximation
            assert j["win_rate"] == pytest.approx(s["win_rate"])
            # different RNGs: bootstrap intervals agree to a few percent
            assert j["ci_low"] == pytest.approx(s["ci_low"], rel=0.05)
            assert j["ci_high"] == pytest.approx(s["ci_high"], rel=0.05)
            assert j["verdict"] == s["verdict"]


def test_anomaly_scores_match(panel):
    from timesfm3.anomaly import detect_anomalies

    entry = ModelRegistry.from_env(include_bundled=False).get("last-value")
    x = panel[1]
    got = _run_js(f"""
import * as F from './{JS}';
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',async()=>{{
  const x=JSON.parse(input), out=[];
  const fn=async(c,h)=>{{const r=F.forecastClassical('last-value',[c],h);return {{point:r.point[0],quantiles:r.quantiles[0]}};}};
  for (const b of [0,2]) out.push((await F.detectAnomalies(fn,x,96,24,1,b)).scores);
  console.log(JSON.stringify(out));
}});""", [None if not np.isfinite(v) else float(v) for v in x])
    for scores, min_band in zip(got, (0, 2)):
        ref = detect_anomalies(entry, x, 96, 24, 1, min_band=min_band).scores
        np.testing.assert_allclose(np.array(scores, dtype=float), ref, rtol=1e-5, atol=1e-5)


def test_browser_scale_of_a_noisy_constant():
    from timesfm3.scaling import SeriesScale

    x = 7 * (1 + np.finfo(float).eps * np.random.default_rng(0).integers(-2, 3, 200))
    x[50] = 7 * (1 + 40 * np.finfo(float).eps)
    got = _run_js("""
import { fitScale } from './cloudflare/public/js/timesfm3-onnx.js';
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',()=>console.log(JSON.stringify(fitScale(JSON.parse(input)))));
""", x.tolist())
    ref = SeriesScale.fit(x)
    assert (got["center"], got["scale"]) == pytest.approx((ref.center, ref.scale), rel=1e-14)
    assert np.abs(x - got["center"]).max() <= got["noise"] < 1e-12


@pytest.mark.parametrize("scale, shift", [(1.0, 0.0), (1e-5, 0.0), (1.0, 1e5)])
def test_browser_forecaster_matches(scale, shift):
    """Same numbers as the Python forecaster, also far from unit scale."""
    from timesfm3 import TimesFM3Forecaster

    rng = np.random.default_rng(6)
    t = np.arange(600)
    x = np.stack([
        3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.4, len(t)),
        np.cumsum(rng.normal(0, 0.3, len(t))),
        np.sin(2 * np.pi * t / 24),
        np.full(len(t), 2.0),
    ]) * scale + shift
    x[0, 50:60] = np.nan
    x[0, 70] = 1.79e308  # beyond float32: missing in both
    x[3] *= 1 + np.finfo(float).eps * rng.integers(-2, 3, len(t))
    context, horizon = 300, 300  # rolls once: one pass is 256 steps
    past, future = x[:, :context], x[2:, : context + horizon]
    f = TimesFM3Forecaster.from_checkpoint("timesfm3/assets/starter-small.pt", device="cpu")
    ref = f.forecast(list(past[[0, 3]]), horizon, [past[1]], list(future))
    as_json = lambda rows: [[None if np.isnan(v) else float(v) for v in r] for r in rows]
    got = _run_js("""
import fs from 'node:fs';
import * as ort from './cloudflare/public/vendor/ort/ort.wasm.min.mjs';
import { TimesFM3Browser } from './cloudflare/public/js/timesfm3-onnx.js';
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',async()=>{
  const base='cloudflare/public/models/starter-small';
  ort.env.wasm.numThreads=1;
  const session=await ort.InferenceSession.create(fs.readFileSync(base+'.onnx'),{executionProviders:['wasm']});
  const model=new TimesFM3Browser(ort,session,JSON.parse(fs.readFileSync(base+'.json','utf8')));
  console.log(JSON.stringify(await model.forecast(JSON.parse(input))));
});""", {"targets": as_json(past[[0, 3]]), "pastCovariates": as_json(past[[1]]),
         "futureCovariates": as_json(future), "horizon": horizon})
    for i, unit in enumerate((3 * scale, 1e-3 * (1 + abs(2 * scale + shift)))):
        np.testing.assert_allclose(got["point"][i], ref.point[i], rtol=0, atol=2e-3 * unit)
        np.testing.assert_allclose(got["quantiles"][i], ref.quantiles[i], rtol=0, atol=2e-3 * unit)
