"""The free edge's POST /v1/volatility must reproduce the Python service.

Drives the real Worker (cloudflare/src/index.js, edge-native mode: no
API_ORIGIN) under Node and compares its responses with
``timesfm3.serving.app.variance_report`` on the same returns: RiskMetrics,
HAR and the Moreira-Muir weights.  Also checks the request validation and
that gateway mode still proxies the route upstream and the x402 price
still gates it.  Skipped when Node or
cloudflare/node_modules (``cd cloudflare && npm ci``) is absent.
"""

import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from timesfm3.serving.app import variance_report

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKER = ROOT / "cloudflare" / "src" / "index.js"
node = shutil.which("node")
pytestmark = [
    pytest.mark.skipif(node is None, reason="node not installed"),
    pytest.mark.skipif(not (ROOT / "cloudflare" / "node_modules").is_dir(),
                       reason="cloudflare/node_modules missing (cd cloudflare && npm ci)"),
]

# Tight: both sides run the same float64 arithmetic; only summation order,
# the 4x4 solve and libm's log differ.
RTOL = 1e-10

DRIVER = """
import app from %s;
let input=''; process.stdin.on('data',d=>input+=d); process.stdin.on('end',async()=>{
  const p=JSON.parse(input), seen=[];
  globalThis.fetch=async(url,init)=>{
    // x402 facilitator discovery, else the gateway's upstream.
    if (String(url).endsWith('/supported')) return Response.json({kinds:[{x402Version:2,scheme:'exact',network:'eip155:84532'}],extensions:[],signers:{}});
    seen.push({url:String(url), method:init.method, body:await new Response(init.body).text()});
    return Response.json({upstream:true}); };
  const env={...p.env, ASSETS:{fetch:async()=>new Response('not found',{status:404})}};
  const out=[];
  for (const b of p.bodies) {
    const res=await app.fetch(new Request('http://edge.test/v1/volatility',{method:'POST',headers:{'content-type':'application/json'},body:typeof b==='string'?b:JSON.stringify(b)}), env, {waitUntil(){}});
    const text=await res.text(), pr=res.headers.get('payment-required');
    out.push({status:res.status, points:res.headers.get('x-usage-points'), body:text?JSON.parse(text):null, payment_required:pr?JSON.parse(Buffer.from(pr,'base64').toString()):null});
  }
  console.log(JSON.stringify({out, seen}));
});
""" % json.dumps(WORKER.as_uri())


def _worker(bodies: list, env: dict | None = None) -> dict:
    out = subprocess.run(
        [node, "--input-type=module", "-e", DRIVER],
        input=json.dumps({"bodies": bodies, "env": env or {}}),
        capture_output=True, text=True, check=True, cwd=ROOT,
    )
    return json.loads(out.stdout)


def _cases() -> dict:
    rng = np.random.default_rng(11)
    calm = rng.normal(0, 0.006, 900)
    # GARCH(1,1)-style clustering with a crash day, long enough to exercise the 756-day HAR window.
    n, var, vol = 1400, 1e-4, np.empty(1400)
    for t in range(n):
        vol[t] = rng.normal(0, np.sqrt(var))
        var = 2e-6 + 0.09 * vol[t] ** 2 + 0.89 * var
    vol[1000] = -0.2
    zeros = rng.normal(0, 0.01, 400)
    zeros[rng.random(400) < 0.15] = 0.0  # stale prices / holidays: hits the realized-variance floor
    short = rng.normal(0, 0.02, 75)  # just over the 60-return minimum
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, 600)))
    return {
        "calm": dict(returns=calm, horizon=5, vol_target=0.10, max_leverage=3.0),
        "volatile": dict(returns=vol, horizon=21, vol_target=0.15, max_leverage=2.0),
        "zero_days": dict(returns=zeros, horizon=1, vol_target=0.2, max_leverage=5.0),
        "short": dict(returns=short, horizon=252, vol_target=0.05, max_leverage=0.5),
        "prices": dict(prices=prices, horizon=10, vol_target=0.12, max_leverage=4.0),
    }


def test_volatility_matches_python():
    cases = _cases()
    bodies = []
    for c in cases.values():
        b = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        bodies.append(b)
    got = _worker(bodies)["out"]
    worst = 0.0
    for (name, c), res in zip(cases.items(), got):
        assert res["status"] == 200, (name, res)
        assert res["points"] == str(c["horizon"])
        r = c["returns"] if "returns" in c else np.diff(np.log(c["prices"]))
        ref = variance_report(r[np.isfinite(r)], c["horizon"], c["vol_target"], c["max_leverage"])
        js = res["body"]
        assert js["horizon"] == ref["horizon"] and js["n_returns"] == ref["n_returns"], name
        assert isinstance(js["latency_ms"], (int, float))
        assert [f["model"] for f in js["forecasts"]] == [f["model"] for f in ref["forecasts"]] == ["riskmetrics", "har"]
        pairs = [(js["realized_vol_annualized"], ref["realized_vol_annualized"])]
        for fj, fp in zip(js["forecasts"], ref["forecasts"]):
            assert len(fj["variance_path"]) == c["horizon"]
            pairs += list(zip(fj["variance_path"], fp["variance_path"]))
            pairs += [(fj[k], fp[k]) for k in ("mean_variance", "annualized_vol", "weight")]
        a, b = np.array(pairs).T
        np.testing.assert_allclose(a, b, rtol=RTOL, atol=0, err_msg=name)
        worst = max(worst, float(np.max(np.abs(a - b) / np.abs(b))))
    print(f"max relative difference JS vs Python: {worst:.3e}")


def test_volatility_validation_matches_python_statuses():
    ok = np.random.default_rng(0).normal(0, 0.01, 80).tolist()
    bodies = [
        {},                                         # neither returns nor prices -> 400
        {"returns": [0.01] * 10},                   # < 60 returns -> 400
        {"prices": [1, -1] * 40},                   # non-positive prices -> 422
        {"returns": ok, "horizon": 0},              # horizon out of 1..252 -> 422
        {"returns": ok, "horizon": 253},
        {"returns": ok, "horizon": 2.5},
        {"returns": ok, "vol_target": 0},           # vol_target in (0, 2] -> 422
        {"returns": ok, "vol_target": 2.5},
        {"returns": ok, "max_leverage": 0},         # max_leverage in (0, 20] -> 422
        {"returns": ok, "max_leverage": 21},
        {"returns": ok[:30] + [None] + ok[30:]},    # nulls are not numbers -> 422
        {"returns": ok, "horizon": 252, "vol_target": 2.0, "max_leverage": 20},  # edges accepted
        [1, 2, 3],                                  # not an object -> 422
        "not json",                                 # -> 422
    ]
    got = [r["status"] for r in _worker(bodies)["out"]]
    assert got == [400, 400, 422, 422, 422, 422, 422, 422, 422, 422, 422, 200, 422, 422]


def test_gateway_mode_still_proxies_volatility():
    body = {"returns": [0.01, -0.01] * 40, "horizon": 3}
    res = _worker([body], env={"API_ORIGIN": "http://upstream.test/"})
    assert res["out"][0]["status"] == 200 and res["out"][0]["body"] == {"upstream": True}
    assert res["seen"] == [{"url": "http://upstream.test/v1/volatility", "method": "POST", "body": json.dumps(body, separators=(",", ":"))}]


def test_x402_price_still_gates_volatility():
    env = {"X402_PAY_TO": "0x" + "11" * 20, "X402_PAYWALL_EDGE_NATIVE": "1"}
    res = _worker([{"returns": [0.01, -0.01] * 40}], env=env)["out"][0]
    assert res["status"] == 402
    accept = res["payment_required"]["accepts"][0]
    assert res["payment_required"]["resource"]["url"].endswith("/v1/volatility")
    assert accept["amount"] == "5000"  # the $0.005 PRICED entry, in 6-decimal USDC units
