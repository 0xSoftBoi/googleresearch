# Verification ledger

*Audit date: 2026-09-04 for sections 1–8, from a fresh clone in a clean
4-vCPU CPU-only container (torch 2.14.0+cpu, Python 3.11). Sections 9–16
were measured on 2026-11-21 (torch 2.15.0, Python 3.13) and section 17 on
2026-11-27 (torch 2.15.0+cpu, Python 3.11); section 18 on 2026-11-30
(torch 2.15.0+cpu, Python 3.13); each names its own commands. Every measured number in
`README.md`, `docs/PRODUCT.md`, `docs/HEDGE_FUND_APPLICATIONS.md` and
`docs/BUSINESS.md` was re-run from the commands below, and every external
citation was re-fetched and read. Verdicts:*

- **REPRODUCED** — re-run gives the printed figure (to the printed precision,
  or within the drift explained in the note).
- **PARTIAL** — the claim's mechanism was checked on a subset; the full
  original run was not repeated (and why).
- **NOT REPRODUCED** — the re-run gave a different figure; the doc has been
  corrected to what was measured.
- **UNVERIFIABLE** — no artifact or script exists that could reproduce it;
  the doc has been rewritten or the claim removed.
- **CITATION OK / CITATION FIXED** — the cited page does / did not support
  the statement attributed to it.

Nothing in this ledger was taken on trust from the earlier sessions that
wrote the documents; where a figure could not be re-derived it is marked.

---

## 1. Bundled model and model card (`docs/PRODUCT.md`, `timesfm3/assets/`)

| Claim | Verdict | Evidence |
|---|---|---|
| `starter-small.pt` is the `small` config, ≈5.2 M parameters, trained 6000 steps, batch 16, on ETTh1/ETTm1/ETTm2/exchange, holdout ETTh2 | REPRODUCED | Checkpoint `meta` block (also in `cloudflare/public/models/starter-small.json`): `num_parameters 5191808`, `training_steps 6000`, `batch_size 16`, `corpus [ETTh1, ETTm1, ETTm2, exchange]`, `holdout [ETTh2]`, `best_val_loss 45.12`, `train_minutes 26.0`, created `2026-09-01T23:28:44Z`. Instantiating `TimesFM3Config.small()` gives 5.19 M parameters. |
| The dashboard sample panel is the ETTh2 tail (~~so the demo is zero-shot~~, withdrawn in §21) | REPRODUCED | `timesfm3/serving/static/sample.csv` is byte-for-byte the last 2000 rows of `data/raw/ETTh2.csv` (same dates, max abs value diff 0.0). |
| Model-card table: ETTh2, 7 series, context 256, horizon 24, 20 windows — starter 2.183 / 0.881 / [0.751, 1.008] / p 0.085 / 78% / 140 (33) / no difference; ewma 2.309 / 0.931 / better; ar4 2.432; ar1 2.448; last-value 2.479; drift 2.488; ctx-mean 2.555 | REPRODUCED | `timesfm3 backtest timesfm3/serving/static/sample.csv --context 256 --horizon 24 --windows 20` — every cell identical. 70 s wall. |
| "tiny/small/base ≈ 1 M / 5.2 M / 334 M parameters; base = 20 layers, dim 1280, 16 heads" | REPRODUCED (with a caveat, §5) | Instantiated: tiny 0.97 M, small 5.19 M, base 334.08 M; 20 / 1280 / 16. |
| Fine-tune: "200 CPU steps (under a minute) cut MAE 2.3% versus the base model" on the ETTh2 demo panel | NOT REPRODUCED (direction yes, size no) | `timesfm3 finetune timesfm3/serving/static/sample.csv --steps 200 --periods 24,168`: 0.8 min, fine-tuned MAE 2.823 vs base 2.855 = **−1.1%**, verdict vs last-value "no difference"; AR(4) 2.471 ("better") beat both on that tail. Same seed (`seed=0`), different torch build. Doc now reports the range and the AR(4) result. |
| Anomalies: "on seasonal test data with two planted spikes, the bundled model flags exactly those two with no false alarms; EWMA misses one and raises five" | UNVERIFIABLE → rewritten | No script or dataset for this sentence exists in the repo. On a synthetic daily+weekly sinusoid (noise σ 0.8, ±12 spikes at t=400, 520; `--context 192 --block 24 --threshold 2`) the starter scored the spikes 1.78 / 1.90 and EWMA 0.51 / 0.98 — neither crossed the threshold of 2; nothing else scored above 2 for the starter, 54 points scored above 1 for EWMA. The only pinned behaviour is `tests/test_anomaly.py` (random walk, ±8 spikes, last-value model: both flagged, ≤6 false alarms). The paragraph now says that. |
| Test counts: "113 total" (0.3.0), "102 total" (0.2.0) | PARTIAL | Current suite: **131 passed, 3 skipped, 1 failed** — the failure (`tests/test_x402.py::test_worker_x402_flow_matches_spec`) is only because `cloudflare/node_modules` was not installed; after `npm install` in `cloudflare/` all x402 and JS-parity tests pass (8 passed). Historical counts not re-checked. |
| Docker image "~1 GB" | UNVERIFIABLE here | No Docker daemon in the audit container. |

## 2. Real-data notebook (`notebooks/timesfm3_real_data.ipynb`, README table)

| Claim | Verdict | Evidence |
|---|---|---|
| Notebook was actually executed: 5.2 M params, 25 min on CPU | REPRODUCED (provenance) | Cell execution metadata: training cell ran 03:39:03 → 04:04:02 UTC on 2026-09-01 (25.0 min, printed `wall time: 25.0 min`); git commits `bc6dfe5` (03:39) and `faebb3b` (04:04) bracket it. Execution counts are sequential 1–8. |
| Scaled-MAE table: ETTh1 +cal 0.66 / 1.10 / 0.73; ETTh1 no-cal 0.81; ETTh2 ~~zero-shot~~ (withdrawn in §21) +cal 0.76 / 1.06 / 0.92; no-cal 0.87; calendar ≈13% on ETTh2; calibration gap 0.064 | REPRODUCED (from stored outputs) | Cell outputs contain exactly 0.659 / 1.097 / 0.734, 0.807, 0.760 / 1.061 / 0.921, 0.872, "+12.9% improvement", "0.064". The notebook itself was **not** re-executed (25 min of training whose checkpoint is not shipped); the bundled starter uses the identical recipe and its ETTh2 backtest reproduced (§1). |

## 3. Hedge-fund applications (`docs/HEDGE_FUND_APPLICATIONS.md`, README)

FRED data re-downloaded 2026-09-04 (two trading days longer than the
2026-09-01 run); all 17 default instruments fetched except `GOLDPMGBD228NLBM`
(FRED 404 — the loader skips it, giving the documented 16-asset universe).

| Claim | Verdict | Evidence (`python examples/hedge_fund/…`) |
|---|---|---|
| TSMOM 1975–2026: 0 bps +5.10% / 4.53% / Sharpe 1.13 / t 7.2; 5 bps 0.89 / 5.6; 10 bps +2.95% / 0.65 / 4.1; 20 bps +0.80% / 0.18 / 1.1; long-only 10 bps +1.32% / 5.50% / 0.24 / 1.5 | REPRODUCED | `trend_following.py`: +5.11% / 4.53% / 1.13 / 7.2; +4.04% / 0.89 / 5.7; +2.96% / 0.65 / 4.1; +0.81% / 0.18 / 1.1; +1.33% / 5.50% / 0.24 / 1.5. Differences ≤0.01 from two extra days. |
| Decade decay "1980s Sharpe 1.67 → 2010s −0.53" | REPRODUCED | 1.67 and −0.52. |
| HAR vs RiskMetrics QLIKE ratios: NASDAQ 0.960 (p=0.056, tie), EURUSD 1.024, WTI 1.009, UST10Y 1.112 (worse); last-value loses by ~10³ | REPRODUCED | `volatility_forecasting.py`: 0.960 p=5.6e-02 [no difference]; 1.024; 1.009; 1.112 [worse]; last-rv ratios 415–3111. |
| Moreira–Muir overlay on NASDAQ: Sharpe 0.49 → 0.71, vol 20.1% → 15.8% | REPRODUCED | 0.49 → 0.71; 20.07% → 15.81%. |
| Signal harness net 10 bps: drift +2.19% / 1.25; AR(4) −2.78% / −1.44; EWMA placebo −0.03% / −0.87 | REPRODUCED | `model_signal.py`: +2.19% / 1.26; −2.77% / −1.44; −0.04% / −0.90. |
| TimesFM-3 `tiny`, 2000 CPU steps on the FRED panel: −3.39% / Sharpe −1.57 | see §3a | Re-trained from scratch (`pretrain_markets.py 2000`, 4.0 min, best val loss 6.06) and run through `model_signal.py <ckpt>`. |
| "16 assets: 9 FX majors, NASDAQ and S&P 500, WTI/Brent/natural gas, 2y and 10y Treasury proxies, histories to 1971" | REPRODUCED | Loader output: 16 assets, 1975-01-02 .. 2026-09-03; GBPUSD etc. from 1971-01-04. Note: `DEFAULT_UNIVERSE` also lists LBMA gold, which FRED no longer serves (404) — it is skipped at load time, so the doc's 16 is what runs. |

### 3a. TimesFM-3 tiny signal row (re-trained in this audit)

Documented: **−3.39% / Sharpe −1.57**. Re-trained from scratch
(`pretrain_markets.py 2000`: 16 channels × 16,527 steps, 1.0 M params,
best val loss 6.06 at step 1750, 4.0 min) and scored:
`signal[timesfm3]  ann.ret −1.89%  ann.vol 1.27%  Sharpe −1.49 (t = −9.0)`.
Verdict **PARTIAL**: a fresh random initialization on a different torch
build cannot be expected to land on the same weights; what the doc claims —
that an under-trained tiny checkpoint loses money through the harness and
clusters with AR(4) (−1.44) rather than drift (+1.26) — holds. The doc now
prints both runs.

## 4. Polymarket (`README.md`, `timesfm3/data/polymarket.py`)

Full re-run needs ~21 GB of hourly parquet (8 training hours + 13 test
hours) plus training; not repeated. Two hours were downloaded in full and the
verifiable mechanisms checked on them.

| Claim | Verdict | Evidence |
|---|---|---|
| Hourly files are ~1 GB, ~10⁸ rows/hour | REPRODUCED | `2026-08-29T02.parquet` 1,164,084,589 bytes; `T03` 1,051,910,499 bytes. |
| "Of 24 hours audited, 23 verified and one (`2026-08-29T02`) reproducibly hashed to a value the manifest does not list" | REPRODUCED | Downloaded `T02` once more, full length (matches `content-length`): sha256 `696c6356…6bce8`; the archive's `v3/SHA256SUMS.txt` (fetched 2026-09-04) lists `467d071c…f591` for that file. `T03` hashes to exactly its manifest entry `6c4bc48f…7970`. So the discrepancy is still live three days later. |
| "the two mid prices are *exactly* complementary (`p_yes + p_no == 1` to the tick, zero variance)" | REPRODUCED | On `T03`, top-300 traded markets → 267 continuously quoted: max |p_yes + p_no − 1| over every grid cell of every market = 0.000000; per-market std 0.000000. |
| Lag-1 AC table over 13 hours / 163 markets / 15 s grid: mid 0.982, spread 0.910, ret −0.009, abs_ret 0.204, quotes 0.812, trades 0.568, volume 0.332 | PARTIAL | One hour (`T03`, 240-step grids, 267 markets), median per market: mid **+0.962**, spread +0.872, ret **−0.032**, abs_ret +0.192, quotes +0.580, trades +0.216, volume +0.045. Same ordering and the same conclusion (levels ≈ random walk, returns ≈ 0, book activity persistent); absolute values on a 240-step window are biased toward zero relative to the 13-hour (3120-step) series, which explains the lower activity numbers. No script in the repo produces the README table; the code used here is recorded below. |
| Cross-day benchmark table (TimesFM-3 `quotes` 0.704 \*, `mid` 1.074 \* worse, seeds 0.725/0.728/0.731, horizon sweep, leak check) | NOT RE-RUN | Requires the 21-hour download and four training runs. The scripts (`examples/train_polymarket.py`, `examples/evaluate_polymarket.py`) exist and implement the described protocol (non-overlapping windows, HAC DM, market-cluster bootstrap, Holm, frozen/active split); the numbers themselves were not independently regenerated. Treat them as reported-by-one-run until someone re-runs. |
| "183,641 markets appear in an hour; most are five-minute contracts" | (new measurement) | `scan_markets` on `T03`: 183,641 distinct market ids, 3,213 with two tokens and at least one fill, 267 of the top 300 quoted ≥98% of the hour. |

Lag-1 AC code used (one hour):

```python
from timesfm3.data.polymarket import top_markets, build_market_panels, select_covered
paths = ["data/polymarket/v3/2026-08-29/03/2026-08-29T03.parquet"]
cov = select_covered(build_market_panels(paths, top_markets(paths, 300), freq_seconds=15.0))
def lag1(x):
    x = x[np.isfinite(x)]; x = x - x.mean()
    return float((x[:-1] * x[1:]).sum() / (x * x).sum()) if x.size > 10 and x.std() else np.nan
{ch: np.nanmedian([lag1(p.features[ch][0]) for p in cov]) for ch in
 ["mid", "spread", "ret", "abs_ret", "quotes", "trades", "volume"]}
```

## 5. Architecture claims about the *released* model (README, `ARCHITECTURE.md`)

| Claim | Verdict | Source read |
|---|---|---|
| Patches of 32 steps; 9 quantiles q10…q90; >1 T time points; Contiguous Patch Masking; alternating (temporal / variate) attention | CITATION OK | Google Research blog, 2026-08-31. |
| 20 layers, model dim 1280, 16 heads; "CPM Iterative RevIN"; 64-step output patches; GiftEvalPretrain / Wikipedia pageviews / Google Trends corpora | CITATION OK (source is the HF model card, not the blog) | `huggingface.co/google/timesfm-3.0-pytorch` README. |
| "≈334 M parameters" | CITATION FIXED | Google says "330 million" (blog) / "0.3B" (card). 334.08 M is what this implementation's `base` config instantiates. README and ARCHITECTURE now say both. |
| "contexts up to 16k steps" | CITATION FIXED | Stated by Google for TimesFM **2.5**, not in the TimesFM-3 blog or card. Now labelled as this implementation's configured limit. |
| License: "TimesFM Non-Commercial License v1.0", forbids "any revenue-generating activity" and use "in direct or indirect interactions with end users or production systems" | CITATION OK | HF `LICENSE` file, verbatim. |
| The New Stack "You can't use it at work (yet)"; aiweekly 31 Aug 2026 release, BigQuery "in coming weeks" | CITATION OK | Both pages fetched. |
| BigQuery `AI.FORECAST` "hosts TimesFM 2.0 (500M)" | CITATION FIXED | Docs page: supports TimesFM 2.0 and 2.5, default 2.5; no parameter count on the page. |

## 6. Business research (`docs/BUSINESS.md`)

| Claim | Verdict | Note |
|---|---|---|
| Nixtla Enterprise "$12,000/month flat", 30-day trial | CITATION OK | SoftwareAdvice ("$12,000.00 flat rate per month"); Nixtla plans page (30-day trial, no prices listed). |
| Nixtla Series A $16 M, Feb 2026 | CITATION FIXED | Fact is right (AccessNewswire / Axios, 2026-02-05, led by Energize Capital) but the cited newmarketpitch.com page never mentions Nixtla. Now cites the press release. |
| Vertex forecasting $0.20 → $0.02 per 1,000 predictions | CITATION OK | Vertex pricing table: $0.20 / $0.10 / $0.02 per 1,000 by volume tier. |
| Pecan "$760–$1,400/month" | CITATION FIXED | pecan.ai/pricing shows no prices. Capterra/GetApp list $950 and $1,750/month. Doc restated. |
| ForecastAPI 200 free/month, $0.0016–$0.0033/call | CITATION OK | forecastapi.com. |
| "$0.50–$5 per SKU/month" (setupbots) | PARTIAL | Cited page is JS-rendered and returned no text; the same range appears on getmonetizely.com. Left in place, flagged here. |
| "$250–$28,000/month, 4-week to 6-month setup" (shivlab) | CITATION OK | Verbatim on page. |
| "ORATS from ~$100/month; large funds spend $15–60M/yr on alt data" (permutable.ai) | CITATION FIXED | permutable.ai page mentions neither ORATS nor any spend figure. ORATS: $99/month (orats.com). Alt-data: Hedgeweek — large multi-strategy funds average ~$5 M/yr. No source found for $60 M; removed. |
| Amazon Forecast closed to new customers 2024 | CITATION OK | signisys.com. |
| Moirai 2.0 research-only; Granite TTM Apache-2.0 | CITATION OK | HF cards (TTM card says "starting from 1M params"; the 5 M upper bound is from the TTM paper). |
| x402: Coinbase protocol, Cloudflare Agents SDK + MCP support Sept 2025; CDP facilitator 1,000 free settlements/month then $0.001 | CITATION OK | Cloudflare blog 2025-09-23; CDP docs. Note the fee is per on-chain settlement, not per HTTP request. |
| Unit economics "~55 ms per request for 7 × 48 ≈ 6,000 points/s" | NOT REPRODUCED (faster) | Measured: 11.5 ms model time single-threaded, 14.6 ms HTTP round trip through the FastAPI app in-process (server-reported `latency_ms` 10.9), ≈23,000 points/s. Doc updated; conclusion unchanged. |

## 7. Hedge-fund literature citations (`docs/HEDGE_FUND_APPLICATIONS.md`)

| Claim | Verdict | Note |
|---|---|---|
| Rahimikia et al. 2025 "Man Group-affiliated" | CITATION FIXED | arXiv 2511.18578 authors are at Alliance Manchester Business School, UCL and Shanghai University; no Man Group / Oxford-Man affiliation anywhere in the PDF. Finding as described (zero-shot TSFMs underperform CatBoost/LightGBM; financially pre-trained ones gain) is accurate. |
| Hurst–Ooi–Pedersen "Century of Evidence": positive every decade, "~0.4 net Sharpe" | CITATION FIXED | Positive net-of-fee Sharpe in every decade: yes. Full-sample net Sharpe is **0.77**; 0.4 appears only as "suppose that the strategy only realizes a Sharpe ratio of 0.4 net of fees". Doc corrected. |
| Gu–Kelly–Xiu ~0.4% monthly OOS R² | CITATION OK | "R²oos … peaks at 0.40% for NN3". |
| Voleon "a little bit better than 50%" | CITATION OK | Bloomberg Businessweek, 2019-12-04 (body confirmed via reprint). |
| Man AHL ML in client portfolios since early 2014 | CITATION OK | man.com, 2016. |
| Lim–Zohren–Roberts DMN; Wood et al. SMFR "~33% Sharpe improvement 1995–2020"; Momentum Transformer; TFT; 101 Formulaic Alphas (0.6–6.4 days, ~16% correlation); Demystifying Managed Futures gross Sharpe 1.8; Frazzini–Israel–Moskowitz ~$1 T, ~10× below academic estimates; Harvey et al. JPM 2018; D. E. Shaw 2018; Two Sigma, Cubist pages | CITATION OK | All fetched and matched (SSRN pages returned 403; AQR/Quantpedia mirrors used). |
| arXiv 2606.27100 "small and sparse" | CITATION OK | Noguer i Alonso & Pereira Franklin, June 2026, TimesFM-2.5 on five US equities; abstract says exactly that. |
| Renaissance ~66% gross 1988–2018 | as stated | Doc already labels this folklore-with-sources; not re-checked. |

## 8. Synthetic-only pre-training (README "Pre-training (synthetic only)")

| Claim | Verdict | Evidence |
|---|---|---|
| tiny config, 8000 steps: best val loss 1.405; held-out synthetic scaled MAE 0.94 vs last-value 1.26 / ctx-mean 1.18; ETTh1 zero-shot 0.90 vs 1.04 / seasonal-naive 0.70; "~25 minutes on CPU" | REPRODUCED (evaluation); val loss not comparable | Re-trained from scratch with the README command (`python -m timesfm3.train --config tiny --steps 8000 --batch-size 16 --context-patches 8 --horizon-patches 2`): 7.1 min wall on 4 cores (25 min CPU time). `examples/evaluate.py`: model **0.913**, last-value 1.256, ctx-mean 1.184. `examples/evaluate_ett.py --data data/raw/ETTh1.csv`: model **0.892**, last-value 1.040, seasonal-naive 0.699. Baselines identical to the README, the model marginally better than printed. Best validation loss was 0.846, not 1.405: the README figure dates from commit `1f61195` (2026-08-31), before the loss/data code was revised, so the two are not on the same scale and the README now says so. |

## 9. Chronos through this repo's registry (measured 2026-11-21)

Container: 4 vCPU, CPU only, Python 3.13, torch 2.15.0, chronos-forecasting
2.3.2, weights from the Hugging Face Hub (`amazon/chronos-bolt-tiny`,
`amazon/chronos-bolt-small`, `amazon/chronos-2`).

**Accuracy** — the model-card command, unchanged, plus Chronos entries:

```bash
TIMESFM3_CHRONOS_MODELS="chronos-bolt-tiny=amazon/chronos-bolt-tiny,chronos-bolt-small=amazon/chronos-bolt-small,chronos-2=amazon/chronos-2" \
  timesfm3 backtest timesfm3/serving/static/sample.csv --context 256 --horizon 24 --windows 20
```

| model | params | mean MAE | ratio vs last-value [95% CI] | p (Holm) | win | verdict |
|---|---|---|---|---|---|---|
| chronos-bolt-small | 47.7 M | 1.704 | 0.687 [0.578, 0.796] | 0.000 | 86% | better |
| chronos-bolt-tiny | 8.65 M | 1.709 | 0.690 [0.588, 0.792] | 0.000 | 84% | better |
| chronos-2 (univariate) | 119.5 M | 1.770 | 0.714 [0.602, 0.824] | 0.000 | 83% | better |
| starter-small | 5.19 M | 2.183 | 0.881 [0.751, 1.008] | 0.085 | 78% | no difference |
| ewma | — | 2.309 | 0.931 [0.854, 0.982] | 0.000 | 65% | better |
| ar4 / ar1 / drift / ctx-mean | — | 2.432 / 2.448 / 2.488 / 2.555 | ≥ 0.981 | 1.000 | | no difference |

The starter, EWMA and classical rows are identical to §1's model-card
reproduction, which cross-checks the harness. Head-to-head with
`--reference starter-small --models starter-small,chronos-bolt-tiny,chronos-bolt-small,chronos-2,ewma`:
chronos-bolt-tiny **0.783 [0.738, 0.845]**, chronos-bolt-small 0.780
[0.735, 0.839], chronos-2 0.811 [0.763, 0.872], all Holm p < 0.001 and
"better"; ewma 1.057 [0.930, 1.228], p 0.33, "no difference". Wall time for
the full table: 20 s.

**Leakage caveat (UNVERIFIED for Bolt and Chronos-2).** The Chronos paper
(arXiv 2403.07815, Tables 9–10) lists "ETT (Hourly)" in Benchmark II,
"datasets not seen by Chronos models during training". The Chronos-Bolt card
says only "trained on nearly 100 billion time series observations" without
a corpus list, and the Chronos-2 card lists "Subset of Chronos Datasets
(excluding test portion of datasets that overlap with GIFT-Eval)", GIFT-Eval
Pretrain and synthetic data, without naming ETT. A clean zero-shot claim is
therefore established for neither model; the comparison is "on this panel",
not "zero-shot".

**Latency** — one thread, 7 series × 48 steps, context 512, median of 15
after warm-up, model time only (`ModelEntry.forecast`):

| model | median ms | ≈ points/s |
|---|---|---|
| starter-small | 17.3 | 19,400 |
| chronos-bolt-tiny | 28.1 | 11,900 |
| chronos-2 | 502.4 | 670 |
| ewma (with walk-forward bands) | 71.2 | 4,700 |

NOT REPRODUCED: "Classical models are cheaper still" (BUSINESS.md, from the
first draft). As served, a classical entry refits its baseline at up to 16
earlier origins to build empirical bands, so EWMA is ~4× slower per request
than the starter. Corrected. The starter's 17 ms vs §6's 11 ms is a
different container and torch build.

**Adapter bug found while measuring (FIXED).** `ChronosAdapter` crashed on
Chronos-2 (`'list' object has no attribute 'numpy'`): `Chronos2Pipeline.predict_quantiles`
returns one `(variates, H, Q)` tensor per input, while Chronos / Chronos-Bolt
return stacked tensors. Only Bolt had been tested. The adapter now
normalizes both, and `tests/test_adapters.py::test_adapter_normalizes_both_pipeline_output_shapes`
pins both conventions with stub pipelines. It fails on the old adapter
(Chronos-2 case), passes on the fix, and runs without `chronos-forecasting`
installed. The adapter's error message also wrongly said "Chronos has no
covariate mechanism"; Chronos-2 has one, and this adapter just does not pass
covariates through. Reworded.

## 10. Claims added by the 2026-09-13 BUSINESS.md draft (re-checked 2026-11-21)

That draft was written from web-search summaries, not from reading the
sources, and on top of the pre-audit text, so it also carried forward
errors §6 had already fixed. Each claim was re-read at its primary source:

| Claim (2026-09-13 draft) | Verdict | Source read / correction |
|---|---|---|
| TimesFM-3 "still not live in BigQuery"; `AI.FORECAST`/`AI.EVALUATE` "GA" | OUTDATED / NOT SUPPORTED | AI.FORECAST reference now: "`TimesFM 2.5` and `TimesFM 3.0` (Preview)", 2.5 default, multivariate requires 3.0 under pre-GA terms; no GA label on either page. google-research/timesfm README: commercial use of 3.0 "fully permitted through authorized Google Cloud services, including BigQuery ML". §1 rewritten. |
| TimesFM ≤2.5 weights Apache-2.0, 3.0 non-commercial | CITATION FIXED | Fact correct; now cites the google-research/timesfm README instead of a news article. |
| Datadog Toto 2.0: five sizes 4M–2.5B, Apache-2.0, decoder-only multivariate | CITATION OK | Toto 2.0 blog (14 May 2026), HF card (4m/22m/313m/1B/2.5B). |
| Toto 2.0 "currently #1 on BOOM, GIFT-Eval and TIME" | PARTLY → reworded | Blog: "takes the top spots on BOOM … GIFT-Eval … and TIME"; HF: three largest "rank first, second, and third among foundation models on GIFT-Eval CRPS rank". Now quoted and attributed to Datadog, not stated as a current fact. |
| Toto "pretrained ~70% on Datadog's private telemetry" | NOT SUPPORTED → removed | No percentage on either page. Toto 2.0 blog: "does not see any public forecasting data during pretraining". |
| Kronos: 12B+ K-line records, 45 exchanges, RankIC +93%, public weights | CITATION OK | arXiv 2508.02739 abstract. |
| Kronos "up to 102M params" | UNVERIFIED → removed | Not on the abstract page. |
| Chronos-2: 120M, encoder-only, univariate/multivariate/covariates, Apache-2.0 | CITATION OK | HF card; README text (the README's badge says MIT, its text says Apache-2.0). |
| Chronos-2 on AWS via AutoGluon-Cloud, "June 2026", 3 lines | CITATION FIXED | README news "5 Jun 2026 … in 3 lines of code". Previously cited to an unrelated Decathlon blog. |
| Amazon Forecast closed "29 July 2024"; AWS points to Canvas, AutoGluon, Bedrock+Chronos | PARTLY → trimmed | 2024 closure as §6. AWS blog body could not be read; its title (migration to SageMaker Canvas) is kept, the exact date and the other alternatives are removed. |
| TimeGPT 2.1 "first multivariate TimeGPT", "private preview only, not GA" | PARTLY → reworded | Nixtla blog (2025-12-10): multivariate support, exogenous handling, air-gapped deployment; private preview with waitlist "ahead of general availability". "First" is not stated; current GA status is not stated anywhere read. |
| Nixtla Series A investors (Energize, True Ventures, GreatPoint); "$28M total" | CITATION OK / NOT SUPPORTED | Investors confirmed in the press release; $28M total not on the page (not used in the doc). |
| x402 "cumulative $50M, 165M transactions, 69,000 active agents" | NOT SUPPORTED → replaced | Presenc (snapshot 2026-05-15): "~167M" settled transactions; no $50M or 69,000 figure on any page read. Chainalysis (3 Jun 2026): >100M agentic payments on Base. |
| "Solana alone logged 35M x402 transactions by March 2026" | NOT SUPPORTED → removed | On none of the pages read. |
| "$28,000/day; about half is testing traffic" | PARTLY → reworded | CoinDesk (11 Mar 2026): "$28,000 in daily volume"; "roughly half of observed x402 transactions reflect artificial activity" (gamed/self-dealing, not "testing"). |
| "Ecosystem valued in the billions" | MISLEADING → corrected | CoinDesk: ~$7B is a CoinGecko token-category market cap dominated by Chainlink's LINK, "not a pure-play x402 asset". |
| Average transaction "$0.20–$0.30" | PARTLY → "around $0.20" | CoinDesk. |
| AP2 "complementary", "A2A x402 extension co-built with Coinbase" | UNVERIFIED → removed | ap2-protocol.org page returned 404; not load-bearing. |
| Coinbase facilitator fee (cited to an X post) | CITATION FIXED | Fact verified in §6 against CDP docs; now cites this ledger. Claim about competing free facilitators (an X post) removed. |
| AIMA: 95% (from 86% in 2023), 58%, 60% | CITATION OK, wording fixed | Published 16 Sep 2025. 58% "expect increased Gen AI use in investment processes over the next year" (an expectation, not current use); 60% is of the 18 institutional investors surveyed. |
| MLX port of TimesFM-3 "matching to ~1e-6"; Node.js port | UNVERIFIED → removed | Came from a search summary; no repository was read. |
| FareedKhan-dev/timesfm-from-scratch: MIT, 70M checkpoint, no server | CITATION OK | Repository page read 2026-09-13; "within days of the license change" timing removed (not established). |

## 11. Pre-registration: a volatility-specialized TimesFM-3 (written 2026-11-21, before any test-period evaluation)

**Why.** §9 shows our general-purpose starter loses to Chronos-Bolt by ~22%
on ETTh2. A release has to beat something buyers pay for, measured out of
sample. Target: daily-variance forecasting, the problem quant and risk desks
pay for, where the industry bar is RiskMetrics and HAR-RV under QLIKE.
This section is committed and pushed before the test period is scored; the
commit that adds the test results must come after it.

**Data.** FRED panel from `timesfm3.data.markets.load_universe` (16 assets,
downloaded 2026-11-21, last day 2026-11-19). Variance proxy: squared daily
log return, `realized_variance(r, demean=False)`.

**Origins and splits** (by date, per asset; code: `timesfm3/quant/volmodel.py`):
context 512 trading days ending at origin day *t*; targets are next-day
variance (h=1) and mean variance over days *t*+1..*t*+5 (h=5).

- train: target window ends before 2015-01-01 (139,463 origins at h=5);
- validation: origin on/after 2015-01-01, target window before 2020-01-01 (19,623);
- test: origin on/after 2020-01-01 (28,398 forecasts, through 2026-11-12).

SP500 starts in FRED on 2016-11-22, so it has no training windows and is a
held-out asset (reported separately, not gating).

**Models (the competitor family, fixed now).** RiskMetrics EWMA λ=0.94
(`ewma_variance`); HAR-RV in levels and HAR in log space (`HAR`, fit on each
512-day context); and zero-shot, on the same log-variance input
(log of the context floored at its own 1st percentile; exp of the
forecast): the bundled `starter-small`, `amazon/chronos-bolt-tiny`,
`amazon/chronos-bolt-small`, `amazon/chronos-2`. Seven competitors.

**Candidate.** `starter-small` fine-tuned on training-split windows with
QLIKE on exp(point) per step over a 32-step patch, plus QLIKE of the five-day
mean, plus 0.1× pinball on log variance (`finetune_qlike`). At most six
fine-tuning configurations, each recorded in this ledger, whatever its
result. Exactly one candidate is chosen, by calibrated validation five-day
QLIKE, before the test is run.

**Calibration (symmetric).** Every model, classical and neural, gets one
multiplicative scale per horizon, `c = mean(target / forecast)` over the
validation forecasts (the QLIKE-optimal scale), applied unchanged to the
test period.

**Metric and test.** QLIKE (`timesfm3.quant.qlike`), averaged across assets
per test date. `timesfm3.evaluation.compare` with the candidate as
reference: HAC Diebold–Mariano p-values, Holm-corrected across the seven
comparisons, bootstrap 95% CI on the loss ratio.

**Release gate (primary: h=5).** The candidate is released as a
differentiated model only if, for **every** one of the seven competitors,
the competitor's five-day QLIKE ratio to the candidate is above 1 with
Holm-adjusted p < 0.05. h=1, per-asset and SP500-only results are reported
but do not gate. If the gate fails, nothing is released as "better", and the
result is published here anyway.

## 12. Fine-tuning runs and candidate selection (validation only; written before the test)

All six pre-registered configurations, every one from `starter-small`, CPU
only. "Val" is calibrated five-day QLIKE on 2015–2019 (selection metric);
for reference, on the same view RiskMetrics scores **0.4351**, HAR 0.4536,
HAR-log 0.8489, zero-shot Chronos-Bolt-tiny 0.6006 and zero-shot
starter-small 1.4808 (in-sample calibration; Chronos-Bolt-small and
Chronos-2 were left out of this selection-time reference view to save
compute. The test command later runs every competitor, these two included,
on validation to fit its calibration scale, which is why
`results/vol_test.json` lists scales for them.)

| # | input channels | objective | steps / lr / batch | best val (step) | minutes |
|---|---|---|---|---|---|
| 1 | log_rv | per-step QLIKE (32) + 5-day QLIKE + 0.1 pinball | 1500 / 5e-5 / 32 | 0.4778 (800) | 7 |
| 2 | log_rv | same | 3000 / 1e-4 / 32 | 0.4535 (2600) | 13 |
| 3 | log_rv, log_ewma94, log_mean22 | same | 2000 / 1e-4 / 32 | 0.4443 (1800) | 25 |
| 4 | same 3 channels | same | 2500 / 1e-4 / 64 | 0.4452 (2500) | 39 |
| 5 | same 3 channels | per-step QLIKE (first 5) + 2× 5-day QLIKE + 0.1 pinball | 2500 / 1e-4 / 32 | 0.4401 (2500) | 27 |
| 6 | same 3 channels | as 5 | 6000 / 1e-4 / 32 | **0.4384 (3500)** | 31 |

`log_ewma94` and `log_mean22` are causal smoothings of the same squared
returns (λ=0.94 EWMA and a 22-day mean, each using days ≤ *t*), fed as
past-only covariates — the multivariate input TimesFM-3 supports and
univariate Chronos-Bolt does not. `tests/test_volmodel.py` checks they do
not use future data.

**Selected candidate: #6**, `timesfm3-vol-small`, sha256
`cf0be3950fdd6d6d029e216f0a52305d703447f698f9738bd1c0ce641dea6862`
(10,401,768 bytes). On validation it beats HAR and every zero-shot model
but is still 0.75% behind RiskMetrics, so the gate (significantly better
than all seven competitors) is expected to be hard to pass. The test below
is run once, with this file.

## 13. Test result: gate FAILED (run once, 2026-11-21)

> **Corrected in §17.** The preprocessing below leaked future returns into
> the variance floor and RiskMetrics. The gate result stands; the HAR
> verdict and several figures changed.

`python examples/hedge_fund/train_vol_model.py test --candidate data/vol/ft6.pt`
(candidate sha256 `cf0be395…6862`, as locked in §12). Test period
2020-01-02 .. 2026-11-12: 1,775 dates, 28,398 forecasts, 16 assets.
Full output: [`results/vol_test.json`](../results/vol_test.json).

Five-day QLIKE, averaged across assets per date; ratio = competitor /
candidate (> 1 means the candidate is better); HAC DM, Holm across seven:

| competitor | QLIKE | ratio [95% CI] | Holm p | candidate wins | verdict |
|---|---|---|---|---|---|
| **timesfm3-vol-small (candidate)** | **0.5002** | — | — | — | — |
| riskmetrics | 0.4944 | 0.988 [0.969, 1.006] | 0.53 | 45.8% | **no difference** |
| har | 0.5396 | 1.079 [1.052, 1.106] | 0.021 | 58.8% | candidate better |
| chronos-bolt-small | 0.6470 | 1.293 [1.256, 1.334] | 1.5e-9 | 75.2% | candidate better |
| chronos-bolt-tiny | 0.6544 | 1.308 [1.265, 1.353] | 6.9e-11 | 77.9% | candidate better |
| chronos-2 | 0.7068 | 1.413 [1.331, 1.515] | 1.5e-8 | 82.2% | candidate better |
| har-log | 0.7193 | 1.438 [1.346, 1.523] | 1.3e-5 | 89.9% | candidate better |
| starter-small (zero-shot) | 1.3358 | 2.671 [2.431, 2.980] | 3.4e-36 | 94.2% | candidate better |

**Gate (§11): FAILED** — the candidate is not significantly better than
RiskMetrics (it is 1.2% worse in point estimate, not significant). Per the
pre-registration it is **not released** as a differentiated model, and its
weights are not committed (`data/vol/` is git-ignored).

Reported, not gating:

- Next-day horizon: RiskMetrics 0.995× the candidate (p 0.32, no
  difference); the candidate beats HAR (1.027×, p 0.038), HAR-log and every
  Chronos model (1.11–1.36×) and the starter (1.86×).
- SP500 only (never in training): five-day ties with HAR (0.992×, p 0.86)
  and RiskMetrics (1.037×, p 0.69); beats every Chronos model (1.23–1.24×,
  p ≤ 0.011) and HAR-log.
- Validation-fitted calibration scales: candidate 0.995 (already unbiased —
  QLIKE training learns the conditional mean); zero-shot Chronos 3.7–11.6,
  starter 20–50, HAR 1.08, RiskMetrics 1.15.

**What this shows.** Zero-shot foundation models are poor variance
forecasters on daily closes (Chronos-2 41% worse than our candidate).
Fine-tuning a 5.2 M-parameter TimesFM-3 directly on QLIKE, with causal
smoothed-variance covariates, takes it from 2.7× worse than RiskMetrics to
statistical parity and significantly past HAR and every Chronos model — but
not past RiskMetrics. With squared daily returns as the only signal, a
λ=0.94 EWMA is close to the efficient frontier; beating it plausibly needs
better information (intraday realized variance or high/low ranges), not a
different optimizer. RL was considered and not used: the objective is
differentiable and was optimized directly. The 2020–2026 period is now used;
any further model must be judged on data it has not been tuned against
(new assets, or a forward window starting after 2026-11-19).

## 14. Pre-registration, attempt 2: more data, implied vol, an asset holdout (written before training)

Attempt 1 (§11–13) tied RiskMetrics and was not released. Its 2020–2026
test is spent for those 16 assets. Attempt 2 adds data and is judged only on
assets that take no part in training, validation or selection.

**More data.** FRED, loaded as three panels so calendars do not mix (code:
`examples/hedge_fund/train_vol_model_v2.py`, `timesfm3.data.markets`):
the original 16; `EXTRA_UNIVERSE` (Nasdaq-100, Dow, 12 more currencies,
1/5/30-year Treasuries); `CRYPTO_UNIVERSE` (Coinbase BTC/ETH/LTC, seven-day
calendar). HKD is excluded (hard peg). New information: CBOE implied
volatility (FRED closes) → daily implied variance (IV/100)²/252 on the same
day only: SP500←VIX, NASDAQ and NASDAQ100←VXN, DJIA←VXD, WTI and BRENT←OVX,
EURUSD←EVZ. Fed as a fourth input channel `log_iv`, unobserved where missing
and masked out entirely when a window has none
(`tests/test_volmodel.py::test_missing_implied_vol_channel_equals_dropping_it`).

**Asset split (fixed now).**
- Training/validation (24): the original 16 + MXN, INR, CNY, TWD, THB, MYR,
  UST1Y, UST30Y. Train windows: targets before 2015 (210,502 origins, +51%
  vs attempt 1); validation 2015–2019 (29,687).
- **Holdout (11), test only:** NASDAQ100 and DJIA (each with an implied-vol
  index), KRW, BRL, ZAR, SGD, DKK, UST5Y, BTC, ETH, LTC. Test origins
  2020-01-02 onward: 21,410 forecasts.

Caveat stated up front: the test period is the one attempt 1 used for other
assets, some correlated with these (NASDAQ100 with NASDAQ). Nothing was tuned
on it, but this is weaker evidence than a fresh period; the strongest
remaining check is a forward test on data after 2026-11-20.

**Competitors (10, fixed now).** RiskMetrics, HAR, HAR-log, **HAR-IV** (HAR
plus the previous close's implied variance; plain HAR where implied vol is
missing), **iv-or-riskmetrics** (implied variance where available, else
RiskMetrics), zero-shot starter-small, Chronos-Bolt tiny and small,
Chronos-2, and the attempt-1 model `timesfm3-vol-v1` (§12 #6, sha256
`cf0be395…6862`). The two implied-vol baselines are here so any gain from
VIX-type data is not credited to the model when a regression with the same
input achieves it.

**Candidate.** Fine-tuned (from starter-small or from the attempt-1 model)
on training-asset windows only; at most four configurations, all logged;
exactly one chosen by calibrated validation five-day QLIKE on the training
assets, its sha256 committed before the test.

**Unchanged from §11:** variance proxy, 512-day context, horizons,
symmetric validation-fitted calibration (fitted on the training assets'
validation forecasts), per-date cross-asset QLIKE, HAC DM with Holm.

**Gate.** Released as a differentiated model only if its five-day QLIKE on
the holdout is significantly lower (Holm p < 0.05) than **every one** of the
ten competitors. Otherwise not released, and the result is published here.

## 15. Attempt 2: training runs and candidate selection (validation only; written before the test)

Four configurations, the pre-registered maximum. "Val" is calibrated
five-day QLIKE on the 24 training assets, 2015–2019. On this view (in-sample
calibration): HAR-IV **0.490**, HAR 0.501, the attempt-1 model 0.538,
RiskMetrics 0.575. A per-asset breakdown shows why the bar moved:
implied variance improves HAR by 25% on NASDAQ and 20% on SP500, and CNY's
managed regime alone gives RiskMetrics 3.27 and the attempt-1 model 2.50
against HAR's 1.14.

| # | start from | channels | steps / lr | implied-vol oversampling | best val (step) |
|---|---|---|---|---|---|
| v2a | starter-small | 4 (with log_iv) | 6000 / 1e-4 | none | 0.5444 (4000) |
| v2b | attempt-1 model | 4 | 3000 / 5e-5 | none | **0.5363 (0 — start)** |
| v2c | attempt-1 model | 4 | 4000 / 5e-5 | 50% of each batch | 0.5363 (0 — start) |
| v2d | attempt-1 model | 4 | 2000 / 1e-5 | 30% of each batch | 0.5363 (0 — start) |

All runs used the attempt-1 objective (per-step QLIKE over 5 steps + 2×
five-day QLIKE + 0.1 pinball), batch 32. Implied-vol windows (≥90% coverage)
come from only four training assets (EURUSD, NASDAQ, WTI, BRENT; 7,255
windows).

**Finding: more data did not produce a better model.** No warm-started run
ever improved on its starting weights on validation (v2b, v2c and v2d saved
weights bit-identical to the attempt-1 model), and training from the
starter on the expanded data (v2a) did not reach them. Validation losses
are dominated by a few assets (CNY above all), which makes the selection
signal noisy, but no run moved it in the right direction.

**Selected candidate: v2b** (best validation, ties broken by order): the
attempt-1 weights used with the fourth input channel, so it sees implied
variance at inference without having been trained to use it. sha256
`61b2b9844db7bbebf7862ee1e6a9c53c179bb3b669bceb559405f6595ac27a4b` (10,402,152 bytes). Because it is nearly the same model as the
`timesfm3-vol-v1` competitor, the gate (significantly better than every
competitor) is expected to fail on that comparison; the test is run anyway,
once, as pre-registered, for the out-of-asset evidence.

## 16. Attempt 2 test result: gate FAILED (run once, 2026-11-21)

> **Corrected in §17.** Same look-ahead as §13. The gate result stands; the
> candidate is no longer the lowest of the eleven, and Chronos-2's ratio
> changed by a factor of 2.5.

`python examples/hedge_fund/train_vol_model_v2.py test --candidate data/vol/v2b.pt`
(sha256 `61b2b984…7a4b`, as locked in §15). Holdout: 11 assets never used
for training, validation or selection; 2020-01-01 .. 2026-11-15 (2,511
dates, crypto trades every day), 21,410 forecasts. Full output:
[`results/vol_test_v2.json`](../results/vol_test_v2.json).

Five-day QLIKE, per-date average across holdout assets; ratio = competitor /
candidate; HAC DM, Holm across ten:

| competitor | QLIKE | ratio [95% CI] | raw p | Holm p | verdict |
|---|---|---|---|---|---|
| **candidate (attempt-1 weights + implied-vol channel)** | **0.4806** | — | | | lowest of all |
| timesfm3-vol-v1 | 0.4819 | 1.003 [1.001, 1.004] | 0.018 | 0.087 | no difference |
| har | 0.4853 | 1.010 [0.990, 1.030] | 0.53 | 0.53 | no difference |
| har-iv | 0.4925 | 1.025 [1.000, 1.051] | 0.20 | 0.39 | no difference |
| riskmetrics | 0.4969 | 1.034 [1.012, 1.059] | 0.073 | 0.22 | no difference |
| iv-or-riskmetrics | 0.5024 | 1.045 [1.022, 1.072] | 0.017 | 0.087 | no difference |
| chronos-bolt-small | 0.6818 | 1.418 | | 2.4e-26 | candidate better |
| chronos-bolt-tiny | 0.6956 | 1.447 | | 1.3e-24 | candidate better |
| har-log | 0.9448 | 1.966 | | 9.5e-11 | candidate better |
| chronos-2 | 1.6016 | 3.332 | | 2e-136 | candidate better |
| starter-small (zero-shot) | 1.7519 | 3.645 | | 6e-259 | candidate better |

**Gate (§14): FAILED.** Not significantly better than five competitors
(the attempt-1 model, HAR, HAR-IV, RiskMetrics, iv-or-riskmetrics). Not
released; weights not committed.

What the test does show, on assets the model never saw (crypto, emerging-
market FX, Nasdaq-100, Dow, a new Treasury maturity):

- Our QLIKE-trained model has the lowest five-day loss of all eleven
  models: 3.4% below RiskMetrics (bootstrap CI excludes 1; HAC DM raw
  p 0.073, so not significant under the pre-registered test) and 1% below
  HAR. Next-day: within ±0.7% of RiskMetrics, HAR and HAR-IV (all no
  difference).
- Zero-shot foundation models transfer badly to new assets: Chronos-Bolt
  is 42–45% worse at five days and 2.4–2.7× worse next-day; Chronos-2 is
  3.3× and 5.0× worse.
- Implied volatility did not deliver on the holdout. On the two holdout
  assets with an index (Nasdaq-100, Dow), HAR-IV was 12% *worse* than plain
  HAR at five days (0.494 vs 0.440), reversing its validation advantage;
  the candidate scored 0.433 there, best, not significant.

**What attempt 2 established.** Adding 51% more training windows, eight
assets and an implied-vol input did not improve the model on validation
(§15), and on unseen assets the attempt-1 weights match the best classical
forecasters without beating them significantly. Neither more daily-close
history nor CBOE implied vol moved the frontier here; that leaves
higher-frequency information (intraday realized variance) as the untested
lever.

---

## 17. Erratum: look-ahead in the variance proxy and RiskMetrics (found 2026-11-27, re-run)

**What was wrong.** Automated review of PR #6 (Devin, cubic) found two
look-ahead paths in the §11–16 harness, both confirmed in code:

1. `realized_variance` floored zero-return days at 1e-4 × the median squared
   return of the asset's *whole* history, so test-period returns changed
   earlier inputs and targets (all models).
2. `ewma_variance`, used for RiskMetrics, squared returns demeaned by the
   *whole-history* mean.

**Fix** (commit `74640f2`): the floor is fixed from each asset's first 252
observations, which precede every scored origin (the first is day 511);
demeaning is off by default; the benchmark's RiskMetrics runs the recursion
on the same variance series as the targets (`ewma_of_variance`).
`tests/test_volmodel.py::test_no_future_return_changes_any_earlier_input_target_or_benchmark`
replaces every return after day k and asserts that no input, target,
feature or classical forecast up to k moves; it fails on the old code.
The same commit makes HAR-IV start its iteration from raw history, like
HAR, so the two differ only by the implied-variance term (Devin).

**Re-run** (2026-11-27, same cached FRED files, the same locked candidates
`cf0be395…6862` and `61b2b984…7a4b`, torch 2.15.0+cpu, Python 3.11):

```bash
python examples/hedge_fund/train_vol_model.py test --candidate data/vol/ft6.pt --json results/vol_test_causal.json
python examples/hedge_fund/train_vol_model_v2.py test --candidate data/vol/v2b.pt --json results/vol_test_v2_causal.json
```

The candidates were **not** retrained: they were fit on inputs built with
the old floor, which is a small train/test mismatch for them (their
validation-fitted five-day scales moved from 0.995 to 0.916 and from 1.035
to 0.953). Re-training would be a new experiment on spent test data.

Five-day QLIKE as a ratio to RiskMetrics (lower is better; per-date average
across assets; validation-fitted calibration for every model):

| model | §13 panel, old | §13 panel, **corrected** | §16 holdout, old | §16 holdout, **corrected** |
|---|---|---|---|---|
| RiskMetrics | 1.000 | **1.000** | 1.000 | **1.000** |
| HAR | 1.091 | **1.092** | 0.977 | **0.973** |
| fine-tuned candidate | 1.012 | **1.028** | 0.967 | **0.974** |
| Chronos-Bolt-tiny | 1.324 | **1.322** | 1.400 | **1.406** |
| Chronos-Bolt-small | 1.309 | **1.334** | 1.372 | **1.387** |
| Chronos-2 | 1.430 | **1.482** | 3.223 | **8.436** |
| starter-small (no fine-tuning) | 2.702 | **3.648** | 3.526 | **4.161** |
| HAR-log | 1.455 | **2.510** | 1.902 | **3.442** |

Pre-registered tests against the candidate (HAC Diebold–Mariano, Holm),
corrected:

- **§13 panel.** RiskMetrics 0.972× the candidate (Holm p 0.12, no
  difference); **HAR 1.062× (Holm p 0.12, no difference)**, previously
  "candidate better" at p 0.021; every Chronos model, HAR-log and the
  starter remain significantly worse (Holm p ≤ 2e-10). Next day: RiskMetrics
  and HAR no difference (p 0.10), the rest worse.
- **§16 holdout.** All five classical/attempt-1 competitors no difference
  (Holm p 0.37–0.96). **HAR now has the lowest five-day loss (0.4859 vs the
  candidate's 0.4863)**, so "the candidate is lowest of eleven" is
  withdrawn. Chronos models, HAR-log and the starter remain significantly
  worse. On the two holdout assets with an implied-vol index, HAR-IV is
  still 14% worse than plain HAR at five days (0.502 vs 0.440).
- **Gates.** Both still FAILED; nothing is released.

**Sensitivity.** RiskMetrics and HAR, which forecast in levels, barely
moved (RiskMetrics 0.4944 → 0.4940 on the §13 panel). Models that forecast
log variance moved a lot, because zero-return days become very negative
log values and the floor level is a preprocessing choice: Chronos-2 on the
holdout went from 3.2× to 8.4× RiskMetrics with nothing else changed. Treat
any single multiple for a log-space model as fragile; the robust finding is
the ordering: on all four five-day views every off-the-shelf foundation
model is at least 30% worse than RiskMetrics (next day, corrected, at least
13%).

**Confidence intervals.** The CIs in these result files resample dates
independently (`paired_bootstrap` without groups), which ignores the
four-day overlap of consecutive five-day targets and understates
uncertainty (Devin, cubic). The verdicts and gates use the HAC
Diebold–Mariano p-values, which do account for it. Example: the §13
RiskMetrics CI [0.954, 0.990] excludes 1 while HAC p is 0.12; the HAC
verdict is the one reported. "Cluster bootstrap" in earlier wording was
wrong for these tables.

**What changes downstream.** `docs/launch/volatility-benchmark.md`, the
landing page, `docs/LAUNCH.md`, `docs/BUSINESS.md` and `CHANGELOG.md` now
use the corrected figures. Withdrawn: "significantly beat HAR by 7.9%",
"lowest of all eleven forecasters", "3.4% below RiskMetrics", "Chronos-2
3.2× on unseen assets". The original result files are kept unchanged next
to the corrected ones.

---

## 18. Chronos-2 with covariates (measured 2026-11-30)

Container: 4 vCPU, CPU only, Python 3.13.18, torch 2.15.0+cpu,
chronos-forecasting 2.3.2, transformers 5.24.1; `amazon/chronos-2`
(119,477,664 parameters) from the Hugging Face Hub.

**What changed.** `ChronosAdapter` used to raise on covariates for every
Chronos family. It now passes them through when the pipeline is a
`Chronos2Pipeline` (`add_chronos` reports `supports_covariates=True` for
Chronos-2 only; Bolt and the original Chronos still raise). Each target is
one Chronos-2 task conditioned on all covariates. A known-future covariate
`f` (length context + horizon, as in `TimesFM3Forecaster.forecast`) is split
at the forecast origin: `f[:C]` into Chronos-2's `past_covariates`, `f[C:]`
into `future_covariates`, both under one key. A past-only covariate goes into
`past_covariates` only. This mapping comes from the installed
`chronos/chronos2/pipeline.py` docstring (future keys must be a subset of
past keys, past values have the target's history length, future values have
`prediction_length`).

**Alignment checks.**
- `tests/test_adapters.py::test_chronos2_adapter_maps_covariates_onto_pipeline_inputs`
  (offline, stub named `Chronos2Pipeline`) asserts the exact arrays the
  pipeline receives: keys, lengths, and the split point, value by value.
- `tests/test_backtest_covariates.py::test_backtest_aligns_covariate_windows`
  gives the backtest a covariate oracle on a target fully determined by a
  known-ahead flag. With covariates its loss is exactly 0.0, which it would
  not be if any window were off by a step.
- `tests/test_adapters.py::test_chronos2_real_weights_use_aligned_future_covariates`
  (real weights; skips without the package or network) uses 6 series. Each
  is a daily sine plus 6 × a random promo flag (p = 0.2) plus noise, context
  192, horizon 24. MAE with the true future flag is **0.535**; without
  covariates 2.182; with a wrong horizon flag (independent draw, same
  context) 2.185. The test asserts with < 0.5 × each.
  A one-step-late copy of the flag gave 1.150 on this seed but only 0.500
  vs 0.448 on another. Chronos-2 learns a lead/lag relation in context, so
  a one-step shift is not a usable null. The test does not use one.

**Panel.** EPF day-ahead electricity prices (Lago et al. 2021, via
`autogluon/fev_datasets` `epf_*`): hourly price plus two exogenous series
that are *day-ahead forecasts published before the auction*. That makes
them genuinely known in advance for a 24-hour horizon starting at midnight.
The series are load and PV + wind for DE, grid load and wind for NP, system
load and generation for BE, and system and COMED zonal load for PJM.
Their correlation with price is 0.61 / −0.39 for DE, 0.33 / −0.14 for NP,
0.39 / 0.35 for BE and 0.51 / 0.46 for PJM. FR is omitted because it shares
both covariates with BE in this benchmark. Each market has 52,416 hours,
and windows are the last 364 days (364 non-overlapping origins at midnight).
Forecast origins run 2017-01-02 → 2017-12-31 for DE, 2017-12-26 →
2018-12-24 for NP and PJM, and 2016-01-03 → 2016-12-31 for BE.

```bash
pip install -e ".[serve,test,chronos]"
python scripts/epf_covariate_panel.py                 # data/epf/{de,np,be,pjm}.csv
export TIMESFM3_CHRONOS_MODELS="chronos-2=amazon/chronos-2"
C="--targets price --future-covariates load_fc,gen_fc --context 512 -H 24 --windows 364"
for m in de np be pjm; do
  timesfm3 backtest data/epf/$m.csv $C --models chronos-2,starter-small,ewma --ablate-covariates
  timesfm3 backtest data/epf/$m.csv $C --models chronos-2 --reference chronos-2-nocov
  timesfm3 backtest data/epf/$m.csv $C --models chronos-2,chronos-2-nocov --reference starter-small
  timesfm3 backtest data/epf/$m.csv $C --models starter-small --reference starter-small-nocov
done
```

`*` = given the covariates; `-nocov` = the same model on the same windows
without them. Mean MAE (EUR/MWh; USD/MWh for PJM), 364 windows per market:

| market | chronos-2* | chronos-2-nocov | starter-small* | starter-small-nocov | last-value |
|---|---|---|---|---|---|
| DE | **4.015** | 6.638 | 9.113 | 9.523 | 10.79 |
| NP | **2.045** | 2.420 | 3.763 | 3.930 | 4.604 |
| BE | **4.882** | 5.557 | 8.655 | 9.027 | 10.25 |
| PJM | **3.658** | 4.133 | 5.700 | 6.283 | 8.479 |

Paired tests: MAE ratio [95% CI], HAC Diebold–Mariano, Holm. Every row has
p < 0.001 except where shown:

| market | chronos-2* vs chronos-2-nocov | starter* vs starter-nocov | chronos-2* vs starter* | chronos-2-nocov vs starter* |
|---|---|---|---|---|
| DE | 0.605 [0.570, 0.640], win 83% | 0.957 [0.926, 0.991], p 0.012 | 0.441 [0.414, 0.468] | 0.728 [0.683, 0.778] |
| NP | 0.845 [0.791, 0.900], win 61% | 0.957 [0.928, 0.986], p 0.011 | 0.544 [0.504, 0.586] | 0.643 [0.591, 0.694] |
| BE | 0.879 [0.844, 0.916], win 67% | 0.959 [0.933, 0.987], p 0.011 | 0.564 [0.527, 0.606] | 0.642 [0.602, 0.687] |
| PJM | 0.885 [0.845, 0.925], win 66% | 0.907 [0.888, 0.926] | 0.642 [0.605, 0.677] | 0.725 [0.683, 0.765] |

Read plainly:
- **Covariates help Chronos-2 in all four markets.** The gain is 11–40% MAE,
  all significant, and largest in DE, where load and renewables drive prices
  most.
- They also help the starter, significantly, but by only 4–9%. Its gain is
  smaller than Chronos-2's in every market.
- **The starter loses this comparison outright.** Chronos-2 with covariates
  has 44–64% of the starter's MAE (with covariates). Even Chronos-2
  *without* covariates beats the starter *with* them, at 0.64–0.73.
- The covariate pathway works for both models, as the paired gains show.
  What separates them is the base model.
- EWMA equals last-value in DE, NP and PJM: on hourly prices the in-context
  one-step fit picks α = 1, which is its documented behaviour. In BE it is
  0.989, p 0.084.

**Leakage caveat (authors' claim, not independently verifiable).** The
Chronos-2 technical report (arXiv 2510.15821) has these tasks in fev-bench
(Table 10: EPF-BE/DE/FR/NP/PJM, H = 24, 2 known covariates). §5.1 says
"None of these datasets or tasks were seen by Chronos-2 during training",
and the training-data table (Table 6) lists no electricity-price dataset.
The starter never saw EPF (`timesfm3/assets/README.md`). The report also
uses EPF-DE as its covariate showcase (Figure 6), so this is a panel the
model's authors chose to highlight. Read it as "Chronos-2's covariate input
works through this adapter and is worth 11–40% here", not as a neutral
benchmark draw.

Wall time: about 80–120 s per market for the five-model run with ablation.
The whole table above took about 20 min.

Unchanged by this work: the §9 ETTh2 backtest (no covariates) re-ran to the
same figures (starter-small 2.183 / 0.881 [0.751, 1.008]). The CLI only
changed its header ("7 target series") and column width.

## 20. Scale invariance, forecast options, and claims about the released model (2026-12-25)

**How this was run.** First with the bundled ONNX export of `starter-small`
(onnxruntime 1.29.0, numpy 2.5.3, Python 3.13) standing in for the torch
network; the tables below are from that run. Then with the torch checkpoint
(torch 2.16.0, Python 3.12) and the command below. Every row of the tables
came out the same, except 8.531 for 8.529 at +100,000.

```bash
python scripts/eval_forecaster_options.py     # all tables in this section
```

### Scale and shift

ETTh2 tail (`timesfm3/serving/static/sample.csv`), 7 series one at a time,
context 256, horizon 24, 20 windows. Errors are mapped back to the original
units, so a forecaster that follows a change of units repeats one row. "Raw
values" is the network applied to the unscaled input, which is what the
forecaster did before.

| Input | Raw values: MAE (80% band coverage) | Forecaster now |
|---|---|---|
| original | 2.183 (0.70) | 2.183 (0.70) |
| ×1e-3 | 2.187 (0.72) | 2.183 (0.70) |
| ×1e-4 | 2.674 (0.95) | 2.183 (0.70) |
| ×1e-5 | 8.531 (1.00) | 2.183 (0.70) |
| +10,000 | 2.674 (0.95) | 2.183 (0.70) |
| +100,000 | 8.529 (1.00) | 2.183 (0.70) |

2.183 is the model-card figure (§1), so that table stands.

Old against new forecaster at ordinary scale, with gaps, past and known-future
covariates and rolling horizons (contexts 100–1500, horizons 24–400): largest
difference in any point or quantile 2.3e-6 context standard deviations. With
history beyond the 2048-step limit: 4.6e-6. Constant series, series that vary
by one rounding step, a single observation and all-missing input keep their old
bands to within 2.6e-5 of the band width. The browser port against the Python
forecaster (Node 22, vendored onnxruntime-web, horizon 300, both covariate
kinds): 3.2e-6 standard deviations at ×1, ×1e-5 and +100,000; the old port was
off by 40 at the last two. These checks used local harness scripts that are not
in the repo; `tests/test_registry.py` and `tests/test_js_parity.py` cover the
same properties.

### Options

Each option alone against the default. "ETTh2 tail" is the held-out panel. **All
other sets are synthetic**, generated by the script (40 series each, seed 7),
because the repo ships no other real series: trends with a daily season and
noise, Gaussian random walks, and low seasonal Poisson counts. They show what
each option does; they are not evidence about anyone's real data. SE is over
windows for ETTh2 and over series for synthetic sets, without correction for the
number of comparisons. n is series × windows.

| Option | Data | H | n | MAE off | on | Difference (SE) | Coverage off | on |
|---|---|---|---|---|---|---|---|---|
| detrend | ETTh2 tail | 24 | 140 | 2.183 | 2.183 | 0 (never triggers) | 0.70 | 0.70 |
| detrend | trends | 24 | 800 | 0.543 | 0.283 | −0.260 (0.049) | 0.86 | 0.96 |
| detrend | trends | 192 | 360 | 2.778 | 1.002 | −1.775 (0.314) | 0.53 | 0.81 |
| detrend | random walks | 24 | 800 | 3.606 | 3.750 | +0.144 (0.035) | 0.70 | 0.61 |
| detrend | random walks | 192 | 360 | 10.120 | 10.767 | +0.647 (0.264) | 0.49 | 0.40 |
| symmetric | ETTh2 tail | 24 | 140 | 2.183 | 2.173 | −0.010 (0.016) | 0.70 | 0.71 |
| symmetric | ETTh2 tail | 192 | 63 | 3.144 | 3.057 | −0.087 (0.057) | 0.78 | 0.79 |
| symmetric | trends | 24 | 800 | 0.543 | 0.534 | −0.009 (0.014) | 0.86 | 0.84 |
| symmetric | trends | 192 | 360 | 2.778 | 2.730 | −0.048 (0.036) | 0.53 | 0.55 |
| symmetric | random walks | 24 | 800 | 3.606 | 3.557 | −0.049 (0.025) | 0.70 | 0.72 |
| symmetric | random walks | 192 | 360 | 10.120 | 9.998 | −0.122 (0.040) | 0.49 | 0.49 |
| symmetric | counts | 24 | 800 | 0.804 | 0.807 | +0.003 (0.002) | 0.83 | 0.83 |
| nonnegative | counts | 24 | 800 | 0.804 | 0.802 | −0.002 (0.001) | 0.83 | 0.83 |
| nonnegative | random walks | 24 | 800 | 3.606 | 3.607 | +0.001 (0.001) | 0.70 | 0.70 |
| interpolate | ETTh2, 10% missing | 24 | 140 | 2.221 | 2.195 | −0.026 (0.021) | 0.73 | 0.70 |
| interpolate | ETTh2, 30% missing | 24 | 140 | 2.336 | 2.295 | −0.041 (0.033) | 0.78 | 0.68 |
| interpolate | ETTh2, ~20% in runs of 12 | 24 | 140 | 2.237 | 2.272 | +0.036 (0.029) | 0.75 | 0.66 |
| interpolate | trends, 30% missing | 24 | 800 | 0.828 | 0.765 | −0.063 (0.007) | 0.84 | 0.75 |
| interpolate | counts, 30% missing | 24 | 800 | 0.874 | 0.828 | −0.046 (0.007) | 0.88 | 0.81 |
| interpolate | counts, ~20% in runs of 12 | 24 | 800 | 0.861 | 0.879 | +0.019 (0.004) | 0.86 | 0.78 |

The script prints the remaining rows and the pinball losses. None of the four
earns a place as a default. Detrending depends on whether the trend is real:
large gains on built-in trends, worse on random walks. Symmetric averaging is
small and mostly in the right direction at twice the compute. The clamp barely
moves MAE but lowers pinball loss on counts (0.628 to 0.607 at H = 24, 0.741 to
0.702 at H = 192). Interpolation helps with scattered gaps, hurts on two of
three sets with 12-step gaps, and always narrows the bands, which are too
narrow on ETTh2 already.

### Fine-tuning

Fine-tuning used to train on raw float32 values, where the floor still
flattened small-unit data that the forecaster scales first. It now scales each
series in float64 with the mean and standard deviation of its training region.
On the demo panel, held-out MAE divided by the unit (last 400 steps, context
256, horizon 64, 2 windows for each of 7 series):

```bash
python - <<'EOF'
import random
import numpy as np
from timesfm3.finetune import finetune
from timesfm3.tabular import read_series_csv
x = np.asarray(read_series_csv("timesfm3/serving/static/sample.csv").values)
for a, b in ((1, 0), (1e-5, 0), (1, 1e4)):
    random.seed(0)  # the version before did not seed this itself
    r = finetune(a * x + b, "timesfm3/assets/starter-small.pt", "/tmp/ft.pt",
                 steps=40, batch_size=8, device="cpu", verbose=False)
    print(a, b, *(f"{s['model']} {s['mean_loss'] / a:.3f}"
                  for s in r.evaluation["scores"] if s["model"] in ("base", "finetuned")))
EOF
```

| Input | Base | Fine-tuned, before (`041f52a`) | Fine-tuned, now |
|---|---|---|---|
| original | 2.855 | 2.482 | 2.482 |
| ×1e-5 | 2.855 | 2.795 | 2.482 |
| +10,000 | 2.855 | 2.545 | 2.482 |

This shows that units no longer matter, not how much fine-tuning helps: it is
one seed and 14 windows, and the step whose weights are kept is chosen by
validation loss on windows from the same held-out tail.

### Known limits

- Anomaly flags on nearly constant series went up, because bands follow the
  series' own spread. The starter with default settings, 504 scored steps, seed
  0 (before is `bde4266`, which has no `min_band`):

  | Series | Before | Now | Now, `min_band=0.01` |
  |---|---|---|---|
  | standard normal noise | 27 | 27 | 27 |
  | the same noise ×1e-3, +100 | 0 | 27 | 0 |
  | 20.00, with 5% of readings at 20.01 | 0 | 26 | 0 |

  The first two rows are one series in two units, so equal counts are right, and
  the old 0 came from the floor. Whether such moves matter is for the user to
  say, with `min_band`.

  ```bash
  python - <<'EOF'
  import numpy as np
  from timesfm3.anomaly import detect_anomalies
  from timesfm3.serving.registry import ModelRegistry
  e = ModelRegistry.from_env().get("starter-small")
  g = np.random.default_rng(0)
  z = g.normal(size=600)
  s = np.where(g.random(600) < .05, 20.01, 20.0)
  for x in (z, 100 + 1e-3 * z, s):
      print([int(detect_anomalies(e, x, min_band=b).flagged.sum()) for b in (0, .01)])
  EOF
  ```
- A constant series still has bands of about `1e-3 * (1 + |level|)`, so it does
  not follow a change of units. "Constant" means a standard deviation within 16
  rounding errors of the level: 3.6e-15 of it for float64 input, 1.9e-6 for
  float32.
- Just above that limit bands follow the series' own spread. A series at 7.75
  with noise of 1e-4 had a mean band width of 0.013 and now has 0.00019.
- A known-future covariate that hardly moves in the context and jumps in the
  horizon now reaches the network as a larger value than before. Not measured.
- The starter was trained with the floor in place, and pre-training still uses
  it. Fine-tuning scales first (above) but once per series, not per window: a
  window that varies by less than about 1e-3 of its series' overall spread is
  still flattened in training.

### Claims about the released model

Checked against `google-research/timesfm` at `ea457bd` (`src/timesfm3/torch`)
and `config.json` of `google/timesfm-3.0-pytorch`, both read on 2026-12-25.
These supersede the matching rows of §5.

| Statement in our docs | Verdict | Source |
|---|---|---|
| Base config "matches the released TimesFM-3 dimensions" | FIXED | 20 layers, 1280, 16 heads and 32-step patches match. FFN is 1280 wide, not 3840, and each layer holds both attentions (`config.json`; `transformer.py`, `MixingTransformer`). |
| The parameter gap is in "embedding/head details" | FIXED | Counted from the layer shapes: 330,710,976 released, 334,075,520 here. The layers differ; the totals are close by coincidence. |
| Layers alternate between the two attentions (as a description of the released model) | FIXED | Every released layer runs both. The blog says the two "alternate for several layers". |
| Pre-norm, SiLU | FIXED (now a listed deviation) | Pre- and post-norm, ReLU. |
| Learned mask and role embeddings | FIXED (now a listed deviation) | Neither exists (`model.py`, `_preprocess`). |
| Every masked token emits its own patch | FIXED | Tokens emit the next 64 steps; the first forecast comes from the last context token (`model.py`, `decode`). |
| A point (mean) forecast beside 9 quantiles | FIXED | Quantiles only; the point forecast is the median (`timesfm3_forecaster.py`). |
| Statistics come only from the observed context | FIXED | Over the horizon they include the model's own median forecasts (`cpm_revin_refine.py`). |
| No stated context limit | FIXED | True of the blog and model card; the code sets 15,360 (`_MAX_CONTEXT_LENGTH`). |
| "334 M-parameter TimesFM-3" for the released model | FIXED | 330.7 M. |

Wrong about this repo, also fixed: "point MSE" (Huber with delta 5,
`timesfm3/loss.py`); "128 steps per single-pass decode" for the starter (256,
`max_horizon_len` in `cloudflare/public/models/starter-small.json`); "no
pre-trained weights are included" and "ships only the synthetic side" (a starter
checkpoint and a real-data pipeline are included).

## 21. Erratum: ETTh2 was not an unseen dataset for the starter (found 2026-12-25)

**What was wrong.** README, `docs/PRODUCT.md`, the landing page and the
checkpoint notes said the bundled starter never saw ETTh2, and called its ETTh2
numbers zero-shot. The starter trained on the first 80% of ETTm2. ETTh2 and
ETTm2 are the same telemetry at hourly and 15-minute steps:

```bash
bash data/download.sh
python -c "
import numpy as np
r = lambda n: np.loadtxt(f'data/raw/{n}.csv', delimiter=',', skiprows=1, usecols=range(1, 8))
h, m = r('ETTh2'), r('ETTm2')
print(h.shape, m.shape, np.abs(m[::4] - h).max())"
# (17420, 7) (69680, 7) 7.105427357601002e-15
```

**What it changes.** No number changes. Every reported ETTh2 figure uses the last
20% of the dates (the notebook samples from step 13,936, and
`static/sample.csv` starts at 15,420), which no training window reached. The
label changes: those are results on unseen *dates* of series the model had
trained on, not on an unseen dataset. The comparison with Chronos on the same
panel (§9) was therefore tilted towards the starter, which lost it anyway. The
stored notebook and the checkpoint's `meta` still carry the old wording.

## 22. Released-style model against the bundled starter (measured 2026-12-25)

**Result: no gain.** On the primary endpoint the two are tied. A week ahead the
new model is worse. It stays opt-in and no checkpoint ships.

**Training.** `python scripts/train_starter.py --architecture released`, 4 vCPU,
torch 2.16.0, Python 3.12: 4.9M parameters, 5,993 steps in 68.5 minutes, best
validation loss 0.2463 at step 5,993. The machine was shared with other work, so the time
is an upper bound. Corpus: ETTh1, ETTm1 and exchange rates (50%) plus synthetic
data (50%). One run, one seed, no tuning. Checkpoint SHA-256
`d59be624d3d92897b14666bbcf3cc1b5f9cab3ea4de02e2102dd457ca69bc700`.

**Test.** `scripts/compare_starters.py`, run once, on Italian day-ahead prices
(NORD, SUD, SICI; the zones of §19), which neither model trained on. The holdout
and primary endpoint were committed before training. The weekly origins for the
168-hour row were set during training, before anything was scored. Losses are
scaled per zone and averaged; intervals resample 14-day blocks.

| Task | Metric | Released-style | Starter | Ratio [95% CI] | p | Verdict |
|---|---|---|---|---|---|---|
| **24 h (primary)** | pinball | 0.594 | 0.589 | 1.009 [0.980, 1.041] | 0.49 | no difference |
| 24 h | MAE | 1.502 | 1.479 | 1.015 [0.986, 1.049] | 0.26 | no difference |
| 24 h + covariates | pinball | 0.547 | 0.538 | 1.016 [0.993, 1.040] | 0.13 | no difference |
| 24 h + covariates | MAE | 1.371 | 1.334 | 1.027 [1.001, 1.054] | 0.023 | worse |
| 168 h, 52 weekly origins | pinball | 0.722 | 0.688 | 1.050 [1.013, 1.093] | – | interval only |
| 168 h, 52 weekly origins | MAE | 1.831 | 1.713 | 1.068 [1.026, 1.118] | – | interval only |

The p-values are not corrected for the four tests; only the primary one decides.

**A day ahead, both models lose to a rule of thumb.** Repeating yesterday's prices has a
24-hour MAE of 1.277, against 1.479 for the starter and 1.502 for the new model,
and still 1.334 for the starter with covariates. At 168 hours it is 1.823, behind
the starter and level with the new model. Do not use either for day-ahead
prices. Last value: 1.717 and 1.945.

**What this does not show.** Whether the layout is worse in general. The new
model trained on different data (no ETTm2, more synthetic data) with a different,
home-made objective, so this compares two recipes, not two layouts. The 168-hour
task needs 22 patches and training windows held 20. One dataset, one seed.

```bash
bash data/download.sh
python scripts/train_starter.py --architecture released
python scripts/compare_starters.py models/released-small.pt --out results/new.json
```

---

## How to re-run this audit

```bash
pip install -e ".[serve,test,polymarket,examples]"
bash data/download.sh                                   # ETT + exchange (≈25 MB)
python -m pytest -q                                     # 173 passed, 4 skipped on 2026-11-30 with the chronos extra and network (+ Node tests after `cd cloudflare && npm install`)
timesfm3 backtest timesfm3/serving/static/sample.csv --context 256 --horizon 24 --windows 20
timesfm3 finetune timesfm3/serving/static/sample.csv --out ft.pt --steps 200 --periods 24,168
python examples/hedge_fund/trend_following.py           # downloads FRED (≈4 MB)
python examples/hedge_fund/volatility_forecasting.py
python examples/hedge_fund/model_signal.py
python examples/hedge_fund/pretrain_markets.py 2000 && python examples/hedge_fund/model_signal.py data/markets_tiny.pt
python -m timesfm3.train --config tiny --steps 8000 --batch-size 16 --context-patches 8 --horizon-patches 2 --checkpoint tiny.pt
python examples/evaluate.py --checkpoint tiny.pt && python examples/evaluate_ett.py --checkpoint tiny.pt --data data/raw/ETTh1.csv
data/download_polymarket.sh 2026-08-29T02 2026-08-29T03   # ≈2.2 GB; T02 will fail its checksum
pip install -e ".[chronos]"                                # §9/§11-13: Chronos models
python examples/hedge_fund/train_vol_model.py finetune --steps 6000 --lr 1e-4 --channels log_rv,log_ewma94,log_mean22 --step-horizon 5 --agg-weight 2 --out data/vol/ft6.pt
python examples/hedge_fund/train_vol_model.py test --candidate data/vol/ft6.pt   # §13 (≈35 min on 4 vCPU)
python examples/hedge_fund/train_vol_model_v2.py finetune --base data/vol/ft6.pt --steps 3000 --lr 5e-5 --out data/vol/v2b.pt
python examples/hedge_fund/train_vol_model_v2.py test --candidate data/vol/v2b.pt  # §16 (≈60 min)
TIMESFM3_CHRONOS_MODELS="chronos-bolt-tiny=amazon/chronos-bolt-tiny,chronos-bolt-small=amazon/chronos-bolt-small,chronos-2=amazon/chronos-2" \
  timesfm3 backtest timesfm3/serving/static/sample.csv --context 256 --horizon 24 --windows 20
python scripts/epf_covariate_panel.py                     # §18: EPF panels, then the §18 loop
```
