# Changelog

## Unreleased — opt-in released-style architecture

- `TimesFM3Config(architecture="released")`, with presets `released_small()`
  (~4.9M parameters), `released_tiny()` and `released_base()`: a second model,
  `timesfm3/released.py`, that follows how Google's released TimesFM-3 code
  works. Each layer has temporal attention, cross-variate attention and one
  feed-forward block, with QK-norm, a learned per-dimension query scale and
  norms before and after each block. One embedding covers all series, with a
  two-patch lookahead. Tokens forecast the next 64 steps, which are stitched.
  Normalization runs causally patch by patch and is refined over the horizon.
  Any horizon decodes in one pass, and the point forecast is the median. The
  base preset has exactly the released parameter count. It is our own code;
  Google's weights are not included and cannot be loaded.
- The default is unchanged. Existing checkpoints, the bundled starter included,
  load the original model; a test pins the starter's forecasts.
- `timesfm3/released_train.py`: pinball loss at every visible patch and over
  the masked horizon, varied horizon and context lengths, random gaps, and a
  loss that flat windows cannot dominate. Google's training objective is
  unpublished, so this part is our own design.
- `python scripts/train_starter.py --architecture released` trains it on a CPU
  within `--max-minutes`. `scripts/compare_starters.py` scores the result
  against the bundled starter on Italian day-ahead prices, a holdout fixed in
  `timesfm3/data/holdout.py` before training. Trained once and scored once: no difference from the
  starter at 24 hours (pinball ratio 1.009 [0.980, 1.041]), worse at 168 hours
  (1.050 [1.013, 1.093]), and both lose to repeating yesterday's prices at 24
  hours (ledger §22). No checkpoint ships.
- `timesfm3 finetune` adds its data to the checkpoint's `corpus` and keeps the
  base model's `holdout` only as `base_holdout`; `compare_starters.py` refuses
  fine-tuned checkpoints. `/v1/models` reports `max_horizon_single_pass: null`
  for the new architecture.
- `scripts/export_onnx.py` refuses the new architecture; the browser port only
  runs the original one.

## Unreleased — larger real corpora, opt-in

- `bash data/download.sh --large` also
  fetches electricity (321 series), traffic (862) and solar (137), ~56 MB
  compressed and ~411 MB unpacked, and exits non-zero naming any download that
  failed; the source repository states no licence.
  `load_csv_dataset(cache=True)` keeps the parsed array in `<path>.cache`,
  invalidated when the source file's size or modification time changes.
  `RealWindowDataset(weight_power=...)` tempers source sampling by
  points^power (0.5 is meant for the mixed corpus). `scripts/train_starter.py
  --large-corpus` combines the three (31.9M points). All defaults are
  unchanged, and no model has been retrained on the larger corpus with this
  code.

## Unreleased — Chronos-2 covariates

- `ChronosAdapter` passes covariates through when the wrapped pipeline is a
  `Chronos2Pipeline`. Each target becomes one Chronos-2 task conditioned on
  every covariate in the request; a known-future covariate's context segment
  goes into Chronos-2's `past_covariates` and its horizon segment into
  `future_covariates`, past-only covariates into `past_covariates` only.
  Lengths are validated exactly as `TimesFM3Forecaster.forecast` does.
  Chronos and Chronos-Bolt still raise on covariates. `add_chronos` (and so
  `TIMESFM3_CHRONOS_MODELS`) reports `supports_covariates=True` only for
  Chronos-2, so `/v1/forecast` now accepts covariates for it.
- Covariate backtests: `timesfm3 backtest --targets/--past-covariates/
  --future-covariates/--ablate-covariates`, the same fields on
  `/v1/backtest` and `ForecastClient.backtest`. Covariate-capable models get
  the per-window covariates, the rest are scored univariately on the same
  windows; `--ablate-covariates` adds `<model>-nocov` rows, and
  `<model>-nocov` works as `--reference`. Scores carry `used_covariates`.
  A column listed twice across the three flags (a target that is also a
  covariate leaks the answer) is an error, as is ablating `<model>` when
  `<model>-nocov` is itself registered. `/v1/backtest` bills one run per row.
- `scripts/epf_covariate_panel.py` writes the EPF day-ahead electricity
  panels (price + published load / generation forecasts) as backtest CSVs.
- Measured (ledger §18, EPF DE/NP/BE/PJM, 364 origins each, horizon 24):
  covariates cut Chronos-2's MAE by 11–40% and the starter's by 4–9%, all
  significant; Chronos-2 with covariates is at 0.44–0.64× the starter's MAE,
  and Chronos-2 without covariates still beats the starter with them.

## Unreleased — forecasts follow a change of units; forecast options (ledger §20)

- **Fix.** The network's scale floor, `1e-3 * (1 + |mean|)`, is absolute, so
  series in tiny units or with small moves on a large level were flattened: on
  the bundled ETTh2 tail the starter's MAE went from 2.183 to 2.674 at ×1e-4 or
  +10,000 and to 8.53 at ×1e-5 or +100,000, with bands covering 95–100%.
  `TimesFM3Forecaster.forecast` now scales every series, covariates included, to
  zero mean and unit variance in float64 first (new `timesfm3/scaling.py`;
  statistics from the visible context only, fitted once for all rolling chunks)
  and maps the forecast back: 2.183 in every one of those units. The service and
  the CLI no longer cut input to float32 before that step, and the browser port
  does the same. Ordinary-scale forecasts move by at most 2.3e-6 of the series'
  standard deviation (4.6e-6 with history beyond the 2048-step limit), constant
  series keep their narrow bands, and pre-training is unchanged. Results are now
  float64. Series whose standard deviation is under 0.1% of `1 + |mean|` get
  different, narrower bands than before.
- **Fix.** `finetune` trained on raw float32 values, so the same floor flattened
  small-unit data there. It now scales each series in float64 with statistics
  from its training region, and is reproducible from `seed`: the fine-tuned
  model's held-out MAE on the demo panel is 2.482 at ×1, ×1e-5 and +10,000,
  where it was 2.482, 2.795 and 2.545.
- **Changed: anomaly flags on nearly constant series.** Flags now follow the
  series' own spread at any level. Noise of 1e-3 around 100 gets the 27 flags in
  504 steps that the same noise around 0 always got; it used to get none, and so
  did a sensor that sits on 20.00 with a few readings of 20.01 (now 26). If such
  moves do not matter, set the new `min_band` (`--min-band`, and a field of
  `/v1/anomalies`, on the edge too) to the smallest one that does; with 0.01
  both are back to none. It is 0 by default, which keeps flags unit-free.
- Finite values beyond float32's range count as missing again, in Python and in
  the browser, instead of setting the scale. In a constant context, rounding
  error reaches the network as exact zeros.
- `ModelEntry.forecast` passes a forecast option on only if it is on, and raises
  a clear error if the forecaster behind the entry does not take it.
- **Options**, off by default: `detrend`, `symmetric`, `nonnegative` and
  `interpolate` on `TimesFM3Forecaster.forecast` and as `timesfm3 forecast`
  flags. Detrending cut MAE on synthetic trends (0.543 to 0.283 at 24 steps) and
  raised it on random walks (3.606 to 3.750).
  `scripts/eval_forecaster_options.py` measures all four.
- **Docs.** `ARCHITECTURE.md`, `README.md`, `docs/PRODUCT.md` and docstrings
  corrected against Google's released code: the base config shares its layer
  count, width and heads but not its layers (330.7 M parameters against our
  334.1 M), its point forecast is the median, and its context limit is 15,360
  steps. "Known deviations" now lists all the differences we know of. Two errors
  about this repo are fixed too: the point loss is Huber, not MSE, and the
  starter decodes 256 steps per pass, not 128.
- **Erratum (ledger §21).** ETTh2 is ETTm2 at hourly steps, and the starter
  trained on the first 80% of ETTm2. Its ETTh2 results are on unseen dates, not
  on a dataset it never saw. The figures stand; the "never seen" and "zero-shot"
  wording is gone from the docs and the landing page.

## 0.9.1 — stop the model research, launch the benchmark

- **Look-ahead fix (ledger §17).** `realized_variance` floored zero-return
  days with the full-history median and `ewma_variance` demeaned with the
  full-history mean, so later returns touched earlier values. The floor now
  comes from each asset's first 252 days and RiskMetrics runs on the same
  variance series as the targets (`ewma_of_variance`); a test rewrites every
  return after day k and asserts nothing up to k moves. Both volatility tests
  re-run with the locked candidates (`results/vol_test_causal.json`,
  `results/vol_test_v2_causal.json`; originals kept). Gates still fail.
  Withdrawn: the fine-tune "significantly beats HAR (7.9%)" and "lowest of
  eleven on unseen assets". HAR-IV now starts from raw history like HAR.
- Review fixes: `finetune_qlike` returned base weights without a validation
  set; `add_checkpoint(make_default=False)` displaced a Chronos default;
  `finetune --evaluate` no longer loads env-listed models; `/v1/forecast`
  rejects unequal-length targets when timestamps are given; Chronos
  quantiles are sorted; adapter tests skip only on network errors; the vol
  test commands refuse to overwrite a result file; the edge deploy job needs
  both Cloudflare secrets and applies D1 migrations; tests no longer
  hard-code a local checkout path.
- `docs/launch/volatility-benchmark.md`: launch write-up of the volatility
  results (ledger §11–17). Used off the shelf, Chronos models lose to
  RiskMetrics by 32–48% on 2020–2026 five-day QLIKE (the bundled starter by
  3.6×); two pre-registered fine-tunes tie RiskMetrics and HAR without
  significantly beating either.
- `docs/LAUNCH.md`: deploy checklist (the edge Worker is not yet deployed),
  Show HN / Reddit / X copy, a direct-outreach script for quant and risk
  teams, day-14 success metrics, and what we are deliberately not doing.
- Landing page: new volatility benchmark section; the unverifiable "two
  planted spikes" anomaly sentence (flagged in ledger §1) and the unproven
  "base config closes the gap" roadmap claim are replaced with the measured
  Chronos result. README links the write-up.

## 0.9.0 — measured against the competition, research re-verified

### Volatility attempt 2: more data (pre-registered; gate failed, not released)

- `timesfm3.data.markets`: `EXTRA_UNIVERSE` (Nasdaq-100, Dow, 12 currencies,
  1/5/30-year Treasuries), `CRYPTO_UNIVERSE` (separate calendar), CBOE
  implied-vol mapping. `timesfm3/quant/volmodel.py`: implied-variance input
  channel (masked when absent), HAR-IV and iv-or-riskmetrics competitors,
  implied-vol window oversampling. `examples/hedge_fund/train_vol_model_v2.py`.
- `docs/VERIFICATION.md` §14–16: four configurations never beat the
  attempt-1 weights on validation; on 11 never-seen assets the model has the
  lowest five-day QLIKE of eleven (3.4% below RiskMetrics, 1% below HAR) but
  not significantly, so not released. Results: `results/vol_test_v2.json`.
  *Corrected in 0.9.1 (ledger §17): HAR is lowest after the look-ahead fix.*

### Volatility specialization (pre-registered; gate failed, not released)

- `timesfm3/quant/volmodel.py`, `examples/hedge_fund/train_vol_model.py`:
  log-variance inputs with causal smoothed-variance covariates, date splits,
  batched TimesFM-3 and Chronos forecasters, symmetric validation-fitted
  calibration, and a QLIKE fine-tuning loop. Tests pin split boundaries,
  feature causality, and batched-vs-forecaster equivalence.
- `docs/VERIFICATION.md` §11–13: protocol and gate committed before the
  test; six configurations logged; the selected model, fine-tuned from
  starter-small, ties RiskMetrics on 2020–2026 five-day QLIKE (0.988×,
  p 0.53) and significantly beats HAR (7.9%) and every Chronos model
  (29–41%). The gate required beating RiskMetrics too, so it is not
  released. Results: `results/vol_test.json`. *Corrected in 0.9.1 (ledger
  §17): the HAR win is not significant after the look-ahead fix.*

### Re-audit and benchmark (2026-11-21)

- `docs/VERIFICATION.md` §9: Chronos-Bolt-tiny/-small and Chronos-2 served
  through the registry and backtested with the model-card command. All three
  beat the bundled starter (Bolt-tiny MAE ratio 0.783 [0.738, 0.845], Holm
  p < 0.001); the starter row reproduces the model card exactly. Leakage
  caveat recorded; per-model CPU latency measured.
- `ChronosAdapter` crashed on Chronos-2 (list-shaped `predict_quantiles`
  output; only Bolt had been tested). Fixed; an offline stub test pins both
  output conventions and runs without `chronos-forecasting` installed. The
  adapter's covariate error no longer claims Chronos has no covariate input.
- `docs/VERIFICATION.md` §10: every claim the 2026-09-13 BUSINESS.md draft
  added was re-read at its source. Removed as unsupported: the x402
  "$50M / 165M transactions / 69,000 agents" and "Solana 35M" figures,
  Toto "~70% private telemetry", Kronos "102M", the MLX/Node ports, the AP2
  paragraph. Reworded: Toto's benchmark position (now quoted from Datadog),
  TimeGPT 2.1 status, the x402 "$7B" figure (a token-category market cap),
  AIMA percentages and date.
- `docs/BUSINESS.md`: TimesFM 3.0 is now in BigQuery `AI.FORECAST` (Preview)
  and Google permits commercial use there, so §1/§3 no longer claim there is
  no commercial TimesFM-3; positioning leads with model-agnostic, measured
  serving; "classical models are cheaper still" corrected (they are slower
  as served). The landing-page FAQ no longer says the registry serves Toto,
  Granite or Kronos checkpoints.

### Chronos adapter

- `timesfm3/serving/adapters.py`: `ChronosAdapter` runs Amazon's own
  `chronos-forecasting` package (Chronos / Chronos-Bolt) through the
  registry's forecaster contract; `add_chronos()` registers it, and
  `TIMESFM3_CHRONOS_MODELS` loads one or more alongside TimesFM-3
  checkpoints with no code changes (`timesfm3[chronos]` extra).
- `ModelRegistry.add_forecaster` generalized to accept `kind` and
  `supports_covariates`; `ModelEntry.forecast()` dispatch generalized from
  `kind == "timesfm3"` to "has a forecaster", so a foreign model reports its
  real kind on `GET /v1/models` instead of being mislabeled `timesfm3`.
  Default-model selection generalized the same way.
- `tests/test_adapters.py` runs a real forecast against the actual
  Chronos-Bolt-tiny weights (skipped, not mocked, when the optional
  dependency or network is unavailable).
- `docs/BUSINESS.md`, `docs/PRODUCT.md`: corrected an earlier claim that the
  registry already served "any checkpoint" from a competitor — it only
  served this repo's own `.pt` format. That claim is now true for Chronos,
  documented as an adapter (a few dozen lines), not a config toggle.

### Verification pass (2026-09-04 audit, merged into this release)

- `docs/VERIFICATION.md`: every measured figure in the README, model card,
  hedge-fund and Polymarket sections re-run from a clean container on
  2026-09-04, and every external citation re-fetched; ledger of what
  reproduced, what did not, and what was corrected.
- Corrections: Rahimikia, Ni & Wang (2025) is a Manchester/UCL paper, not
  "Man Group-affiliated"; Hurst–Ooi–Pedersen's century-scale *net* Sharpe is
  0.77, the 0.4 figure was a stress assumption; Nixtla Series A and ORATS /
  alt-data spend now cite pages that actually contain the figures; Pecan
  pricing restated from third-party listings; BigQuery `AI.FORECAST` serves
  TimesFM 2.5 by default; the released model's parameter count is stated by
  Google as 330 M (≈334 M as configured here) and its 16k context is a
  TimesFM 2.5 figure; the anomaly "two planted spikes" anecdote replaced by a
  reproducible statement; the fine-tune gain reported as a range across runs;
  unit economics re-measured (faster than the earlier draft claimed).

## 0.8.0 — built on Cloudflare's own primitives

- Credits are now standard **Privacy Pass** tokens (RFC 9576/9577/9578,
  token type `0x0002` Blind RSA): `timesfm3/privacypass.py` (challenges,
  token requests/responses, generic batched issuance, issuer directory,
  `PrivateToken` HTTP auth) and `timesfm3/serving/privacypass.py` (issuer +
  origin with lossless rotation). Endpoints: `/.well-known/private-token-issuer-directory`,
  `GET /token-request/challenge`, `POST /token-request`,
  `POST /token-request/batch/{10|25|100}`, `GET /token-request/stats`;
  priced calls answer `401 WWW-Authenticate: PrivateToken ...` and accept
  `Authorization: PrivateToken token="..."`. `timesfm3.credits.CreditWallet`,
  the client and `timesfm3 credits buy|status` speak the standard protocol.
  Replaces the bespoke `/v1/credits/*` and `X-Credit` API.
- Cloudflare Worker rewritten on **Hono** (`cloudflare/src/index.js`) with the
  official `@x402/hono` paywall middleware and Privacy Pass issuance and
  redemption through `@cloudflare/privacypass-ts` (`cloudflare/src/privacy-pass.js`);
  D1 binding `PRIVACY_PASS_DB`, secret `PRIVACY_PASS_PRIVATE_JWK`, vars
  `PRIVACY_PASS_OLD_PUBLIC_JWKS`, `PRIVACY_PASS_ISSUER_NAME`,
  `PRIVACY_PASS_ORIGIN`. Tokens issued by the Python service and the Worker
  are interchangeable; interop is tested in every issuer/client/origin
  combination, including against Cloudflare's library.
- Configuration renamed: `TIMESFM3_PRIVACY_PASS_{KEY_FILE,OLD_KEYS,LEDGER_FILE,PRICE,ORIGIN,ISSUER_NAME}`.

## 0.7.0 — standard blind signatures, key rotation, credits at the edge

- `timesfm3/blindrsa.py`: RFC 9474 RSA blind signatures (all four suites),
  pure Python, validated against the RFC's test vectors and cross-checked
  with `@cloudflare/blindrsa-ts` in both directions.
- The credit pool now uses RSABSSA-SHA384-PSSZERO-Deterministic; keys are
  JWK files shared by the service and the Worker; overlapping keys make
  rotation lossless (`TIMESFM3_CREDITS_OLD_KEYS`, `CREDITS_OLD_PUBLIC_JWKS`);
  `/v1/credits/pool` lists keys with the issuing flag; blinded messages and
  signatures travel as base64url.
- The Cloudflare Worker issues and redeems credits itself in edge-native
  mode: `cloudflare/src/credits.js`, D1 ledger (`migrations/0001_credits.sql`,
  database created in the account), x402-priced batches, `x-credits-spent`.
- `scripts/credits_keygen.py`; tests for vectors, interop, rotation, the
  edge pool with a D1 shim, and a Python-issued token redeemed at the edge.

## 0.6.0 — privacy pools

- **Unlinkable prepaid credits**: RSA-FDH blind signatures (`timesfm3/credits.py`
  client wallet, `timesfm3/serving/credits.py` pool). `GET /v1/credits/pool`,
  `POST /v1/credits/buy/{10|25|100}` (paid with x402 at $0.004/credit or with
  plan points), `X-Credit` redemption with nullifiers, persisted key and
  ledger. Costs: forecast 1, volatility 1, anomalies 2, backtest 4.
  `timesfm3 credits buy|status`; `ForecastClient(credits=...)` spends
  automatically. The edge passes `X-Credit` through the paywall.
- **docs/PRIVACY.md**: what each payment channel reveals, the credit pool's
  guarantees and limits, and funding purchases from a Privacy Pools
  (0xbow) withdrawal, with the operator-side treasury flow.

## 0.5.0 — pay per call with x402

- The service answers priced endpoints with x402 `402 Payment Required`
  challenges (USDC on Base via the official `x402` package): $0.005
  forecast, $0.005 volatility, $0.01 anomalies, $0.02 backtest. API-key
  holders bypass the paywall and stay metered; anonymous callers pay per
  request and are metered under an `x402` identity. `GET /v1/pricing`
  publishes both channels. Config via `TIMESFM3_X402_*`.
- The Cloudflare Worker enforces the same paywall in gateway mode with a
  small spec-exact implementation (`cloudflare/src/x402.js`): verify before
  the handler, settle after, `PAYMENT-RESPONSE` on success, CORS for the
  payment headers; optional on the edge classical API.
- Tests with a mocked facilitator for both, plus a cross-check that the
  Worker's challenge parses with the official Python models.

## 0.4.0 — the whole product on Cloudflare's free tier

- `scripts/export_onnx.py`: TimesFM-3 checkpoints export to ONNX (dynamic
  series/time axes, horizon as a tensor input) with a PyTorch parity check.
- `cloudflare/public/js/timesfm3-onnx.js`: the model runs in the browser via
  ONNX Runtime Web with the Python forecaster's padding, rolling decode and
  quantile repair.
- `cloudflare/public/js/forecast.js`: JS port of the classical baselines,
  empirical bands, Diebold–Mariano / bootstrap / Holm, walk-forward backtest
  and anomaly scoring; `tests/test_js_parity.py` pins it to the Python
  numbers.
- The Worker now has an edge-native mode (no `API_ORIGIN`): `/v1/forecast`,
  `/v1/backtest`, `/v1/anomalies` for classical models in the free plan's
  CPU budget, `/v1/models`, `/v1/sample`, `/healthz`, a static `/docs`, and
  the in-browser dashboard at `/app`. Rate limiting moved to the Workers
  rate-limit binding (no KV writes).
- Deploy-to-Cloudflare button; no token, no server, no bill.

## 0.3.1 — Cloudflare edge front end

- `cloudflare/`: one Worker (no build step) serving the landing page with a
  live forecast demo, pricing and waitlist; proxying `/v1/*`, `/healthz`,
  `/docs` to the service with the upstream key attached server-side
  (bring-your-own-key passes through); per-IP rate limiting and lead
  storage in Workers KV; 60 s edge cache for `/v1/models`, `/v1/sample`,
  `/healthz`; dashboard at `/app`; `/api/leads` for the founder;
  `/metrics` never exposed. GitHub Actions deploy on push to `main`.

## 0.3.0 — what the market sells

Driven by the competitive research in `docs/BUSINESS.md`.

- **Anomaly detection**: `POST /v1/anomalies` and `timesfm3 anomalies` score
  every observation against the forecast made before it was seen.
- **Fine-tuning**: `timesfm3 finetune` adapts a checkpoint to a CSV panel,
  validates on the held-out tail, packages the result and prints a
  DM-tested backtest of base vs fine-tuned vs classical baselines.
  `train()` accepts `init_state`; `RealWindowDataset(tail=True)` samples
  held-out windows.
- **API keys, plans, quotas, metering**: named keys from env or JSON file,
  monthly forecast-point quotas, `X-Usage-Points`/`X-Usage-Remaining`
  headers, `/v1/usage`, 429 on exhaustion, persistent counters.
- **Classical quantile bands** never narrower than the Gaussian √h estimate
  (cuts false alarms with few in-context origins).
- `LICENSE` (Apache-2.0) and `NOTICE`; `docs/BUSINESS.md`.
- 11 new tests (113 total).

## 0.2.0 — forecasting service

Turned the research implementation into a deployable product.

- **Service**: `timesfm3 serve` runs a FastAPI app with `/v1/forecast`,
  `/v1/backtest`, `/v1/volatility`, `/v1/models`, `/healthz`, `/metrics`,
  OpenAPI docs and a single-file dashboard (paste/upload CSV, fan chart,
  backtest table). Optional API key, request size limits.
- **Model registry**: serves TimesFM-3 checkpoints and the classical
  baselines through one interface; classical models get walk-forward
  empirical quantile bands.
- **Bundled starter checkpoint** (`timesfm3/assets/starter-small.pt`):
  small config pre-trained on real data, packaged in half precision with
  provenance metadata; `scripts/train_starter.py` reproduces it.
- **Checkpoint packaging** (`timesfm3.checkpoint`, `timesfm3 pack`): fp16
  weights + metadata, loadable by `TimesFM3Forecaster.from_checkpoint`.
- **CLI** (`timesfm3 serve|forecast|backtest|models|pack|train`) and a
  dependency-free Python client (`timesfm3.client.ForecastClient`).
- **Tabular I/O** for CSV in / long-format CSV or JSON out with timestamps.
- **Packaging**: `serve` extra, console script, Dockerfile, docker-compose,
  Makefile, GitHub Actions CI (tests on 3.10/3.12 + Docker boot probe).
- 33 new tests (102 total).

## 0.1.0

Independent PyTorch implementation of TimesFM-3 with synthetic and real
pre-training, classical baselines, significance testing, Polymarket and
FRED data loaders, and hedge-fund application harnesses.
