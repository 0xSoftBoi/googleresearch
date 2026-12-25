# Leaving Amazon Forecast: a self-hosted alternative, and when not to use it

*A comparison written by the maintainers of this repository, an Apache-2.0
forecasting service. We are not affiliated with AWS. Everything we say about
AWS links to an AWS page, with the date we read it. Everything we say about
this repo can be checked in the code. If your setup depends on a Forecast
feature we lack, the [what this repo does not do](#what-this-repo-does-not-do)
section says so.*

## Who this is for

Ops and data teams who already use Amazon Forecast, usually for demand,
inventory, staffing, traffic or capacity, and who now have to decide what
comes next. It is most useful if:

- your forecasts come mostly from the **target time series** (item, timestamp,
  value), not from related time series or item metadata;
- you would rather run a forecasting API on your own machines than move to
  another managed AWS workflow; or
- you want a reproducible, statistically tested answer to "is the new model
  better than what we had?" before you switch anything.

If you rely on item metadata for cold-start items, on related time series
such as price and promotions, or on what-if analysis, read the
[limits](#what-this-repo-does-not-do) first. SageMaker Canvas may suit you
better.

## What changed at AWS

- **Amazon Forecast has been closed to new customers since 29 July 2024.**
  AWS wrote: "we have made the decision to close new customer access to
  Amazon Forecast, effective July 29, 2024. Amazon Forecast existing customers
  can continue to use the service as normal. AWS continues to invest in
  security, availability, and performance improvements for Amazon Forecast,
  but we do not plan to introduce new features."
  ([AWS Machine Learning Blog, 29 Jul 2024](https://aws.amazon.com/blogs/machine-learning/transition-your-amazon-forecast-usage-to-amazon-sagemaker-canvas/), read 2026-12-25)
- The developer guide now opens with "Amazon Forecast is no longer available
  to new customers. Existing customers of Amazon Forecast can continue to use
  the service as normal."
  ([What Is Amazon Forecast?](https://docs.aws.amazon.com/forecast/latest/dg/what-is-forecast.html), read 2026-12-25)
- AWS lists Amazon Forecast under **Services in Maintenance**, with an
  announcement date of July 29, 2024. In AWS's definition, maintenance means
  that customers can't on-board, existing customers can keep using the
  service, and AWS "will continue to operate and support these services and
  features but won't enhance or add functionality to them."
  ([Services in Maintenance](https://docs.aws.amazon.com/general/latest/gr/maintenance_services.html), read 2026-12-25)
- As of the same date, Forecast is **not** on AWS's
  [Services in Sunset](https://docs.aws.amazon.com/general/latest/gr/sunset_services.html)
  list, the list that carries end-of-support dates (read 2026-12-25). We found
  no AWS page giving a shutdown date. Anyone who quotes one should cite it.

So nothing breaks today. But the service gets no new features, and every new
AWS account has to start somewhere else.

## Your options

### 1. SageMaker Canvas (AWS's recommended path)

AWS's migration guide recommends moving to SageMaker Canvas. In AWS's own
words, the guide covers the following
([AWS ML Blog](https://aws.amazon.com/blogs/machine-learning/transition-your-amazon-forecast-usage-to-amazon-sagemaker-canvas/), read 2026-12-25):

- **One dataset instead of three.** "Forecast uses multiple datasets – target
  time series, related time series (optional), and item metadata (optional).
  In contrast, SageMaker Canvas requires only one dataset." You merge them
  either in the Canvas UI (a data flow) or with a Python script. AWS provides
  a [workshop](https://catalog.us-east-1.prod.workshops.aws/workshops/db0c1d54-580e-4383-959f-7856a94d7633/en-US)
  and a [data-merge notebook](https://github.com/aws/amazon-sagemaker-examples/blob/main/autopilot/autopilot_ts_data_merge.ipynb).
- **Training through AutoML**, either in the Canvas UI or through the
  [SageMaker AutoML API for time series](https://docs.aws.amazon.com/sagemaker/latest/dg/autopilot-create-experiment-timeseries-forecasting.html).
  Canvas "train[s] an ensemble of forecasting models using both statistical
  and neural network algorithms".
- **New ways to get forecasts.** You can make in-app predictions and
  download them or export them to QuickSight, read them from Canvas's S3
  location, or deploy the model to a SageMaker real-time endpoint. Forecast's
  "create a forecast, then query it" flow goes away, so application code that
  calls Forecast has to change.
- **AWS's performance and cost claims.** "up to 50% faster model building
  performance and up to 45% quicker predictions on average for time series
  models compared to Forecast", with prediction costs "based solely on the
  Amazon SageMaker compute resources used". These are AWS's figures; we have
  not measured them.

The Canvas input needs a timestamp column, a target column and an item ID
column. Canvas also detects "future values" columns and can use them for
what-if analysis
([Time Series Forecasts in Amazon SageMaker Canvas](https://docs.aws.amazon.com/sagemaker/latest/dg/canvas-time-series.html), read 2026-12-25).

| Pros | Cons |
|---|---|
| AWS's supported successor; migration guide, workshop and notebooks exist | Still a managed AWS workflow: your data, training and endpoints stay in SageMaker |
| Uses related data and item attributes in the single merged dataset; future values and what-if analysis | You rebuild the data pipeline (three datasets into one) and the inference integration |
| AutoML ensembles, a model leaderboard and model insight reports, per AWS | Costs scale with SageMaker compute. We have not read a price for your workload and will not guess one |

### 2. Open-weight models, served by this repo

Amazon also publishes forecasting models with open weights, under
Apache-2.0: the Chronos family. This repo serves them through the same REST
API, CLI and dashboard as its own TimesFM-3 implementation and six classical
baselines (`timesfm3/serving/adapters.py`; set `TIMESFM3_CHRONOS_MODELS`). It
also ships a walk-forward backtest that tests every model against a baseline
using HAC Diebold–Mariano tests with Holm correction, and returns a verdict
for each model.

We publish the measurements that go against our own model. On the model
card's ETTh2 panel, Chronos-Bolt-tiny (8.7 M parameters) beat this repo's
bundled TimesFM-3 starter by about 22% in MAE: ratio 0.783, 95% CI
[0.738, 0.845], verdict "better" after Holm correction
([BUSINESS.md §2](../BUSINESS.md#2-market-map)). So we serve Chronos too, and
you should pick whichever wins on *your* data. Measured on one CPU thread, a
7-series × 48-step request took 28 ms with Chronos-Bolt-tiny
([BUSINESS.md §5](../BUSINESS.md#5-business-model)).

Foundation models are not automatically better. On five-day volatility
forecasts, off-the-shelf Chronos-Bolt-tiny had 1.32× the loss of a 1994
exponentially weighted moving average formula (RiskMetrics)
([volatility benchmark](volatility-benchmark.md)). That is why the walkthrough
below starts with a backtest.

| Pros | Cons |
|---|---|
| Self-hosted: runs on your own hardware (CPU is fine for the small models), in any cloud or none | You operate it: deployment, upgrades, monitoring (it ships `/healthz`, Prometheus `/metrics` and a Docker image) |
| Zero-shot: no per-dataset training job before the first forecast | No AutoML ensemble and no per-dataset training (the TimesFM-3 starter can be fine-tuned; Chronos is served as-is) |
| A backtest with per-model verdicts, run on your data before you switch | Related time series only for TimesFM-3 checkpoints, through the API. No item metadata at all ([details](#what-this-repo-does-not-do)) |
| Apache-2.0 code and weights; Chronos weights are Apache-2.0 too | A young open-source project, not an AWS service with an SLA |

### 3. Build it in-house

You can assemble your own stack from open-source libraries and
open-weight models, with your own training, evaluation and serving.

| Pros | Cons |
|---|---|
| Full control over features, related data, hierarchies and metrics | You own everything: evaluation methodology, serving, retraining, on-call |
| Can match exactly the Forecast features you use | Usually the slowest path to a first trustworthy number |

Many teams combine these: run the backtest below to see whether a zero-shot
model is good enough for most items, and keep a heavier pipeline (Canvas or
in-house) for the items that need related data.

## Migration walkthrough: from a Forecast CSV to a verdict

These commands were run on the synthetic sample in this repo
(`examples/amazon_forecast_sample.csv`). The output shown is real. Swap in
your own file.

### 1. Get your target time series CSV

The Forecast target time series is a long table, with one row per item and
timestamp. In the CUSTOM domain the required fields are `item_id`,
`timestamp` and `target_value`
([CUSTOM Domain](https://docs.aws.amazon.com/forecast/latest/dg/custom-domain.html), read 2026-12-25).
Other domains name the target differently, for example `demand` in the
RETAIL example, and a target time series "can also add up to ten other
dimensions", such as `store`
([Importing Datasets](https://docs.aws.amazon.com/forecast/latest/dg/howitworks-datasets-groups.html), read 2026-12-25).

Forecast imports CSV or Parquet files from S3, with the columns in schema
order, and AWS recommends omitting the CSV header
([Dataset Guidelines](https://docs.aws.amazon.com/forecast/latest/dg/dataset-import-guidelines-troubleshooting.html), read 2026-12-25).
So the file you already imported is the file you need:

```bash
aws s3 cp s3://YOUR-BUCKET/path/to/target_time_series.csv target.csv
head -3 target.csv
# sku_1001,2025-01-01,50
# sku_1001,2025-01-02,49
# sku_1001,2025-01-03,33
```

If your import was Parquet, convert it to CSV first. The converter below
reads CSV only.

### 2. Reshape it to the format `timesfm3` reads

`timesfm3 backtest`, `timesfm3 forecast` and the dashboard read a **wide**
table: one row per time step and one column per series, with a leading
timestamp column and a header row of series names. Empty cells are missing
values (`timesfm3/tabular.py`). The converter does the pivot:

```bash
git clone https://github.com/0xSoftBoi/googleresearch && cd googleresearch
pip install -e ".[serve,chronos]"

python scripts/convert_amazon_forecast.py examples/amazon_forecast_sample.csv -o sample_wide.csv
# 718 rows -> 4 series x 182 timestamps (10 empty cells)
head -3 sample_wide.csv
# timestamp,sku_1001,sku_1002,sku_1003,sku_1004
# 2025-01-01,50,148,,95
# 2025-01-02,49,120,,83
```

Options for real exports:

- `--schema timestamp,item_id,store,demand --target demand` when your
  schema's column order or target name differs from the CUSTOM default
  (`item_id,timestamp,target_value`). A header row, if present, overrides
  `--schema`.
- Extra dimensions such as `store` become part of the series name
  (`socks/NYC`): one column per item × dimension combination.
- Duplicate (item, timestamp) rows are an error unless you pass
  `--duplicates sum|mean|last`. Forecast aggregates data to the forecast
  frequency for you; this repo does not, so resample first if your rows are
  finer than the frequency you want to forecast at.
- The models treat each column as evenly spaced. If a timestamp is missing
  for every item, the converter warns, and `--fill-gaps` inserts empty rows
  (fixed spacings only: minutes to weeks).

In the sample, `sku_1003` starts nine days late and `sku_1002` is missing a
day. Both become empty cells, and the models treat them as missing values.

### 3. Backtest: does any model beat what you have?

```bash
TIMESFM3_CHRONOS_MODELS=amazon/chronos-bolt-tiny,amazon/chronos-bolt-small \
  timesfm3 backtest sample_wide.csv --context 64 --horizon 14
```

`--horizon` should be your Forecast predictor's forecast horizon, in steps.
`--context` is how much history each forecast sees. Every series needs at
least `context + horizon + 1` rows. The first run downloads the Chronos
weights from Hugging Face. Output from the synthetic sample:

```text
sample_wide.csv: 4 series, 8 non-overlapping windows/series, context 64, horizon 14, MAE ratio vs last-value (< 1 is better)
model               mean mae   ratio            95% CI  p (Holm)   win    n (eff)  verdict
chronos-bolt-small       6.759   0.523    [0.445, 0.655]     0.000   97%   32 (   9)  better
chronos-bolt-tiny       6.811   0.527    [0.451, 0.655]     0.000   97%   32 (   9)  better
ar4                     8.37   0.648    [0.567, 0.762]     0.000   84%   32 (  11)  better
ar1                    9.659   0.748    [0.675, 0.804]     0.000   81%   32 (  17)  better
ctx-mean               9.814   0.760    [0.677, 0.822]     0.000   81%   32 (  17)  better
starter-small          10.05   0.778    [0.691, 0.827]     0.000   78%   32 (  27)  better
ewma                   10.14   0.785    [0.677, 0.833]     0.000   81%   32 (  24)  better
last-value             12.92   1.000                 -         -     -   32 (  32)  reference
drift                  13.27   1.027    [0.992, 1.071]     0.063   50%   32 (  11)  no difference
```

This is synthetic data. It shows how to read the table, and says nothing
about how any model performs on real demand.

### 4. Read the verdict table

- **ratio**: the model's mean MAE divided by the reference's mean MAE.
  Below 1 is better. The reference is `last-value` (repeat the last
  observation) unless you pass `--reference`.
- **95% CI**: a cluster-bootstrap interval on the ratio, resampled by series.
- **p (Holm)**: a HAC Diebold–Mariano test of "same accuracy as the
  reference", corrected for the number of models compared.
- **win**: the share of forecast windows where the model beat the reference.
- **n (eff)**: windows scored, and the effective sample size after
  accounting for autocorrelation. A small effective n means a wide interval.
- **verdict**: `better` or `worse` only when the Holm-adjusted p < 0.05.
  Otherwise `no difference`.

The more useful question is usually "does the foundation model beat the
best classical model?", so make that model the reference:

```bash
TIMESFM3_CHRONOS_MODELS=amazon/chronos-bolt-tiny,amazon/chronos-bolt-small \
  timesfm3 backtest sample_wide.csv --context 64 --horizon 14 \
  --reference ar4 --models chronos-bolt-tiny,chronos-bolt-small
```

```text
sample_wide.csv: 4 series, 8 non-overlapping windows/series, context 64, horizon 14, MAE ratio vs ar4 (< 1 is better)
model               mean mae   ratio            95% CI  p (Holm)   win    n (eff)  verdict
chronos-bolt-small       6.759   0.808    [0.741, 0.921]     0.000   88%   32 (  13)  better
chronos-bolt-tiny       6.811   0.814    [0.745, 0.921]     0.000   88%   32 (  13)  better
ar4                     8.37   1.000                 -         -     -   32 (  32)  reference
```

Two caveats when comparing against Forecast itself. This backtest scores
point forecasts with MAE or MSE (`--metric mse`). Forecast reports RMSE,
wQL, MAPE, MASE and WAPE
([Evaluating Predictor Accuracy](https://docs.aws.amazon.com/forecast/latest/dg/metrics.html), read 2026-12-25).
To compare against your current predictor, export its backtest results and
compute the same metric over the same windows yourself. Neither tool does
that cross-comparison for you.

### 5. Serve the winner

```bash
TIMESFM3_CHRONOS_MODELS=amazon/chronos-bolt-small timesfm3 serve --default-model chronos-bolt-small
# dashboard http://localhost:8000  API docs http://localhost:8000/docs

# or, without a server:
TIMESFM3_CHRONOS_MODELS=amazon/chronos-bolt-small \
  timesfm3 forecast sample_wide.csv --horizon 14 --model chronos-bolt-small -o forecast.csv
```

`forecast.csv` is long again, which is close to what you are used to:
`step,timestamp,series,point,q10,q20,...,q90`. Over HTTP, `POST /v1/forecast`
takes `{"targets": [{"name": ..., "values": [...]}], "horizon": 14}` and
returns a point forecast plus nine quantiles per target. By default a request
holds at most 64 series (`TIMESFM3_MAX_SERIES`), so send large catalogues
in batches. API keys, plans and usage metering are described in
[docs/PRODUCT.md](../PRODUCT.md).

## What this repo does not do

Compared with Amazon Forecast, as of this commit:

- **Item metadata: not supported.** Nothing in the API, CLI or models takes
  static per-item attributes (`brand`, `category`, ...). Forecast uses item
  metadata with CNN-QR and DeepAR+, and it is "especially useful in
  coldstart forecasting scenarios"
  ([Importing Datasets](https://docs.aws.amazon.com/forecast/latest/dg/howitworks-datasets-groups.html)).
  This repo has **no cold-start forecasting**: a series needs its own
  history (at least two observations to forecast, and `context + horizon + 1`
  rows to backtest).
- **Related time series: partial, and not with Chronos.**
  - `POST /v1/forecast` accepts `past_covariates` (history only, which
    corresponds to Forecast's *historical* related time series) and
    `future_covariates` (covering context + horizon, which corresponds to
    *forward-looking* ones;
    [Using Related Time Series](https://docs.aws.amazon.com/forecast/latest/dg/related-time-series-datasets.html)).
  - Only TimesFM-3 checkpoints accept them. The Chronos adapter rejects
    covariates with HTTP 400 rather than silently ignoring them. Chronos-2
    itself accepts covariates, but the adapter does not wire them up yet.
  - Covariates apply to every target in a request, so a per-item price
    series means one request per item.
  - `timesfm3 backtest`, `timesfm3 forecast` and the dashboard do not take
    covariates. **You cannot measure with this repo's backtest whether
    your related data helps.**
  - We have not measured whether the bundled TimesFM-3 starter with
    covariates beats Chronos without them. On the panel we did measure,
    without covariates, Chronos won
    ([BUSINESS.md §2](../BUSINESS.md#2-market-map)).
- **No converter for related time series or item metadata files.**
  `scripts/convert_amazon_forecast.py` handles the target time series only.
- **No AutoML, ensembles or per-dataset training.** Models run zero-shot.
  `timesfm3 finetune` adapts the TimesFM-3 starter to your data; Chronos is
  served as-is.
- **No built-in holiday or weather features.** Forecast has a Weather
  Index ([Dataset Guidelines](https://docs.aws.amazon.com/forecast/latest/dg/dataset-import-guidelines-troubleshooting.html)),
  and AWS says Canvas adds country-specific holidays
  ([AWS ML Blog](https://aws.amazon.com/blogs/machine-learning/transition-your-amazon-forecast-usage-to-amazon-sagemaker-canvas/)).
  Here you pass your own calendar features to TimesFM-3 as future
  covariates.
- **Fixed quantiles.** You always get q10, q20, …, q90. Forecast lets you
  choose up to five forecast types from P1 to P99, plus the mean
  ([Evaluating Predictor Accuracy](https://docs.aws.amazon.com/forecast/latest/dg/metrics.html)).
  There is no P1, P95 or P99 here.
- **Backtest metrics are MAE or MSE on the point forecast.** There is no
  wQL, WAPE, MAPE or MASE, and the bands are not scored.
- **No aggregation, dimension-level forecasts or what-if analysis.**
  Forecast aggregates data to the forecast frequency, can forecast at a
  dimension level instead of per item, and offers what-if analyses
  ([Importing Datasets](https://docs.aws.amazon.com/forecast/latest/dg/howitworks-datasets-groups.html),
  [Dataset Guidelines](https://docs.aws.amazon.com/forecast/latest/dg/dataset-import-guidelines-troubleshooting.html)).
  Here each column is one series at one frequency. Resample or sum before
  converting.
- **Monthly and yearly output timestamps are approximate.** Future
  timestamps step by a fixed interval (`timesfm3/tabular.py`), not by
  calendar months. The forecast values are unaffected; map the steps back
  to months yourself.
- **No managed S3 import, IAM integration, scheduled jobs or SLA.** You
  run the service, and you decide when to call it.

## FAQ

**Is Amazon Forecast shutting down?**
AWS has not published a shutdown date that we could find. Forecast is in
"maintenance": closed to new customers since 29 July 2024, still operated
for existing customers, with no new features planned. It was not on AWS's
sunset list when we checked on 2026-12-25 (sources above).

**Can I keep using Forecast while I evaluate alternatives?**
Yes. Per AWS, existing customers "can continue to use the service as
normal". Running the backtest above touches only a copy of your CSV.

**Is Chronos the same model Amazon Forecast uses?**
We have not seen AWS say so, so we don't claim it. Chronos is an open-weight
model family that Amazon publishes. This repo serves it with the code in
`timesfm3/serving/adapters.py`.

**My data has related time series (price, promotions). Should I still look
at this?**
Run the backtest on the target series alone first: it shows how much
accuracy you get without the related data, which you can compare with your
current predictor's metrics. If your accuracy depends on prices or promotions, see
the [related time series limits](#what-this-repo-does-not-do). Canvas or an
in-house model may be the better choice.

**Do I need a GPU?**
No, for the small models. The numbers in [BUSINESS.md §5](../BUSINESS.md#5-business-model)
were measured on one CPU thread.

**What does it cost?**
The code and the bundled weights are Apache-2.0, and self-hosting costs
whatever your machines cost. We do not quote AWS prices here. For
Forecast's and Canvas's prices, see AWS's own pricing pages.

**How many items can I backtest at once?**
The CLI has no item limit, but it scores every window of every series for
every model, one after another. Start with a representative subset of items.
