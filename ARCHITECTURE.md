# TimesFM-3 architecture notes

This document maps the publicly described TimesFM-3 design onto this
implementation, and records where we deviate. The sections before "Known
deviations" describe **this repo's model**; statements about the released one
were checked against Google's PyTorch code (`google-research/timesfm` at
`ea457bd`, `src/timesfm3/torch`) and the `config.json` of
`google/timesfm-3.0-pytorch`. That code is inference-only, so nothing here
describes how Google trains.

## The token grid

Every forecasting task is laid out as a 2D grid of tokens: one row per
series (targets, past-only covariates, past-future covariates), one column
per 32-step patch. The grid spans **context and horizon together**:

```
                     context patches          horizon patches
                 ┌─────┬─────┬─────┬─────┐  ┌─────┬─────┐
target A         │  t1 │  t2 │  t3 │  t4 │  │ ▒▒▒ │ ▒▒▒ │   ▒ = masked
target B         │  t1 │  t2 │  t3 │  t4 │  │ ▒▒▒ │ ▒▒▒ │       (to forecast)
past covariate   │  t1 │  t2 │  t3 │  t4 │  │ ▒▒▒ │ ▒▒▒ │
future covariate │  t1 │  t2 │  t3 │  t4 │  │  t5 │  t6 │   ← stays visible
                 └─────┴─────┴─────┴─────┘  └─────┴─────┘
                            time →
```

**Contiguous Patch Masking (CPM):** over the horizon region, target and
past-only covariate patches are masked — their values are hidden, an
indicator channel is set, and a learned mask embedding is added — while
past-future covariates remain visible so known future signals (holidays,
scheduled events) can steer the forecast. Here every masked token directly
emits its own patch of predictions (the released tokens emit the *next* 64
steps, see below), so the whole horizon decodes in **one
forward pass**; there is no autoregressive roll-out within a pass. (The
high-level forecaster does roll the pass forward for horizons beyond the
single-pass maximum.)

## Token construction (`timesfm3/embedding.py`)

- The forecaster scales each series to zero mean and unit variance in float64
  (`timesfm3/scaling.py`), so forecasts follow a change of units. The network
  then normalizes values **per series** from visible-context statistics
  (`timesfm3/normalization.py`), as in training, and groups them into 32-step
  patches.
- Standard tokens (targets, past-only covariates): a residual MLP embeds
  `[patch values, observed flags]` — 2×32 inputs — into the model
  dimension. NaNs and padding enter as zeros with the flag off.
- Future-covariate tokens use **lookahead**: the current patch is
  concatenated with the next `lookahead_patches` patches (values + flags),
  letting the model peek at upcoming known signals while temporal
  attention itself stays strictly causal.
- A learned role embedding (target / past covariate / future covariate)
  and, at masked positions, a learned mask embedding are added. The released
  model has neither.

## Alternating attention (`timesfm3/attention.py`, `timesfm3/blocks.py`)

Layers alternate between the two grid axes (pre-norm, RMSNorm, SiLU FFN).
Each layer here holds one attention; a released layer holds both:

- **Temporal attention** (even layers): series are folded into the batch
  and tokens attend across time with a **strictly causal** mask and rotary
  position embeddings — a token only sees past tokens of its *own* series.
- **Cross-variate attention** (odd layers): time steps are folded into the
  batch and tokens attend across **all series at the same time step**.
  Series form a set: no positional information is injected along this
  axis, so the model is permutation-invariant over variates. Padding
  variates (from batching examples of different widths) are masked out of
  the keys.

## Output head (`timesfm3/model.py`)

Each token decodes its own 32-step patch through a residual MLP producing
`32 × (1 + 9)` values: a point forecast plus 9 quantiles (q10 … q90, the
median at index 4) per time step. The separate point output is this repo's; the
released model has quantiles only and returns the median as its point
forecast. Outputs are mapped back to original
units with the stored normalization statistics. The forecaster optionally
repairs quantile crossings by sorting per step.

## Training objective (`timesfm3/loss.py`, `timesfm3/train.py`)

Training replicates the inference regime: mask the trailing horizon
patches (the length is randomized per step so every offset is learned) and
minimize a Huber point loss (delta 5) + mean pinball loss **in normalized units** over masked
positions. Masked past-only covariate patches contribute at half weight as
an auxiliary signal. Validation runs on a fixed held-out stream and the
best checkpoint is kept.

## Dimensions

The base config shares the released model's 20 layers, model dim 1280, 16
heads and 32-step patches, but not its layers. Its FFN is 3840 wide, the
released one 1280, and a released layer has a second attention instead. The
totals land close by coincidence: 334,075,520 parameters here, 330,710,976 in
the released model.

The base config allows contexts up to 16,384 steps. Google's blog post and
model card state no limit, but the released forecaster keeps at most the last
15,360 steps, so 16k is this implementation's choice.

## Known deviations from the released model

Network (closing any of these needs a retrain):

- **Normalization.** The released model uses "CPM Iterative RevIN": each
  context patch is normalized by the statistics of the patches up to it, and
  over the horizon the statistics also absorb the model's own median forecasts.
  We fit statistics once from the visible context (classic reversible instance
  normalization).
- **Output.** Released tokens emit the *next* 64 steps. The first forecast
  comes from the last context token, and consecutive forecasts overlap by 32
  steps and are blended linearly. Here every masked token decodes its own 32
  steps, without overlap. The released head is one linear layer with quantiles
  only; ours is a residual MLP with an extra point output.
- **Layers.** Every released layer runs temporal attention, then cross-variate
  attention, then one FFN, so its 20 layers hold 40 attentions. Our 20
  alternate and hold 20.
- **Attention.** Released queries and keys are RMS-normalized after the rotary
  embedding and queries get a learned per-dimension scale. Ours is plain scaled
  dot-product attention.
- **Norms and FFN.** Released blocks normalize before *and* after each
  attention and FFN, use ReLU, no biases and no final norm. Ours are pre-norm
  with SiLU, FFN biases and a final RMSNorm.
- **Tokens.** One released embedding serves every series: it always takes the
  current patch and the next two, with the lookahead hidden for targets and
  past-only covariates. There is no role or mask embedding, and its flags mark
  hidden values rather than observed ones. We use two embeddings, a one-patch
  lookahead for known-future covariates only, and learned role and mask
  embeddings.
- **Empty history.** Released attention skips leading patches with no
  observation; ours attends to them.

Forecaster:

- **Long horizons.** The released model decodes any horizon in one pass. Ours
  rolls forward beyond `max_horizon_patches`, feeding its point forecasts back
  as observations.
- **Scaling.** The z-normalization before the network is an option there (off
  by default, unit scale for a constant series) and always on here (narrow
  bands around a constant series).
- **Detrending** happens inside the released model, always, under the same
  test as our `detrend` option: the residual's standard deviation must be below
  half the original. Ours is off by default.
- **Symmetric averaging and the nonnegative clamp** are off by default in both
  forecasters and on in Google's benchmark evaluator. Ours: `symmetric`,
  `nonnegative`.
- **Missing values.** The released forecaster drops leading steps without any
  target, then always interpolates, and holds the last value over a trailing
  gap. We mask missing values; `interpolate` fills only gaps between
  observations.
- **Number of series.** The released evaluator puts at most 32 series in a
  pass, subsampling covariates and splitting targets. We have no such cap.

Data:

- The released model was pre-trained on >1T real + synthetic time points
  (GiftEvalPretrain, Wikipedia pageviews, Google Trends, synthetic). This
  repo has a synthetic generator, a small real-data pipeline
  (`timesfm3/data/real.py`: ETT, exchange rates) and a 5.2M-parameter starter
  trained on both, which does not stand in for the released model's zero-shot
  quality.

## Two architectures

**Use the default.** Trained at the same size, the released layout has not beaten
the bundled starter (`docs/VERIFICATION.md` §22).

`TimesFM3Config.architecture` selects the network. `"alternating"` is the
default and what the bundled starter uses. `"released"` follows Google's
released inference code (`google-research/timesfm`, `src/timesfm3/torch`).
Both have the same inputs and outputs, so `TimesFM3Forecaster`, `finetune`, the
registry and the service work with either. A checkpoint's config records which
one it is; older checkpoints have no such field and mean `"alternating"`.

| | `alternating` (default) | `released` |
|---|---|---|
| Layer | one attention, axes alternate | temporal, then variate attention, then one FFN |
| Attention | dot product, 1/sqrt(d) | normalized queries and keys, learned scale per dimension |
| Norms | before each block | before and after each block |
| Embedding | two networks, role and mask embeddings | one network, a "hidden" flag per value |
| Lookahead | 1 patch, known-future series only | 2 patches, zeroed and flagged for all other series |
| A token forecasts | its own 32 steps | the next 64 steps, overlaps cross-faded |
| Output | point + 9 quantiles | 9 quantiles; the point is the median |
| Normalization | once, from the whole context | per patch from patches 0..i, then refined with the model's own medians over the horizon |
| Long horizons | rolls forward in chunks | one pass |

### What is Google's and what is ours

**Published or readable in the released code:** everything in the right-hand
column above, the 32-step input and 64-step output patches, the nine quantile
levels, rotary positions on the time axis only, ReLU feed-forward blocks without
biases, hiding leading empty patches from attention, and the base dimensions.
`TimesFM3Config.released_base()` reproduces the released parameter count.

**Outside the network:** detrending, symmetric averaging, the positivity clamp
and gap interpolation are options of `TimesFM3Forecaster.forecast` for either
architecture, off by default. Loading Google's weights is not supported.

**Our guesses, because Google has published no training objective, schedule,
data mix or report:**

- the loss: pinball, at every visible patch and over the masked horizon, the two
  averaged; past-only covariates at half weight; known-future covariates never
  scored, because their lookahead shows the answer;
- one masked block per window with a random length, a random context length, and
  random gaps;
- not scoring tokens whose own history is flat or shorter than a patch, and
  clipping actuals at ten standard deviations. Both keep flat windows from
  dominating. Neither biases the forecast inside the bound: the first depends on
  the past only, and quantiles commute with clipping;
- no gradient through the refined statistics;
- the scale of a flat history (Google substitutes 1.0, which depends on the
  units), the input clip and the small output initialization;
- the optimizer, learning rate, corpus and the `small` dimensions.

### Why no token sees what it forecasts

Token *i* of a target or past-only series forecasts patches *i+1* and *i+2*. Its
input holds patch *i*, with the lookahead slots zeroed. It is normalized with
sums over patches 0..*i*. Temporal attention reads tokens 0..*i*, and variate
attention reads tokens at the same *i*, for which the same holds. The mask of
leading empty patches is cumulative. Over the horizon, statistics absorb the
model's medians, never actual values. Known-future covariates are the exception
by definition. A test rewrites the future from each patch on and requires every
earlier token to stay put.

### Train and compare

    bash data/download.sh
    python scripts/train_starter.py --architecture released
    python scripts/compare_starters.py models/released-small.pt --out results/released-vs-starter.json

The checkpoint is chosen on the last 20% of each training series. Validation
losses are not comparable between the two architectures. The holdout is Italian
day-ahead electricity prices (NORD, SUD, SICI), named in
`timesfm3/data/holdout.py` before training and written to the checkpoint's
metadata when it is packaged afterwards. The primary endpoint is the 24-hour
pinball loss; the rest is secondary, and the 168-hour result is an interval
without a verdict. Do not select models on it. A fine-tuned checkpoint is
refused, because its metadata cannot rule out that it saw the holdout.

`released_small` accepts 32 context patches (1,024 steps), but this recipe
trains on windows of at most 20 patches (640 steps), context and horizon
together. Anything longer relies on extrapolation, including the 168-hour
comparison (16 context + 6 horizon patches).

ETTm2 is left out of its training data because it holds ETTh2
(`docs/VERIFICATION.md` §21).

Not supported for `released` yet: ONNX export and the browser port.
