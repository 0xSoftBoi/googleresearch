# Free partner backtest: how to produce and send it

The outreach message in [`../LAUNCH.md`](../LAUNCH.md) promises: "we'll run the
same significance-tested backtest on your own series for free and send you the
table." This is the one command that makes that table.

## 1. Get the data

Ask for a CSV in the format `timesfm3 backtest` accepts: one optional
timestamp column, then one numeric column per series. Several files are fine.
Each series needs at least `context + horizon + 1` rows. More history means
more windows, and more windows mean narrower intervals.

Keep each prospect's files in their own folder. Do not upload them anywhere.
The report runs locally.

## 2. Run it

```bash
python scripts/partner_report.py their_prices.csv their_volumes.csv \
    --context 256 --horizon 24 --windows 20 \
    --prepared-for "Acme Capital" --out reports/acme-2026-12
```

- `--horizon`: the step count they actually forecast (for example 5 for a
  week of daily data). `--context`: how much history each forecast sees.
- `--models a,b,c`: restrict the comparison. The default is every model in the
  registry: the classical baselines, the bundled TimesFM-3 checkpoint and any
  `--checkpoint`. Set `TIMESFM3_CHRONOS_MODELS` to add Chronos as well; that
  needs the optional `chronos` extra and network access the first time it
  downloads weights.
- `--reference` defaults to `last-value`. Change it only if the prospect has a
  model of their own they want beaten, and you have that model as a registry
  entry.
- Use a new `--out` directory for every prospect. The script will not
  overwrite an existing report without `--force`, so one prospect's report
  never ends up in another's folder.

It prints the headline verdict and writes two files:

- `report.html`: one self-contained page (inline CSS and SVG; no scripts,
  fonts or external links). It works offline and follows the
  reader's light or dark setting. It has the verdict, the table, a ratio chart
  with confidence intervals, the method and the caveats.
- `report.json`: the same numbers, machine-readable.

Before sending, check the run on the repo's sample data looks sane:
`python scripts/partner_report.py timesfm3/serving/static/sample.csv --context 96 --horizon 24 --windows 4 --out /tmp/sample-report`.

## 3. What to send

- `report.html` as an attachment, with `report.json` if they want the raw
  numbers.
- Two or three sentences in the email body: the headline verdict, copied
  word for word from the report, plus an offer to walk through it in 20
  minutes.
- Nothing else. Never attach or quote another prospect's report or numbers,
  even anonymised. The report lists only file names (not paths) and series
  names from the run it came from. Read the "Your data" section before
  sending to confirm it shows the right files.

## 4. What not to claim

- **Only claim what the verdict column says.** "Better" means Holm-adjusted
  p < 0.05 against the reference on these windows. A lower ratio marked
  "no difference" is not a win, so do not describe it as one.
- **"No difference" does not mean "equally good".** It means this much data
  cannot tell the models apart.
- **Past windows are not a promise.** Do not say a model "will" cut their
  error by N%. Say it "had N% lower MAE than last-value on your last K
  windows".
- **No trading claims.** This is point-forecast accuracy, not P&L, risk or
  calibration. Quantile bands are not scored.
- **No fine-tuning was done.** Every model ran as it is. If they want a
  fine-tuned comparison, that is a separate, scoped piece of work.
- **Do not round the numbers in your favour** or quote a result from a
  different `--horizon`, `--context` or model set than the report you send.
  If you re-run with different settings, send the new report.

If the headline is "no model is significantly better than last-value", send
it anyway. That is the honest result, and it is the product's whole pitch:
test before paying for a fancy model.
