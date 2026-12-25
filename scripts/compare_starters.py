"""Score a new starter checkpoint against the bundled one on unseen series.

    python scripts/compare_starters.py models/released-small.pt

The protocol was fixed here before any candidate was trained, with one later
change noted below:

- **Data:** the holdout in ``timesfm3/data/holdout.py`` (Italian day-ahead
  prices, three zones). Neither checkpoint may have trained on it, and the
  candidate must have named it in its metadata, which the training script
  writes. Fine-tuned checkpoints are refused: what they were tuned on cannot
  be checked. Otherwise this script refuses to score.
- **Origins:** the last 364 midnights with a full week of actuals after them.
- **Context:** 512 hours, each zone forecast on its own.
- **Primary endpoint:** mean pinball loss over the nine quantiles, 24 hours
  ahead. Each zone's loss is divided by its mean absolute day-over-day change
  before the first origin, then averaged over zones, giving one number per
  origin.
- **Secondary:** the same at 168 hours, on every 7th origin (52 weeks that do
  not overlap) and reported as a ratio with its interval, without a p-value or
  verdict; 24 hours with the day-ahead demand and wind forecasts as
  known-future covariates; MAE of the point forecast in all three; last-value and same-hour-yesterday baselines (MAE only).
- **Test:** Diebold-Mariano with HAC variance on the per-origin losses, and a
  bootstrap interval that resamples blocks of 14 consecutive days. The
  candidate is "better" only if the primary endpoint says so.

Changed on 2026-12-25, before the first scoring: the 168-hour endpoint used
all 364 daily origins and gave a verdict. Its windows overlap by six days, and
the test's 7 HAC lags under-cover that: in simulation it rejected a true null
in about 10% of cases at a nominal 5%. On weekly origins the test still
rejected about 7% (and more under autocorrelation), so there is no verdict;
read the interval as slightly too narrow for the same reason. The primary
24-hour endpoint is unchanged.

Do not tune a model on the result: a second look at the same holdout is no
longer a holdout. Model selection belongs to the validation tails in
``scripts/train_starter.py``.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from timesfm3 import TimesFM3Forecaster
from timesfm3.data.holdout import HOLDOUT_NAME, load_holdout, training_conflicts
from timesfm3.evaluation import compare

CONTEXT = 512
ORIGINS = 364
MAX_HORIZON = 168
BLOCK = 14
#: name -> (horizon, use known-future covariates, days between origins); the
#: first is primary. Only daily tasks get a p-value and a verdict.
TASKS = {"24h": (24, False, 1), "168h": (168, False, 7), "24h+covariates": (24, True, 1)}
BUNDLED = "timesfm3/assets/starter-small.pt"


def pinball(quantiles: np.ndarray, truth: np.ndarray, levels: tuple[float, ...]) -> float:
    """Mean pinball loss of (h, Q) quantiles against (h,) actuals."""
    error = truth[:, None] - quantiles
    q = np.asarray(levels)
    return float(np.maximum(q * error, (q - 1.0) * error).mean())


def score(forecaster, panels, origins: np.ndarray, horizon: int, covariates: bool):
    """Per-origin (pinball, MAE), scaled per zone and averaged over zones."""
    out = np.zeros((2, len(origins)))
    for panel in panels:
        scale = np.abs(np.diff(panel.price[: origins[0]].reshape(-1, 24), axis=0)).mean()
        for i, o in enumerate(origins):
            truth = panel.price[o : o + horizon]
            known = [k[o - CONTEXT : o + horizon] for k in panel.known] if covariates else []
            r = forecaster.forecast(
                [panel.price[o - CONTEXT : o]], horizon, future_covariates=known
            )
            out[0, i] += pinball(r.quantiles[0], truth, r.quantile_levels) / scale
            out[1, i] += np.abs(r.point[0] - truth).mean() / scale
    return out / len(panels)


def check_provenance(name: str, meta: dict) -> None:
    """Exits unless the metadata rules out training on the holdout."""
    if "base_checkpoint" in meta:
        raise SystemExit(f"{name} was fine-tuned on data its metadata cannot identify.")
    corpus = meta.get("corpus")
    if not corpus:
        raise SystemExit(f"{name}: no training corpus in the metadata; cannot rule out overlap.")
    if training_conflicts(corpus, [HOLDOUT_NAME]):
        raise SystemExit(f"{name} was trained on the holdout.")
    if name == "candidate" and HOLDOUT_NAME not in meta.get("holdout", ()):
        raise SystemExit(f"candidate does not name {HOLDOUT_NAME!r} as its holdout.")


class _Naive:
    """Repeats the last ``period`` values; only its MAE is meaningful."""

    def __init__(self, period: int):
        self.period = period

    def forecast(self, targets, horizon, future_covariates=()):
        from timesfm3 import ForecastResult

        path = np.resize(targets[0][-self.period :], horizon)
        return ForecastResult(path[None], path[None, :, None], (0.5,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("candidate")
    parser.add_argument("--baseline", default=BUNDLED)
    parser.add_argument("--data", default="data/raw/italy", help="downloaded here if missing")
    parser.add_argument("--out", help="write the result as JSON (never overwrites)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out and os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; keep it and choose another name.")

    models = {
        name: TimesFM3Forecaster.from_checkpoint(path, device=args.device)
        for name, path in (("baseline", args.baseline), ("candidate", args.candidate))
    }
    for name, model in models.items():
        check_provenance(name, model.meta)

    panels = load_holdout(args.data)
    days = len(panels[0].price) // 24
    last = days - MAX_HORIZON // 24
    origins = 24 * np.arange(last - ORIGINS + 1, last + 1)
    blocks = np.arange(ORIGINS) // BLOCK

    report: dict = {
        "holdout": HOLDOUT_NAME, "context": CONTEXT, "origins": ORIGINS,
        "candidate": {"path": args.candidate, "meta": models["candidate"].meta},
        "baseline": {"path": args.baseline, "meta": models["baseline"].meta},
        "tasks": {},
    }
    for task, (horizon, covariates, stride) in TASKS.items():
        starts = origins[::stride]
        losses = {n: score(m, panels, starts, horizon, covariates) for n, m in models.items()}
        rows: dict = {"origins": len(starts)}
        for k, metric in enumerate(("pinball", "mae")):
            c = compare(
                {n: v[k] for n, v in losses.items()}, "baseline", groups=blocks[::stride]
            )["candidate"]
            rows[metric] = {
                "candidate": c.mean_loss, "baseline": c.reference_loss, "ratio": c.ratio,
                "ci95": [c.ci_low, c.ci_high],
            }
            if stride == 1:
                rows[metric] |= {"p_value": c.p_value, "verdict": c.verdict}
        for name, period in (("last-value", 1), ("yesterday", 24)):
            rows[f"mae_{name}"] = float(score(_Naive(period), panels, starts, horizon, False)[1].mean())
        report["tasks"][task] = rows
        primary = " (primary)" if task == next(iter(TASKS)) else ""
        for metric in ("pinball", "mae"):
            r = rows[metric]
            verdict = f"p={r['p_value']:.3g}  {r['verdict']}" if "verdict" in r else "no verdict"
            print(f"{task:15s} {metric:8s} candidate {r['candidate']:.4f}  baseline {r['baseline']:.4f}  "
                  f"ratio {r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  "
                  f"{verdict}{primary if metric == 'pinball' else ''}")
        print(f"{'':15s} mae      last-value {rows['mae_last-value']:.4f}  yesterday {rows['mae_yesterday']:.4f}")
    if args.out:
        with open(args.out, "x") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
