"""Score a new starter checkpoint against the bundled one on unseen series.

    python scripts/compare_starters.py models/released-small.pt

The protocol is fixed here, before any candidate is trained:

- **Data:** the holdout in ``timesfm3/data/holdout.py`` (Italian day-ahead
  prices, three zones). Neither checkpoint may have trained on it, and the
  candidate must have named it in its metadata, which the training script
  writes. Otherwise this script refuses to score.
- **Origins:** the last 364 midnights with a full week of actuals after them.
- **Context:** 512 hours, each zone forecast on its own.
- **Primary endpoint:** mean pinball loss over the nine quantiles, 24 hours
  ahead. Each zone's loss is divided by its mean absolute day-over-day change
  before the first origin, then averaged over zones, giving one number per
  origin.
- **Secondary:** the same at 168 hours; 24 hours with the day-ahead demand and
  wind forecasts as known-future covariates; MAE of the point forecast in all
  three; last-value and same-hour-yesterday baselines (MAE only).
- **Test:** Diebold-Mariano with HAC variance on the per-origin losses, and a
  bootstrap interval that resamples blocks of 14 consecutive origins. The
  candidate is "better" only if the primary endpoint says so.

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
#: name -> (horizon, use known-future covariates); the first is primary.
TASKS = {"24h": (24, False), "168h": (168, False), "24h+covariates": (24, True)}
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
        corpus = model.meta.get("corpus")
        if not corpus:
            raise SystemExit(f"{name}: no training corpus in the metadata; cannot rule out overlap.")
        if training_conflicts(corpus, [HOLDOUT_NAME]):
            raise SystemExit(f"{name} was trained on the holdout.")
    if HOLDOUT_NAME not in models["candidate"].meta.get("holdout", ()):
        raise SystemExit(f"candidate did not name {HOLDOUT_NAME!r} as its holdout before training.")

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
    for task, (horizon, covariates) in TASKS.items():
        losses = {n: score(m, panels, origins, horizon, covariates) for n, m in models.items()}
        rows = {}
        for k, metric in enumerate(("pinball", "mae")):
            c = compare({n: v[k] for n, v in losses.items()}, "baseline", groups=blocks)["candidate"]
            rows[metric] = {
                "candidate": c.mean_loss, "baseline": c.reference_loss, "ratio": c.ratio,
                "ci95": [c.ci_low, c.ci_high], "p_value": c.p_value, "verdict": c.verdict,
            }
        for name, period in (("last-value", 1), ("yesterday", 24)):
            rows[f"mae_{name}"] = float(score(_Naive(period), panels, origins, horizon, False)[1].mean())
        report["tasks"][task] = rows
        primary = " (primary)" if task == next(iter(TASKS)) else ""
        for metric in ("pinball", "mae"):
            r = rows[metric]
            print(f"{task:15s} {metric:8s} candidate {r['candidate']:.4f}  baseline {r['baseline']:.4f}  "
                  f"ratio {r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  p={r['p_value']:.3g}  "
                  f"{r['verdict']}{primary if metric == 'pinball' else ''}")
        print(f"{'':15s} mae      last-value {rows['mae_last-value']:.4f}  yesterday {rows['mae_yesterday']:.4f}")
    if args.out:
        with open(args.out, "x") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
