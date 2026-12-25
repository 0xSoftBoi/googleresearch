"""Scale invariance and the forecast options of TimesFM3Forecaster, measured.

Part 1 forecasts the bundled ETTh2 tail in several units, by the network on the
raw values (what the forecaster did up to 0.9.1) and by the forecaster. Part 2
switches each option on by itself, on that panel and on synthetic series built
here (no other real series ships with the repo). One series per call, windows
non-overlapping and counted back from the end. Coverage is of the q10-q90 band.

    python scripts/eval_forecaster_options.py [checkpoint.pt]
"""

from __future__ import annotations

import sys

import numpy as np

from timesfm3 import TimesFM3Forecaster
from timesfm3.tabular import read_series_csv

CONTEXT = 256
LEVELS = np.arange(1, 10) / 10


def evaluate(predict, panel, horizon, windows=20, corrupt=None):
    """(series, window) arrays of MAE, pinball loss and coverage."""
    windows = min(windows, (panel.shape[1] - CONTEXT) // horizon)
    out = np.empty((3, len(panel), windows))
    for w in range(windows):
        origin = panel.shape[1] - (w + 1) * horizon
        for i, series in enumerate(panel):
            x, y = series[origin - CONTEXT : origin], series[origin : origin + horizon]
            point, q = predict(x if corrupt is None else corrupt(x, i, w), horizon)
            e = y[:, None] - q
            out[:, i, w] = (np.abs(point - y).mean(), 2 * np.maximum(LEVELS * e, (LEVELS - 1) * e).mean(),
                            ((y >= q[:, 0]) & (y <= q[:, -1])).mean())
    return out


def scale_table(f, panel):
    def raw(x, h):
        point, q = f._forecast_chunk([x], 1, [], h)
        return point[0], np.sort(q[0], axis=-1)

    def scaled(x, h):
        r = f.forecast([x], h)
        return r.point[0], r.quantiles[0]

    def in_units(predict, a, b):
        def g(x, h):
            point, q = predict(x * a + b, h)
            return (point.astype(float) - b) / a, (q.astype(float) - b) / a
        return g

    print("ETTh2 tail, 7 series, horizon 24, 20 windows: MAE (coverage), in original units")
    print(f"{'input':>12s} {'raw values':>14s} {'forecaster':>14s}")
    for a, b in ((1, 0), (1e-3, 0), (1e-4, 0), (1e-5, 0), (1, 1e4), (1, 1e5)):
        cells = [evaluate(in_units(p, a, b), panel, 24).mean((1, 2)) for p in (raw, scaled)]
        print(f"{f'x{a:g}' if a != 1 or not b else f'+{b:g}':>12s} "
              + " ".join(f"{m:8.3f} ({c:.2f})" for m, _, c in cells))


def synthetic():
    """Trend + daily season + noise; random walks; low seasonal counts."""
    rng = np.random.default_rng(7)
    t = np.arange(CONTEXT + 9 * 192)
    season = np.sin(2 * np.pi * (t + rng.integers(0, 24, (40, 1))) / 24)
    slopes = rng.uniform(-8, 8, (40, 1))
    return {
        "synthetic trends": slopes * t / 256 + season + rng.normal(0, 0.2, season.shape),
        "synthetic random walks": np.cumsum(rng.normal(size=season.shape), axis=1),
        "synthetic counts": rng.poisson(rng.uniform(0.2, 2, (40, 1)) * (1 + season)).astype(float),
    }


def gaps(rate, block):
    """Hides a share of the context, in single steps or runs of ``block``."""
    def corrupt(x, i, w):
        rng = np.random.default_rng([i, w])
        starts = rng.random(len(x)) < rate / block
        return np.where(np.convolve(starts, np.ones(block))[: len(x)] > 0, np.nan, x)
    return corrupt


def compare(f, name, panel, horizon, option, by_series, corrupt=None):
    def run(**options):
        def predict(x, h):
            r = f.forecast([x], h, **options)
            return r.point[0], r.quantiles[0]
        return evaluate(predict, panel, horizon, corrupt=corrupt)

    off, on = run(), run(**{option: True})
    # Independent units: series if synthetic, windows if one real panel.
    diff = (on - off)[0].mean(axis=1 if by_series else 0)
    a, b = off.mean((1, 2)), on.mean((1, 2))
    print(f"{option:12s} {name:36s} {horizon:4d} {off[0].size:5d}  {a[0]:7.3f} {b[0]:7.3f} "
          f"{diff.mean():+8.4f} {diff.std(ddof=1) / len(diff) ** 0.5:7.4f}  "
          f"{a[1]:7.3f} {b[1]:7.3f}  {a[2]:.2f} {b[2]:.2f}")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "timesfm3/assets/starter-small.pt"
    f = TimesFM3Forecaster.from_checkpoint(path, device="cpu")
    etth2 = np.asarray(read_series_csv("timesfm3/serving/static/sample.csv").values)
    scale_table(f, etth2)

    print(f"\n{'option':12s} {'data':36s} {'H':>4s} {'n':>5s}  {'MAE off':>7s} {'on':>7s} {'diff':>8s} {'SE':>7s}"
          f"  {'pinball':>7s} {'on':>7s}  {'cov':>4s} {'on':>4s}")
    panels = {"ETTh2 tail": etth2, **synthetic()}
    for name, panel in panels.items():
        for horizon in (24, 192):
            for option in ("detrend", "symmetric", "nonnegative"):
                compare(f, name, panel, horizon, option, panel is not etth2)
    for name in ("ETTh2 tail", "synthetic trends", "synthetic counts"):
        for label, rate, block in (("10% missing", 0.1, 1), ("30% missing", 0.3, 1), ("~20% in runs of 12", 0.2, 12)):
            compare(f, f"{name}, {label}", panels[name], 24, "interpolate", name != "ETTh2 tail", gaps(rate, block))


if __name__ == "__main__":
    main()
