"""Chronos-2 with vs without covariates on Italian day-ahead zonal prices.

    python scripts/italy_covariate_panel.py
    python scripts/italy_covariate_benchmark.py                      # needs the serve,chronos extras
    python scripts/italy_covariate_benchmark.py --models starter-small,ewma,last-value  # no Chronos

Pre-registered in ``docs/VERIFICATION.md`` section 19. The protocol is section
18's: context 512, horizon 24, the last 364 days as non-overlapping midnight
origins, per-window MAE exactly as ``timesfm3.serving.app.run_backtest``
computes it. That function returns only summaries, so the window loop is
repeated here to keep every window's loss; the statistics all come from
``timesfm3.evaluation``.

Arms: ``<model>`` gets the demand and wind forecasts, ``<model>-demand`` the
demand forecast only, ``<model>-nocov`` neither. Results are written after every
zone and arm, and a rerun with the same protocol, data, code, weights and
package versions picks up where it stopped. If any of those changed it stops
instead of overwriting (``--fresh`` starts again).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from italy_covariate_panel import COLUMNS, PANEL_SHA256  # noqa: E402

CONTEXT, HORIZON, WINDOWS = 512, 24, 364
PRIMARY = ("NORD", "SUD", "SICI")
SECONDARY = ("CNOR", "CSUD", "SARD")
ZONES = PRIMARY + SECONDARY
SEED, RESAMPLES = 0, 1000  # run_backtest's bootstrap settings
BLOCK_DAYS = 7

CHRONOS_ID = "amazon/chronos-2"
MODELS = ("chronos-2", "starter-small", "ewma", "last-value")
#: arm suffix -> covariate columns; only models that take covariates get all three.
COVARIATES = {"": ("demand_fc", "wind_fc"), "-demand": ("demand_fc",), "-nocov": ()}

PRIMARY_PAIR = ("chronos-2", "chronos-2-nocov")
SECONDARY_PAIRS = (
    ("chronos-2-demand", "chronos-2-nocov"),
    ("chronos-2", "chronos-2-demand"),
    ("starter-small", "starter-small-nocov"),
    ("chronos-2", "starter-small"),
    ("chronos-2-nocov", "starter-small"),
    ("chronos-2", "last-value"),
)
PACKAGES = ("torch", "chronos-forecasting", "transformers", "numpy")


def _numpy_module(name: str):
    """``timesfm3.<name>``, or the same file on its own when torch is absent."""
    try:
        return importlib.import_module(f"timesfm3.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    spec = importlib.util.spec_from_file_location(
        f"_{name}", os.path.join(ROOT, "timesfm3", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


evaluation = _numpy_module("evaluation")


# -- models -------------------------------------------------------------------

def arms_of(model: str) -> dict[str, tuple[str, ...]]:
    """Arm name -> covariate columns for one model."""
    if model in ("chronos-2", "starter-small"):
        return {model + suffix: cols for suffix, cols in COVARIATES.items()}
    return {model: ()}


def load_model(name: str, chronos_revision: str):
    """``(point forecast function, identity)``; identity goes into the results."""
    if name in ("ewma", "last-value"):
        baselines = _numpy_module("baselines")
        model = {"ewma": baselines.EWMA, "last-value": baselines.LastValue}[name]()
        return (lambda target, horizon, future: model.forecast(target, horizon)), {"kind": "classical"}

    import torch

    from timesfm3.serving.registry import ASSET_DIR, ModelRegistry

    torch.manual_seed(SEED)
    registry = ModelRegistry(include_classical=False)
    if name == "chronos-2":
        from huggingface_hub import snapshot_download

        from timesfm3.serving.adapters import add_chronos

        # Resolve the revision first and load that snapshot, so that the commit
        # recorded is the one that ran. The folder is named after the commit.
        path = snapshot_download(CHRONOS_ID, revision=chronos_revision)
        entry = add_chronos(registry, path, name=name)
        if not entry.supports_covariates:
            raise SystemExit(f"{CHRONOS_ID} did not load as a Chronos-2 pipeline")
        identity = {"kind": "chronos", "id": CHRONOS_ID,
                    "revision": os.path.basename(os.path.normpath(path))}
    else:
        path = os.path.join(ASSET_DIR, f"{name}.pt")
        entry = registry.add_checkpoint(path, name=name, device="cpu")
        identity = {"kind": "timesfm3", "checkpoint_sha256": sha256(path)}
    identity["parameters"] = entry.parameters

    def forecast(target, horizon, future):
        return entry.forecast([target], horizon, (), future).point[0]

    return forecast, identity


# -- data and windows ---------------------------------------------------------

def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_panel(path: str) -> tuple[list[dt.datetime], dict[str, np.ndarray]]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if tuple(rows[0]) != COLUMNS:
        raise SystemExit(f"{path}: columns {rows[0]}, expected {list(COLUMNS)}")
    stamps = [dt.datetime.fromisoformat(r[0]) for r in rows[1:]]
    values = np.array([[float(v) for v in r[1:]] for r in rows[1:]], dtype=np.float64)
    if any(b - a != dt.timedelta(hours=1) for a, b in zip(stamps, stamps[1:])):
        raise SystemExit(f"{path}: timestamps are not hourly")
    if not np.isfinite(values).all():
        raise SystemExit(f"{path}: non-finite values")
    return stamps, dict(zip(COLUMNS[1:], values.T))


def window_starts(n: int, windows: int) -> np.ndarray:
    """``run_backtest``'s non-overlapping starts, the last one ending the series."""
    latest = n - CONTEXT - HORIZON
    if latest // HORIZON + 1 < windows:
        raise SystemExit(f"{n} steps are too few for {windows} windows")
    return latest - HORIZON * np.arange(windows)[::-1]


def window_losses(forecast, series, columns, starts) -> np.ndarray:
    """MAE per window. Covariates cover context + horizon, the target context only."""
    span = CONTEXT + HORIZON
    losses = np.empty(len(starts))
    for i, s in enumerate(starts):
        truth = series["price"][s + CONTEXT : s + span]
        point = forecast(series["price"][s : s + CONTEXT], HORIZON,
                         [series[c][s : s + span] for c in columns])
        if np.shape(point) != (HORIZON,) or not np.isfinite(point).all():
            raise SystemExit(f"bad forecast at window {i}")
        losses[i] = np.mean(np.abs(point - truth))
    # Statistics use the rounded values, so the JSON alone reproduces them.
    return np.round(losses, 6)


# -- statistics ---------------------------------------------------------------

def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Arm ``a`` against ``b`` on daily losses, through ``evaluation.compare``."""
    c = evaluation.compare({"a": a, "b": b}, "b", resamples=RESAMPLES, seed=SEED)["a"]
    _, low, high = evaluation.paired_bootstrap(
        a, b, np.arange(len(a)) // BLOCK_DAYS, resamples=RESAMPLES, seed=SEED)
    return {"mae": c.mean_loss, "reference_mae": c.reference_loss, "ratio": c.ratio,
            "ci95_day": [c.ci_low, c.ci_high], "ci95_week_block": [low, high],
            "p_dm": c.p_value, "days_better": c.win_rate, "days": c.n,
            "days_effective": c.n_effective}


def family(pairs: dict[str, tuple[str, str, np.ndarray, np.ndarray]]) -> list[dict]:
    """Contrasts for one family of tests: Holm-adjusted p and a verdict for each."""
    rows = {k: {"zones": k.split("|")[0], "arm": a, "reference": b, **contrast(x, y)}
            for k, (a, b, x, y) in pairs.items()}
    adjusted = evaluation.holm({k: r["p_dm"] for k, r in rows.items()})
    for k, r in rows.items():
        r["p_holm"], r["family_size"] = adjusted[k], len(rows)
        low, high = r["ci95_day"]
        if r["p_holm"] < 0.05 and (high < 1 or low > 1):
            r["verdict"] = "better" if high < 1 else "worse"
        else:
            r["verdict"] = "no difference shown"
    return list(rows.values())


def statistics(zones: dict) -> dict:
    """Every pre-registered comparison that the finished arms allow."""
    def losses(zone, arm):
        return np.asarray(zones[zone]["arms"][arm]["losses"])

    def pooled(arm):
        # One value per day: the mean over the three zones. Resampling days then
        # moves all zones together, i.e. a bootstrap clustered by day, and the DM
        # test sees one time-ordered series instead of three coupled ones.
        return np.mean([losses(z, arm) for z in PRIMARY], axis=0)

    have = {z: set(zones.get(z, {}).get("arms", {})) for z in ZONES}
    in_all = set.intersection(*(have[z] for z in PRIMARY))
    label = "+".join(PRIMARY)

    def pooled_family(pairs):
        return family({f"{label}|{a}|{b}": (a, b, pooled(a), pooled(b))
                       for a, b in pairs if {a, b} <= in_all})

    a, b = PRIMARY_PAIR
    return {
        "primary": pooled_family([PRIMARY_PAIR]),
        "secondary_pooled": pooled_family(SECONDARY_PAIRS),
        "secondary_by_zone": family({f"{z}|{a}|{b}": (a, b, losses(z, a), losses(z, b))
                                     for z in ZONES if {a, b} <= have[z]}),
        "pooled_mae": {arm: float(pooled(arm).mean()) for arm in expected_arms(MODELS) if arm in in_all},
    }


def expected_arms(models) -> list[str]:
    return [arm for m in models for arm in arms_of(m)]


# -- output -------------------------------------------------------------------

def finite(x):
    """Non-finite floats become null: the output is strict JSON."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write_json(path: str, report: dict) -> None:
    text = json.dumps(finite(report), indent=1, allow_nan=False)
    # Lists without nesting go on one line each: short enough to read from a log.
    text = re.sub(r"\[[^\[\]{}]*\]", lambda m: re.sub(r"\s*\n\s*", " ", m.group()), text)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text + "\n")
    os.replace(path + ".tmp", path)


def markdown(report: dict) -> str:
    zones, stats = report["zones"], report["results"]
    arms = [a for a in expected_arms(MODELS) if any(a in z["arms"] for z in zones.values())]
    lines = [f"Mean MAE, EUR/MWh, {report['protocol']['windows']} daily origins per zone. "
             "Plain name = demand + wind forecasts given."]
    if not report["preregistered"]:
        lines.append("**Not the pre-registered run** (other data or window count).")
    if not report["complete"]:
        lines.append("**Incomplete**: some zones or arms are missing.")
    lines += ["", "| zone | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
    for z in ZONES:
        if z in zones:
            cells = [f"{zones[z]['arms'][a]['mae']:.3f}" if a in zones[z]["arms"] else "" for a in arms]
            lines.append(f"| {z} | " + " | ".join(cells) + " |")
    if stats["pooled_mae"]:
        cells = [f"{stats['pooled_mae'][a]:.3f}" if a in stats["pooled_mae"] else "" for a in arms]
        lines.append(f"| {'+'.join(PRIMARY)} | " + " | ".join(cells) + " |")
    lines += ["", "| family | zones | arm vs reference | MAE ratio [95% CI by day] | "
              "[95% CI, 7-day blocks] | p (DM) | p (Holm) | days better | verdict |",
              "|---" * 9 + "|"]
    for name in ("primary", "secondary_pooled", "secondary_by_zone"):
        for r in stats[name]:
            (a, b), (c, d) = r["ci95_day"], r["ci95_week_block"]
            lines.append(
                f"| {name} | {r['zones']} | {r['arm']} vs {r['reference']} | "
                f"{r['ratio']:.3f} [{a:.3f}, {b:.3f}] | [{c:.3f}, {d:.3f}] | {r['p_dm']:.2g} | "
                f"{r['p_holm']:.2g} | {100 * r['days_better']:.0f}% | {r['verdict']} |")
    return "\n".join(lines)


def git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "italy"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "italy_covariates.json"))
    ap.add_argument("--models", default=",".join(MODELS), help=f"Subset of {','.join(MODELS)}.")
    ap.add_argument("--zones", default=",".join(ZONES), help=f"Subset of {','.join(ZONES)}.")
    ap.add_argument("--chronos-revision", default="main",
                    help="Hub revision of amazon/chronos-2; the commit it resolves to is recorded.")
    ap.add_argument("--windows", type=int, default=WINDOWS,
                    help="For smoke tests; anything but 364 is marked as not pre-registered.")
    ap.add_argument("--fresh", action="store_true", help="Ignore an existing output file.")
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    zones = [z.strip() for z in args.zones.split(",") if z.strip()]
    for given, known in ((models, MODELS), (zones, ZONES)):
        if not given or set(given) - set(known):
            ap.error(f"expected names from {list(known)}, got {given}")

    started = time.time()
    np.random.seed(SEED)
    protocol = {
        "context": CONTEXT, "horizon": HORIZON, "windows": args.windows, "metric": "mae",
        "target": "price", "covariates": {k or "(plain)": list(v) for k, v in COVARIATES.items()},
        "primary_zones": list(PRIMARY), "secondary_zones": list(SECONDARY),
        "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "block_days": BLOCK_DAYS},
    }
    # Everything an arm's losses depend on; a finished arm is reused only if it matches.
    code = {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!results")),
            "versions": versions()}

    report = {"benchmark": "italy_covariates", "protocol": protocol, "zones": {}, "runs": []}
    if os.path.exists(args.out) and not args.fresh:
        with open(args.out) as f:
            report = json.load(f)
        if report["protocol"] != protocol:
            raise SystemExit(f"{args.out} holds another protocol; use --fresh or another --out")
    run = {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "models": models, "zones": zones, **code,
           "platform": platform.platform(), "cpus": os.cpu_count(), "wall_seconds": None}
    report["runs"].append(run)

    def save() -> None:
        done = report["zones"]
        report["complete"] = all(
            arm in done.get(z, {}).get("arms", {}) for z in ZONES for arm in expected_arms(MODELS))
        report["preregistered"] = args.windows == WINDOWS and all(
            z["panel_sha256"] == PANEL_SHA256[name] for name, z in done.items())
        report["results"] = statistics(done)
        run["wall_seconds"] = round(time.time() - started, 1)
        write_json(args.out, report)

    loaded = {}
    for m in models:
        loaded[m] = load_model(m, args.chronos_revision)
        print(f"loaded {m}: {json.dumps(loaded[m][1])}", flush=True)
    if "torch" in sys.modules:
        run["torch_threads"] = sys.modules["torch"].get_num_threads()

    for zone in zones:
        path = os.path.join(args.data_dir, f"{zone}.csv")
        stamps, series = read_panel(path)
        starts = window_starts(len(stamps), args.windows)
        origins = [stamps[s + CONTEXT] for s in starts]
        if any(o.hour for o in origins):
            raise SystemExit(f"{zone}: forecast origins are not at midnight")
        dates = [o.date().isoformat() for o in origins]
        meta = {"panel_sha256": sha256(path), "first_origin": dates[0], "last_origin": dates[-1]}
        entry = report["zones"].setdefault(zone, {**meta, "arms": {}})
        if {k: entry[k] for k in meta} != meta or any(
                z["first_origin"] != dates[0] or z["last_origin"] != dates[-1]
                for z in report["zones"].values()):
            raise SystemExit(f"{zone}: data or dates differ from those in {args.out}; use --fresh")
        for m in models:
            forecast, identity = loaded[m]
            made_by = {"model": identity, **code}
            for arm, columns in arms_of(m).items():
                old = entry["arms"].get(arm)
                if old is not None:
                    if old["made_by"] != made_by:
                        raise SystemExit(f"{zone}/{arm}: in {args.out} from other code, weights or "
                                         "package versions; use --fresh or another --out")
                    print(f"{zone} {arm}: already done", flush=True)
                    continue
                t0 = time.time()
                losses = window_losses(forecast, series, columns, starts)
                entry["arms"][arm] = {
                    "covariates": list(columns), "mae": float(losses.mean()),
                    "seconds": round(time.time() - t0, 1), "made_by": made_by,
                    "losses": losses.tolist()}
                save()
                print(f"{zone} {arm}: {len(losses)} windows, "
                      f"{entry['arms'][arm]['seconds']} s", flush=True)
    save()
    print("\n" + markdown(report))
    print(f"\nwrote {args.out} in {run['wall_seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
