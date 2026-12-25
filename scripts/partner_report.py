"""Produce the free design-partner deliverable: a significance-tested backtest
of every registered model on a prospect's own series, as ``report.json`` plus a
single self-contained ``report.html`` (inline CSS and SVG, no scripts, fonts
or network assets).

    python scripts/partner_report.py their_data.csv [more.csv ...] \\
        --context 256 --horizon 24 --windows 20 --out reports/acme \\
        [--models a,b] [--reference last-value] [--prepared-for "Acme Capital"]

Set ``TIMESFM3_CHRONOS_MODELS`` to add Chronos to the comparison when the
optional package is installed. See ``docs/launch/partner-report.md`` for what
to send and what not to claim.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import html
import inspect
import json
import math
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

REPORT_VERSION = 1
DASH = "\u2013"


# -- data ---------------------------------------------------------------------


def load_series(paths: list[str]) -> tuple[list, list[dict]]:
    """Reads every CSV the way ``timesfm3 backtest`` does; returns the series
    (one array per column, files in order) and a per-file summary that holds
    names and lengths only, never values."""
    from timesfm3.tabular import read_series_csv

    series, files = [], []
    for path in paths:
        table = read_series_csv(path)
        entry = {
            # Basename only: a local path can name other clients' folders.
            "file": os.path.basename(path),
            "num_steps": int(table.num_steps),
            "series": list(table.names),
        }
        if table.timestamps:
            entry["first_timestamp"] = table.timestamps[0]
            entry["last_timestamp"] = table.timestamps[-1]
        files.append(entry)
        series.extend(v for v in table.values)
    return series, files


def _bootstrap_resamples() -> int | None:
    """The resample count ``run_backtest`` passes to the bootstrap, read from
    its source so the method text cannot drift from the code."""
    try:
        from timesfm3.serving.app import run_backtest

        m = re.search(r"resamples\s*=\s*(\d+)", inspect.getsource(run_backtest))
        return int(m.group(1)) if m else None
    except (OSError, TypeError):
        return None


def _clean(x):
    """JSON-safe copy: non-finite floats become null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):  # numpy scalar
        return _clean(x.item())
    return x


# -- verdict --------------------------------------------------------------------


def _pct(ratio: float) -> str:
    pct = abs(1.0 - ratio) * 100
    return f"{pct:.1f}%" if pct >= 0.05 else "under 0.1%"


def _p(p: float | None) -> str:
    if p is None:
        return "Holm p unavailable"
    return "Holm p < 0.001" if p < 0.001 else f"Holm p = {p:.3f}"


def headline(backtest: dict) -> dict:
    """A plain-English verdict built only from the backtest numbers."""
    ref = backtest["reference"]
    scores = backtest["scores"]  # sorted by ratio, reference included at 1.0
    rows = [s for s in scores if s["verdict"] != "reference"]
    better = [s for s in rows if s["verdict"] == "better"]
    worse = [s for s in rows if s["verdict"] == "worse"]
    lowest = min(scores, key=lambda s: s["ratio"])

    if better:
        b = better[0]
        if b is lowest:
            text = (f"On your data, {b['model']} has the lowest error: {_pct(b['ratio'])} "
                    f"below {ref} (significant after Holm correction, {_p(b['p_adjusted'])}).")
        else:
            text = (f"On your data, {b['model']} has {_pct(b['ratio'])} lower error than "
                    f"{ref} (significant after Holm correction, {_p(b['p_adjusted'])}). "
                    f"{lowest['model']} has a lower mean error still ({_pct(lowest['ratio'])} "
                    f"below {ref}), but its difference from {ref} is not significant after "
                    f"Holm correction ({_p(lowest['p_adjusted'])}).")
        others = [s for s in better if s is not b]
        if others:
            text += (" Also significantly better than " + ref + ": "
                     + ", ".join(f"{s['model']} ({_pct(s['ratio'])} below)" for s in others)
                     + ".")
        kind, model = "better", b["model"]
    else:
        text = f"On your data, no model is significantly better than {ref} after Holm correction."
        if lowest["verdict"] == "reference":
            text += f" {ref} itself had the lowest mean error."
        else:
            text += (f" The lowest mean error was {lowest['model']} ({_pct(lowest['ratio'])} "
                     f"below {ref}), but that difference is not significant "
                     f"({_p(lowest['p_adjusted'])}).")
        kind, model = "none", None
    if worse:
        names = ", ".join(s["model"] for s in worse)
        text += (f" {len(worse)} model{'s were' if len(worse) > 1 else ' was'} "
                 f"significantly worse than {ref}: {names}.")
    return {
        "text": text,
        "kind": kind,
        "model": model,
        "significantly_better": [s["model"] for s in better],
        "significantly_worse": [s["model"] for s in worse],
        "lowest_mean_error": lowest["model"],
    }


# -- report ---------------------------------------------------------------------


def build_report(args, registry, series, files) -> dict:
    from timesfm3 import __version__
    from timesfm3.serving.app import run_backtest

    models = ([m.strip() for m in args.models.split(",") if m.strip()]
              if args.models else registry.names())
    for m in models + [args.reference]:
        registry.get(m)  # KeyError with the available names if unknown
    backtest = run_backtest(
        registry, series, args.context, args.horizon, models,
        args.reference, args.windows, args.metric, False,
    )
    backtest = _clean(backtest)
    in_run = {s["model"] for s in backtest["scores"]}
    described = [
        {"name": d["name"], "kind": d["kind"], "description": d["description"]}
        for d in registry.describe() if d["name"] in in_run
    ]
    n = max((s["n"] for s in backtest["scores"]), default=0)
    return {
        "report_version": REPORT_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "timesfm3_version": __version__,
        "prepared_for": args.prepared_for,
        "data": {
            "owner": args.prepared_for or "the recipient",
            "note": ("All series in this report were supplied by the recipient. "
                     "No other organisation's data is included."),
            "files": files,
            "num_series": len(series),
        },
        "settings": {
            "context": args.context,
            "horizon": args.horizon,
            "windows_requested": args.windows,
            "reference": args.reference,
            "metric": args.metric,
            "overlap": False,
            "models": [s["model"] for s in backtest["scores"]],
        },
        "method": {
            "ci": "cluster_bootstrap_by_series" if len(series) > 1 else "paired_bootstrap_by_window",
            "bootstrap_resamples": _bootstrap_resamples(),
            "hac_lags": max(1, int(round(n ** (1.0 / 3.0)))) if n >= 2 else None,
            "windows_scored": n,
        },
        "models": described,
        "backtest": backtest,
        "headline": headline(backtest),
    }


# -- HTML -----------------------------------------------------------------------

_CSS = """
:root{color-scheme:light dark;--bg:#ffffff;--fg:#1b1b1b;--muted:#5d5d5d;--rule:#e3e3e3;
--panel:#f5f5f4;--good:#0aac23;--bad:#dc3c3d;--neutral:#9a9a9a;--refbar:#4a4a4a;
--good-text:#006c10;--bad-text:#b42318;--accent:#1f5fbf}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--fg:#ececec;--muted:#a9a9a9;
--rule:#343434;--panel:#222222;--neutral:#7c7c7c;--refbar:#bdbdbd;--good-text:#53c556;
--bad-text:#ff8a80;--accent:#8ab4f8}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
-webkit-text-size-adjust:100%}
main{max-width:780px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:1.45rem;line-height:1.25;margin:0 0 4px}
h2{font-size:1.1rem;margin:32px 0 8px;padding-top:12px;border-top:1px solid var(--rule)}
.meta{color:var(--muted);font-size:.9rem;margin:0 0 16px}
.verdict{background:var(--panel);border-left:4px solid var(--accent);padding:14px 16px;
border-radius:4px;font-size:1.08rem;line-height:1.5;margin:16px 0}
.verdict.better{border-left-color:var(--good)}
.owner{font-size:.9rem;color:var(--muted)}
.hint{display:none;font-size:.8rem;color:var(--muted);margin:0}
@media (max-width:640px){.hint{display:block}}
.tw{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:8px 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--muted);font-size:.8rem}
td.v-better{color:var(--good-text);font-weight:600}
td.v-worse{color:var(--bad-text);font-weight:600}
td.v-reference,td.v-nodiff{color:var(--muted)}
svg{display:block;width:100%;max-width:480px;height:auto;margin:8px 0}
svg text{fill:var(--fg);font-family:inherit;paint-order:stroke;stroke:var(--bg);stroke-width:3px;stroke-linejoin:round}
svg .ax{stroke:var(--rule)}
svg .axl{fill:var(--muted);font-size:11px}
svg .refl{stroke:var(--fg);stroke-dasharray:3 3;opacity:.6}
svg .b-better{fill:var(--good)}
svg .b-worse{fill:var(--bad)}
svg .b-nodiff{fill:var(--neutral)}
svg .b-reference{fill:var(--refbar)}
svg .wh{stroke:var(--fg);stroke-width:1.5}
svg .val{fill:var(--muted);font-size:12px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:.85rem;color:var(--muted);margin:4px 0 0}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
ul{padding-left:20px}
li{margin:4px 0}
code{font-size:.88em;background:var(--panel);padding:1px 4px;border-radius:3px}
footer{margin-top:32px;font-size:.8rem;color:var(--muted)}
"""

_VERDICT = {
    "better": ("v-better", "b-better", "\u25bc better"),
    "worse": ("v-worse", "b-worse", "\u25b2 worse"),
    "no difference": ("v-nodiff", "b-nodiff", "= no difference"),
    "reference": ("v-reference", "b-reference", "reference"),
}


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _f(x, fmt: str, none: str = DASH) -> str:
    return none if x is None else format(x, fmt)


def _num(x) -> str:
    """Four significant figures, trailing zeros kept; thousands as integers."""
    if x is None:
        return DASH
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:#.4g}"


def _chart(backtest: dict) -> str:
    ref = backtest["reference"]
    metric = backtest["metric"].upper()
    rows = [s for s in backtest["scores"] if s["ratio"] is not None]
    if not rows:
        return ""
    hi_vals = [s["ratio"] for s in rows] + [s["ci_high"] for s in rows if s["ci_high"] is not None]
    xmax = max(1.1, max(hi_vals) * 1.06)
    step = 0.25 if xmax <= 2 else (0.5 if xmax <= 4 else 1.0)
    xmax = math.ceil(xmax / step) * step
    width, pad_l, pad_r, row_h, top = 380, 4, 8, 46, 4
    plot_w = width - pad_l - pad_r

    def x(v: float) -> float:
        return pad_l + max(0.0, min(v, xmax)) / xmax * plot_w

    height = top + row_h * len(rows) + 18
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="{_e(metric)} ratio versus {_e(ref)} for each model, with 95% '
           f'confidence intervals; the table above has the same numbers">']
    base_y = top + row_h * len(rows)
    ticks = [i * step for i in range(int(round(xmax / step)) + 1)]
    for t in ticks:
        out.append(f'<line class="ax" x1="{x(t):.1f}" y1="{top}" x2="{x(t):.1f}" y2="{base_y}"/>')
        anchor = "start" if t == 0 else ("end" if t == ticks[-1] else "middle")
        out.append(f'<text class="axl" x="{x(t):.1f}" y="{base_y + 14}" '
                   f'text-anchor="{anchor}">{t:g}</text>')
    for i, s in enumerate(rows):
        y0 = top + i * row_h
        _, bar_cls, label = _VERDICT.get(s["verdict"], _VERDICT["no difference"])
        ci = (f" [{s['ci_low']:.3f}, {s['ci_high']:.3f}]"
              if s["ci_low"] is not None and s["ci_high"] is not None else "")
        tip = f"{s['model']}: ratio {s['ratio']:.3f}{ci}, {label}"
        out.append(f'<g><title>{_e(tip)}</title>')
        out.append(f'<text x="{pad_l}" y="{y0 + 16}" font-size="13" font-weight="600">'
                   f'{_e(s["model"])}</text>')
        out.append(f'<text class="val" x="{width - pad_r}" y="{y0 + 16}" text-anchor="end">'
                   f'{s["ratio"]:.3f}{_e(ci)}</text>')
        bw = max(x(s["ratio"]) - pad_l, 1.0)
        out.append(f'<rect class="{bar_cls}" x="{pad_l}" y="{y0 + 23}" width="{bw:.1f}" '
                   f'height="12" rx="3"/>')
        if s["ci_low"] is not None and s["ci_high"] is not None:
            lo, hi, cy = x(s["ci_low"]), x(s["ci_high"]), y0 + 29
            out.append(f'<line class="wh" x1="{lo:.1f}" y1="{cy}" x2="{hi:.1f}" y2="{cy}"/>'
                       f'<line class="wh" x1="{lo:.1f}" y1="{cy - 5}" x2="{lo:.1f}" y2="{cy + 5}"/>'
                       f'<line class="wh" x1="{hi:.1f}" y1="{cy - 5}" x2="{hi:.1f}" y2="{cy + 5}"/>')
        out.append("</g>")
    out.append(f'<line class="refl" x1="{x(1.0):.1f}" y1="{top}" x2="{x(1.0):.1f}" y2="{base_y}"/>')
    out.append("</svg>")
    legend = "".join(
        f'<span><span class="sw" style="background:var({var})"></span>{_e(text)}</span>'
        for var, text in (("--good", "significantly better"), ("--neutral", "no significant difference"),
                          ("--bad", "significantly worse"), ("--refbar", f"reference ({ref})"))
    )
    caption = (f'<p class="meta">{_e(metric)} ratio vs {_e(ref)} with 95% CI whiskers; the '
               f'dashed line is 1 (same error as {_e(ref)}), bars to its left mean lower error.</p>')
    return "\n".join(out) + f'\n{caption}\n<div class="legend">{legend}</div>'


def render_html(report: dict) -> str:
    bt, st, method, data = report["backtest"], report["settings"], report["method"], report["data"]
    ref, metric = bt["reference"], bt["metric"].upper()
    head = report["headline"]
    owner = data["owner"]

    rows = []
    for s in bt["scores"]:
        cell_cls, _, label = _VERDICT.get(s["verdict"], _VERDICT["no difference"])
        is_ref = s["verdict"] == "reference"
        ci = (DASH if s["ci_low"] is None or s["ci_high"] is None
              else f"{s['ci_low']:.3f} {DASH} {s['ci_high']:.3f}")
        p_cell = DASH if is_ref else _f(s["p_adjusted"], ".3f")
        win_cell = (DASH if is_ref or s["win_rate"] is None
                    else f"{100 * s['win_rate']:.0f}%")
        rows.append(
            f"<tr><td>{_e(s['model'])}</td><td>{_num(s['mean_loss'])}</td>"
            f"<td>{_f(s['ratio'], '.3f')}</td><td>{ci}</td>"
            f"<td>{p_cell}</td><td>{win_cell}</td>"
            f"<td>{s['n']} ({_f(s['n_effective'], '.0f')})</td>"
            f'<td class="{cell_cls}">{_e(label)}</td></tr>'
        )

    files = "".join(
        f"<li><code>{_e(f['file'])}</code>: {len(f['series'])} series "
        f"({_e(', '.join(f['series']))}), {f['num_steps']} rows"
        + (f", {_e(f['first_timestamp'])} to {_e(f['last_timestamp'])}"
           if f.get("first_timestamp") else "") + "</li>"
        for f in data["files"]
    )
    models = "".join(
        f"<li><strong>{_e(m['name'])}</strong> ({_e(m['kind'])}): {_e(m['description'])}</li>"
        for m in report["models"]
    )

    n_series = data["num_series"]
    resamples = method["bootstrap_resamples"]
    rs = f"{resamples:,} " if resamples else ""
    if method["ci"] == "cluster_bootstrap_by_series":
        ci_text = (
            f"The 95% interval for each ratio is a percentile <em>cluster</em> bootstrap: "
            f"each of the {rs}resamples draws whole series (all {n_series} of them, with "
            f"replacement), keeps every window of each drawn series, and recomputes "
            f"mean {_e(metric)} of the model divided by mean {_e(metric)} of {_e(ref)} on the "
            f"same windows. The 2.5th and 97.5th percentiles of those ratios are the interval. "
            f"Resampling whole series keeps the dependence between windows of one series "
            f"inside each draw.")
    else:
        ci_text = (
            f"The 95% interval for each ratio is a percentile paired bootstrap: each of the "
            f"{rs}resamples draws windows with replacement (the model's and {_e(ref)}'s "
            f"errors on a window stay paired) and recomputes mean {_e(metric)} of the model "
            f"divided by mean {_e(metric)} of {_e(ref)}. The 2.5th and 97.5th percentiles are "
            f"the interval. With a single series it treats windows as independent, which "
            f"they are not quite; read the interval as optimistic.")
    lags = method["hac_lags"]
    lag_text = (f" With {method['windows_scored']} windows per model that is {lags} lag"
                f"{'s' if lags != 1 else ''}." if lags else "")
    title = "Forecast backtest" + (f" for {owner}" if report["prepared_for"] else "")
    m_tested = len([s for s in bt["scores"] if s["verdict"] != "reference"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{_e(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<h1>{_e(title)}</h1>
<p class="meta">Generated {_e(report['generated_at'])} with timesfm3 {_e(report['timesfm3_version'])}.
Context {st['context']} steps, horizon {st['horizon']} steps, up to {st['windows_requested']}
windows per series ({bt['windows_per_series']} used), {_e(metric)} against {_e(ref)}.</p>
<p class="owner">Data: {_e(owner)}'s own series. {_e(data['note'])}</p>

<div class="verdict {'better' if head['kind'] == 'better' else ''}" id="verdict">{_e(head['text'])}</div>

<h2>Results</h2>
<p class="hint">Swipe the table sideways for every column.</p>
<div class="tw"><table>
<thead><tr><th>model</th><th>mean {_e(metric)}</th><th>ratio vs {_e(ref)}</th><th>95% CI</th>
<th>Holm p</th><th>win rate</th><th>n (eff.)</th><th>verdict</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody></table></div>
<p class="meta">Ratio below 1 means lower error than {_e(ref)}. Win rate is the share of windows
where the model's {_e(metric)} was strictly lower than {_e(ref)}'s. n is windows scored; the
figure in brackets is the effective sample size of the loss difference after autocorrelation.
"Better" and "worse" mean Holm-adjusted p &lt; 0.05; anything else is "no difference".</p>

{_chart(bt)}

<h2>Your data</h2>
<ul>{files}</ul>

<h2>Models compared</h2>
<ul>{models}</ul>

<h2>Method</h2>
<ul>
<li><strong>Walk-forward windows.</strong> In each series, the most recent non-overlapping
windows are scored, up to {st['windows_requested']} per series. Each window gives a model the
{st['context']} steps before a cut-off and scores its point forecast of the next
{st['horizon']} steps against what actually happened. Nothing after the cut-off is visible to
any model. Windows whose targets are all missing are skipped. Every model sees exactly the
same windows.</li>
<li><strong>Error.</strong> {_e(metric)} per window, averaged over the horizon. "Mean {_e(metric)}"
pools all windows of all series; the ratio is a model's mean divided by {_e(ref)}'s mean on the
same windows.</li>
<li><strong>Diebold&ndash;Mariano test with HAC variance.</strong> For each model, the per-window
difference in {_e(metric)} against {_e(ref)} is tested for zero mean. Windows of all series are
pooled into one sequence, series after series. The variance of the mean uses a Newey&ndash;West
(Bartlett kernel) estimator with round(n<sup>1/3</sup>) lags (at least 1), so correlated
neighbouring windows do not pass as independent evidence.{_e(lag_text)} p-values are
two-sided, from the normal approximation.</li>
<li><strong>Holm correction.</strong> {m_tested} model{'s were' if m_tested != 1 else ' was'}
tested against {_e(ref)}, so the raw p-values are adjusted with the Holm&ndash;Bonferroni
step-down procedure across that family. A model is called better or worse only if its
adjusted p is below 0.05.</li>
<li><strong>Confidence interval.</strong> {ci_text}</li>
</ul>

<h2>Caveats</h2>
<ul>
<li>This measures past accuracy on the history you sent. It is not a guarantee of future
accuracy, and it is not a trading or investment result.</li>
<li>"No difference" means the data cannot tell the models apart at this sample size. It does
not prove they are equally good. More windows or more series narrow the intervals.</li>
<li>Only point forecasts are scored. Prediction intervals, calibration and covariates are
not evaluated here.</li>
<li>Models are used as they are: no model was fine-tuned on your data. Classical baselines are
re-fitted inside each window's context.</li>
<li>{_e(metric)} is in the units of your data. When series have different scales, the larger
series dominate the pooled mean and the ratio.</li>
<li>The Holm family is the set of models in this report. Adding or removing models changes
the adjusted p-values.</li>
<li>Series are treated as independent clusters. If several series move together (for example,
the same market), the intervals and p-values are optimistic.</li>
</ul>

<footer>Produced by <code>scripts/partner_report.py</code> from the open-source timesfm3
harness. Every number above comes from this run; the same figures are in
<code>report.json</code>.</footer>
</main>
</body>
</html>
"""


# -- CLI ------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+", metavar="CSV", help="The prospect's CSV file(s).")
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--horizon", "-H", type=int, required=True)
    p.add_argument("--windows", type=int, default=20, help="Walk-forward windows per series.")
    p.add_argument("--models", default=None, help="Comma-separated; default every registered model.")
    p.add_argument("--reference", default="last-value")
    p.add_argument("--metric", choices=["mae", "mse"], default="mae")
    p.add_argument("--out", required=True, metavar="DIR", help="Directory for report.json/.html.")
    p.add_argument("--prepared-for", default=None, help="Recipient name shown in the report.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing report in DIR.")
    p.add_argument("--checkpoint", "-c", action="append", metavar="[NAME=]PATH",
                   help="Extra TimesFM-3 checkpoint to include (repeatable).")
    p.add_argument("--no-bundled", action="store_true", help="Skip the bundled starter model.")
    p.add_argument("--device", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    json_path = os.path.join(args.out, "report.json")
    html_path = os.path.join(args.out, "report.html")
    if not args.force and (os.path.exists(json_path) or os.path.exists(html_path)):
        print(f"error: {args.out} already holds a report; use a fresh directory per "
              f"prospect or pass --force", file=sys.stderr)
        return 1
    try:
        from timesfm3.serving.registry import ModelRegistry

        series, files = load_series(args.inputs)
        registry = ModelRegistry.from_env(
            checkpoints=args.checkpoint or (), include_bundled=not args.no_bundled,
            device=args.device,
        )
        report = build_report(args, registry, series, files)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    with open(html_path, "w") as f:
        f.write(render_html(report))
    print(report["headline"]["text"])
    print(f"wrote {json_path} and {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
