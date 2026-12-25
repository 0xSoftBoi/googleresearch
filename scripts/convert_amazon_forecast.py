"""Reshape an Amazon Forecast target-time-series CSV into the ``timesfm3`` table.

Amazon Forecast imports a *long* table: one row per (item, timestamp), with
the columns in the order of the dataset schema (for the CUSTOM domain:
``item_id``, ``timestamp``, ``target_value``) and, as AWS recommends, no
header row.  ``timesfm3 backtest``, ``timesfm3 forecast`` and the dashboard
read a *wide* table: one row per timestamp, one column per series.  This
script does that pivot and nothing else.

    python scripts/convert_amazon_forecast.py target.csv -o wide.csv
    python scripts/convert_amazon_forecast.py target.csv --schema timestamp,item_id,store,demand \\
        --target demand -o wide.csv

* ``--schema`` is the attribute order from your Forecast dataset schema.  It
  is ignored when the file has a header row (the header is used instead).
* Every column that is neither the timestamp nor the target is a forecast
  dimension (``item_id``, ``store``, ...); each distinct combination becomes
  one output column named ``item/store/...``.
* Missing (item, timestamp) cells are left empty; ``timesfm3`` treats them as
  missing values.  Duplicate (item, timestamp) rows are an error unless
  ``--duplicates`` says how to combine them.
* The models see each column as an evenly spaced sequence.  If some
  timestamps are absent for *every* item the script warns; ``--fill-gaps``
  inserts empty rows at the most common spacing (fixed spacings only:
  minutes, hours, days, weeks).

Related time series and item metadata datasets are not converted: see
docs/launch/amazon-forecast-alternative.md for what maps and what does not.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import io
import math
import sys
from collections.abc import Iterable, Sequence

DEFAULT_SCHEMA = ("item_id", "timestamp", "target_value")
_MISSING = {"", "nan", "na", "n/a", "null", "none"}
# Month-to-month spacings of 28..31 days count as one regular monthly step.
_MONTH = dt.timedelta(days=28), dt.timedelta(days=31)


def _parse_time(token: str, line: int) -> dt.datetime:
    t = token.strip()
    try:
        return dt.datetime.fromisoformat(t.replace("T", " ").rstrip("Z"))
    except ValueError:
        raise ValueError(
            f"line {line}: timestamp {token!r} is not yyyy-MM-dd or yyyy-MM-dd HH:mm:ss"
        ) from None


def _is_time(token: str) -> bool:
    try:
        _parse_time(token, 0)
    except ValueError:
        return False
    return True


def _parse_value(token: str, line: int) -> float | None:
    t = token.strip()
    if t.lower() in _MISSING:
        return None
    try:
        return float(t)
    except ValueError:
        raise ValueError(f"line {line}: target value {token!r} is not a number") from None


def _combine(values: list[float | None], how: str) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    if how == "sum":
        return math.fsum(present)
    if how == "mean":
        return math.fsum(present) / len(present)
    return present[-1]  # "last"


def _format(v: float | None) -> str:
    if v is None:
        return ""
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


def _regular(step: dt.timedelta, gap: dt.timedelta) -> bool:
    if _MONTH[0] <= step <= _MONTH[1]:
        return _MONTH[0] <= gap <= _MONTH[1]
    return gap == step


def convert(
    rows: Iterable[Sequence[str]],
    schema: Sequence[str] = DEFAULT_SCHEMA,
    target: str = "target_value",
    timestamp: str = "timestamp",
    duplicates: str = "error",
    fill_gaps: bool = False,
) -> tuple[list[str], list[list[str]], list[str]]:
    """Pivots long Forecast rows to ``(header, rows, notes)`` of a wide table."""
    rows = [list(r) for r in rows if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("the input is empty")
    names = [s.strip() for s in schema]
    if not any(_is_time(c) for c in rows[0]):  # a header row: trust it over --schema
        names = [c.strip() for c in rows[0]]
        rows = rows[1:]
    for col in (target, timestamp):
        if col not in names:
            raise ValueError(f"column {col!r} not found in {names}; pass --schema/--target")
    i_target, i_time = names.index(target), names.index(timestamp)
    dims = [i for i in range(len(names)) if i not in (i_target, i_time)]
    if not dims:
        raise ValueError(f"no item column in {names}: need at least item_id")

    cells: dict[tuple[str, dt.datetime], list[float | None]] = collections.defaultdict(list)
    stamp_text: dict[dt.datetime, str] = {}
    series: set[str] = set()
    for n, row in enumerate(rows, start=1):
        if len(row) != len(names):
            raise ValueError(f"line {n}: {len(row)} cells, expected {len(names)} ({names})")
        key = "/".join(row[i].strip() for i in dims)
        when = _parse_time(row[i_time], n)
        stamp_text.setdefault(when, row[i_time].strip())
        cells[(key, when)].append(_parse_value(row[i_target], n))
        series.add(key)

    dupes = sum(1 for v in cells.values() if len(v) > 1)
    if dupes and duplicates == "error":
        (key, when), _ = next((k, v) for k, v in cells.items() if len(v) > 1)
        raise ValueError(
            f"{dupes} (item, timestamp) pairs appear more than once, e.g. {key!r} at "
            f"{stamp_text[when]}; pass --duplicates sum|mean|last to combine them"
        )

    times = sorted(stamp_text)
    notes = []
    if len(times) > 1:
        gaps = [b - a for a, b in zip(times, times[1:])]
        step = collections.Counter(gaps).most_common(1)[0][0]
        irregular = [g for g in gaps if not _regular(step, g)]
        if irregular and fill_gaps:
            if _MONTH[0] <= step <= _MONTH[1] or step <= dt.timedelta(0):
                raise ValueError("--fill-gaps supports fixed spacings only (minutes to weeks)")
            if any(g % step for g in irregular):
                raise ValueError(f"timestamps are not on a {step} grid; resample them first")
            grid = [times[0] + k * step for k in range((times[-1] - times[0]) // step + 1)]
            added = len(grid) - len(times)
            for t in grid:
                if t not in stamp_text:
                    stamp_text[t] = t.isoformat(sep=" ") if t.time() != dt.time() else t.date().isoformat()
            times = grid
            notes.append(f"inserted {added} empty rows to make the {step} spacing regular")
        elif irregular:
            notes.append(
                f"{len(irregular)} gaps differ from the usual spacing ({step}); the models "
                "treat rows as evenly spaced, so pass --fill-gaps or resample first"
            )

    names_out = sorted(series)
    out = []
    empty = 0
    for t in times:
        line = [stamp_text[t]]
        for key in names_out:
            v = _combine(cells.get((key, t), []), duplicates)
            empty += v is None
            line.append(_format(v))
        out.append(line)
    notes.insert(0, f"{len(rows)} rows -> {len(names_out)} series x {len(times)} timestamps"
                    f" ({empty} empty cells)" + (f"; combined {dupes} duplicates" if dupes else ""))
    return [timestamp] + names_out, out, notes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("input", help="Forecast target time series CSV ('-' for stdin)")
    p.add_argument("-o", "--output", default=None, help="wide CSV to write (default stdout)")
    p.add_argument("--schema", default=",".join(DEFAULT_SCHEMA),
                   help="column order from the Forecast schema (default: %(default)s)")
    p.add_argument("--target", default="target_value", help="target field (RETAIL: demand)")
    p.add_argument("--timestamp", default="timestamp", help="timestamp field name")
    p.add_argument("--duplicates", choices=["error", "sum", "mean", "last"], default="error")
    p.add_argument("--fill-gaps", action="store_true",
                   help="insert empty rows so the spacing is regular")
    args = p.parse_args(argv)
    try:
        if args.input == "-":
            text = sys.stdin.read()
        else:
            with open(args.input, newline="") as f:
                text = f.read()
        header, rows, notes = convert(
            csv.reader(io.StringIO(text)), args.schema.split(","), args.target,
            args.timestamp, args.duplicates, args.fill_gaps,
        )
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    finally:
        if args.output:
            out.close()
    for note in notes:
        print(note, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
