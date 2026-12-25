"""Write the Italian day-ahead zonal price panels as covariate backtest CSVs.

    python scripts/italy_covariate_panel.py [OUT_DIR]          # default data/italy, downloads ~15 MB
    python scripts/italy_covariate_panel.py --source DIR       # use local copies of the six files

Source: PefCodeBench (https://github.com/bruale/PefCodeBench, Apache-2.0), the
code and data of Brusaferri et al., Applied Energy 398 (2025) 126412, pinned to
one commit. Each file is checked against the SHA-256 in ``SOURCE_SHA256`` before
anything is written, and each output against ``PANEL_SHA256``.

Each zone becomes ``<zone>.csv`` with columns ``timestamp, price, demand_fc,
wind_fc``: hourly day-ahead price, and the zone's demand and wind forecasts.
Values are copied as the source prints them. Timestamps are the source's local
``Date`` and ``Hour``; every day has 24 rows, clock-change days included. See
``docs/VERIFICATION.md`` section 19 for what is known about when the two
forecasts were published. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import math
import os
import time
import urllib.request

COMMIT = "cf89a89239d18f02eaed279d97e7d279cb637045"
BASE_URL = f"https://raw.githubusercontent.com/bruale/PefCodeBench/{COMMIT}/data/datasets/"
FILE = "MGP_{zone}_market__2015-01-01__2019-08-31.csv"
ROWS = 40_896  # 1,704 days x 24
FIRST, LAST = dt.datetime(2015, 1, 1, 0), dt.datetime(2019, 8, 31, 23)
COLUMNS = ("timestamp", "price", "demand_fc", "wind_fc")

SOURCE_SHA256 = {
    "NORD": "e17a43c1ff6eee166d1328367bc4f2098c9485477d0e588d1ed3dd88be386c28",
    "SUD": "0af0806c1b2ba3a4e07dc385ef2b7eafb7c7d5c957f7db450063175ac81ce917",
    "SICI": "626f8af90932bb5372f2562444fb97e27d77ad06e0be0f58c51abb9327489a6e",
    "CNOR": "52e363a1fab6071b366fc772f6256341b7467e57ed3e2ef8a05c1f4440b0d3a2",
    "CSUD": "cefc63e02035c37ad012bdbf11a45e0b0561f73e1cf53f8edfba6a3b6fccf294",
    "SARD": "b40586a14c11c8ce0b024842ff1497357aa09295876ab8a01479562ed20093ac",
}

#: SHA-256 of the CSVs this script writes; the benchmark checks them too.
PANEL_SHA256: dict[str, str] = {
    "NORD": "ef071b2f1a5ccd591af0d17918a746c1dfb6c4527dc3ec38993aa63d1248c24d",
    "SUD": "7817c694333a5070b39c70c6c91d3426f21036ed1b9c613995a69b54c036e1a4",
    "SICI": "2baabbd45e217d5ffdb1406b598cdcdca5503b588efa0bef1738952b457cd5af",
    "CNOR": "7e7cfb8d770b34bbbbd5c14abc6dcfb2a479bd3e5d9cab797cf40d6ceb5d279a",
    "CSUD": "830cfde0150d5fe65f4a9a8c6fb4fb5fb183d868bcb3f7a300757fc4105d5c22",
    "SARD": "0455fd4d2cf953291b7e057e984c14eed9391f38e34f085cd58f6918d79e68bc",
}


def fetch(zone: str, source: str | None) -> bytes:
    """The zone's raw file, from ``source`` or the pinned URL, checksum verified."""
    name = FILE.format(zone=zone)
    if source:
        with open(os.path.join(source, name), "rb") as f:
            raw = f.read()
    else:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(BASE_URL + name, timeout=60) as r:
                    raw = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256[zone]:
        raise SystemExit(f"{name}: SHA-256 {digest}, expected {SOURCE_SHA256[zone]}")
    return raw


def convert(zone: str, raw: bytes) -> bytes:
    """Source file -> panel CSV; raises if the hourly grid or a value is broken."""
    names = (f"TARG__MGP_{zone}", f"FUTU__D_{zone}", f"FUTU__WIND_{zone}")
    out = io.StringIO()
    out.write(",".join(COLUMNS) + "\n")
    n = 0
    for n, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8"))), start=1):
        stamp = dt.datetime.fromisoformat(row["Date"]) + dt.timedelta(hours=int(row["Hour"]))
        if stamp != FIRST + dt.timedelta(hours=n - 1):
            raise SystemExit(f"{zone}: row {n} is {stamp}, which breaks the hourly grid")
        values = [row[c] for c in names]
        if not all(math.isfinite(float(v)) for v in values):
            raise SystemExit(f"{zone}: non-finite value at {stamp}")
        out.write(",".join([stamp.isoformat(), *values]) + "\n")
    if n != ROWS:
        raise SystemExit(f"{zone}: {n} rows, expected {ROWS}")
    return out.getvalue().encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir", nargs="?", default="data/italy")
    ap.add_argument("--source", help="Directory with local copies of the source files.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for zone in SOURCE_SHA256:
        panel = convert(zone, fetch(zone, args.source))
        digest = hashlib.sha256(panel).hexdigest()
        if digest != PANEL_SHA256[zone]:
            raise SystemExit(f"{zone}: panel SHA-256 {digest}, expected {PANEL_SHA256[zone]}")
        path = os.path.join(args.out_dir, f"{zone}.csv")
        with open(path + ".tmp", "wb") as f:
            f.write(panel)
        os.replace(path + ".tmp", path)
        print(f"{zone}: {ROWS} hourly rows ({FIRST.isoformat()} .. {LAST.isoformat()}), "
              f"sha256 {digest[:12]} -> {path}")


if __name__ == "__main__":
    main()
