"""The holdout for comparing starter checkpoints, fixed before any training.

**Italian day-ahead electricity prices** (hourly, 2015-01-01 to 2019-08-31),
zones NORD, SUD and SICI, from the authors' repository of Brusaferri et al.,
Applied Energy 398 (2025) 126412: github.com/bruale/PefCodeBench, Apache-2.0,
pinned to one commit and checked by SHA-256. The other three zones repeat
these prices most of the time, so they would add little but false confidence.
No electricity price is in the corpus of the bundled starter or of the
released-style one.

**ETTh2 is not used here.** ETTm2 is the same transformer sampled every 15
minutes: every fourth ETTm2 row equals the ETTh2 row. The bundled starter
trained on the first 80% of ETTm2, with stride 4 among others, so it has seen
that part of ETTh2. Only the last 20% is unseen, and it is not a different
series. :func:`training_conflicts` treats the two as one dataset.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import os
import urllib.request
from collections.abc import Iterable

import numpy as np

HOLDOUT_NAME = "italy-day-ahead"
ZONES = ("NORD", "SUD", "SICI")

_BASE = (
    "https://raw.githubusercontent.com/bruale/PefCodeBench/"
    "cf89a89239d18f02eaed279d97e7d279cb637045/data/datasets/"
)
_FILE = "MGP_{zone}_market__2015-01-01__2019-08-31.csv"
_SHA256 = {
    "NORD": "e17a43c1ff6eee166d1328367bc4f2098c9485477d0e588d1ed3dd88be386c28",
    "SUD": "0af0806c1b2ba3a4e07dc385ef2b7eafb7c7d5c957f7db450063175ac81ce917",
    "SICI": "626f8af90932bb5372f2562444fb97e27d77ad06e0be0f58c51abb9327489a6e",
}

#: Names that denote the same underlying series.
_SAME_SERIES = (
    frozenset({"ETTh1", "ETTm1"}),
    frozenset({"ETTh2", "ETTm2"}),
)
#: Never trained on by the released-style starter.
RESERVED = (HOLDOUT_NAME, "ETTh2")


def training_conflicts(
    corpus: Iterable[str], reserved: Iterable[str] = RESERVED
) -> list[str]:
    """Corpus names that are, or resample, a reserved dataset."""
    blocked = set(reserved)
    for group in _SAME_SERIES:
        if group & blocked:
            blocked |= group
    return sorted(set(corpus) & blocked)


@dataclasses.dataclass
class ZonePanel:
    zone: str
    price: np.ndarray  # (T,) hourly, first value at midnight
    known: np.ndarray  # (2, T) day-ahead demand and wind forecasts


def _fetch(zone: str, folder: str) -> str:
    path = os.path.join(folder, _FILE.format(zone=zone))
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        with urllib.request.urlopen(_BASE + _FILE.format(zone=zone)) as resp:  # noqa: S310
            data = resp.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != _SHA256[zone]:
        raise ValueError(f"{path} is not the pinned file (sha256 {digest}); delete it.")
    return path


def load_holdout(folder: str = "data/raw/italy") -> list[ZonePanel]:
    """Loads the three zones, downloading them on first use (~8 MB)."""
    panels = []
    for zone in ZONES:
        with open(_fetch(zone, folder), newline="") as f:
            rows = list(csv.DictReader(f))
        hours = np.array([int(r["Hour"]) for r in rows])
        if not np.array_equal(hours, np.arange(len(rows)) % 24):
            raise ValueError(f"{zone}: hours are not a complete midnight-aligned grid.")
        panels.append(ZonePanel(
            zone=zone,
            price=np.array([float(r[f"TARG__MGP_{zone}"]) for r in rows]),
            known=np.array([
                [float(r[f"FUTU__D_{zone}"]) for r in rows],
                [float(r[f"FUTU__WIND_{zone}"]) for r in rows],
            ]),
        ))
    return panels
