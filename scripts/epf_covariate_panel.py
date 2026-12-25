"""Write the EPF day-ahead electricity-price panels as covariate backtest CSVs.

    python scripts/epf_covariate_panel.py [OUT_DIR] [--days N]   # default data/epf, all days
    TIMESFM3_CHRONOS_MODELS="chronos-2=amazon/chronos-2" timesfm3 backtest data/epf/de.csv \\
        --targets price --future-covariates load_fc,gen_fc --context 512 -H 24 \\
        --windows 364 --models chronos-2,starter-small --ablate-covariates

Source: ``autogluon/fev_datasets`` on the Hugging Face Hub (``epf_*``), the
Lago et al. (2021) EPF benchmark: hourly day-ahead prices plus two exogenous
series per market that are *day-ahead forecasts published before the price
auction* (load, and wind / solar / generation forecasts). That makes them
genuinely known-ahead covariates for a 24-step horizon starting at midnight,
which is exactly what ``--future-covariates`` assumes. (Requires ``pandas``
and ``huggingface_hub``, which come with the ``chronos`` extra, and
``pyarrow``, which does not: add the ``test`` or ``polymarket`` extra.)

Each market becomes ``<market>.csv`` with columns
``timestamp, price, load_fc, gen_fc``. ``fr`` is skipped by default: it
shares both covariates with ``be`` in this benchmark (pass ``--markets``).
"""

from __future__ import annotations

import argparse
import os

# market -> (load-type forecast column, second covariate column)
MARKETS = {
    "de": ("Ampirion Load Forecast", "PV+Wind Forecast"),
    "np": ("Grid load forecast", "Wind power forecast"),
    "be": ("System load forecast", "Generation forecast"),
    "fr": ("System load forecast", "Generation forecast"),
    "pjm": ("System load forecast", "Zonal COMED load foecast"),  # sic, upstream spelling
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir", nargs="?", default="data/epf")
    ap.add_argument("--markets", default="de,np,be,pjm")
    ap.add_argument("--days", type=int, default=None, help="Keep only the last N days.")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download

    os.makedirs(args.out_dir, exist_ok=True)
    for market in [m.strip() for m in args.markets.split(",") if m.strip()]:
        load_col, gen_col = MARKETS[market]
        path = hf_hub_download(
            "autogluon/fev_datasets", f"epf_{market}/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        row = pd.read_parquet(path).iloc[0]
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(row["timestamp"]).strftime("%Y-%m-%dT%H:%M:%S"),
            "price": np.asarray(row["target"], dtype=float),
            "load_fc": np.asarray(row[load_col], dtype=float),
            "gen_fc": np.asarray(row[gen_col], dtype=float),
        })
        if args.days:
            frame = frame.iloc[-24 * args.days:]
        out = os.path.join(args.out_dir, f"{market}.csv")
        frame.to_csv(out, index=False, float_format="%.6g")
        print(f"{market}: {len(frame)} hourly steps "
              f"({frame.timestamp.iloc[0]} .. {frame.timestamp.iloc[-1]}) -> {out}")


if __name__ == "__main__":
    main()
