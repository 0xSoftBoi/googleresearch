"""Train the bundled *starter* checkpoint that ``timesfm3 serve`` ships with.

The recipe is the one from ``notebooks/timesfm3_real_data.ipynb``: the
``small`` config (~5M parameters) pre-trained on a real corpus (ETTh1,
ETTm1, ETTm2, daily exchange rates -- ``bash data/download.sh`` fetches
them) mixed 70/30 with the synthetic generator, with calendar covariates
and role randomization.  ETTm2 is ETTh2 at 15-minute steps, so only the last
20% of ETTh2 is unseen (docs/VERIFICATION.md section 21).

``--large-corpus`` (off by default; not how the bundled checkpoint was
trained) adds the electricity, traffic and solar corpora that ``bash
data/download.sh --large`` fetches, and draws sources by points^0.5.

The result is packaged as a half-precision checkpoint with provenance
metadata so it is small enough to ship inside the repository / image.

``--architecture released`` trains the opt-in layout that follows Google's
released model instead (:mod:`timesfm3.released`), at about the same size and
within ``--max-minutes`` on a CPU.  Its recipe is :func:`train_released_starter`;
the default recipe and the bundled checkpoint are unaffected.  Score the result
with ``scripts/compare_starters.py``.

Run:  python scripts/train_starter.py [--steps 6000] [--out models/starter-small.pt]
      python scripts/train_starter.py --architecture released
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from timesfm3 import TimesFM3Config
from timesfm3.checkpoint import package_checkpoint
from timesfm3.data import (
    MixedCorpus,
    RealWindowDataset,
    SyntheticMultivariateCorpus,
    load_csv_dataset,
)
from timesfm3.data.holdout import RESERVED, training_conflicts
from timesfm3.released_train import train_released
from timesfm3.train import train


def train_released_starter(args: argparse.Namespace, sources: list) -> None:
    """Trains and packages the released-style starter.

    Differences from the default recipe, all our own choices:

    - The holdout is declared before the first step and stored in the
      checkpoint. ETTm2 is dropped because it is ETTh2 sampled every 15
      minutes, so training on it would train on ETTh2.
    - The real share is 50% rather than 70%: without ETTm2 only about half
      of the real points are left.
    - Validation windows come from the last 20% of each training series,
      which training never touches, not from the training region.
    - Windows are 20 patches (up to 8 masked) instead of 10 (up to 2).
    """
    dropped = training_conflicts(s.name for s in sources)
    sources = [s for s in sources if s.name not in dropped]
    print(f"holdout, fixed before training: {', '.join(RESERVED)}; dropped from corpus: {dropped}")
    context_patches, horizon_patches = 12, 8
    cfg = getattr(TimesFM3Config, f"released_{args.config}")()
    shape = dict(context_patches=context_patches, horizon_patches=horizon_patches)
    history: list = []
    t0 = time.time()
    train_released(
        cfg, steps=args.steps, batch_size=args.batch_size, **shape,
        dataset=MixedCorpus(
            RealWindowDataset(cfg, sources, seed=11, **shape),
            SyntheticMultivariateCorpus(cfg, seed=12, **shape),
            primary_prob=0.5, seed=13,
        ),
        val_dataset=RealWindowDataset(cfg, sources, seed=987_654, tail=True, **shape),
        val_batches=8, val_every=500, log_every=100, checkpoint_path=args.scratch,
        history=history, max_minutes=args.max_minutes,
    )
    minutes = (time.time() - t0) / 60
    best_val = min(h["val_loss"] for h in history if "val_loss" in h)
    print(f"wall time: {minutes:.1f} min, best val loss {best_val:.4f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    package_checkpoint(
        args.scratch, args.out,
        meta={
            "name": f"released-{args.config}",
            "description": (
                f"Released-style TimesFM-3 layout, {args.config} size, pre-trained on "
                f"{'/'.join(s.name for s in sources)} (50%) + synthetic corpus (50%). "
                "The layout follows Google's released code; the training objective is ours."
            ),
            "training_steps": history[-1]["step"],
            "batch_size": args.batch_size,
            **shape,
            "best_val_loss": float(best_val),
            "val_loss_definition": (
                "pinball loss of stitched horizon forecasts in units of the visible std, "
                "last 20% of each training series; not comparable with starter-small"
            ),
            "train_minutes": float(minutes),
            "corpus": [s.name for s in sources],
            "holdout": list(RESERVED),
        },
    )
    print(f"packaged checkpoint -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--config", choices=["tiny", "small"], default="small")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--architecture", choices=["alternating", "released"],
                        default="alternating")
    parser.add_argument("--max-minutes", type=float, default=55.0,
                        help="released only: lower --steps to fit this wall time (0: no limit)")
    parser.add_argument("--out", help="default: timesfm3/assets/starter-small.pt, or "
                                      "models/released-<config>.pt for --architecture released")
    parser.add_argument("--scratch", default="starter_train.pt",
                        help="where the full-precision best checkpoint is written")
    parser.add_argument("--large-corpus", action="store_true",
                        help="add electricity, traffic and solar (needs data/download.sh --large)")
    args = parser.parse_args()
    released = args.architecture == "released"
    if args.out is None:
        args.out = (f"models/released-{args.config}.pt" if released
                    else "timesfm3/assets/starter-small.pt")

    np.random.seed(0)
    torch.manual_seed(0)
    context_patches, horizon_patches = 8, 2

    sources = [
        load_csv_dataset(f"{args.data}/ETTh1.csv", "ETTh1", periods=(24, 168)),
        load_csv_dataset(f"{args.data}/ETTm1.csv", "ETTm1", periods=(96, 672)),
        load_csv_dataset(f"{args.data}/ETTm2.csv", "ETTm2", periods=(96, 672)),
        load_csv_dataset(
            f"{args.data}/exchange_rate.txt", "exchange", periods=(7,),
            skip_first_col=False,
        ),
    ]
    corpus_label, weight_power = "ETTh1/ETTm1/ETTm2/exchange-rate", 1.0
    if args.large_corpus:
        sources += [
            load_csv_dataset(
                f"{args.data}/{stem}.txt", name, periods=periods,
                skip_first_col=False, cache=True,
            )
            for stem, name, periods in [
                ("electricity", "electricity", (24, 168)),
                ("traffic", "traffic", (24, 168)),
                ("solar_AL", "solar", (144, 1008)),
            ]
        ]
        corpus_label += "/electricity/traffic/solar"
        weight_power = 0.5
    total = sum(s.values.size for s in sources)
    print(f"training corpus: {total / 1e6:.2f}M real points across {len(sources)} datasets")
    if released:
        args.max_minutes = args.max_minutes or None
        train_released_starter(args, sources)
        return

    cfg = getattr(TimesFM3Config, args.config)()
    real = RealWindowDataset(
        cfg, sources, context_patches=context_patches,
        horizon_patches=horizon_patches, seed=11, weight_power=weight_power,
    )
    synth = SyntheticMultivariateCorpus(
        cfg, context_patches=context_patches, horizon_patches=horizon_patches, seed=12
    )
    val_real = RealWindowDataset(
        cfg, sources, context_patches=context_patches,
        horizon_patches=horizon_patches, seed=987_654, weight_power=weight_power,
    )
    history: list = []
    t0 = time.time()
    train(
        cfg, steps=args.steps, batch_size=args.batch_size,
        context_patches=context_patches, horizon_patches=horizon_patches,
        dataset=MixedCorpus(real, synth, primary_prob=0.7, seed=13),
        val_dataset=val_real, checkpoint_path=args.scratch, history=history,
        log_every=200, val_every=500,
    )
    minutes = (time.time() - t0) / 60
    best_val = min(h["val_loss"] for h in history if "val_loss" in h)
    print(f"wall time: {minutes:.1f} min, best val loss {best_val:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    package_checkpoint(
        args.scratch, args.out,
        meta={
            "name": f"starter-{args.config}",
            "description": (
                "TimesFM-3 %s config pre-trained on %s "
                "(70%%) + synthetic corpus (30%%) with calendar covariates."
                % (args.config, corpus_label)
            ),
            "training_steps": args.steps,
            "batch_size": args.batch_size,
            "context_patches": context_patches,
            "horizon_patches": horizon_patches,
            "best_val_loss": float(best_val),
            "train_minutes": float(minutes),
            "corpus": [s.name for s in sources],
            "holdout": ["ETTh2 (last 20% of dates; ETTm2 covers the rest)"],
        },
    )
    print(f"packaged starter checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
