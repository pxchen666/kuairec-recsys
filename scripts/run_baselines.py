"""Train and evaluate the Phase 1 baselines (popularity, BPR matrix factorization).

Usage:
    uv run python scripts/run_baselines.py                      # all baselines
    uv run python scripts/run_baselines.py --models popularity  # only the ones listed

Each model is fitted on train and evaluated under two protocols:
    val        later slice of the big matrix; whole catalogue ranked, train exposures excluded
    test_full  fully-observed small matrix; only small-matrix items ranked
Results are printed and written to artifacts/phase1_results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.config import load_config
from recsys.eval.evaluate import evaluate_topk
from recsys.models.mf import MFRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["popularity", "mf_bpr"],
        choices=["popularity", "mf_bpr"],
        help="which baselines to run (default: all)",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    processed = Path(cfg["data"]["processed_dir"])
    train = pd.read_parquet(processed / "train.parquet")
    val = pd.read_parquet(processed / "val.parquet")
    test_full = pd.read_parquet(processed / "test_full.parquet")
    meta = json.loads((processed / "meta.json").read_text(encoding="utf-8"))
    n_users, n_items = meta["n_users"], meta["n_items"]

    ks = cfg["eval"]["ks"]
    batch_size = cfg["eval"]["batch_size"]
    small_items = np.sort(test_full["item_idx"].unique())
    device = get_device(args.device)
    print(f"device={device} n_users={n_users:,} n_items={n_items:,}")

    builders = {
        "popularity": lambda: PopularityRecommender(n_items),
        "mf_bpr": lambda: MFRecommender(
            n_users, n_items, device=device, seed=cfg["seed"], **cfg["mf"]
        ),
    }
    models = {name: builders[name]() for name in args.models}

    results: dict[str, dict] = {}
    for name, model in models.items():
        start = time.time()
        model.fit(train)
        fit_seconds = time.time() - start
        results[name] = {
            "fit_seconds": round(fit_seconds, 1),
            "val": evaluate_topk(model, val, ks, exclude_df=train, batch_size=batch_size),
            "test_full": evaluate_topk(
                model, test_full, ks, candidate_items=small_items, batch_size=batch_size
            ),
        }
        print(f"{name}: fitted in {fit_seconds:.1f}s")

    for protocol in ("val", "test_full"):
        table = pd.DataFrame({name: res[protocol] for name, res in results.items()}).T
        print(f"\n== {protocol} ==")
        print(table.round(4).to_string())

    out_path = Path("artifacts/phase1_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()
