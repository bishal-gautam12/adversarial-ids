"""Stage 4: train the baseline detectors (Random Forest, XGBoost, SVM, MLP)
on the processed training data and save them.

  python scripts/02_train_baseline.py                          # dataset from config.yaml
  python scripts/02_train_baseline.py --dataset unsw_nb15
  python scripts/02_train_baseline.py --dataset unsw_nb15 --only SVM

Each model seeds itself from config.yaml (the trees and the SVM subsample by
random_state, the MLP by the torch seed set at the start), so training one
model with --only gives the same model as training all four together.
"""
import _bootstrap  # noqa: F401

import argparse

from src.config import load_config
from src.pipeline import MODEL_NAMES, stage_train
from src.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="default: 'dataset' in config.yaml")
    ap.add_argument("--only", nargs="+", choices=MODEL_NAMES, default=None,
                    help="train only these models (default: all four)")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    stage_train(cfg, args.dataset or cfg["dataset"], only=args.only)


if __name__ == "__main__":
    main()
