"""Stage 5: evaluate every trained model on clean (unattacked) test data.
Writes clean metrics into results/<dataset>/summary.json and
results/<dataset>/clean_summary.json (the file the experiments read).

  python scripts/03_evaluate_clean.py                          # dataset from config.yaml
  python scripts/03_evaluate_clean.py --dataset unsw_nb15
"""
import _bootstrap  # noqa: F401

import argparse

from src.config import load_config
from src.pipeline import stage_clean_eval
from src.utils import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="default: 'dataset' in config.yaml")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    stage_clean_eval(cfg, args.dataset or cfg["dataset"])


if __name__ == "__main__":
    main()
