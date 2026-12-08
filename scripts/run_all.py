"""Run proposal stages 1-5 (preprocess, train, clean evaluation) for the
dataset set in config.yaml.

Stages 6-8 (attacks, defences, re-evaluation) are the drivers in
experiments/; see README.md for their order. Cross-dataset validation
(UNSW-NB15) is not supported yet: the constraint model in src/schema.py is
CICIDS2017-specific.

Memory: stage 1-2 needs well over 8 GB of RAM on the full CICIDS2017 data; on a
smaller machine run kaggle_train.py on Kaggle instead (same preprocess code).
"""
import _bootstrap  # noqa: F401

from src.config import load_config
from src.pipeline import run_all
from src.utils import set_seed


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    run_all(cfg, cfg["dataset"])
    print("\nStages 1-5 complete. Next:")
    print("    python scripts/build_eval_artifacts.py --write")
    print("    then the experiments/ drivers (see README.md)")


if __name__ == "__main__":
    main()
