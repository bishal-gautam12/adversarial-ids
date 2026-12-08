"""Fast end-to-end smoke test on synthetic data: stages 1-5.

This is NOT a robustness experiment and does NOT exercise the constraint model
or the attacks (those are CICIDS2017-specific; tests for them are to come). It
verifies that the metric formulas are right and that preprocessing, training
and clean evaluation run end to end.

Run:  python tests/smoke_test.py
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from src import metrics as M
from src.config import load_config, results_dir
from src.pipeline import stage_clean_eval, stage_preprocess, stage_train
from src.utils import load_json


def main():
    cfg = load_config()
    cfg["models"]["svm"]["train_subsample"] = 4000
    dataset = "synthetic"

    print("\n[1/3] metric unit checks ...")
    _check_metrics()

    print("\n[2/3] preprocess + train (synthetic) ...")
    stage_preprocess(cfg, dataset)
    stage_train(cfg, dataset)

    print("\n[3/3] clean eval ...")
    stage_clean_eval(cfg, dataset)

    summary = load_json(os.path.join(results_dir(cfg, dataset), "summary.json"))
    assert set(summary["clean"]) == {"RandomForest", "XGBoost", "SVM", "MLP"}, summary["clean"].keys()
    for name, m in summary["clean"].items():
        assert m["accuracy"] > 0.8, f"{name} clean accuracy {m['accuracy']:.3f} is implausibly low"
    print("\nSMOKE TEST PASSED.")
    print("Clean accuracies:", {k: round(v["accuracy"], 3) for k, v in summary["clean"].items()})


def _check_metrics():
    y_true = np.array([1, 1, 1, 1, 0, 0])
    pred_before = np.array([1, 1, 1, 0, 0, 0])  # 3 of 4 malicious detected
    pred_after = np.array([0, 0, 1, 0, 0, 0])   # 2 of those 3 now evade
    asr = M.attack_success_rate(y_true, pred_before, pred_after)
    assert abs(asr - 2 / 3) < 1e-9, asr
    assert abs(M.robustness_score(0.8, 0.4) - 0.5) < 1e-9
    drr = M.defense_recovery_rate(acc_clean=1.0, acc_undef_attacked=0.2, acc_def_attacked=0.6)
    assert abs(drr - 0.5) < 1e-9, drr
    print("    metrics OK (ASR=2/3, R=0.5, DRR=0.5)")


if __name__ == "__main__":
    main()
