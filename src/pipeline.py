"""Data + model pipeline: proposal stages 1-5.

  stage_preprocess   Stage 1-2  load, clean, session-split, scale; save arrays
  stage_train        Stage 3-4  train RandomForest, XGBoost, SVM, MLP
  stage_clean_eval   Stage 5    clean metrics -> results/<dataset>/summary.json
                                and clean_summary.json

The attack, defence and re-evaluation stages (6-8) are NOT here. They live in
experiments/ (run_attacks.py, run_blackbox.py, run_defense*.py, ...), which
implement the three-tier constraint model in src/schema.py and
src/constraints.py and produced every number in results/<dataset>/*.json. An
older in-pipeline version of those stages targeted a constraint model that no
longer exists and was removed rather than kept half-working.

Artifacts per dataset land in results/<dataset>/:
  processed/     scaled train/test arrays, scaler, feature names, families
  models/        trained models
  summary.json   clean metrics (read by the dashboard)
  clean_summary.json  the same clean metrics (read by experiments/)

Memory: stage_preprocess holds the full raw CICIDS2017 frame (~2.1M rows) and
needs well over 8 GB of RAM. It is normally run on Kaggle via kaggle_train.py,
which calls the same preprocess().
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch

from . import metrics as M
from .config import processed_dir, results_dir, split_assignment_path
from .data_loaders import load_dataset
from .models_classical import build_classical_models, fit_classical
from .models_neural import MLP, mlp_predict, train_mlp
from .preprocess import preprocess
from .utils import get_logger, load_json, save_json, set_seed

log = get_logger("pipeline")


# --------------------------------------------------------------------------- #
# Stage 1-2: data acquisition + preprocessing
# --------------------------------------------------------------------------- #
def stage_preprocess(cfg, dataset):
    set_seed(cfg["seed"])
    ds_cfg = cfg["datasets"][dataset]
    df = load_dataset(dataset, ds_cfg.get("path"), seed=cfg["seed"],
                      attempted=ds_cfg.get("attempted", "drop"),
                      float_dtype=ds_cfg.get("float_dtype", "float64"))

    # Session-aware split when results/<dataset>/split_assignment.parquet exists;
    # otherwise preprocess()'s time-aware / stratified split. Opt-in by presence
    # of the file, so a dataset with no assignment (e.g. synthetic) still runs.
    split_path = split_assignment_path(cfg, dataset)
    assignment = None
    if os.path.exists(split_path):
        assignment = pd.read_parquet(split_path)
        log.info("Using session-aware split from %s (%d rows).", split_path, len(assignment))
    else:
        log.info("No %s; using the default split.", split_path)

    pre = preprocess(
        df,
        test_size=cfg["split"]["test_size"],
        use_smote=cfg["preprocess"]["use_smote"],
        seed=cfg["seed"],
        split_assignment=assignment,
    )
    out = processed_dir(cfg, dataset)
    np.save(os.path.join(out, "x_train.npy"), pre.x_train)
    np.save(os.path.join(out, "x_test.npy"), pre.x_test)
    np.save(os.path.join(out, "y_train.npy"), pre.y_train)
    np.save(os.path.join(out, "y_test.npy"), pre.y_test)
    if pre.fam_test is not None:
        np.save(os.path.join(out, "attack_type_test.npy"),
                pre.fam_test.astype(object), allow_pickle=True)
    save_json(pre.feature_names, os.path.join(out, "feature_names.json"))
    joblib.dump(pre.scaler, os.path.join(out, "scaler.joblib"))
    log.info("Stage 1-2 done. Features=%d  train=%d  test=%d",
             len(pre.feature_names), len(pre.x_train), len(pre.x_test))
    return pre


# --------------------------------------------------------------------------- #
# Stage 3-4: baseline training (RF, XGBoost, SVM, MLP)
# --------------------------------------------------------------------------- #
MODEL_NAMES = ("RandomForest", "XGBoost", "SVM", "MLP")


def stage_train(cfg, dataset, only=None):
    """Train the four models, or only the ones named in `only`. Every model
    seeds itself (random_state / the torch seed set here), so a model trained
    alone equals the same model trained with the others."""
    set_seed(cfg["seed"])
    only = set(only or MODEL_NAMES)
    d = _load_processed(cfg, dataset, test=False)
    mdir = os.path.join(results_dir(cfg, dataset), "models")
    os.makedirs(mdir, exist_ok=True)

    n_pos = int((d["y_train"] == 1).sum())
    n_neg = int((d["y_train"] == 0).sum())

    classical = build_classical_models(cfg, n_pos, n_neg)
    for name, model in classical.items():
        if name not in only:
            continue
        t0 = time.time()
        fit_classical(name, model, d["x_train"], d["y_train"], cfg)
        joblib.dump(model, os.path.join(mdir, f"{name}.joblib"))
        log.info("%s trained in %.0f s", name, time.time() - t0)

    if "MLP" in only:
        t0 = time.time()
        mlp = train_mlp(d["x_train"], d["y_train"], cfg)
        torch.save(mlp.state_dict(), os.path.join(mdir, "MLP.pt"))
        save_json({"in_dim": d["x_train"].shape[1],
                   "n_classes": int(d["y_train"].max()) + 1,
                   "hidden": cfg["models"]["mlp"]["hidden"],
                   "dropout": cfg["models"]["mlp"]["dropout"]},
                  os.path.join(mdir, "MLP_arch.json"))
        log.info("MLP trained in %.0f s", time.time() - t0)
    log.info("Stage 3-4 done (%s). Models saved to %s", ", ".join(sorted(only)), mdir)


# --------------------------------------------------------------------------- #
# Stage 5: clean evaluation
# --------------------------------------------------------------------------- #
def stage_clean_eval(cfg, dataset):
    d = _load_processed(cfg, dataset, train=False)
    mdir = os.path.join(results_dir(cfg, dataset), "models")
    summary = _load_summary(cfg, dataset)
    summary["dataset"] = dataset
    summary.setdefault("clean", {})

    for name in ("RandomForest", "XGBoost", "SVM"):
        p = os.path.join(mdir, f"{name}.joblib")
        if not os.path.exists(p):
            continue
        model = joblib.load(p)
        pred = model.predict(d["x_test"])
        score = (model.predict_proba(d["x_test"])[:, 1]
                 if hasattr(model, "predict_proba") else None)
        summary["clean"][name] = M.clean_metrics(d["y_test"], pred, score)

    mlp = load_mlp(cfg, dataset)
    summary["clean"]["MLP"] = M.clean_metrics(
        d["y_test"], mlp_predict(mlp, d["x_test"]), _mlp_scores(mlp, d["x_test"]))

    _save_summary(cfg, dataset, summary)

    # clean_summary.json is the file the experiments/ drivers read (the
    # CICIDS2017 one was written by kaggle_train.py). Keep any other keys it
    # already has, such as "split".
    p = os.path.join(results_dir(cfg, dataset), "clean_summary.json")
    clean = load_json(p) if os.path.exists(p) else {}
    clean["dataset"] = dataset
    clean["clean"] = summary["clean"]
    save_json(clean, p)
    log.info("Stage 5 done. Clean accuracy: %s",
             {k: round(v["accuracy"], 4) for k, v in summary["clean"].items()})


def run_all(cfg, dataset):
    """Stages 1-5. Attacks/defences: run the drivers in experiments/."""
    log.info("===== PIPELINE START: %s =====", dataset)
    stage_preprocess(cfg, dataset)
    stage_train(cfg, dataset)
    stage_clean_eval(cfg, dataset)
    log.info("===== PIPELINE DONE: %s (stages 1-5) =====", dataset)


# ----------------------------- helpers ------------------------------------- #
def _load_processed(cfg, dataset, train=True, test=True):
    """train=False / test=False skip arrays a stage does not need (training
    never reads the test arrays, evaluation never reads the training ones)."""
    out = processed_dir(cfg, dataset)
    d = {
        "feature_names": load_json(os.path.join(out, "feature_names.json")),
        "scaler": joblib.load(os.path.join(out, "scaler.joblib")),
    }
    if train:
        d["x_train"] = np.load(os.path.join(out, "x_train.npy"))
        d["y_train"] = np.load(os.path.join(out, "y_train.npy"))
    if test:
        d["x_test"] = np.load(os.path.join(out, "x_test.npy"))
        d["y_test"] = np.load(os.path.join(out, "y_test.npy"))
    return d


def load_mlp(cfg, dataset, fname="MLP.pt"):
    mdir = os.path.join(results_dir(cfg, dataset), "models")
    arch = load_json(os.path.join(mdir, "MLP_arch.json"))
    model = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
    model.load_state_dict(torch.load(os.path.join(mdir, fname), map_location="cpu"))
    model.eval()
    return model


def _mlp_scores(mlp, x):
    mlp.eval()
    with torch.no_grad():
        logits = mlp(torch.tensor(x, dtype=torch.float32))
        return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def _load_summary(cfg, dataset):
    p = os.path.join(results_dir(cfg, dataset), "summary.json")
    return load_json(p) if os.path.exists(p) else {}


def _save_summary(cfg, dataset, summary):
    save_json(summary, os.path.join(results_dir(cfg, dataset), "summary.json"))
