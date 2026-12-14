"""Where the UNSW-NB15 baseline models make their clean-data errors.

The audit (audit_unsw.py) found that the source TTL (sttl) alone separates
the classes with 98.9% balanced accuracy: in the testbed, benign traffic
mostly has sttl 31 and attacks mostly 254 or 62. This script splits the
test set by sttl and reports, per model:

  * metrics on the whole test set, including false-alarm rate (benign flows
    flagged as attacks), which is the error the CICIDS2017 models did not make;
  * false alarms and missed attacks per sttl value;
  * metrics on the "mixed-TTL" slice (sttl values where both classes occur in
    training), the only part of the test set where the TTL does not decide,
    with the slice's own ROC-AUC: a high AUC with many false alarms means the
    scores still rank the flows well and the threshold is the problem (the
    class weights, about 22:1 for attacks, push borderline flows to "attack");
    a low AUC means the features cannot separate the slice;
  * how much of each tree model's importance sits on sttl, dttl and
    ct_state_ttl (ct_state_ttl is computed from the TTLs).

Reads results/unsw_nb15/{processed,models}; writes
results/unsw_nb15/clean_breakdown.json. About 6 min (the SVM dominates).
"""
import _bootstrap  # noqa: F401

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.models_neural import mlp_predict
from src.pipeline import load_mlp
from src.utils import save_json

DS = "unsw_nb15"
R = f"results/{DS}"
P = f"{R}/processed"
TTL = ("sttl", "dttl", "ct_state_ttl")
MIN_MINORITY = 0.01   # a TTL value is "mixed" if its rarer class is >= 1% of its training rows


def metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    return {"n": int(len(y)), "attacks": tp + fn, "benign": tn + fp,
            "accuracy": (tp + tn) / max(len(y), 1),
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "false_alarm_rate": fp / max(fp + tn, 1),
            "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "false_alarms": fp, "missed": fn}


def raw_column(x, names, sc, col):
    j = names.index(col)
    return np.rint(np.asarray(x[:, j], dtype=np.float64) * sc.data_range_[j] + sc.data_min_[j])


def main():
    t0 = time.time()
    cfg = load_config()
    names = json.load(open(f"{P}/feature_names.json"))
    sc = joblib.load(f"{P}/scaler.joblib")
    x = np.load(f"{P}/x_test.npy"); y = np.load(f"{P}/y_test.npy")
    sttl = raw_column(x, names, sc, "sttl")

    # mixed TTL values, decided on the TRAINING split
    xtr = np.load(f"{P}/x_train.npy", mmap_mode="r"); ytr = np.load(f"{P}/y_train.npy")
    tab = pd.crosstab(raw_column(xtr, names, sc, "sttl"), ytr)
    tab.columns = ["benign", "attack"]
    share = tab.min(axis=1) / tab.sum(axis=1)
    mixed = sorted(int(v) for v in share.index[share >= MIN_MINORITY])
    in_mixed = np.isin(sttl, mixed)
    train_by_sttl = {int(v): {"benign": int(r.benign), "attack": int(r.attack)}
                     for v, r in tab.sort_values("attack", ascending=False).head(12).iterrows()}
    del xtr

    # predictions on the whole test set (as in clean_summary.json); attack
    # scores only on the mixed slice, for its ROC-AUC
    preds, slice_scores = {}, {}
    xs = x[in_mixed]
    for name in ("RandomForest", "XGBoost", "SVM"):
        p = f"{R}/models/{name}.joblib"
        if os.path.exists(p):
            model = joblib.load(p)
            preds[name] = model.predict(x)
            slice_scores[name] = model.predict_proba(xs)[:, 1]
            del model
    mlp = load_mlp(cfg, DS)
    preds["MLP"] = mlp_predict(mlp, x)
    with torch.no_grad():
        slice_scores["MLP"] = torch.softmax(mlp(torch.tensor(xs, dtype=torch.float32)), 1)[:, 1].numpy()

    out = {"dataset": DS, "mixed_ttl_rule": f"sttl values whose rarer class is >= {MIN_MINORITY:.0%} "
                                            "of their training rows",
           "mixed_sttl_values": mixed,
           "train_rows_by_sttl": train_by_sttl,
           "test_rows_in_mixed_slice": {"n": int(in_mixed.sum()),
                                        "attacks": int((in_mixed & (y == 1)).sum()),
                                        "attack_share_of_all_test_attacks":
                                            float((in_mixed & (y == 1)).sum() / (y == 1).sum())},
           "models": {}}
    top_vals = pd.Series(sttl).value_counts().index[:8]
    for name, p in preds.items():
        by = {}
        for v in top_vals:
            m = sttl == v
            by[str(int(v))] = {"benign": int((m & (y == 0)).sum()), "attacks": int((m & (y == 1)).sum()),
                               "false_alarms": int((m & (y == 0) & (p == 1)).sum()),
                               "missed": int((m & (y == 1) & (p == 0)).sum())}
        fa = (y == 0) & (p == 1)
        sl = metrics(y[in_mixed], p[in_mixed])
        sl["roc_auc"] = float(roc_auc_score(y[in_mixed], slice_scores[name]))
        out["models"][name] = {
            "all": metrics(y, p),
            "mixed_ttl_slice": sl,
            "rest": metrics(y[~in_mixed], p[~in_mixed]),
            "false_alarms_in_mixed_slice": float(fa[in_mixed].sum() / max(fa.sum(), 1)),
            "by_sttl": by,
        }
    for name in ("RandomForest", "XGBoost"):
        p = f"{R}/models/{name}.joblib"
        if name in preds:
            imp = joblib.load(p).feature_importances_
            o = np.argsort(-imp)
            out["models"][name]["importance_top10"] = {names[i]: float(imp[i]) for i in o[:10]}
            out["models"][name]["importance_ttl_share"] = float(sum(imp[names.index(c)] for c in TTL))

    save_json(out, f"{R}/clean_breakdown.json")
    print(f"mixed sttl values: {mixed}; slice has {out['test_rows_in_mixed_slice']}")
    print("model         all: acc   recall  FAR      | mixed slice: acc   recall  FAR     bal.acc  AUC    | FA in slice")
    for name, m in out["models"].items():
        a, s = m["all"], m["mixed_ttl_slice"]
        print(f"{name:12s}  {a['accuracy']:.4f}  {a['recall']:.4f}  {a['false_alarm_rate']:.5f} | "
              f"{s['accuracy']:.4f}  {s['recall']:.4f}  {s['false_alarm_rate']:.4f}  "
              f"{s['balanced_accuracy']:.4f}  {s['roc_auc']:.4f} | {m['false_alarms_in_mixed_slice']:.3f}")
    for name in ("RandomForest", "XGBoost"):
        if "importance_ttl_share" in out["models"].get(name, {}):
            print(f"{name} TTL importance share: {out['models'][name]['importance_ttl_share']:.3f}")
    print(f"written {R}/clean_breakdown.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
