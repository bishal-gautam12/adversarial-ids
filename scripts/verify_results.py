"""Verify the numbers in results/<dataset>/summary.json (the dashboard's input).

    python scripts/verify_results.py              # all checks (~5 min: SVM predicts slowly)
    python scripts/verify_results.py --fast       # skip re-predicting with the models

Three independent levels; each prints PASS/FAIL per item and the script exits
non-zero if anything fails.

  1. Internal consistency of every confusion matrix:
       total = number of test rows; row sums = the real class counts in y_test;
       accuracy / precision / recall / F1 recomputed from the four cells equal
       the stored values.
  2. Independent recomputation (skipped with --fast): load each saved model,
     predict x_test again, rebuild the confusion matrix, metrics and ROC-AUC,
     and compare with the stored ones.
  3. Traceability: every attack_results value equals the value at the source
     file/key its row names; every robustness_table row's accuracies and DRR
     recompute from the recorded counts.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import os
import re
import sys

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.config import load_config, processed_dir, results_dir

TOL = 1e-9
FAILS = []


def check(ok, label, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------------- #
def level1(summary, y):
    print("\n[1] confusion-matrix internal consistency")
    n, n_ben, n_att = len(y), int((y == 0).sum()), int((y == 1).sum())
    print(f"      test set: {n:,} rows = {n_ben:,} benign + {n_att:,} attack")
    for model, m in summary["clean_metrics"].items():
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        check(tn + fp + fn + tp == n, f"{model}: matrix total == test rows", f"{tn + fp + fn + tp:,}")
        check(tn + fp == n_ben and fn + tp == n_att, f"{model}: row sums == class counts")
        acc = (tn + tp) / n
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        for name, val in (("accuracy", acc), ("precision", prec), ("recall", rec), ("f1", f1)):
            check(close(val, m[name]), f"{model}: {name} follows from the matrix",
                  f"{m[name]:.6f}")


# --------------------------------------------------------------------------- #
def level2(summary, cfg, dataset, x, y):
    print("\n[2] independent recomputation from the saved models")
    import torch
    from src.models_neural import MLP

    mdir = os.path.join(results_dir(cfg, dataset), "models")
    for model, m in summary["clean_metrics"].items():
        if model == "MLP":
            arch = json.load(open(os.path.join(mdir, "MLP_arch.json")))
            net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
            net.load_state_dict(torch.load(os.path.join(mdir, "MLP.pt"), map_location="cpu"))
            net.eval()
            with torch.no_grad():
                prob = torch.softmax(net(torch.tensor(x, dtype=torch.float32)), 1)[:, 1].numpy()
            pred = (prob >= 0.5).astype(int)
        else:
            est = joblib.load(os.path.join(mdir, f"{model}.joblib"))
            pred = est.predict(x)
            prob = est.predict_proba(x)[:, 1]
        cm = confusion_matrix(y, pred).tolist()
        check(cm == m["confusion_matrix"], f"{model}: confusion matrix reproduced",
              f"{cm}" if cm != m["confusion_matrix"] else "")
        for name, fn in (("accuracy", accuracy_score), ("precision", precision_score),
                         ("recall", recall_score), ("f1", f1_score)):
            check(close(fn(y, pred), m[name]), f"{model}: {name} reproduced")
        auc = roc_auc_score(y, prob)
        # ROC-AUC depends on score ties/float order; allow a tiny tolerance.
        check(close(auc, m.get("roc_auc"), 1e-6), f"{model}: roc_auc reproduced",
              f"{auc:.8f} vs {m.get('roc_auc')}")


# --------------------------------------------------------------------------- #
def _get(rdir, source):
    """Resolve 'file.json:a.b.c' (keys may contain dots, e.g. k1.5)."""
    fname, path = source.split(":", 1)
    node = json.load(open(os.path.join(rdir, fname)))
    while path:
        for key in sorted(node, key=len, reverse=True):     # longest key first
            if path == key or path.startswith(key + "."):
                node, path = node[key], path[len(key) + 1:]
                break
        else:
            raise KeyError(f"{source}: cannot resolve '{path}'")
    return node


def _expand(source):
    """'f.json:a.{x,y}.b' -> ['f.json:a.x.b', 'f.json:a.y.b']"""
    m = re.search(r"\{([^}]*)\}", source)
    if not m:
        return [source]
    return [source[:m.start()] + opt + source[m.end():] for opt in m.group(1).split(",")]


# UNSW-NB15's attacker_checks.json names the attacker model in the record key
# (PGD_increase_k1.5, ttl+random_both_k5.0) instead of inside the record.
UNSW_ATTACKER_KEYS = {("both", ""): "both directions",
                      ("increase", ""): "add-only (= increase-only)",
                      ("both", "ttl+"): "both directions + TTL choice",
                      ("increase", "ttl+"): "add-only + TTL choice"}


def _sim_identity(row, rec):
    """(attacker model, k) the source record stands for, read from the record
    itself or, for UNSW-NB15, from its key; also checks the key's attack/model."""
    if "attacker_model" in rec:
        return rec["attacker_model"], rec["k"]
    m = re.search(r"(?:whitebox_mlp\.(PGD|FGSM)_|results\.(\w+)\.original\.(ttl\+)?random_)"
                  r"(both|increase)_k([\d.]+)$", row["source"])
    if not m:
        return None
    atk, model, ttl, mode, k = m.groups()
    if (atk or "Random search") != row["attack"] or (model or "MLP") != row["model"]:
        return None
    return UNSW_ATTACKER_KEYS[(mode, ttl or "")], float(k)


def level3(summary, rdir):
    print("\n[3] traceability of attack, defence and simulation rows")
    bad = 0
    for r in summary["attack_results"]:
        rec = _get(rdir, r["source"])
        stored = rec["overall"]["asr"] if "overall" in rec else rec["asr"]
        ok = close(stored, r["valid_attack_success"]) or (
            stored != stored and r["valid_attack_success"] is None)       # NaN -> null
        if "raw_evasion" in rec:
            ok &= close(rec["raw_evasion"], r["raw_attack_success"])
        cnt = rec["overall"] if "overall" in rec else rec
        if r.get("n_detected") is not None:
            ok &= cnt["evaded"] == r["n_evaded"] and cnt["denominator"] == r["n_detected"]
            lo, hi = r["asr_ci95"]
            ok &= lo - 1e-12 <= cnt["evaded"] / cnt["denominator"] <= hi + 1e-12
        if not ok:
            bad += 1
            print(f"        mismatch: {r['model']} {r['attack']} <- {r['source']}")
    check(bad == 0, f"{len(summary['attack_results'])} attack rows equal their sources",
          f"{bad} mismatches" if bad else "")

    bad = 0
    for r in summary["robustness_table"]:
        und, dfd = (_get(rdir, s) for s in _expand(r["source"]))
        n = r["n_attacked"]
        clean = und["denominator"] / n
        ua = (und["denominator"] - und["evaded"]) / n
        da = (dfd["denominator"] - dfd["evaded"]) / n
        ok = (close(clean, r["clean_metric_accuracy"]) and close(ua, r["undefended_attacked_accuracy"])
              and close(da, r["defended_attacked_accuracy"])
              and close(und["asr"], r["undefended_asr"]) and close(dfd["asr"], r["defended_asr"]))
        # ASR itself must equal evaded / denominator in the source.
        ok &= close(und["asr"], und["evaded"] / und["denominator"])
        ok &= close(dfd["asr"], dfd["evaded"] / dfd["denominator"])
        for key, rec in (("undefended_asr_ci95", und), ("defended_asr_ci95", dfd)):
            lo, hi = r[key]
            ok &= lo - 1e-12 <= rec["asr"] <= hi + 1e-12
        if r["defense_recovery_rate"] is not None:
            ok &= close((da - ua) / (clean - ua), r["defense_recovery_rate"])
        if not ok:
            bad += 1
            print(f"        mismatch: {r['model']} {r['attack']} <- {r['source']}")
    check(bad == 0, f"{len(summary['robustness_table'])} defence rows recompute from recorded counts",
          f"{bad} mismatches" if bad else "")

    sim = summary.get("attacker_simulation")
    if sim:
        bad = 0
        for r in sim["rows"]:
            rec = _get(rdir, r["source"])
            o = rec.get("overall", rec)             # CICIDS2017 nests the counts; UNSW-NB15 does not
            ok = (close(o["asr"], r["asr"]) and o["evaded"] == r["n_evaded"]
                  and o["denominator"] == r["n_detected"]
                  and close(o["asr"], o["evaded"] / o["denominator"]))
            for split, col in (("novel", "asr_novel"), ("memorised", "asr_memorised")):
                ok &= close(rec[split]["asr"], r[col]) if split in rec else r[col] is None
            ok &= (r["attacker_model"], r["budget_k"]) == _sim_identity(r, rec)
            lo, hi = r["asr_ci95"]
            ok &= lo <= r["asr"] <= hi
            for f, pf in r["per_family"].items():
                fam = rec["per_family"][f]
                if isinstance(fam, list):           # [evaded, detected before the attack]
                    ok &= fam == [pf["evaded"], pf["detected"]] and (
                        close(fam[0] / fam[1], pf["asr"]) if fam[1] else pf["asr"] is None)
                else:
                    ok &= close(fam["asr"], pf["asr"])
            if not ok:
                bad += 1
                print(f"        mismatch: {r['attack']} {r['attacker_model']} k={r['budget_k']} <- {r['source']}")
        check(bad == 0, f"{len(sim['rows'])} simulation rows equal their sources",
              f"{bad} mismatches" if bad else "")
        # the standard attacker model must agree with the main attack rows: white-box
        # rows with attack_summary.json, random-search rows with the random-search rows
        main = {r["source"].split("results.")[1]: r["valid_attack_success"]
                for r in summary["attack_results"] if r["source"].startswith("attack_summary.json")}
        rand = {(r["model"], r["budget_k"]): r["valid_attack_success"]
                for r in summary["attack_results"] if r["attack"].startswith("random_search")}
        bad = 0
        for r in sim["rows"]:
            if r["attacker_model"] == "both directions":
                ref = (rand.get((r["model"], r["budget_k"])) if r["attack"] == "Random search"
                       else main.get(f"{r['attack']}_consistent_k{r['budget_k']}"))
                if ref is None or not close(ref, r["asr"]):
                    bad += 1
        n_std = sum(r["attacker_model"] == "both directions" for r in sim["rows"])
        check(bad == 0, f"{n_std} standard-budget simulation rows equal the main attack rows",
              f"{bad} mismatches" if bad else "")

    sv = summary.get("svm_seed_variation")
    if sv:
        bad = 0
        asr = {}
        for r in sv["rows"]:
            rec = _get(rdir, r["source"])
            ok = (close(rec["asr"], r["asr"]) and rec["evaded"] == r["n_evaded"]
                  and rec["denominator"] == r["n_detected"]
                  and close(rec["asr"], rec["evaded"] / rec["denominator"]))
            lo, hi = r["asr_ci95"]
            ok &= lo - 1e-12 <= r["asr"] <= hi + 1e-12
            if not ok:
                bad += 1
                print(f"        mismatch: seed {r['seed']} {r['variant']} {r['attack']} k={r['budget_k']} <- {r['source']}")
            asr[(r["seed"], r["variant"], r["attack"], r["budget_k"])] = r["asr"]
        check(bad == 0, f"{len(sv['rows'])} SVM seed rows equal their source runs",
              f"{bad} mismatches" if bad else "")
        # the original model is shared, so it must score identically in every run
        seeds = sorted({r["seed"] for r in sv["rows"]})
        diff = [k for k, v in asr.items() if k[1] == "original"
                and not close(v, asr[(seeds[0], "original", k[2], k[3])])]
        check(not diff, f"original SVM identical across {len(seeds)} seed runs",
              f"{len(diff)} differences" if diff else "")
        # effects recompute from the rows
        bad = 0
        for e in sv["effects"]:
            var = e["comparison"].split(" ")[0]
            for s, pts in e["points_by_seed"].items():
                want = 100 * (asr[(int(s), var, e["attack"], e["budget_k"])]
                              - asr[(int(s), "original", e["attack"], e["budget_k"])])
                bad += not close(want, pts)
        check(bad == 0, f"{len(sv['effects'])} SVM seed effects recompute from the rows",
              f"{bad} mismatches" if bad else "")

    tv = summary.get("tree_mlp_seed_variation")
    if tv:
        bad = 0
        asr = {}
        for r in tv["rows"]:
            rec = _get(rdir, r["source"])
            ok = (close(rec["asr"], r["asr"]) and rec["evaded"] == r["n_evaded"]
                  and rec["denominator"] == r["n_detected"]
                  and close(rec["asr"], rec["evaded"] / rec["denominator"]))
            lo, hi = r["asr_ci95"]
            ok &= lo - 1e-12 <= r["asr"] <= hi + 1e-12
            if not ok:
                bad += 1
                print(f"        mismatch: {r['model']} seed {r['seed']} {r['variant']} {r['attack']} "
                      f"k={r['budget_k']} <- {r['source']}")
            asr[(r["model"], r["seed"], r["variant"], r["attack"], r["budget_k"])] = r["asr"]
        check(bad == 0, f"{len(tv['rows'])} tree/MLP seed rows equal their source runs",
              f"{bad} mismatches" if bad else "")
        # each original model is shared by its runs, so it must score identically
        for model in sorted({r["model"] for r in tv["rows"]}):
            seeds = sorted({k[1] for k in asr if k[0] == model})
            diff = [k for k, v in asr.items() if k[0] == model and k[2] == "original"
                    and not close(v, asr[(model, seeds[0], "original", k[3], k[4])])]
            check(not diff, f"original {model} identical across {len(seeds)} seed runs",
                  f"{len(diff)} differences" if diff else "")
        # effects and control shares recompute from the rows
        bad = 0
        for e in tv["effects"]:
            var = e["comparison"].split(" ")[0]
            pts = []
            for s, p in e["points_by_seed"].items():
                want = 100 * (asr[(e["model"], int(s), var, e["attack"], e["budget_k"])]
                              - asr[(e["model"], int(s), "original", e["attack"], e["budget_k"])])
                bad += not close(want, p)
                pts.append(want)
            same = all(x > 0 for x in pts) or all(x < 0 for x in pts)
            bad += same != e["same_sign"] or (same and min(abs(x) for x in pts) >= 3.0) != e["consistent"]
        for c in tv["control_share"]:
            for s, share in c["share_by_seed"].items():
                o, ctl, h = (asr[(c["model"], int(s), v, c["attack"], c["budget_k"])]
                             for v in ("original", "control", "hardened"))
                want = (o - ctl) / (o - h) if 100 * (o - h) >= 3.0 else None
                bad += not close(want, share)
        check(bad == 0, f"{len(tv['effects'])} tree/MLP seed effects and "
              f"{len(tv['control_share'])} control shares recompute from the rows",
              f"{bad} mismatches" if bad else "")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--fast", action="store_true", help="skip level 2 (re-predicting)")
    args = ap.parse_args()

    cfg = load_config()
    rdir = results_dir(cfg, args.dataset)
    proc = processed_dir(cfg, args.dataset)
    summary = json.load(open(os.path.join(rdir, "summary.json")))
    x = np.load(os.path.join(proc, "x_test.npy"))
    y = np.load(os.path.join(proc, "y_test.npy"))

    level1(summary, y)
    if not args.fast:
        level2(summary, cfg, args.dataset, x, y)
    level3(summary, rdir)

    print(f"\n{'ALL CHECKS PASSED' if not FAILS else f'{len(FAILS)} CHECK(S) FAILED'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
