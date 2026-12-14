"""
Compare the recorded CICIDS2017 and UNSW-NB15 results side by side.

    python experiments/compare_datasets.py            # write comparison.json
    python experiments/compare_datasets.py --check    # exit 1 if it is out of date

Runs no model and no attack. It reads result files the experiments already
wrote (results/cicids2017/*.json, results/unsw_nb15/*.json) and writes
results/cross_dataset/comparison.json. Every number carries a `source`,
"<dataset>/<file>:<key path>", naming where it was recorded.

Derived quantities (the only things computed here)
  ci95          Wilson 95% interval from evaded / denominator.
  diff_points   UNSW-NB15 minus CICIDS2017, in percentage points.
  diff_ci95     Newcombe's hybrid score interval for that difference (his
                method 10, built from the two Wilson intervals). Like ci95 it
                covers evaluation-sample noise only: not training-seed noise,
                and not the fact that the two datasets differ in everything
                else (traffic, features, split, base rate).
  verdict       "higher on UNSW-NB15" or "higher on CICIDS2017" when diff_ci95
                excludes 0, else "no clear difference".
  false_alarms  for CICIDS2017 controls and hardened trees, whose files record
                only accuracy and recall on the full test set:
                round((1 - accuracy) * N - (1 - recall) * P), N and P from the
                original model's confusion matrix (clean_summary.json). The
                same formula reproduces the recorded counts of the originals.
  ranking       models ordered from most to least evaded, per dataset.

Comparability (`comparable` on every row)
  same protocol        same script, settings and sampling rule on both
                       datasets; only the data and the models differ.
  same protocol, lower bounds
                       same as above, but random search at k = 5 and 20 with
                       the step that practically never raises a feature to
                       x*k (report Section 10.9). Both values are lower bounds,
                       so their difference is not an estimate of the true gap.
  different protocol   the experiments differ beyond the data; `note` says how.

Sections: setup, clean, whitebox_mlp, transfer, query_vs_oracle, random_search,
ranking, shortcut_ablation, attacker_models, tree_defence, one_dataset_only,
headlines.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import json
import math
import os
import sys

DS = ("cicids2017", "unsw_nb15")
NAME = {"cicids2017": "CICIDS2017", "unsw_nb15": "UNSW-NB15"}
OUT_DIR = "results/cross_dataset"
OUT = os.path.join(OUT_DIR, "comparison.json")
TREES = ("RandomForest", "XGBoost")
KS = ("1.5", "5.0", "20.0")

_cache = {}


def load(ds, name):
    key = (ds, name)
    if key not in _cache:
        with open(f"results/{ds}/{name}.json", encoding="utf-8") as f:
            _cache[key] = json.load(f)
    return _cache[key]


def get(ds, name, *path):
    """Value at path in results/<ds>/<name>.json, and its source string."""
    o = load(ds, name)
    for p in path:
        o = o[p]
    return o, f"{ds}/{name}.json:" + ".".join(str(p) for p in path)


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(evaded, n, source, **extra):
    r = {"asr": evaded / n if n else None, "evaded": evaded, "denominator": n,
         "ci95": wilson(evaded, n), "source": source}
    r.update(extra)
    return r


def rec(ds, name, *path, **extra):
    """A recorded {asr, evaded, denominator} record, re-checked and with ci95."""
    o, src = get(ds, name, *path)
    if "overall" in o:
        o, src = o["overall"], src + ".overall"
    e, n = o["evaded"], o["denominator"]
    assert abs(o["asr"] - e / n) < 1e-9, (src, o["asr"], e, n)
    return rate(e, n, src, **extra)


def newcombe(a, b):
    """Interval for p_b - p_a (method 10), from the two Wilson intervals."""
    pa, pb = a["asr"], b["asr"]
    la, ua = a["ci95"]
    lb, ub = b["ci95"]
    d = pb - pa
    lo = d - math.sqrt((pb - lb) ** 2 + (ua - pa) ** 2)
    hi = d + math.sqrt((ub - pb) ** 2 + (pa - la) ** 2)
    return [lo, hi]


def pair(item, cic, unsw, comparable, note=None, **keys):
    """One comparison row: CICIDS2017 value, UNSW-NB15 value, difference."""
    row = dict(keys)
    row["item"] = item
    row["cicids2017"] = cic
    row["unsw_nb15"] = unsw
    if (isinstance(cic, dict) and isinstance(unsw, dict)
            and cic.get("ci95") and unsw.get("ci95")):
        row["diff_points"] = 100 * (unsw["asr"] - cic["asr"])
        lo, hi = newcombe(cic, unsw)
        row["diff_ci95_points"] = [100 * lo, 100 * hi]
        row["verdict"] = ("higher on UNSW-NB15" if lo > 0 else
                          "higher on CICIDS2017" if hi < 0 else "no clear difference")
    row["comparable"] = comparable
    if note:
        row["note"] = note
    return row


def kkey(k):
    return "kNone" if k is None else f"k{float(k)}"


# --------------------------------------------------------------------------
# setup: what the two datasets and the shared protocol look like
# --------------------------------------------------------------------------
def cm(ds, model="RandomForest"):
    (tn, fp), (fn, tp) = get(ds, "clean_summary", "clean", model, "confusion_matrix")[0]
    return tn, fp, fn, tp


def setup():
    rows = []
    for ds in DS:
        tn, fp, fn, tp = cm(ds)
        n_test = tn + fp + fn + tp
        attacks = fn + tp
        a = load(ds, "attack_summary")["config"]
        if ds == "cicids2017":
            n_feat, fsrc = get(ds, "manifest", "n_features")
            n_train, tsrc = get(ds, "manifest", "n_train")
            split = "session-aware stratified split, 20% of each family's sessions in test"
            families = len(get(ds, "split_report", "counts", "test")[0]) - 1
        else:
            kept, fsrc = get(ds, "ttl_ablation", "config", "n_features_kept", "no_ttl")
            n_feat = kept + len(load(ds, "ttl_ablation")["config"]["dropped"]["no_ttl"])
            fsrc += " + config.dropped.no_ttl"
            n_train, tsrc = get(ds, "split_report", "after_dedup", "train", "rows")
            split = ("time split: the last 30% of each capture period in test; "
                     "test rows identical to a training row dropped")
            families = len(get(ds, "split_report", "after_dedup", "test", "per_category")[0]) - 1
        rows.append({
            "dataset": ds,
            "train_rows": n_train, "train_rows_source": tsrc,
            "test_rows": n_test, "test_attacks": attacks, "test_attack_share": attacks / n_test,
            "test_counts_source": f"{ds}/clean_summary.json:clean.RandomForest.confusion_matrix",
            "attack_families": families,
            "n_features": n_feat, "n_features_source": fsrc,
            "tier_a": a["tier_a"], "n_tier_a": len(a["tier_a"]),
            "n_tier_b": len(a["tier_b"]),
            "tier_source": f"{ds}/attack_summary.json:config.tier_a / tier_b",
            "split": split,
            "whitebox_sample": a["n_samples"],
            "budgets_k": a["k_values"],
        })
    return rows


# --------------------------------------------------------------------------
# clean detection
# --------------------------------------------------------------------------
def clean():
    rows = []
    for m in ("RandomForest", "XGBoost", "SVM", "MLP"):
        vals = {}
        for ds in DS:
            c, src = get(ds, "clean_summary", "clean", m)
            (tn, fp), (fn, tp) = c["confusion_matrix"]
            vals[ds] = {"accuracy": c["accuracy"], "precision": c["precision"],
                        "recall": c["recall"], "f1": c["f1"], "roc_auc": c.get("roc_auc"),
                        "false_alarms": fp, "false_alarm_rate": fp / (fp + tn),
                        "missed": fn, "source": src}
        rows.append(pair("clean detection", vals["cicids2017"], vals["unsw_nb15"],
                         "different protocol",
                         "same model settings, different split rule and attack share "
                         "(precision and F1 depend on the attack share; false-alarm "
                         "rate and recall do not)", model=m))
    return rows


# --------------------------------------------------------------------------
# white-box attacks on the MLP: naive versus consistent
# --------------------------------------------------------------------------
def whitebox():
    rows = []
    for atk in ("FGSM", "PGD", "JSMA"):
        for k in (None, 1.5, 2.0, 5.0, 20.0):
            vals = {}
            for ds in DS:
                naive = load(ds, "attack_summary")["results"][f"{atk}_naive_{kkey(k)}"]
                cons = rec(ds, "attack_summary", "results", f"{atk}_consistent_{kkey(k)}")
                src = f"{ds}/attack_summary.json:results.{atk}_naive_{kkey(k)}"
                cons["naive_raw_evasion"] = naive["raw_evasion"]
                cons["naive_valid_fraction"] = naive["valid_fraction"]
                cons["naive_valid_asr"] = naive["overall"]["asr"]
                cons["naive_source"] = src
                cons["consistent_valid_fraction"] = load(ds, "attack_summary")["results"][
                    f"{atk}_consistent_{kkey(k)}"]["valid_fraction"]
                vals[ds] = cons
            rows.append(pair("white-box attack on the MLP (consistent; asr counts valid flows only)",
                             vals["cicids2017"], vals["unsw_nb15"], "same protocol",
                             attack=atk, k=k))
    return rows


# --------------------------------------------------------------------------
# transfer from the MLP, query-based attacks, random-search oracle
# --------------------------------------------------------------------------
def transfer():
    rows = []
    for m in ("RandomForest", "XGBoost", "SVM"):
        for k in (1.5, 20.0):
            for kind in ("naive", "consistent"):
                v = {ds: rec(ds, "blackbox_summary", "transfer", f"{m}_{kind}_k{k}") for ds in DS}
                rows.append(pair("PGD transferred from the MLP", v["cicids2017"], v["unsw_nb15"],
                                 "same protocol", model=m, k=k, variant=kind))
    return rows


def query_vs_oracle():
    for ds in DS:   # the rows below are labelled k = 1.5 and 200 flows
        b, o = load(ds, "blackbox_summary")["config"], load(ds, "feasible_box_oracle")["config"]
        assert (b["k_main"], b["n_query"], o["k"], o["n_samples"]) == (1.5, 200, 1.5, 200), ds
    rows = []
    for m in ("RandomForest", "XGBoost", "SVM", "MLP"):
        for name, path in (("HopSkipJump, unseeded", ("query_based", f"HopSkipJump_{m}_unseeded")),
                           ("HopSkipJump, seeded", ("query_based", f"HopSkipJump_{m}_seeded")),
                           ("ZOO", ("query_based", f"ZOO_{m}")),
                           ("random-search oracle", None)):
            if m == "MLP" and path:
                continue           # query attacks were run on the trees and the SVM only
            v = {}
            for ds in DS:
                if path:
                    v[ds] = rec(ds, "blackbox_summary", *path)
                else:
                    o, src = get(ds, "feasible_box_oracle", "results", m)
                    v[ds] = rate(o["n_found"], o["n_detected"], src + ".n_found / n_detected")
                    assert abs(o["oracle_asr"] - o["n_found"] / o["n_detected"]) < 1e-9
            rows.append(pair("query-based attacks and the random-search oracle, k = 1.5, 200 flows",
                             v["cicids2017"], v["unsw_nb15"], "same protocol",
                             model=m, attack=name, k=1.5))
    # the query attacks and the oracle count the same detected flows
    for ds in DS:
        for m in ("RandomForest", "XGBoost", "SVM"):
            q = load(ds, "blackbox_summary")["query_based"][f"ZOO_{m}"]["denominator"]
            o = load(ds, "feasible_box_oracle")["results"][m]["n_detected"]
            assert q == o, (ds, m, q, o)
    return rows


# --------------------------------------------------------------------------
# random search, 1,000 flows, 1,500 draws (the search the ablations used)
# --------------------------------------------------------------------------
ABL = {"cicids2017": ("shortcut_ablation", "ablated"), "unsw_nb15": ("ttl_ablation", "no_ttl")}


def random_search():
    rows = []
    for m in ("RandomForest", "XGBoost", "MLP"):
        for k in KS:
            v = {ds: rec(ds, ABL[ds][0], "results", m, "original", f"random_k{k}") for ds in DS}
            comp = "same protocol" if k == "1.5" else "same protocol, lower bounds"
            rows.append(pair("random search on the original models, 1,000 flows, 1,500 draws",
                             v["cicids2017"], v["unsw_nb15"], comp, model=m, k=float(k)))
    # how much the step matters, measured on UNSW-NB15 where both searches ran
    step = []
    for m in TREES:
        for k in KS:
            one = rec("unsw_nb15", "ttl_ablation", "results", m, "original", f"random_k{k}")
            two = rec("unsw_nb15", "defense_summary", "results", m, "original", "undefended",
                      f"random_k{k}")
            step.append({"model": m, "k": float(k), "one_sided_step": one, "two_sided_step": two,
                         "diff_points": 100 * (two["asr"] - one["asr"])})
    return rows, step


# --------------------------------------------------------------------------
# robustness ranking per dataset
# --------------------------------------------------------------------------
def ranking(qo_rows, rs_rows, tr_rows, wb_rows):
    def order(rows, ds, pick):
        """Models from most to least evaded; models with the same ASR share a group."""
        sel = sorted(((r["model"], r[ds]["asr"]) for r in rows if pick(r)), key=lambda t: -t[1])
        groups = []
        for m, a in sel:
            if groups and a == groups[-1][1]:
                groups[-1][0].append(m)
            else:
                groups.append(([m], a))
        return [g for g, _ in groups], {m: a for m, a in sel}

    out = []
    for label, rows, pick, src in (
            ("random-search oracle, k = 1.5 (all four models)", qo_rows,
             lambda r: r["attack"] == "random-search oracle", "feasible_box_oracle.json"),
            ("random search, 1,000 flows, k = 1.5", rs_rows,
             lambda r: r["k"] == 1.5, "shortcut_ablation.json / ttl_ablation.json"),
            ("PGD transferred from the MLP, k = 20 (three targets)", tr_rows,
             lambda r: r["k"] == 20.0 and r["variant"] == "consistent", "blackbox_summary.json")):
        o = {ds: order(rows, ds, pick) for ds in DS}
        out.append({"setting": label, "source": src,
                    "cicids2017": {"most_to_least_evaded": o["cicids2017"][0], "asr": o["cicids2017"][1]},
                    "unsw_nb15": {"most_to_least_evaded": o["unsw_nb15"][0], "asr": o["unsw_nb15"][1]},
                    "same_order": o["cicids2017"][0] == o["unsw_nb15"][0],
                    "note": "ordered by point estimate; see the rows' ci95 before reading "
                            "close values as a difference"})
    return out


# --------------------------------------------------------------------------
# shortcut-feature ablation
# --------------------------------------------------------------------------
def shortcut_ablation():
    dropped = {}
    for ds in DS:
        cfg = load(ds, ABL[ds][0])["config"]
        d = cfg["dropped"] if ds == "cicids2017" else cfg["dropped"]["no_ttl"]
        dropped[ds] = {"features": [f for f, _tier in d], "n": len(d),
                       "source": f"{ds}/{ABL[ds][0]}.json:config.dropped"
                                 + ("" if ds == "cicids2017" else ".no_ttl")}
    rows = []
    for m in ("RandomForest", "XGBoost", "MLP"):
        clean_row = {}
        for ds in DS:
            f, var = ABL[ds]
            o, osrc = get(ds, f, "results", m, "original")
            a, asrc = get(ds, f, "results", m, var)
            clean_row[ds] = {"accuracy_original": o["accuracy"], "accuracy_ablated": a["accuracy"],
                             "accuracy_change_points": 100 * (a["accuracy"] - o["accuracy"]),
                             "false_alarms_original": o["false_alarms"],
                             "false_alarms_ablated": a["false_alarms"],
                             "source": f"{osrc} / {var}"}
        rows.append(pair("clean accuracy with and without the shortcut features",
                         clean_row["cicids2017"], clean_row["unsw_nb15"], "different protocol",
                         "different features dropped (see dropped); same retraining settings",
                         model=m))
        attacks = ["random"] + (["pgd", "jsma"] if m == "MLP" else [])
        for atk in attacks:
            for k in KS:
                v = {}
                for ds in DS:
                    f, var = ABL[ds]
                    o = rec(ds, f, "results", m, "original", f"{atk}_k{k}")
                    a = rec(ds, f, "results", m, var, f"{atk}_k{k}")
                    lo, hi = newcombe(o, a)
                    v[ds] = {"original": o, "ablated": a,
                             "change_points": 100 * (a["asr"] - o["asr"]),
                             "change_ci95_points": [100 * lo, 100 * hi]}
                comp = ("different protocol" if atk != "random" or k == "1.5"
                        else "different protocol, lower bounds")
                rows.append(pair("evasion with and without the shortcut features",
                                 v["cicids2017"], v["unsw_nb15"], comp,
                                 "different features dropped (see dropped); same attack settings",
                                 model=m, attack=atk, k=float(k)))
    return dropped, rows


# --------------------------------------------------------------------------
# attacker models: may only add traffic
# --------------------------------------------------------------------------
def attacker_models():
    rows = []
    for atk in ("FGSM", "PGD"):
        for k in ("1.5", "2.0", "5.0", "20.0"):
            cic = {"both directions": rec("cicids2017", "increase_only_check", "results",
                                          f"{atk}_both_directions_k{k}"),
                   "add-only": rec("cicids2017", "increase_only_check", "results",
                                   f"{atk}_add-only_k{k}"),
                   "increase-only": rec("cicids2017", "increase_only_check", "results",
                                        f"{atk}_increase-only_k{k}")}
            uns = {"both directions": rec("unsw_nb15", "attacker_checks", "whitebox_mlp",
                                          f"{atk}_both_k{k}"),
                   "add-only (= increase-only)": rec("unsw_nb15", "attacker_checks",
                                                     "whitebox_mlp", f"{atk}_increase_k{k}")}
            for ds, d in (("cicids2017", cic), ("unsw_nb15", uns)):
                b = d["both directions"]
                for name, r in d.items():
                    if name != "both directions" and b["asr"]:
                        r["share_of_both_directions"] = r["asr"] / b["asr"]
            rows.append({"item": "white-box attack on the MLP under each attacker model",
                         "attack": atk, "k": float(k), "cicids2017": cic, "unsw_nb15": uns,
                         "comparable": "same protocol",
                         "note": "UNSW-NB15's four Tier A features are all totals or delays, "
                                 "so its add-only and increase-only attackers are the same "
                                 "(attacker_checks.json config.attacker_models.increase)"})
    trees = []
    for m in TREES:
        for k in KS:
            b = rec("unsw_nb15", "attacker_checks", "results", m, "original", f"random_both_k{k}")
            i = rec("unsw_nb15", "attacker_checks", "results", m, "original", f"random_increase_k{k}")
            trees.append({"model": m, "k": float(k), "both directions": b, "add-only": i,
                          "share_of_both_directions": i["asr"] / b["asr"] if b["asr"] else None})
    return rows, trees


# --------------------------------------------------------------------------
# adversarial training of the trees
# --------------------------------------------------------------------------
def cic_false_alarms(acc, recall):
    tn, fp, fn, tp = cm("cicids2017")
    n, p = tn + fp + fn + tp, fn + tp
    fa = (1 - acc) * n - (1 - recall) * p
    # whole counts only if accuracy and recall were measured on this full test set
    assert abs(fa - round(fa)) < 0.01 and round(fa) >= 0, (acc, recall, fa)
    return round(fa)


def tree_defence(step):
    small = max(abs(r["diff_points"]) for r in step if r["k"] == 1.5)
    large = max(abs(r["diff_points"]) for r in step if r["k"] != 1.5)
    tn, fp, fn, tp = cm("cicids2017")
    n_neg = tn + fp
    seeds = load("cicids2017", "tree_mlp_seed_summary")["per_seed"]
    rows, clean_rows = [], []
    for m in TREES:
        # sanity: the formula reproduces the recorded counts of the original
        c0 = load("cicids2017", "clean_summary")["clean"][m]
        assert cic_false_alarms(c0["accuracy"], c0["recall"]) == c0["confusion_matrix"][0][1]
        cc, uc = {}, {}
        for arm in ("original", "control", "hardened"):
            cl, src = get("cicids2017", "control_ablation", "results", f"{m}_{arm}_clean")
            fa = cic_false_alarms(cl["accuracy"], cl["recall"])
            cc[arm] = {"accuracy": cl["accuracy"], "recall": cl["recall"], "false_alarms": fa,
                       "false_alarm_rate": fa / n_neg, "false_alarms_derived": True, "source": src}
            uarm = "undefended" if arm == "original" else arm
            u, usrc = get("unsw_nb15", "defense_summary", "results", m, "original", uarm)
            uc[arm] = {"accuracy": u["accuracy"], "recall": u["recall"],
                       "false_alarms": u["false_alarms"], "false_alarm_rate": u["false_alarm_rate"],
                       "false_alarms_derived": False, "source": usrc}
        clean_rows.append({"item": "clean cost of the defence", "model": m,
                           "cicids2017": cc, "unsw_nb15": uc, "comparable": "different protocol",
                           "note": "different datasets and test sets; compare the change, "
                                   "not the level"})
        for k in KS:
            cic, uns = {}, {}
            for arm in ("original", "control", "hardened"):
                cic[arm] = rec("cicids2017", "control_ablation", "results", f"{m}_{arm}_k{k}")
                uarm = "undefended" if arm == "original" else arm
                uns[arm] = rec("unsw_nb15", "defense_summary", "results", m, "original", uarm,
                               f"random_k{k}")
            hard = [seeds[m][s]["hardened"][f"random_k{k}"]["asr"] for s in sorted(seeds[m])]
            cic["hardened_all_seeds"] = {
                "min": min(hard), "max": max(hard), "seeds": sorted(int(s) for s in seeds[m]),
                "source": "cicids2017/tree_mlp_seed_summary.json:per_seed.<model>.<seed>.hardened"}
            for d in (cic, uns):
                o, h = d["original"]["asr"], d["hardened"]["asr"]
                d["hardening_change_points"] = 100 * (h - o)
                if o - h >= 0.03:
                    d["control_share_of_gain"] = (o - d["control"]["asr"]) / (o - h)
            rows.append({
                "item": "random-search evasion of the original, control and hardened trees",
                "model": m, "k": float(k), "cicids2017": cic, "unsw_nb15": uns,
                "comparable": "different protocol" if k == "1.5" else "different protocol, lower bound on CICIDS2017",
                "note": ("both sets of training evasions were found at k = 5 and the evaluation "
                         "uses 1,000 flows and 1,500 draws, but CICIDS2017 used the one-sided "
                         "step for training and evaluation and UNSW-NB15 the two-sided step; "
                         f"on the UNSW-NB15 originals the step changes random-search evasion by "
                         f"at most {small:.1f} points at k = 1.5 and by up to {large:.1f} points "
                         f"at k = 5 and 20 (random_search_step)")})
    return clean_rows, rows


# --------------------------------------------------------------------------
# experiments that exist for one dataset only
# --------------------------------------------------------------------------
ONE_ONLY = {
    "cicids2017": [
        "adversarial training of the MLP and the SVM (Sections 8.2-8.3), three training seeds",
        "tree defences repeated with three training seeds (Section 8.1)",
        "input sanitizer (Section 6.4) and memorised-versus-novel split of every attack (Section 6.3)",
        "budget check epsilon versus k (Section 6.5)",
        "adversarial training of the ablated trees (Section 9.6)",
        "Subflow features treated as attacker-influenced, and re-hardening under that rule (9.7-9.8)",
    ],
    "unsw_nb15": [
        "attacker that sets its own source TTL (Section 10.9)",
        "add-only random search against the trees (Section 10.9)",
        "tree defence evaluated with the two-sided search, also for the ablated (no-TTL) trees (10.10)",
        "Random Forest control with a threshold matched to the hardened model's false alarms (10.10)",
        "second ablation that also drops the TCP features (no_ttl_tcp, Section 10.8)",
    ],
}


# --------------------------------------------------------------------------
def headlines(setup_rows, clean_rows, wb, tr, qo, rs, rank, abl_rows, am, defence):
    h = []

    def at(rows, **kw):
        return [r for r in rows if all(r.get(a) == b for a, b in kw.items())]

    naive_zero = all(r[ds]["naive_valid_asr"] == 0 for r in wb if r["attack"] in ("FGSM", "PGD")
                     for ds in DS)
    pgd = at(wb, attack="PGD", k=None)[0]
    h.append({"claim": "naive FGSM and PGD never produce a valid evasion, on either dataset, at any budget",
              "holds": naive_zero,
              "values": {ds: {"naive_raw_evasion_unbudgeted": pgd[ds]["naive_raw_evasion"],
                              "naive_valid_asr": pgd[ds]["naive_valid_asr"]} for ds in DS}})
    k15 = at(wb, attack="PGD", k=1.5)[0]
    h.append({"claim": "consistent PGD at k = 1.5 evades the CICIDS2017 MLP but not the UNSW-NB15 MLP",
              "holds": k15["cicids2017"]["asr"] > 0.2 and k15["unsw_nb15"]["asr"] < 0.01,
              "values": {ds: k15[ds]["asr"] for ds in DS}})
    h.append({"claim": "the robustness ranking of the models differs between the datasets",
              "holds": not all(r["same_order"] for r in rank),
              "values": {r["setting"]: {ds: r[ds]["most_to_least_evaded"] for ds in DS}
                         for r in rank}})
    failed = []
    for ds in DS:
        for m in TREES:
            q = max(r[ds]["asr"] for r in at(qo, model=m) if r["attack"] != "random-search oracle")
            o = at(qo, model=m, attack="random-search oracle")[0][ds]["asr"]
            failed.append({"dataset": ds, "model": m, "best_query_attack": q, "oracle": o})
    h.append({"claim": "query-based attacks find far fewer evasions of the trees than random search, on both datasets",
              "holds": all(f["best_query_attack"] < f["oracle"] for f in failed), "values": failed})
    up = []
    for r in at(abl_rows, attack="random", k=1.5):
        if r["model"] in TREES:
            up += [{"dataset": ds, "model": r["model"], "change_points": r[ds]["change_points"],
                    "change_ci95_points": r[ds]["change_ci95_points"]} for ds in DS]
    h.append({"claim": "dropping the shortcut features makes both trees easier to evade at k = 1.5, on both datasets",
              "holds": all(u["change_ci95_points"][0] > 0 for u in up), "values": up})
    acc = [{"dataset": ds, "model": r["model"], "accuracy_change_points": r[ds]["accuracy_change_points"]}
           for r in abl_rows if r["item"].startswith("clean accuracy") for ds in DS]
    h.append({"claim": "dropping the shortcut features costs at most 0.2 points of clean accuracy",
              "holds": all(abs(a["accuracy_change_points"]) <= 0.2 for a in acc), "values": acc})
    hard = [{"dataset": ds, "model": r["model"], "k": r["k"], "hardened": r[ds]["hardened"]["asr"],
             "original": r[ds]["original"]["asr"]} for r in defence for ds in DS]
    worst = max(x["hardened"] for x in hard)
    h.append({"claim": f"adversarial training holds random-search evasion of both trees to at most "
                       f"{100 * worst:.1f}% at every k, on both datasets (undefended: up to "
                       f"{100 * max(x['original'] for x in hard):.1f}%)",
              "holds": all(x["hardened"] < x["original"] for x in hard), "values": hard})
    return h


def main():
    ap = argparse.ArgumentParser(description="Compare the CICIDS2017 and UNSW-NB15 results.")
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory and compare with the saved file; write nothing")
    args = ap.parse_args()
    s = setup()
    cl = clean()
    wb = whitebox()
    tr = transfer()
    qo = query_vs_oracle()
    rs, step = random_search()
    rk = ranking(qo, rs, tr, wb)
    dropped, ab = shortcut_ablation()
    am, am_trees = attacker_models()
    dc, df = tree_defence(step)
    out = {
        "producer": "experiments/compare_datasets.py",
        "datasets": list(DS),
        "derived": __doc__.split("Derived quantities")[1].split("Comparability")[0].strip(),
        "setup": s,
        "clean": cl,
        "whitebox_mlp": wb,
        "transfer": tr,
        "query_vs_oracle": qo,
        "random_search": rs,
        "random_search_step": {
            "note": "UNSW-NB15 only, where the same flows were searched with both steps: "
                    "one-sided ttl_ablation.json, two-sided defense_summary.json (undefended)",
            "rows": step},
        "ranking": rk,
        "shortcut_ablation": {"dropped": dropped, "rows": ab},
        "attacker_models": {"whitebox_mlp": am, "unsw_nb15_trees_random_search": am_trees},
        "tree_defence": {"clean": dc, "rows": df},
        "one_dataset_only": ONE_ONLY,
        "headlines": headlines(s, cl, wb, tr, qo, rs, rk, ab, am, df),
    }
    text = json.dumps(out, indent=2)
    if args.check:
        try:
            with open(OUT, encoding="utf-8") as f:
                same = f.read() == text
        except FileNotFoundError:
            same = False
        print(f"{OUT}: {'up to date' if same else 'OUT OF DATE - re-run without --check'}")
        sys.exit(0 if same else 1)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUT}")
    for x in out["headlines"]:
        print(f"  [{'holds' if x['holds'] else 'DOES NOT HOLD'}] {x['claim']}")
    for r in rk:
        print(f"  ranking, {r['setting']}: same order = {r['same_order']}")
        for ds in DS:
            print("     ", NAME[ds], " > ".join(" = ".join(f"{m} {100 * r[ds]['asr'][m]:.1f}%" for m in g)
                                               for g in r[ds]["most_to_least_evaded"]))


if __name__ == "__main__":
    main()
