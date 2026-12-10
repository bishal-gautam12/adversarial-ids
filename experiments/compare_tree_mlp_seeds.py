"""
Compare the tree and MLP adversarial-training results across training seeds.

Run after the extra-seed runs, e.g. for seed 7 (and the same for 123):

    python experiments/run_defense.py --seed 7
    python experiments/run_control.py --seed 7
    python experiments/run_defense_svm_mlp.py --seed 7 --only mlp
    python experiments/compare_tree_mlp_seeds.py

Sources
  RandomForest, XGBoost   seed 42: control_ablation.json, defense_summary.json
                          other  : control_ablation_s<seed>.json, defense_summary_s<seed>.json
  MLP                     seed 42: defense_svm_mlp_summary.json (results.MLP)
                          other  : defense_mlp_summary_s<seed>.json (results.MLP)

Attacks compared
  trees  random search at k = 1.5, 5 and 20 (control_ablation*.json: original,
         control and hardened), and PGD transferred from the MLP at k = 1.5, the
         attack the defence never saw (defense_summary*.json: original and
         hardened only; there is no control for it).
  MLP    PGD, JSMA and random search at k = 1.5, 5 and 20 (original, control,
         hardened).

Checks and reports, per model:
  1. Reproducibility: the ORIGINAL model and the evaluation flows are the same
     in every run, so the original's counts must be identical across seeds.
     If not, the runs are not comparable and the script says so.
  2. Per seed: ASR of each variant with Wilson 95% intervals, and clean
     accuracy / recall.
  3. Across seeds: the hardening effect (hardened - original) and the
     retraining effect (control - original), in points. Verdicts:
        consistent        same sign in every seed and >= 3 points in each
                          (the rule compare_svm_seeds.py uses)
        same sign, small  same sign in every seed, under 3 points in some
        not consistent    the sign differs between seeds
     The intervals cover evaluation noise only; the spread across seeds covers
     training noise.
  4. Share of the gain the control already gives:
        (original - control) / (original - hardened), per seed,
     only where the hardened model gains at least 3 points.

Tree caveat (see run_control.py): the control's 100,000 clean rows are a
different random draw from the hardened model's 100,000 (same size, same
source), in every seed including 42.

Writes results/cicids2017/tree_mlp_seed_summary.json.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import glob
import json
import math
import os
import re
import sys

R = "results/cicids2017"
TREES = ("RandomForest", "XGBoost")
KS = ["1.5", "5.0", "20.0"]
VARIANTS = ("original", "control", "hardened")
MIN_POINTS = 3.0
LABELS = {"pgd": "PGD", "jsma": "JSMA", "random": "Random search",
          "transfer_pgd": "Transfer PGD (unseen)"}
TREE_KEYS = [f"random_k{k}" for k in KS] + ["transfer_pgd_k1.5"]
MLP_KEYS = [f"{a}_k{k}" for a in ("pgd", "jsma", "random") for k in KS]


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rec(r, source):
    return {"asr": r["asr"], "evaded": r["evaded"], "denominator": r["denominator"],
            "ci95": wilson(r["evaded"], r["denominator"]), "source": source}


def seeds_of(pattern):
    out = {}
    for path in glob.glob(f"{R}/{pattern}"):
        m = re.search(r"_s(\d+)\.json$", path)
        if m:
            out[int(m.group(1))] = os.path.basename(path)
    return out


def label(key):
    atk, k = key.rsplit("_k", 1)
    return f"{LABELS.get(atk, atk)} k={k.replace('.0', '')}"


# ---- load ------------------------------------------------------------------
runs = {m: {} for m in (*TREES, "MLP")}          # model -> seed -> {...}
clean = {m: {} for m in runs}
info = {m: {} for m in runs}

ctl_files = {42: "control_ablation.json", **seeds_of("control_ablation_s*.json")}
def_files = {42: "defense_summary.json", **seeds_of("defense_summary_s*.json")}
for seed in sorted(set(ctl_files) & set(def_files)):
    c = json.load(open(f"{R}/{ctl_files[seed]}"))
    d = json.load(open(f"{R}/{def_files[seed]}"))
    for m in TREES:
        if m not in d["results"] or f"{m}_original_k1.5" not in c["results"]:
            continue
        v = {var: {} for var in VARIANTS}
        for var in VARIANTS:
            for k in KS:
                key = f"{m}_{var}_k{k}"
                v[var][f"random_k{k}"] = rec(c["results"][key], f"{ctl_files[seed]}:results.{key}")
            cc = c["results"][f"{m}_{var}_clean"]
            clean[m].setdefault(seed, {})[var] = {
                "accuracy": cc["accuracy"], "recall": cc["recall"],
                "source": f"{ctl_files[seed]}:results.{m}_{var}_clean"}
        for var, phase in (("original", "undefended"), ("hardened", "defended")):
            v[var]["transfer_pgd_k1.5"] = rec(
                d["results"][m][phase]["asr_unseen"],
                f"{def_files[seed]}:results.{m}.{phase}.asr_unseen")
        runs[m][seed] = v
        info[m][seed] = {"sources": [ctl_files[seed], def_files[seed]],
                         "n_adv_found": d["results"][m].get("n_adv_found"),
                         "clean_subset_sha1": d["results"][m].get("clean_subset_sha1"),
                         "control_subset_sha1": c["config"].get("control_subset_sha1")}
missing = sorted(set(ctl_files) ^ set(def_files))
if missing:
    print(f"note: trees skipped for seeds {missing} (need both control_ablation and defense_summary)")

mlp_files = {42: "defense_svm_mlp_summary.json", **seeds_of("defense_mlp_summary_s*.json")}
for seed, fname in sorted(mlp_files.items()):
    mlp = json.load(open(f"{R}/{fname}")).get("results", {}).get("MLP")
    if not mlp:
        continue
    runs["MLP"][seed] = {var: {key: rec(mlp[var][key], f"{fname}:results.MLP.{var}.{key}")
                               for key in MLP_KEYS}
                         for var in VARIANTS if var in mlp}
    clean["MLP"][seed] = {var: {"accuracy": mlp[var]["clean"]["accuracy"],
                                "recall": mlp[var]["clean"]["recall"],
                                "source": f"{fname}:results.MLP.{var}.clean"}
                          for var in VARIANTS if var in mlp}
    info["MLP"][seed] = {"sources": [fname],
                         "pool_sizes": [g.get("pool_size") for g in mlp.get("generation_log", [])]}

for m in runs:
    print(f"{m:13s} seeds {sorted(runs[m])}")
if not any(len(runs[m]) >= 2 for m in runs):
    sys.exit("only seed 42 is available; run the --seed runs listed in the docstring first")

# ---- 1. reproducibility ----------------------------------------------------
print("\n[1] the ORIGINAL model must score identically in every run")
identical = {}
for m, by_seed in runs.items():
    seeds = sorted(by_seed)
    if len(seeds) < 2:
        continue
    ref = by_seed[42]["original"]
    bad = [(s, key) for s in seeds if s != 42 for key, r in ref.items()
           if (by_seed[s]["original"][key]["evaded"], by_seed[s]["original"][key]["denominator"])
           != (r["evaded"], r["denominator"])]
    bad += [(s, "clean") for s in seeds if s != 42
            if clean[m][s]["original"]["accuracy"] != clean[m][42]["original"]["accuracy"]]
    identical[m] = not bad
    print(f"    {m:13s} " + ("identical" if not bad else f"DIFFERENT for {bad[:6]} - runs are not comparable"))

# ---- 2. per-seed tables ----------------------------------------------------
print("\n[2] attack success rate per seed (Wilson 95% interval)")
for m, by_seed in runs.items():
    for s in sorted(by_seed):
        present = [v for v in VARIANTS if v in by_seed[s]]
        print(f"\n  {m}  seed {s}   ({', '.join(info[m][s]['sources'])})")
        print("    " + "clean accuracy".ljust(26)
              + "".join(f"{clean[m][s][v]['accuracy']:.4f}".rjust(24) for v in present))
        print("    " + "attack / k".ljust(26) + "".join(v.rjust(24) for v in present))
        keys = TREE_KEYS if m in TREES else MLP_KEYS
        for key in keys:
            cells = ""
            for v in present:
                r = by_seed[s][v].get(key)
                cells += (f"{r['asr']:7.1%} ({r['ci95'][0]:.1%}-{r['ci95'][1]:.1%})" if r else "-").rjust(24)
            print("    " + label(key).ljust(26) + cells)

# ---- 3. effects across seeds -------------------------------------------------
print("\n[3] effect in percentage points, per seed  "
      f"(consistent = same sign in every seed and >= {MIN_POINTS:g} points in each)")
effects = {}
for m, by_seed in runs.items():
    seeds = sorted(by_seed)
    if len(seeds) < 2:
        continue
    effects[m] = {}
    for var, name in (("hardened", "hardening (hardened - original)"),
                      ("control", "retraining (control - original)")):
        print(f"\n  {m}  {name}   seeds {seeds}")
        effects[m][var] = {}
        for key in by_seed[42]["original"]:
            if not all(key in by_seed[s].get(var, {}) for s in seeds):
                continue
            d = [100 * (by_seed[s][var][key]["asr"] - by_seed[s]["original"][key]["asr"]) for s in seeds]
            same_sign = all(x > 0 for x in d) or all(x < 0 for x in d)
            consistent = same_sign and min(abs(x) for x in d) >= MIN_POINTS
            direction = "increase" if d[0] > 0 else "decrease"
            verdict = (f"consistent {direction}" if consistent
                       else f"same sign ({direction}), under {MIN_POINTS:g} points in some seed" if same_sign
                       else "not consistent")
            effects[m][var][key] = {"points_by_seed": dict(zip(map(str, seeds), d)),
                                    "mean": sum(d) / len(d), "min": min(d), "max": max(d),
                                    "consistent": consistent, "same_sign": same_sign,
                                    "verdict": verdict}
            print("    " + label(key).ljust(26) + "  ".join(f"{x:+6.1f}" for x in d)
                  + f"   mean {sum(d) / len(d):+6.1f}   {verdict}")

# ---- 4. share of the gain the control already gives ------------------------------
print("\n[4] share of the hardened model's gain that the control already gives"
      "\n    (original - control) / (original - hardened); n/a when the gain is under 3 points")
control_share = {}
for m, by_seed in runs.items():
    seeds = sorted(by_seed)
    control_share[m] = {}
    for key in by_seed[seeds[0]]["original"]:
        if not all("control" in by_seed[s] and key in by_seed[s]["control"] for s in seeds):
            continue
        share = {}
        for s in seeds:
            o, c, h = (by_seed[s][v][key]["asr"] for v in VARIANTS)
            share[str(s)] = (o - c) / (o - h) if 100 * (o - h) >= MIN_POINTS else None
        control_share[m][key] = share
        print(f"    {m:13s}" + label(key).ljust(26)
              + "  ".join(("  n/a" if x is None else f"{x:5.0%}").rjust(6) for x in share.values()))

json.dump({
    "seeds": {m: sorted(by_seed) for m, by_seed in runs.items()},
    "runs": {m: {str(s): v for s, v in info[m].items()} for m in runs},
    "original_identical_across_runs": identical,
    "per_seed": {m: {str(s): v for s, v in by_seed.items()} for m, by_seed in runs.items()},
    "clean": {m: {str(s): v for s, v in by_seed.items()} for m, by_seed in clean.items()},
    "effects": effects,
    "control_share": control_share,
    "attacks": {"trees": "random search (control_ablation*.json) at k = 1.5, 5, 20; transfer PGD from "
                         "the MLP at k = 1.5 (defense_summary*.json, original and hardened only)",
                "MLP": "PGD, JSMA, random search at k = 1.5, 5, 20"},
    "rule": f"consistent = same sign in every seed and at least {MIN_POINTS:g} points in each",
    "producer": "experiments/compare_tree_mlp_seeds.py",
}, open(f"{R}/tree_mlp_seed_summary.json", "w"), indent=1)
print(f"\nwrote {R}/tree_mlp_seed_summary.json")
