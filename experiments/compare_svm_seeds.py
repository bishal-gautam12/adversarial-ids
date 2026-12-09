"""
Compare the SVM adversarial-training result across training seeds.

Run after one or more extra-seed runs of run_defense_svm_mlp.py, e.g.

    python experiments/run_defense_svm_mlp.py --seed 7   --only svm --svm-control
    python experiments/run_defense_svm_mlp.py --seed 123 --only svm --svm-control
    python experiments/compare_svm_seeds.py

Seed 42 is read from svm_control_summary.json (original / control /
hardened); every other seed from defense_svm_mlp_summary_s<seed>.json.

Checks and reports:
  1. Reproducibility: the ORIGINAL SVM and the evaluation sample are the same
     in every run, so its numbers must be identical across seeds. If not, the
     runs are not comparable and the script says so.
  2. Per seed: ASR of original / control / hardened for PGD, JSMA and random
     search at k = 1.5, 5 and 20, with Wilson 95% intervals.
  3. Across seeds: the hardening effect (hardened - original, in points) and
     the retraining effect (control - original). An effect is called
     "consistent" when it has the same sign in every seed and is at least
     3 points in each; the intervals cover evaluation noise only, the spread
     across seeds covers training noise.

Writes results/cicids2017/svm_seed_summary.json.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import glob
import json
import math
import os
import sys

R = "results/cicids2017"
ATTACKS = [("pgd", "PGD"), ("jsma", "JSMA"), ("random", "Random search")]
KS = ["1.5", "5.0", "20.0"]
VARIANTS = ("original", "control", "hardened")
MIN_POINTS = 3.0


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


# ---- load ------------------------------------------------------------------
runs = {}
ref = json.load(open(f"{R}/svm_control_summary.json"))["results"]
runs[42] = {"source": "svm_control_summary.json",
            **{v: ref[v] for v in VARIANTS if v in ref}}
for path in sorted(glob.glob(f"{R}/defense_svm_mlp_summary_s*.json")):
    d = json.load(open(path))
    svm = d.get("results", {}).get("SVM")
    if not svm:
        continue
    seed = int(d["config"]["seed"])
    runs[seed] = {"source": os.path.basename(path),
                  "subset_sha1": svm.get("subset_sha1"),
                  "pool_size": svm.get("pool_size"),
                  **{v: svm[v] for v in VARIANTS if v in svm}}

seeds = sorted(runs)
print(f"seeds found: {seeds}  ({', '.join(runs[s]['source'] for s in seeds)})")
if len(seeds) < 2:
    sys.exit("only seed 42 is available; run run_defense_svm_mlp.py --seed <n> --only svm first")

# ---- 1. reproducibility of the original model ------------------------------
print("\n[1] the ORIGINAL SVM must score identically in every run")
mismatch = []
for s in seeds[1:]:
    for key, rec in runs[42]["original"].items():
        if isinstance(rec, dict) and "asr" in rec:
            other = runs[s]["original"].get(key)
            if other is None or other["evaded"] != rec["evaded"] or other["denominator"] != rec["denominator"]:
                mismatch.append((s, key))
print("    identical" if not mismatch else f"    DIFFERENT for {mismatch[:6]} - runs are not comparable")

# ---- 2. per-seed tables -------------------------------------------------------
print("\n[2] attack success rate per seed (Wilson 95% interval)")
per_seed = {}
for s in seeds:
    per_seed[s] = {}
    present = [v for v in VARIANTS if v in runs[s]]
    print(f"\n  seed {s}   ({runs[s]['source']})")
    print("    " + "attack / k".ljust(22) + "".join(v.rjust(24) for v in present))
    for atk, label in ATTACKS:
        for k in KS:
            key = f"{atk}_k{k}"
            cells = ""
            for v in present:
                rec = runs[s][v][key]
                ci = wilson(rec["evaded"], rec["denominator"])
                per_seed[s].setdefault(v, {})[key] = {
                    "asr": rec["asr"], "evaded": rec["evaded"],
                    "denominator": rec["denominator"], "ci95": ci}
                cells += f"{rec['asr']:7.1%} ({ci[0]:.1%}-{ci[1]:.1%})".rjust(24)
            print("    " + f"{label} k={k.replace('.0', '')}".ljust(22) + cells)

# ---- 3. effects across seeds ---------------------------------------------------
print("\n[3] effect in percentage points, per seed  (consistent = same sign in every seed, >= 3 points)")
effects = {}
for name, var in (("hardening (hardened - original)", "hardened"),
                  ("retraining (control - original)", "control")):
    have = [s for s in seeds if var in runs[s]]
    if len(have) < 2:
        print(f"\n  {name}: fewer than two seeds have this variant")
        continue
    print(f"\n  {name}   seeds {have}")
    effects[var] = {}
    for atk, label in ATTACKS:
        for k in KS:
            key = f"{atk}_k{k}"
            d = [100 * (runs[s][var][key]["asr"] - runs[s]["original"][key]["asr"]) for s in have]
            same_sign = all(x > 0 for x in d) or all(x < 0 for x in d)
            consistent = same_sign and min(abs(x) for x in d) >= MIN_POINTS
            effects[var][key] = {"points_by_seed": dict(zip(map(str, have), d)),
                                 "mean": sum(d) / len(d), "min": min(d), "max": max(d),
                                 "consistent": consistent}
            verdict = ("consistent " + ("increase" if d[0] > 0 else "decrease")) if consistent else "not consistent"
            print("    " + f"{label} k={k.replace('.0', '')}".ljust(22)
                  + "  ".join(f"{x:+6.1f}" for x in d)
                  + f"   mean {sum(d) / len(d):+6.1f}   {verdict}")

json.dump({
    "seeds": seeds,
    "sources": {str(s): runs[s]["source"] for s in seeds},
    "subset_sha1": {str(s): runs[s].get("subset_sha1") for s in seeds},
    "original_identical_across_runs": not mismatch,
    "per_seed": {str(s): v for s, v in per_seed.items()},
    "effects": effects,
    "rule": f"consistent = same sign in every seed and at least {MIN_POINTS} points in each",
    "producer": "experiments/compare_svm_seeds.py",
}, open(f"{R}/svm_seed_summary.json", "w"), indent=1)
print(f"\nwrote {R}/svm_seed_summary.json")
