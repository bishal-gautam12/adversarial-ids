"""
Check the constraint model against real, unperturbed CICIDS2017 flows.

Every Tier B formula in src/schema.py (DERIVED) must reproduce the value the
CICFlowMeter wrote, every inequality in INEQUALITIES must hold, and every
INTEGER_FEATURES column must be whole. If any of these fail on REAL traffic,
the constraint model would reject genuine flows, and attack success rates
built on it would be wrong.

This script replaces the one that produced the original
constraint_validation.json, which was not kept and predates the current
schema. It reads the raw CSVs directly (not the scaled matrices), so it tests
the formulas against the source data rather than against our own pipeline.

Sampling: a uniform random sample of rows across all CSVs in
data/raw/cicids2017 (seed 42). "Attempted" rows are dropped, matching the
policy used for the split. Each file is read on its own to keep memory low.

Usage:
    python scripts/validate_constraints.py [--n 200000] [--seed 42]
Writes results/cicids2017/constraint_validation.json.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import glob
import json
import os
import time
import numpy as np
import pandas as pd

from src import schema as S

RAW = "data/raw/cicids2017"
OUT = "results/cicids2017/constraint_validation.json"
RTOL_STRICT, RTOL, ATOL = 1e-6, 1e-4, 1e-6     # RTOL/ATOL match C.validate()

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

t0 = time.time()
names = json.load(open("results/cicids2017/processed/feature_names.json"))
sch = S.Schema(names)
files = sorted(glob.glob(os.path.join(RAW, "*.csv")))
if not files:
    raise SystemExit(f"no CSVs in {RAW}")

# ---- pass 1: row counts, so the sample is uniform across files ------------
counts = {}
for f in files:
    with open(f, "rb") as h:
        counts[f] = sum(1 for _ in h) - 1
total = sum(counts.values())
frac = min(1.0, args.n / total)
print(f"{total:,} rows in {len(files)} files; sampling fraction {frac:.5f}")

# ---- pass 2: sample each file ---------------------------------------------
rng = np.random.default_rng(args.seed)
need = set(names) | {"Label"}
parts, per_file = [], {}
for f in files:
    df = pd.read_csv(f, low_memory=False, usecols=lambda c: c.strip() in need)
    df.columns = [c.strip() for c in df.columns]
    missing = sorted(set(names) - set(df.columns))
    if missing:
        raise SystemExit(f"{os.path.basename(f)} lacks features: {missing[:5]}")
    keep = rng.random(len(df)) < frac
    df = df.loc[keep]
    df = df.loc[~df["Label"].astype(str).str.contains("Attempted", case=False)]
    per_file[os.path.basename(f)] = int(len(df))
    parts.append(df)
    print(f"  {os.path.basename(f):16s} {len(df):>7,} rows sampled", flush=True)
df = pd.concat(parts, ignore_index=True)
del parts
labels = df.pop("Label").astype(str).str.strip()
df = df.replace([np.inf, -np.inf], np.nan)
d = {c: df[c].to_numpy(dtype=np.float64) for c in names}
n_rows = len(df)
print(f"{n_rows:,} rows checked ({int((labels.str.upper() != 'BENIGN').sum()):,} attack)\n")

# ---- identities -------------------------------------------------------------
print("Tier B identities (recomputed vs. CSV value)")
identities = {}
for tgt, (inputs, fn) in S.DERIVED.items():
    if tgt not in sch.tier_b:
        continue
    actual = d[tgt]
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = np.asarray(fn(d), dtype=np.float64)
    ok_rows = np.isfinite(actual) & np.isfinite(pred)
    a, p = actual[ok_rows], pred[ok_rows]
    rel = np.abs(a - p) / np.maximum(np.abs(a), 1e-12)
    loose = np.isclose(a, p, rtol=RTOL, atol=ATOL)
    strict = np.isclose(a, p, rtol=RTOL_STRICT, atol=ATOL)
    identities[tgt] = {
        "inputs": inputs,
        "rows_compared": int(ok_rows.sum()),
        "rows_skipped_nonfinite": int((~ok_rows).sum()),
        "pass_rate": float(loose.mean()),
        "pass_rate_rtol_1e-6": float(strict.mean()),
        "max_rel_error": float(rel[np.abs(a) > 1e-9].max()) if (np.abs(a) > 1e-9).any() else 0.0,
    }
    r = identities[tgt]
    flag = "OK  " if r["pass_rate"] == 1.0 else "FAIL"
    print(f"  {flag} {tgt:24s} {r['pass_rate']:.6f}  (strict {r['pass_rate_rtol_1e-6']:.6f}, "
          f"max rel err {r['max_rel_error']:.1e}, skipped {r['rows_skipped_nonfinite']})")

# ---- inequalities ------------------------------------------------------------
print("\nInequalities")
inequalities = {}
for label, feats, pred in S.INEQUALITIES:
    if not set(feats) <= set(names):
        continue
    ok_rows = np.all([np.isfinite(d[f]) for f in feats], axis=0)
    holds = np.asarray(pred({f: d[f][ok_rows] for f in feats}), dtype=bool)
    inequalities[label] = {"features": feats, "rows_compared": int(ok_rows.sum()),
                           "pass_rate": float(holds.mean()),
                           "violations": int((~holds).sum())}
    flag = "OK  " if holds.all() else "FAIL"
    print(f"  {flag} {label:34s} {holds.mean():.6f}  ({int((~holds).sum())} violations)")

# ---- integrality ---------------------------------------------------------------
print("\nInteger features")
integral = {}
for f in sorted(S.INTEGER_FEATURES & set(names)):
    v = d[f][np.isfinite(d[f])]
    ok = np.isclose(v, np.rint(v), atol=1e-6)
    integral[f] = float(ok.mean())
    print(f"  {'OK  ' if ok.all() else 'FAIL'} {f:28s} {ok.mean():.6f}")

# ---- summary ----------------------------------------------------------------------
n_id_ok = sum(r["pass_rate"] == 1.0 for r in identities.values())
n_ineq_ok = sum(r["pass_rate"] == 1.0 for r in inequalities.values())
n_int_ok = sum(v == 1.0 for v in integral.values())
all_passed = (n_id_ok == len(identities) and n_ineq_ok == len(inequalities)
              and n_int_ok == len(integral))

fwd, bwd = d["Total Fwd Packet"], d["Total Bwd packets"]
const = [f for f in names if np.nanstd(d[f]) == 0]

result = {
    "n_rows_checked": n_rows,
    "sample": f"uniform random across all {len(files)} CSVs, seed {args.seed}, "
              f"'Attempted' rows dropped",
    "rows_per_file": per_file,
    "tolerance": {"rtol": RTOL, "atol": ATOL,
                  "note": "same tolerance as constraints.validate(); "
                          "pass_rate_rtol_1e-6 is also reported per identity"},
    "identities_verified": int(n_id_ok),
    "identities_total": len(identities),
    "inequalities_verified": int(n_ineq_ok),
    "inequalities_total": len(inequalities),
    "integer_features_verified": int(n_int_ok),
    "integer_features_total": len(integral),
    "all_passed": bool(all_passed),
    "duration_unit": "microseconds",
    "tier_a_base": sch.tier_a,
    "tier_b_derived": sch.tier_b,
    "n_tier_c": len(sch.tier_c),
    "not_recomputable": sorted(S.NOT_RECOMPUTABLE & set(names)),
    "constant_features": sorted(S.CONSTANT_FEATURES & set(names)),
    "constant_in_this_sample": const,
    "zero_denominator_rows": {
        "fwd_packets_zero": int((fwd == 0).sum()),
        "bwd_packets_zero": int((bwd == 0).sum()),
        "single_packet_flows": int((fwd + bwd <= 1).sum()),
    },
    "identities": identities,
    "inequalities": inequalities,
    "integer_features": integral,
    "producer": "scripts/validate_constraints.py",
    "seconds": round(time.time() - t0, 1),
}
json.dump(result, open(OUT, "w"), indent=1)
print(f"\nidentities {n_id_ok}/{len(identities)}  inequalities {n_ineq_ok}/{len(inequalities)}  "
      f"integers {n_int_ok}/{len(integral)}  all_passed={all_passed}")
print(f"wrote {OUT}  [{result['seconds']:.0f}s]")
