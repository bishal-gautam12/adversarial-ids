"""
Check the UNSW-NB15 constraint model (src/schema.py, UNSW_NB15 profile) on real
flows, and check that the projection only produces flows that pass it.

  1. source files  the exact Tier B formulas on every row of the four original
                   files (float64, as written by Argus/Bro)
  2. preprocessed  the same formulas, the reference formulas of the ratio-rule
                   features, every inequality and integrality, on every
                   preprocessed train and test row (raw units, from the
                   float32 arrays the models see)
  3. projection    random Tier A perturbations of 20,000 test flows, projected
                   with the relative budget at k = 1.5, 5 and 20 and with no
                   budget: every projected flow must pass C.validate; flows
                   the attacker did not touch must come back unchanged

Writes results/unsw_nb15/constraint_validation.json.

    python scripts/validate_constraints_unsw.py      # about 3 min
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import time

import joblib
import numpy as np

from src import attacks as A
from src import constraints as C
from src.data_loaders import read_unsw_raw_file, unsw_raw_files
from src.schema import Schema

RAW = "data/raw/unsw_nb15"
P = "results/unsw_nb15/processed"
OUT = "results/unsw_nb15/constraint_validation.json"
RTOL_STRICT, RTOL, ATOL = 1e-6, 1e-4, 1e-6
T0 = time.time()

names = json.load(open(f"{P}/feature_names.json"))
s = Schema(names)
assert s.dataset == "unsw_nb15", s.dataset
prof = s.profile
print(f"schema: Tier A {s.tier_a}; Tier B exact {list(prof.derived)}, ratio rule {list(prof.scaled_derived)}; "
      f"{len(s.tier_c)} Tier C")
out = {"schema": s.summary()}


def tally(store, key, ok):
    t = store.setdefault(key, [0, 0])
    t[0] += int(np.sum(ok))
    t[1] += int(np.size(ok))


def finish(store):
    return {k: {"pass": a, "rows": n, "fail": n - a, "fraction": a / n if n else None} for k, (a, n) in store.items()}


# ---------------------------------------------------------------------------
# 1. exact formulas on the original files
# ---------------------------------------------------------------------------
src = {}
for f in unsw_raw_files(RAW):
    df = read_unsw_raw_file(f, blank_policy="zero", float_dtype="float64", keep_ids=False)
    d = {c: df[c].to_numpy(np.float64) for c in names if c in df.columns and df[c].dtype != object}
    for tgt, (inputs, fn) in prof.derived.items():
        v = fn(d)
        tally(src, f"{tgt} (rtol {RTOL_STRICT:g})", np.isclose(d[tgt], v, rtol=RTOL_STRICT, atol=ATOL))
    del df, d
out["source_files_exact_formulas"] = finish(src)
print(f"[{time.time() - T0:5.0f}s] source files:")
for k, v in out["source_files_exact_formulas"].items():
    print(f"    {k:28s} {v['fraction']:.7f}  ({v['fail']} of {v['rows']:,} rows fail)")

# ---------------------------------------------------------------------------
# 2. preprocessed rows (what the models and the attacks see)
# ---------------------------------------------------------------------------
sc = joblib.load(f"{P}/scaler.joblib")
B = joblib.load(f"{P}/bounds.joblib")
pre, ratio_q = {}, {}
for part in ("train", "test"):
    X = np.load(f"{P}/x_{part}.npy", mmap_mode="r")
    for a in range(0, len(X), 250000):
        raw = sc.inverse_transform(np.asarray(X[a:a + 250000], dtype=np.float64))
        d = {n: raw[:, i] for n, i in s.idx.items()}
        for f in prof.integer:
            d[f] = np.rint(d[f])          # float32 storage blurs large integers (checked below)
        for tgt, (inputs, fn) in prof.derived.items():
            tally(pre, f"exact: {tgt} (rtol {RTOL:g})", np.isclose(d[tgt], fn(d), rtol=RTOL, atol=ATOL))
        for tgt, (inputs, ref) in prof.scaled_derived.items():
            r = ref(d)
            m = r > 0
            tally(pre, f"reference: {tgt} within 1%", np.isclose(d[tgt][m], r[m], rtol=1e-2, atol=ATOL))
            tally(pre, f"reference: {tgt} within 0.2%", np.isclose(d[tgt][m], r[m], rtol=2e-3, atol=ATOL))
            ratio_q.setdefault(tgt, []).append(d[tgt][m] / r[m])
        for label, feats, pred in prof.inequalities:
            tally(pre, f"inequality: {label}", np.asarray(pred(d), bool))
        for f in prof.integer:
            # the test C.validate applies (np.isclose: rtol 1e-5, atol 1e-6)
            tally(pre, f"integral after float32 storage: {f}", np.isclose(raw[:, s.idx[f]], d[f], atol=1e-6))
        del raw, d
out["preprocessed_rows"] = finish(pre)
out["reference_ratio_quantiles"] = {
    t: dict(zip(["0.1%", "1%", "50%", "99%", "99.9%"],
                np.round(np.quantile(np.concatenate(v), [0.001, 0.01, 0.5, 0.99, 0.999]), 5).tolist()))
    for t, v in ratio_q.items()}
del ratio_q
print(f"[{time.time() - T0:5.0f}s] preprocessed train + test rows:")
for k, v in out["preprocessed_rows"].items():
    print(f"    {k:52s} {v['fraction']:.7f}  ({v['fail']} of {v['rows']:,} rows fail)")
print("    value / reference quantiles: " + "; ".join(f"{t} {q}" for t, q in out["reference_ratio_quantiles"].items()))

# ---------------------------------------------------------------------------
# 3. projection: every projected flow must be valid
# ---------------------------------------------------------------------------
Xte = np.load(f"{P}/x_test.npy", mmap_mode="r")
rng = np.random.default_rng(42)
x0 = np.asarray(Xte[np.sort(rng.choice(len(Xte), 20000, replace=False))], dtype=np.float64)
space = A.Space(sc)
mut = s.mutable_mask()
r0 = space.to_raw(x0)
proj_res = {}
for k in (1.5, 5.0, 20.0, None):
    budget = C.RelativeBudget(s, k=k) if k else None
    proj = A.make_projector("consistent", s, B, space, budget=budget)
    rep = {}
    for scale in (0.05, 0.3, 1.0):
        cand = x0 * (1 + rng.normal(0, scale, x0.shape) * mut)
        adv = proj(cand, x0)
        ok, r = C.validate(space.to_raw(adv), r0, s, B)
        moved = ~np.isclose(space.to_raw(adv)[:, mut], r0[:, mut], rtol=1e-6, atol=1e-9).all(axis=1)
        rep[f"noise_{scale}"] = {"valid": float(ok.mean()), "moved": float(moved.mean()),
                                 "failed_checks": {c: v for c, v in r.items() if v < 1.0}}
    # untouched flows: must come back unchanged (up to float noise) and stay valid
    same = proj(x0, x0)
    ok, r = C.validate(space.to_raw(same), r0, s, B)
    drift = np.abs(space.to_raw(same) - r0) / np.maximum(np.abs(r0), 1e-9)
    rep["untouched"] = {"valid": float(ok.mean()), "max_relative_change": float(drift.max()),
                        "rows_changed_over_1e-4": float((drift > 1e-4).any(axis=1).mean()),
                        "failed_checks": {c: v for c, v in r.items() if v < 1.0}}
    if budget is not None:
        adv = proj(x0 * (1 + rng.normal(0, 1.0, x0.shape) * mut), x0)
        rep["realised_multiplier"] = budget.report(space.to_raw(adv), r0)
    proj_res[f"k{k}" if k else "no_budget"] = rep
out["projection"] = proj_res
ok0, r0rep = C.validate(r0, r0, s, B)
out["unperturbed_flows_validate"] = {"valid": float(ok0.mean()), "checks": r0rep}
print(f"[{time.time() - T0:5.0f}s] projection of 20,000 test flows:")
for kk, rep in proj_res.items():
    cells = "  ".join(f"{n}: valid {v['valid']:.4f}, moved {v['moved']:.3f}" for n, v in rep.items() if n.startswith("noise"))
    u = rep["untouched"]
    print(f"    {kk:9s} {cells}  | untouched: valid {u['valid']:.4f}, max rel change {u['max_relative_change']:.2g}")
    for n, v in rep.items():
        if isinstance(v, dict) and v.get("failed_checks"):
            print(f"        {n} failed checks: {v['failed_checks']}")
print(f"    unperturbed flows through C.validate: {ok0.mean():.4f}  "
      + str({c: round(v, 5) for c, v in r0rep.items() if v < 1.0}))
if "realised_multiplier" in proj_res.get("k1.5", {}):
    print("    realised multipliers at k = 1.5: " + ", ".join(
        f"{f} p95 {v['p95_multiplier']:.3f} max {v['max_multiplier']:.3f}" for f, v in proj_res["k1.5"]["realised_multiplier"].items()))

json.dump(out, open(OUT, "w"), indent=1, default=float)
print(f"[{time.time() - T0:5.0f}s] wrote {OUT}")
