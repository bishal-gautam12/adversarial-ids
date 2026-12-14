"""
run_attacks.py — white-box attack driver.

Run from the repo root:
    python experiments/run_attacks.py                         # CICIDS2017
    python experiments/run_attacks.py --dataset unsw_nb15
    python experiments/run_attacks.py --dataset unsw_nb15 --smoke DIR   # tiny, writes under DIR

Stages, each gated on the one before:
  0  load and self-check
  1  validate the hand-rolled PGD against ART        (must PASS)
  2  sanity: unperturbed real data satisfies every constraint  (must be 1.0)
  3  the naive-vs-consistent comparison on a slice
  4  full run across FGSM / PGD / JSMA, both modes
  5  write results/<dataset>/attack_summary.json (refused if it exists,
     unless --force)

Set SLICE to None in stage 4 to use every test attack flow.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import json
import os
import time

import numpy as np
import joblib
import torch

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

ap = argparse.ArgumentParser(description="White-box attacks on the MLP.")
ap.add_argument("--dataset", default="cicids2017", choices=["cicids2017", "unsw_nb15"])
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
ap.add_argument("--force", action="store_true", help="overwrite an existing attack_summary.json")
args = ap.parse_args()

# ---------------------------------------------------------------------------
R      = f"results/{args.dataset}"
SLICE  = 5000          # rows for the quick pass; None = all attack flows
EPS    = 1          # L-inf budget in scaled space
STEPS  = 40
SEED   = 42
K_VALUES = [1.5, 2.0, 5.0, 20.0]   # relative perturbation budgets
# -----------------------------------------------------------
#
# ----------------
OUT = f"{R}/attack_summary.json"
if args.smoke:
    SLICE, STEPS, K_VALUES = 60, 5, [1.5]
    os.makedirs(args.smoke, exist_ok=True)
    OUT = os.path.join(args.smoke, "attack_summary.json")
if os.path.exists(OUT) and not args.force:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite it.")

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================ 0. load ======================================
print("=" * 70)
print("STAGE 0 — load")
print("=" * 70)

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)

X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")

dev  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net  = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
mlp  = A.TorchModel(net, dev)

print(f"  dataset    : {args.dataset}")
print(f"  features   : {len(names)}   dtype on disk: float32 -> float64 here")
print(f"  test rows  : {len(X):,}   attacks: {(y==1).sum():,}")
print(f"  tiers      : A={len(s.tier_a)}  B={len(s.tier_b)}  C={len(s.tier_c)}")
print(f"  inequality : {len(s.inequalities)} rules")
print(f"  device     : {dev}")

# bounds must be the rebuilt version, not the one with the inverted ICMP range
if "ICMP Code" in s.idx:
    j = s.idx["ICMP Code"]
    assert B.lo[j] <= B.hi[j], (
        f"bounds.joblib is STALE (ICMP Code lo={B.lo[j]} > hi={B.hi[j]}). "
        "Rebuild it before running anything.")
assert (B.lo <= B.hi).all(), "bounds.joblib has lo > hi somewhere; rebuild it."
print("  bounds     : OK")

# Flow IAT Min <= Mean <= Max is a CICIDS2017 cross-check; UNSW-NB15 has no
# such features (its rules are all in s.inequalities and validate()).
IAT = ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max", "Total Fwd Packet", "Total Bwd packets")
HAS_IAT = all(f in s.idx for f in IAT)


# ==================== 1. is the PGD loop correct? ==========================
print("\n" + "=" * 70)
print("STAGE 1 — validate hand-rolled PGD against ART (constraints off)")
print("=" * 70)

idx_chk = np.where(y == 1)[0][:2000]
chk = A.validate_against_art(mlp, X[idx_chk], y[idx_chk], eps=EPS, steps=STEPS)
if not chk["passed"]:
    raise SystemExit("PGD does not match ART. Fix the loop before proceeding.")


# ============ 2. do the constraints hold on REAL, unperturbed data? ========
print("\n" + "=" * 70)
print("STAGE 2 — constraint sanity on unperturbed real traffic")
print("=" * 70)

raw_all = space.to_raw(X)
col = {n: raw_all[:, k] for n, k in s.idx.items()}
worst = 1.0
for label, feats, pred in s.inequalities:
    if set(feats) <= set(s.idx):
        r = float(np.asarray(pred(col)).mean())
        worst = min(worst, r)
        print(f"  {'OK  ' if r > 0.999 else 'FAIL'} {label:34s} {r:.6f}")
if worst <= 0.999:
    raise SystemExit(
        "A constraint is false on real traffic. It would reject valid "
        "adversarial samples and understate every ASR. Remove it first.")
print("  all constraints hold on real data")

del raw_all, col


# ============================ helpers ======================================
def flow_iat_order(adv):
    """Share of samples with Flow IAT Min <= Flow IAT Mean <= Flow IAT Max.

    Now also enforced by validate() (schema INEQUALITIES) and repaired by
    repair_inequalities step 4b, so this should be 1.0 in consistent mode.
    Kept as a visible cross-check; naive mode shows how often it breaks.
    """
    raw = space.to_raw(adv)
    mn, me, mx = (raw[:, s.idx[f]] for f in ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"))
    n = raw[:, s.idx["Total Fwd Packet"]] + raw[:, s.idx["Total Bwd packets"]]
    tol = lambda v: 1e-4 * np.abs(v) + 1e-6   # same slack as schema._tol
    return (n <= 1) | ((mn <= me + tol(me)) & (me <= mx + tol(mx)))


def run_one(attack_name, mode, x0, y0, f0, n0, thr, k=None, **kw):
    """Generate, evaluate undefended and defended, return one result dict.

    k = relative perturbation budget. Each Tier A feature may be scaled by at
    most k (and at least 1/k) relative to ITS OWN original value.
    k=None means no relative cap.
    """
    budget = C.RelativeBudget(s, k=k) if k else None
    proj = A.make_projector(mode, s, B, space, budget=budget)
    t0 = time.time()

    if attack_name == "PGD":
        adv = A.pgd(mlp, x0, y0, proj, eps=EPS, steps=STEPS, seed=SEED, **kw)
    elif attack_name == "FGSM":
        adv = A.fgsm(mlp, x0, y0, proj, eps=EPS)
    elif attack_name == "JSMA":
        adv = A.jsma(mlp, x0, y0, proj, s, theta=0.1, max_features=6)
    else:
        raise ValueError(attack_name)

    r = A.evaluate_attack(mlp, adv, x0, y0, s, B, space, f0, n0, thr, budget=budget)
    # The defended ASR counts every valid SANITIZED flow: the defender's
    # repair produced it, so the attacker's budget does not limit it. The
    # flows still inside the budget are counted separately ("in_budget").
    d = A.evaluate_with_defense(mlp, adv, x0, y0, s, B, space, budget=budget)

    r["defended"] = d
    r["flow_iat_order"] = float(flow_iat_order(adv).mean()) if HAS_IAT else None
    r["seconds"] = round(time.time() - t0, 1)
    r["raw_evasion"] = float((mlp.predict(adv) != y0).mean())
    r["k"] = k
    if budget is not None:
        r["budget_realised"] = budget.report(space.to_raw(adv), space.to_raw(x0))
    return r


def show(attack_name, mode, r):
    o = r["overall"]
    d = r["defended"]
    print(f"  {attack_name:5s} {mode:11s} "
          f"ASR={o['asr']:.4f} ({o['evaded']}/{o['denominator']})  "
          f"valid={r['valid_fraction']:.4f}  "
          f"raw_evade={r['raw_evasion']:.4f}  "
          f"defended_ASR={d['asr']:.4f}  "
          f"sanitizer_moved={d['sanitizer_displacement']:.3g}  "
          + (f"iat_order={r['flow_iat_order']:.3f}  " if HAS_IAT else
             f"defended_valid={d['valid_fraction']:.4f}  ")
          + f"[{r['seconds']}s]")


# ================= 3. the headline comparison on a slice ===================
print("\n" + "=" * 70)
print(f"STAGE 3 — naive vs consistent, PGD, {SLICE} rows")
print("=" * 70)

# Stratified, NOT chronological. att[:SLICE] takes the first rows in test
# order, which is blocked by capture day — it yielded 5 of 11 attack families
# and silently excluded DDoS, PortScan, Infiltration and Botnet.
if SLICE:
    sel, comp = A.stratified_attack_sample(X, y, fam, n_total=SLICE, cap=600, seed=SEED)
else:
    sel = np.where(y == 1)[0]
    comp = {str(f): int((fam[sel] == f).sum()) for f in np.unique(fam[sel])}
x0, y0, f0, n0 = X[sel], y[sel], fam[sel], nov[sel]
thr = float(np.nanmedian(nov[y == 1]))
print(f"  novelty threshold (median): {thr:.6g}\n")

quick = {}
for mode in ("naive", "consistent"):
    quick[mode] = run_one("PGD", mode, x0, y0, f0, n0, thr)
    show("PGD", mode, quick[mode])

vc = quick["consistent"]["valid_fraction"]
if vc < 0.99:
    print(f"\n  consistent valid_fraction = {vc:.4f}, expected ~1.0")
    _, rep = C.validate(space.to_raw(np.zeros_like(x0)), space.to_raw(x0), s, B)
    raise SystemExit("project_consistent is producing invalid vectors. Stop.")


# =============== 4. ASR as a function of attacker budget ===================
print("\n" + "=" * 70)
print("STAGE 4 — ASR vs the attacker's relative budget k")
print("=" * 70)
print("  k = how many times larger (or smaller) a mutable feature may become,")
print("  relative to ITS OWN original value. k=none is the unbudgeted case:")
print("  an L-inf ball in scaled space, which permitted a median 2747x change")
print("  in packet count and is therefore not a constrained attacker at all.\n")

results = {}

for attack_name in ("FGSM", "PGD", "JSMA"):
    for mode in ("naive", "consistent"):
        r = run_one(attack_name, mode, x0, y0, f0, n0, thr, k=None)
        results[f"{attack_name}_{mode}_kNone"] = r
        print("  k= none", end=" ")
        show(attack_name, mode, r)
print()

for k in K_VALUES:
    for attack_name in ("FGSM", "PGD", "JSMA"):
        for mode in ("naive", "consistent"):
            r = run_one(attack_name, mode, x0, y0, f0, n0, thr, k=k)
            results[f"{attack_name}_{mode}_k{k}"] = r
            print(f"  k={k:>5}", end=" ")
            show(attack_name, mode, r)
    print()

# ---- the table that goes in the thesis -----------------------------------
print("=" * 70)
print("  consistent-mode ASR by attacker budget")
print("=" * 70)
keys = ["None"] + [str(k) for k in K_VALUES]
print("  " + "attack".ljust(8) + "".join(f"{('k='+k):>10}" for k in keys))
for attack_name in ("FGSM", "PGD", "JSMA"):
    row = "  " + attack_name.ljust(8)
    for k in keys:
        row += f"{results[f'{attack_name}_consistent_k{k}']['overall']['asr']:>10.4f}"
    print(row)

# ---- is the cap actually binding? ----------------------------------------
print("\n" + "=" * 70)
print("  realised perturbation multipliers (PGD, consistent)")
print("  If median << k the budget is not binding and the ASR is not a")
print("  measurement of the model, it is a measurement of the budget.")
print("=" * 70)
feats_shown = s.tier_a[:6]
print("  " + "feature".ljust(28) + "".join(f"{('k='+str(k)):>12}" for k in K_VALUES))
for f in feats_shown:
    row = "  " + f.ljust(28)
    for k in K_VALUES:
        br = results[f"PGD_consistent_k{k}"].get("budget_realised", {})
        v = br.get(f)
        row += f"{v['median_multiplier']:>12.3f}" if v else f"{'-':>12}"
    print(row)

print("\n  p95 multipliers at k=%s:" % K_VALUES[0])
br = results[f"PGD_consistent_k{K_VALUES[0]}"].get("budget_realised", {})
if not br:
    print("    (empty — budget.report was not recorded)")
for f, v in sorted(br.items(), key=lambda kv: -kv[1]["p95_multiplier"])[:8]:
    print(f"    {f:28s} median={v['median_multiplier']:.3f} "
          f"p95={v['p95_multiplier']:.3f} max={v['max_multiplier']:.3f}")


# ==================== 5. per-family and novelty tables =====================
print("\n" + "=" * 70)
print(f"STAGE 5 — breakdowns (consistent mode, k={K_VALUES[0]})")
print("=" * 70)

for attack_name in ("FGSM", "PGD", "JSMA"):
    r = results[f"{attack_name}_consistent_k{K_VALUES[0]}"]
    print(f"\n  {attack_name} — ASR by attack family:")
    for f, v in sorted(r.get("per_family", {}).items(),
                       key=lambda kv: -kv[1]["n"]):
        print(f"    {f:26s} n={v['n']:>6}  ASR={v['asr']:.4f} "
              f"({v['evaded']}/{v['denominator']})")
    if "memorised" in r and "novel" in r:
        m, n_ = r["memorised"], r["novel"]
        print(f"    {'memorised (seen in train)':26s} n={m['n']:>6}  ASR={m['asr']:.4f}")
        print(f"    {'novel':26s} n={n_['n']:>6}  ASR={n_['asr']:.4f}")


# ============================ 6. persist ===================================
out = {
    "config": {
        "dataset": args.dataset,
        "eps": EPS, "steps": STEPS, "seed": SEED,
        "n_samples": int(len(sel)),
        "slice": SLICE,
        "novelty_threshold": thr,
        "tier_a": s.tier_a,
        "tier_b": s.tier_b,
        "n_inequalities": len(s.inequalities),
        "pgd_vs_art": chk,
        "k_values": K_VALUES,
        "sample_composition": comp,
        "smoke": bool(args.smoke),
    },
    "results": results,
}
json.dump(out, open(OUT, "w"), indent=2, default=float)
print(f"\nwrote {OUT}")