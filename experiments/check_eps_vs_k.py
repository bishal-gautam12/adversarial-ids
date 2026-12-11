"""
Two checks that affect numbers already in the results.

1. Are the oracle's found evasions all valid? The oracle reported overall
   validity of 0.76-0.86, but that was measured over `best`, which is still
   the ORIGINAL flow for rows where nothing was found. If any *found*
   evasion is infeasible, the oracle ASR is inflated.

2. Was PGD doubly constrained? The oracle found 51% on the MLP where PGD
   found 22% on the same model and the same budget. Random search should not
   beat gradient descent on a differentiable model by 2x. The likely cause is
   that PGD obeys BOTH eps=0.1 in scaled space AND k=1.5, while the oracle
   obeys only k. If so, eps was the binding constraint and the budget sweep
   needs a footnote.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import time
import numpy as np
import joblib
import torch

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

R, K_MAIN, STEPS, SEED, N = "results/cicids2017", 1.5, 40, 42, 200

# The oracle's MLP result, read from its own file (experiments/run_oracle.py)
# rather than hard-coded, so this check follows the current constraint model.
ORACLE_ASR = json.load(open(f"{R}/feasible_box_oracle.json"))["results"]["MLP"]["oracle_asr"]

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)

X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")
thr = float(np.nanmedian(nov[y == 1]))

sel, _ = A.stratified_attack_sample(X, y, fam, n_total=N, cap=40, seed=SEED)
x0, y0, f0, n0 = X[sel], y[sel], fam[sel], nov[sel]

dev  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net  = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
mlp  = A.TorchModel(net, dev)

budget = C.RelativeBudget(s, k=K_MAIN)
proj   = A.make_projector("consistent", s, B, space, budget=budget)
mut    = s.mutable_mask()

# =========================================================================
# CHECK 1 — validity among the oracle's found evasions
# =========================================================================
print("=" * 66)
print("CHECK 1 — are the oracle's found evasions valid?")
print("=" * 66)

rng = np.random.default_rng(SEED)
found = np.zeros(len(x0), dtype=bool)
best  = np.array(x0, copy=True)

for i in range(60):                       # 3000 draws, same as the oracle
    scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
    for _ in range(50):
        cand = proj(x0 * (1 + rng.normal(0, scale, x0.shape) * mut), x0)
        hit = (mlp.predict(cand) != y0) & ~found
        best[hit] = cand[hit]
        found |= hit
    if found.all():
        break

valid, rep = C.validate(space.to_raw(best), space.to_raw(x0), s, B, budget=budget)
print(f"  evasions found          : {found.sum()}/{len(x0)}")
print(f"  validity over ALL rows  : {valid.mean():.4f}   <- what the oracle printed")
print(f"  validity among FOUND    : {valid[found].mean():.4f}   <- the one that matters")
if valid[found].mean() < 0.999:
    print("  FAIL — some counted evasions are infeasible. Oracle ASR is inflated.")
    for k, v in rep.items():
        if v < 0.999:
            print(f"    failing check: {k} ({v:.4f})")
else:
    print("  OK — every found evasion is feasible. Oracle ASR stands.")

# non-found rows are just x0 put through projection, so any invalidity there
# is a projection artifact on unperturbed data, not an attack problem
print(f"  validity among NOT-found: {valid[~found].mean():.4f}"
      f"   (these are projected originals, not attacks)")

# =========================================================================
# CHECK 2 — was PGD limited by eps rather than by k?
# =========================================================================
print("\n" + "=" * 66)
print("CHECK 2 — is eps or k the binding constraint on PGD?")
print("=" * 66)
print("  Same model, same k=1.5 budget, only eps varies.\n")

print(f"  {'eps':>6} {'ASR':>9} {'valid':>8} {'raw_evade':>11} {'mean L2':>10}")
base = proj(x0, x0)
results = {}
for eps in (0.05, 0.1, 0.3, 0.5, 1.0, 2.0):
    adv = A.pgd(mlp, x0, y0, proj, eps=eps, steps=STEPS, seed=SEED)
    r = A.evaluate_attack(mlp, adv, x0, y0, s, B, space, f0, n0, thr, budget=budget)
    r["raw_evasion"] = float((mlp.predict(adv) != y0).mean())
    l2 = float(np.linalg.norm(adv - base, axis=1).mean())
    results[eps] = r["overall"]["asr"]
    print(f"  {eps:>6.2f} {r['overall']['asr']:>9.4f} "
          f"{r['valid_fraction']:>8.4f} {r['raw_evasion']:>11.4f} {l2:>10.6f}")

print(f"\n  oracle (random search, no eps limit, same k): {ORACLE_ASR:.4f}")

hi = results[max(results)]
if hi > 0.45:
    print("\n  CONFIRMED: eps was the binding constraint, not k.")
    print("  PGD reaches the oracle's level once eps is relaxed. Every ASR in")
    print("  the budget sweep was measured under BOTH limits, so the reported")
    print("  k values understate what a k-only attacker can do. Footnote this.")
elif hi < 0.30:
    print("\n  NOT eps. PGD plateaus below the oracle even unbounded, so random")
    print("  search genuinely beats gradient descent here — likely because the")
    print("  projection makes the loss surface non-smooth and gradients point")
    print("  toward infeasible directions. That is a finding in itself.")
else:
    print("\n  PARTIAL. eps explains some of the gap but not all. Report both.")

json.dump({"validity_found": float(valid[found].mean()),
           "n_found": int(found.sum()),
           "pgd_asr_by_eps": {str(k): float(v) for k, v in results.items()},
           "oracle_asr": ORACLE_ASR,
           "oracle_source": "feasible_box_oracle.json"},
          open(f"{R}/eps_vs_k_check.json", "w"), indent=2)
print(f"\nwrote {R}/eps_vs_k_check.json")



base = proj(x0, x0)
v, rep = C.validate(space.to_raw(base), space.to_raw(x0), s, B, budget=budget)
print(f"projected originals valid: {v.mean():.4f}")
for k, r in rep.items():
    if r < 0.999: print(f"  {k}: {r:.4f}")