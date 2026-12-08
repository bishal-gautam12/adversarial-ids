"""
eval_hardened.py — how do the hardened models hold up at LARGER budgets?

The defence was trained on evasions generated at k=5 but evaluated only at
k=1.5. So an attacker operating at the budget the defence was trained
against has never been tested, which is the first question anyone will ask.

Also re-runs k=1.5 with a different seed, because XGBoost scored 0.0020 and
0.0000 on ~1000 samples and near-perfect numbers on small samples deserve a
second look before they go in a thesis.

Loads the saved hardened models — does not retrain anything.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import numpy as np
import joblib

from src.schema import Schema
from src import constraints as C
from src import attacks as A

R       = "results/cicids2017"
TARGETS = ["RandomForest", "XGBoost"]
K_EVAL  = [1.5, 5.0, 20.0]
N_EVAL  = 1000
N_DRAWS = 1500
SEEDS   = [42, 7]          # two seeds: is 0.0020 stable or a fluke?

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)
mut   = s.mutable_mask()

X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)


def find_evasions(model, x0, y0, proj, n_draws, seed):
    rng = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            cand = proj(x0 * (1 + rng.normal(0, scale, x0.shape) * mut), x0)
            hit = (model.predict(cand) != y0) & ~found
            best[hit] = cand[hit]
            found |= hit
        if found.all():
            break
    return found, best


out = {}
print(f"{'model':16s} {'state':10s} {'k':>6} {'seed':>5} {'ASR':>9} {'n':>6}")
print("-" * 60)

for name in TARGETS:
    base = joblib.load(f"{R}/models/{name}.joblib")
    hard = joblib.load(f"{R}/models_adv/{name}.joblib")

    for k in K_EVAL:
        proj = A.make_projector("consistent", s, B, space,
                                budget=C.RelativeBudget(s, k=k))
        for seed in (SEEDS if k == 1.5 else SEEDS[:1]):
            sel, _ = A.stratified_attack_sample(X, y, fam, n_total=N_EVAL,
                                                cap=120, seed=seed)
            xq, yq = X[sel], y[sel]

            for tag, m in (("undefended", base), ("hardened", hard)):
                w = A.SklearnModel(m, name)
                found, evas = find_evasions(w, xq, yq, proj, N_DRAWS, seed)
                valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
                r = A.attack_success_rate(w, evas, xq, yq, valid & found)
                out[f"{name}_{tag}_k{k}_s{seed}"] = r
                print(f"{name:16s} {tag:10s} {k:>6} {seed:>5} "
                      f"{r['asr']:>9.4f} {r['denominator']:>6}")

print("\n" + "=" * 60)
print("  ASR by budget: undefended -> hardened")
print("=" * 60)
print("  " + "model".ljust(16) + "".join(f"{('k='+str(k)):>18}" for k in K_EVAL))
for name in TARGETS:
    row = "  " + name.ljust(16)
    for k in K_EVAL:
        u = out[f"{name}_undefended_k{k}_s42"]["asr"]
        h = out[f"{name}_hardened_k{k}_s42"]["asr"]
        row += f"{u:>8.4f} ->{h:>7.4f}"
    print(row)

print("\n  seed stability at k=1.5 (hardened):")
for name in TARGETS:
    vals = [out[f"{name}_hardened_k1.5_s{sd}"]["asr"] for sd in SEEDS]
    print(f"    {name:16s} " + "  ".join(f"{v:.4f}" for v in vals))

json.dump({"config": {"k_eval": K_EVAL, "seeds": SEEDS, "n_eval": N_EVAL,
                      "n_draws": N_DRAWS, "trained_at_k": 5.0},
           "results": out},
          open(f"{R}/hardened_budget_sweep.json", "w"), indent=2, default=float)
print(f"\nwrote {R}/hardened_budget_sweep.json")