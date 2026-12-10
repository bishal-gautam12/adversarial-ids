"""
run_control.py — is the robustness gain from adversarial training, or just
from training on less data?

THE CONCERN
-----------
The hardened RandomForest is 5.9 MB; the original is 13.7 MB. It was fit on
100,000 rows instead of 1,480,474 — 7% of the data. A model fit on less data
has a simpler, smoother decision boundary, and smoother boundaries have fewer
exploitable pockets. So part of the measured robustness gain may have nothing
to do with the adversarial examples.

THE CONTROL
-----------
Retrain on the SAME 100,000 clean rows with ZERO adversarial samples, then
attack it identically. Three-way comparison:

    original     1.48M clean                      -> baseline
    control      100k clean, no adversarial       -> isolates the data effect
    hardened     100k clean + adversarial         -> the full defence

  control ~ hardened   the adversarial samples contributed nothing; the
                       reported DRR is really "less training data"
  control ~ original   adversarial training is doing the work; DRR stands

REPEATING WITH OTHER TRAINING SEEDS
-----------------------------------
    python experiments/run_control.py --seed 7     (after run_defense.py --seed 7)
    python experiments/compare_tree_mlp_seeds.py   (compares seeds 42, 7, ...)

--seed changes the control's clean subset and random_state; the evaluation
sample and the random-search attack stay on seed 42. It reads
models_adv/<model>_s7.joblib as the hardened model and writes
<model>_control_s7.joblib and control_ablation_s7.json.

NOTE ON THE SUBSET: the control draws its 100k rows as the FIRST draw of
default_rng(seed), while run_defense.py draws the attack flows to perturb
first and the clean rows after. So control and hardened are fitted on
different random 100k clean rows of the same size, not the same rows. This
is kept as it was for seed 42 so the seeds stay comparable; the fingerprints
are printed and saved.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import hashlib
import json
import time

import numpy as np
import joblib
from sklearn.base import clone
from sklearn.metrics import accuracy_score, recall_score

from src.schema import Schema
from src import constraints as C
from src import attacks as A

# ---------------------------------------------------------------------------
R           = "results/cicids2017"
TARGETS     = ["RandomForest", "XGBoost"]
N_CLEAN     = 100000     # must match run_defense.py's N_CLEAN_MIX
K_EVAL      = [1.5, 5.0, 20.0]
N_EVAL      = 1000
N_DRAWS     = 1500
ap = argparse.ArgumentParser(description="Size-matched clean control for the tree defence.")
ap.add_argument("--seed", type=int, default=42, help="training seed (evaluation stays on 42)")
args = ap.parse_args()
SEED        = args.seed  # training randomness (control subset, random_state)
EVAL_SEED   = 42         # evaluation sample and random-search attack: fixed
DEFAULT_RUN = SEED == 42
TAG         = "" if DEFAULT_RUN else f"_s{SEED}"
OUT_JSON    = f"{R}/control_ablation{TAG}.json"
# ---------------------------------------------------------------------------
import os
if not DEFAULT_RUN and os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run seed {SEED}.")
for _n in TARGETS:
    if not os.path.exists(f"{R}/models_adv/{_n}{TAG}.joblib"):
        raise SystemExit(f"missing {R}/models_adv/{_n}{TAG}.joblib: "
                         f"run experiments/run_defense.py --seed {SEED} first.")

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)
mut   = s.mutable_mask()

Xtr = np.load(f"{R}/processed/x_train.npy").astype(np.float64)
ytr = np.load(f"{R}/processed/y_train.npy")
X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)


# ===========================================================================
# 1. Fit the control models — same subset, same hyperparameters, no adv data
# ===========================================================================
print("=" * 68)
print("STAGE 1 — fit control models (clean subset only)")
print("=" * 68)

# SAME seed and SAME draw as run_defense.py, so the only difference between
# control and hardened is the presence of the adversarial rows.
rng = np.random.default_rng(SEED)
idx = rng.choice(len(Xtr), min(N_CLEAN, len(Xtr)), replace=False)
Xc, yc = Xtr[idx], ytr[idx]
subset_sha1 = hashlib.sha1(np.sort(idx).tobytes()).hexdigest()[:12]
print(f"  subset: {len(Xc):,} rows, {(yc==1).mean():.4f} attack fraction, "
      f"fingerprint {subset_sha1}")

for name in TARGETS:
    path = f"{R}/models_adv/{name}_control{TAG}.joblib"
    base = joblib.load(f"{R}/models/{name}.joblib")
    ctrl = clone(base)                   # same hyperparameters, fresh fit
    if not DEFAULT_RUN:
        ctrl.set_params(random_state=SEED)
    t0 = time.time()
    ctrl.fit(Xc, yc)
    joblib.dump(ctrl, path)
    import os
    print(f"  {name:14s} fitted in {time.time()-t0:>5.0f}s  "
          f"({os.path.getsize(path)/1e6:.1f} MB) -> {os.path.basename(path)}")


# ===========================================================================
# 2. Attack all three variants
# ===========================================================================
def find_evasions(model, x0, y0, proj, n_draws, seed):
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            cand = proj(x0 * (1 + r.normal(0, scale, x0.shape) * mut), x0)
            hit = (model.predict(cand) != y0) & ~found
            best[hit] = cand[hit]
            found |= hit
        if found.all():
            break
    return found, best


print("\n" + "=" * 68)
print("STAGE 2 — attack original / control / hardened")
print("=" * 68)

sel, _ = A.stratified_attack_sample(X, y, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
xq, yq = X[sel], y[sel]

out = {}
for name in TARGETS:
    variants = {
        "original": joblib.load(f"{R}/models/{name}.joblib"),
        "control":  joblib.load(f"{R}/models_adv/{name}_control{TAG}.joblib"),
        "hardened": joblib.load(f"{R}/models_adv/{name}{TAG}.joblib"),
    }

    print(f"\n  {name} — clean performance")
    for tag, m in variants.items():
        p = m.predict(X)
        acc, rec = accuracy_score(y, p), recall_score(y, p)
        out[f"{name}_{tag}_clean"] = {"accuracy": float(acc), "recall": float(rec)}
        print(f"    {tag:10s} acc={acc:.4f}  rec={rec:.4f}")

    print(f"  {name} — ASR by budget")
    for k in K_EVAL:
        proj = A.make_projector("consistent", s, B, space,
                                budget=C.RelativeBudget(s, k=k))
        line = f"    k={k:<5}"
        for tag, m in variants.items():
            w = A.SklearnModel(m, name)
            found, evas = find_evasions(w, xq, yq, proj, N_DRAWS, EVAL_SEED)
            valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
            r = A.attack_success_rate(w, evas, xq, yq, valid & found)
            out[f"{name}_{tag}_k{k}"] = r
            line += f"  {tag}={r['asr']:.4f}"
        print(line)


# ===========================================================================
# 3. Verdict
# ===========================================================================
print("\n" + "=" * 68)
print("  ASR: original / control / hardened")
print("=" * 68)
print("  " + "model".ljust(15) + "".join(f"{('k='+str(k)):>24}" for k in K_EVAL))
print("  " + " " * 15 + "".join(f"{'orig':>8}{'ctrl':>8}{'hard':>8}" for _ in K_EVAL))
for name in TARGETS:
    row = "  " + name.ljust(15)
    for k in K_EVAL:
        for tag in ("original", "control", "hardened"):
            row += f"{out[f'{name}_{tag}_k{k}']['asr']:>8.4f}"
    print(row)

print("\n  VERDICT")
for name in TARGETS:
    o = out[f"{name}_original_k20.0"]["asr"]
    c = out[f"{name}_control_k20.0"]["asr"]
    h = out[f"{name}_hardened_k20.0"]["asr"]
    # how much of the original->hardened gap does the control already close?
    share = (o - c) / (o - h) if abs(o - h) > 1e-9 else float("nan")
    print(f"\n  {name} at k=20:  original {o:.4f}  control {c:.4f}  hardened {h:.4f}")
    if share > 0.7:
        print(f"    {share:.0%} of the gain is explained by the smaller training")
        print( "    set alone. The adversarial samples contributed little; the")
        print( "    reported DRR overstates what adversarial training achieved.")
    elif share < 0.3:
        print(f"    only {share:.0%} of the gain comes from the smaller training")
        print( "    set. Adversarial training is doing the work. DRR stands.")
    else:
        print(f"    {share:.0%} from the smaller training set, the rest from")
        print( "    adversarial training. Report both contributions.")

cfg_out = {"n_clean": N_CLEAN, "k_eval": K_EVAL, "seed": SEED,
           "n_eval": N_EVAL, "n_draws": N_DRAWS}
if not DEFAULT_RUN:
    cfg_out.update({"eval_seed": EVAL_SEED, "control_subset_sha1": subset_sha1})
json.dump({"config": cfg_out, "results": out},
          open(OUT_JSON, "w"), indent=2, default=float)
print(f"\nwrote {OUT_JSON}")