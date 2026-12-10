"""
run_defense.py — adversarial training on the tree models.

Run from the repo root:   python experiments/run_defense.py

SCOPE, AND WHY
--------------
RandomForest and XGBoost only, retrained locally. SVM takes an hour per fit
on CPU and the MLP wants a GPU; both go to Kaggle later if time allows.
Reporting adversarial training for two of four models is defensible as long
as the scope is stated, and these two are the strongest baselines anyway.

WHICH ATTACK GENERATES THE TRAINING SAMPLES
-------------------------------------------
Random search, not PGD. This is forced by our own measurements: against
XGBoost at k=1.5, PGD-crafted transfers achieve 0.4% ASR while random search
inside the feasible box achieves 32.2%. Training on PGD samples would teach
the trees to resist an attack that already fails against them — the defence
would look excellent and mean nothing.

  Attack on XGBoost        ASR
  --------------------     -----
  Transfer from MLP (PGD)  0.004
  ZOO                      0.000
  HopSkipJump              0.105
  Random search in box     0.322   <- the only one that finds real evasions

THE EVALUATION THAT MATTERS
---------------------------
Train on random-search evasions, then test against:
  (a) random search        — same attack. Measures memorisation.
  (b) transfer from MLP    — an attack the defence never saw.
  (c) clean traffic        — the cost of defending.

A defence that only resists (a) has memorised one attack. The proposal
commits to this cross-attack test explicitly, and it is the difference
between a robustness claim and a training artifact.

METRICS
-------
  ASR    attack success rate, undefended vs defended
  DRR    Defence Recovery Rate = how much of the accuracy lost to the attack
         is restored:  (Acc_def_att - Acc_undef_att) / (Acc_clean - Acc_undef_att)
         CAUTION: the "drr" saved by this script mixes populations (Acc_clean
         is full-test accuracy, Acc_*_att is 1 - ASR on the attacked flows),
         which inflates it (Random Forest: 0.90 here vs 0.55 on one
         population). Do not quote it; the report and dashboard use the
         one-population DRR that scripts/export_dashboard_summary.py computes
         from the evaded/denominator counts saved below.
  cost   clean accuracy before minus after. A defence that fixes robustness
         and ruins clean accuracy is not deployable, so this is always
         reported next to the gain.

REPEATING WITH OTHER TRAINING SEEDS
-----------------------------------
    python experiments/run_defense.py --seed 7
    python experiments/run_control.py --seed 7
    python experiments/compare_tree_mlp_seeds.py   (after the MLP seed runs too)

--seed changes only the TRAINING randomness: which training attack flows are
searched for evasions, the random-search draws that generate them, the 100k
clean rows, and the model's random_state. The evaluation sample and the
evaluation attacks stay on seed 42, so the "undefended" numbers must
reproduce the seed-42 run. A non-default run writes its own files
(models_adv/RandomForest_s7.joblib, defense_summary_s7.json) and refuses to
overwrite an existing summary.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import hashlib
import json
import time

import numpy as np
import joblib
from sklearn.metrics import accuracy_score, recall_score

from src.schema import Schema
from src import constraints as C
from src import attacks as A

# ---------------------------------------------------------------------------
R           = "results/cicids2017"
OUT         = f"{R}/models_adv"
N_ADV_TRAIN = 100000     # was 10000
N_CLEAN     = 100000   # clean flows mixed in
N_EVAL      = 1000     # test flows for the ASR measurements
K_MAIN      = 1.5      # evaluation budget — keep, this is your headline
K_GEN       = 5.0      # GENERATION budget — larger, because evasions are scarce
                  # on training data (0.22% RF / 1.79% XGB at k=1.5, versus
                  # 12.1% / 32.2% on test flows the model never saw). Training
                  # on stronger attacks that generalise downward is standard.
N_DRAWS     = 1500     # random draws per flow when generating
ap = argparse.ArgumentParser(description="Adversarial training for RandomForest and XGBoost.")
ap.add_argument("--seed", type=int, default=42, help="training seed (evaluation stays on 42)")
args = ap.parse_args()
SEED        = args.seed  # training randomness
EVAL_SEED   = 42         # evaluation sample and evaluation attacks: fixed
DEFAULT_RUN = SEED == 42
TAG         = "" if DEFAULT_RUN else f"_s{SEED}"   # non-default runs never overwrite
OUT_JSON    = f"{R}/defense_summary{TAG}.json"
# ---------------------------------------------------------------------------

import os
os.makedirs(OUT, exist_ok=True)
if not DEFAULT_RUN and os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run seed {SEED}.")
rng = np.random.default_rng(SEED)
print(f"training seed {SEED}, evaluation seed {EVAL_SEED}, outputs tagged '{TAG}'")

# ============================ load =========================================
print("=" * 72)
print("STAGE 0 — load")
print("=" * 72)

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)

Xtr = np.load(f"{R}/processed/x_train.npy").astype(np.float64)
ytr = np.load(f"{R}/processed/y_train.npy")
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)

budget = C.RelativeBudget(s, k=K_MAIN)
proj   = A.make_projector("consistent", s, B, space, budget=budget)
proj_gen = A.make_projector("consistent", s, B, space,
                            budget=C.RelativeBudget(s, k=K_GEN))
mut    = s.mutable_mask()

print(f"  train {Xtr.shape}  test {Xte.shape}  k={K_MAIN}")


# ==================== random-search evasion generator ======================
def find_evasions(model, x0, y0, projector, n_draws=N_DRAWS, seed=SEED, label=""):
    """Search the feasible box for points the model calls benign.

    Returns (found_mask, best_points). Unfound rows keep their original value,
    so callers must filter on the mask before using the output as training
    data — feeding unperturbed attack flows in as 'adversarial' would do
    nothing and would silently weaken the defence.
    """
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    t0 = time.time()

    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            cand = projector(x0 * (1 + r.normal(0, scale, x0.shape) * mut), x0)
            hit = (model.predict(cand) != y0) & ~found
            best[hit] = cand[hit]
            found |= hit
        if found.all():
            break
        if label and (i + 1) % 6 == 0:
            print(f"    {label}: {found.sum()}/{len(x0)} found "
                  f"({(i+1)*50} draws, {time.time()-t0:.0f}s)")

    return found, best


def evaluate(model, name, tag):
    """Clean metrics + ASR under two attacks the defence did or did not see."""
    p_clean = model.predict(Xte)
    acc_clean = accuracy_score(yte, p_clean)
    rec_clean = recall_score(yte, p_clean)

    sel, _ = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL,
                                        cap=120, seed=EVAL_SEED)
    xe, ye = Xte[sel], yte[sel]

    # (a) SEEN attack — random search, the same method used for training
    f_seen, adv_seen = find_evasions(model, xe, ye, proj, seed=EVAL_SEED + 1)
    v_seen, _ = C.validate(space.to_raw(adv_seen), space.to_raw(xe), s, B)
    r_seen = A.attack_success_rate(model, adv_seen, xe, ye, v_seen)

    # (b) UNSEEN attack — transfer of the MLP's PGD samples
    r_unseen = A.attack_success_rate(model, ADV_TRANSFER[sel], xe, ye,
                                     VALID_TRANSFER[sel])

    print(f"  {tag:12s} clean_acc={acc_clean:.4f} clean_rec={rec_clean:.4f}  "
          f"ASR_seen={r_seen['asr']:.4f}  ASR_unseen={r_unseen['asr']:.4f}")
    return {"clean_accuracy": float(acc_clean), "clean_recall": float(rec_clean),
            "asr_seen": r_seen, "asr_unseen": r_unseen,
            "acc_under_seen_attack": float(1.0 - r_seen["asr"])}


# ============ pre-compute the UNSEEN attack once, for both models ==========
print("\n" + "=" * 72)
print("STAGE 1 — prepare the unseen (transfer) attack")
print("=" * 72)
print("  PGD on the MLP surrogate, replayed against the tree models. The")
print("  defence is never trained on these, so they test generalisation.\n")

import torch
from src.models_neural import MLP
dev  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net  = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
mlp  = A.TorchModel(net, dev)

ADV_TRANSFER = np.array(Xte, copy=True)
att_idx = np.where(yte == 1)[0]
ADV_TRANSFER[att_idx] = A.pgd(mlp, Xte[att_idx], yte[att_idx], proj,
                            eps=1.0, steps=40, seed=EVAL_SEED)
VALID_TRANSFER, _ = C.validate(space.to_raw(ADV_TRANSFER),
                             space.to_raw(Xte), s, B)
print(f"  transfer samples ready, validity {VALID_TRANSFER.mean():.4f}")


# ======================= per-model defence =================================
results = {}
for name in ("RandomForest", "XGBoost"):
    print("\n" + "=" * 72)
    print(f"MODEL: {name}")
    print("=" * 72)

    base = joblib.load(f"{R}/models/{name}.joblib")
    print("\n  BEFORE defence:")
    results[name] = {"undefended": evaluate(base, name, "undefended")}

    # ---- generate adversarial training data --------------------------
    print(f"\n  generating up to {N_ADV_TRAIN} evasions on TRAINING data ...")
    att_tr = np.where(ytr == 1)[0]
    pick = rng.choice(att_tr, min(N_ADV_TRAIN, len(att_tr)), replace=False)
    t0 = time.time()
    found, adv = find_evasions(base, Xtr[pick], ytr[pick], proj_gen,
                               seed=SEED, label=name)

    x_adv = adv[found]
    y_adv = ytr[pick][found]
    print(f"    {found.sum()}/{len(pick)} evasions found in "
          f"{time.time()-t0:.0f}s — these become the adversarial training set")

    if found.sum() < 50:
        print("    too few evasions to train on; skipping this model")
        continue

    # sanity: every adversarial training sample must be a feasible flow
    v, _ = C.validate(space.to_raw(x_adv), space.to_raw(Xtr[pick][found]), s, B)
    print(f"    adversarial training samples valid: {v.mean():.4f}")
    x_adv, y_adv = x_adv[v], y_adv[v]

    # ---- build the augmented training set ----------------------------
    clean_idx = rng.choice(len(Xtr), min(N_CLEAN, len(Xtr)), replace=False)
    clean_sha1 = hashlib.sha1(np.sort(clean_idx).tobytes()).hexdigest()[:12]
    print(f"    clean subset fingerprint {clean_sha1}")
    X_aug = np.vstack([Xtr[clean_idx], x_adv])
    y_aug = np.concatenate([ytr[clean_idx], y_adv])
    print(f"    augmented set: {len(Xtr[clean_idx]):,} clean + "
          f"{len(x_adv):,} adversarial = {len(X_aug):,}")

    # ---- retrain -------------------------------------------------------
    print("\n  retraining ...")
    t0 = time.time()
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(
            n_estimators=base.n_estimators, max_depth=base.max_depth,
            min_samples_leaf=base.min_samples_leaf, class_weight="balanced",
            n_jobs=-1, random_state=SEED)
    else:
        from xgboost import XGBClassifier
        p = base.get_params()
        m = XGBClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            scale_pos_weight=p.get("scale_pos_weight", 1),
            n_jobs=-1, random_state=SEED, eval_metric="logloss")
    m.fit(X_aug, y_aug)
    joblib.dump(m, f"{OUT}/{name}{TAG}.joblib")
    print(f"    done in {time.time()-t0:.0f}s -> {OUT}/{name}{TAG}.joblib")

    print("\n  AFTER defence:")
    results[name]["defended"] = evaluate(m, name, "defended")

    # ---- DRR and the cost ---------------------------------------------
    # Mixed-population DRR, kept so old and new runs stay comparable; see the
    # CAUTION in the module docstring before using it.
    u, d = results[name]["undefended"], results[name]["defended"]
    acc_clean = u["clean_accuracy"]
    acc_u_att = u["acc_under_seen_attack"]
    acc_d_att = d["acc_under_seen_attack"]
    denom = acc_clean - acc_u_att
    drr = (acc_d_att - acc_u_att) / denom if abs(denom) > 1e-9 else float("nan")
    cost = acc_clean - d["clean_accuracy"]

    results[name]["summary"] = {
        "asr_seen_before": u["asr_seen"]["asr"],
        "asr_seen_after": d["asr_seen"]["asr"],
        "asr_unseen_before": u["asr_unseen"]["asr"],
        "asr_unseen_after": d["asr_unseen"]["asr"],
        "drr": float(drr), "clean_accuracy_cost": float(cost),
    }
    if not DEFAULT_RUN:
        results[name]["n_adv_found"] = int(found.sum())
        results[name]["clean_subset_sha1"] = clean_sha1
    print(f"\n  {name} SUMMARY")
    print(f"    ASR, attack the defence SAW    : "
          f"{u['asr_seen']['asr']:.4f} -> {d['asr_seen']['asr']:.4f}")
    print(f"    ASR, attack it did NOT see     : "
          f"{u['asr_unseen']['asr']:.4f} -> {d['asr_unseen']['asr']:.4f}")
    print(f"    Defence Recovery Rate          : {drr:.4f}")
    print(f"    clean accuracy cost            : {cost:+.4f}")

    if d["asr_seen"]["asr"] < 0.5 * u["asr_seen"]["asr"] and \
       d["asr_unseen"]["asr"] >= u["asr_unseen"]["asr"]:
        print("    NOTE: large gain on the seen attack, none on the unseen one.")
        print("    That is memorisation of one attack, not robustness.")


# ============================ persist ======================================
out = {"config": {"scope": "RandomForest and XGBoost only; SVM and MLP deferred",
                  "n_adv_train": N_ADV_TRAIN, "n_clean": N_CLEAN,
                  "n_eval": N_EVAL, "k": K_MAIN, "k_gen": K_GEN, "n_draws": N_DRAWS,
                  "seed": SEED, "eval_seed": EVAL_SEED, "default_run": DEFAULT_RUN,
                  "generator": "random search in the feasible box",
                  "generator_rationale": (
                      "PGD transfers achieve 0.4% ASR against these models "
                      "while random search achieves 32%; training on PGD "
                      "samples would not expose a real weakness.")},
       "results": results}
json.dump(out, open(OUT_JSON, "w"), indent=2, default=float)
print(f"\nwrote {OUT_JSON}")