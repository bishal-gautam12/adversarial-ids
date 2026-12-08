"""
run_svm_control.py — the control the hardened SVM does not yet have.

Run from the repo root:   python experiments/run_svm_control.py

WHY THIS EXISTS
---------------
run_defense_svm_mlp.py hardened the SVM but ran no control. On the trees, a
control showed that about half of the apparent gain came from the smaller
training set rather than from the adversarial rows, so an uncontrolled SVM
claim is not safe to report. The MLP did get a control.

WHY THE OBVIOUS FIX (RUN_SVM_CONTROL = True) IS WRONG
-----------------------------------------------------
The 200,000-row clean subset was drawn from a shared random stream, and the
draw depends on everything that consumed that stream earlier: the MLP
section, the SVM verification, and the adversarial-pool draw. A rerun that
reuses the saved pool skips the pool draw, the stream shifts, and the
control would be fitted on a DIFFERENT subset than the hardened model. That
costs an hour and produces an invalid comparison with no error message.

WHAT THIS SCRIPT DOES INSTEAD
-----------------------------
1. Replays the original stream's consumption, line for line, to rebuild the
   exact clean subset the hardened model was fitted on. Nothing was saved
   from the original run, so it is reconstructed rather than loaded.
2. PROVES the reconstruction. Every support vector of the hardened SVM is a
   copy of a training row. If the rebuilt subset plus the saved adversarial
   pool contains all of them, it is the right subset. If not, the script
   stops before spending an hour on the fit.
3. Fits the control on that subset with the adversarial rows removed, with
   gamma pinned to the original's value, as for the hardened fit.
4. Re-evaluates original, hardened and control with the same samples and
   seeds as before. The original and hardened numbers should reproduce the
   earlier run exactly; the script reports whether they do.

SPEED
-----
probability=True makes sklearn run an internal 5-fold fit for Platt scaling,
which is most of the earlier 85 minutes. It does not change the decision
function, and nothing in this pipeline uses SVM probabilities. The script
checks that on a small fit first and only then drops the flag for the
control. If the check fails it keeps probability=True and tells you to
expect the long fit.

Requires: results/cicids2017/models_adv/SVM.joblib (hardened) and
          results/cicids2017/processed/adv_train_SVM.npy (pool).
Do not delete either.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import os
import time

import numpy as np
import joblib
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, precision_score

from src.schema import Schema
from src import constraints as C
from src import attacks as A

# ---------------------------------------------------------------------------
# These MUST equal the values used when the hardened SVM was fitted. They are
# what the stream replay depends on, and the support-vector check below
# catches any mismatch.
R             = "results/cicids2017"
OUT_DIR       = f"{R}/models_adv"
SEED          = 42
MLP_N_CLEAN   = 200000
MLP_N_GEN     = 20000
MLP_ROUNDS    = 3
SVM_N_TOTAL   = 200000
SVM_N_GEN     = 10000
VERIFY_PTS    = 6            # verify_rbfsvm n_grad_pts in the original run
VERIFY_COORDS = 8

K_EVAL    = [1.5, 5.0, 20.0]
PGD_EPS   = 1.0
PGD_STEPS = 40
N_EVAL    = 1000
N_DRAWS   = 1500

# numbers from the earlier run, used only to report reproducibility
EARLIER = {
    "original": {"random_k1.5": 0.4407, "random_k5.0": 0.7897, "pgd_k1.5": 0.1492},
    "hardened": {"random_k1.5": 0.2183, "random_k5.0": 0.3462, "pgd_k1.5": 0.2582},
}
# ---------------------------------------------------------------------------

t_start = time.time()


# ===========================================================================
# RBF SVM: exact numpy decision function + analytic gradient
# (same class as run_defense_svm_mlp.py; verified against sklearn below)
# ===========================================================================
class RBFSVM:
    def __init__(self, svc, batch=4096):
        if not isinstance(svc, SVC) or svc.kernel != "rbf":
            raise TypeError(f"expected an RBF SVC, got {type(svc).__name__}")
        if list(svc.classes_) != [0, 1]:
            raise ValueError(f"classes_ = {svc.classes_}, expected [0, 1]")
        self.sv = np.asarray(svc.support_vectors_, dtype=np.float64)
        self.coef = np.asarray(svc.dual_coef_, dtype=np.float64).ravel()
        self.b = float(np.asarray(svc.intercept_).ravel()[0])
        g = getattr(svc, "_gamma", None)
        if g is None:
            g = svc.gamma
        if isinstance(g, str):
            raise ValueError("cannot resolve gamma")
        self.gamma = float(g)
        self.sv_sq = (self.sv ** 2).sum(axis=1)
        self.batch = batch
        self.n_queries = 0
        self.n_grad_calls = 0

    def _k(self, x):
        d2 = (x ** 2).sum(axis=1, keepdims=True) + self.sv_sq[None, :] \
             - 2.0 * (x @ self.sv.T)
        np.maximum(d2, 0.0, out=d2)
        return np.exp(-self.gamma * d2)

    def decision(self, x):
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(len(x))
        for i in range(0, len(x), self.batch):
            out[i:i + self.batch] = self._k(x[i:i + self.batch]) @ self.coef + self.b
        return out

    def predict(self, x):
        self.n_queries += len(x)
        return (self.decision(x) > 0).astype(int)

    def grad_decision(self, x):
        x = np.asarray(x, dtype=np.float64)
        g = np.empty_like(x)
        for i in range(0, len(x), self.batch):
            xb = x[i:i + self.batch]
            w = self._k(xb) * self.coef[None, :]
            g[i:i + self.batch] = -2.0 * self.gamma * (
                xb * w.sum(axis=1, keepdims=True) - w @ self.sv)
        return g

    def loss_grad(self, x, y):
        self.n_grad_calls += 1
        sign = np.where(np.asarray(y) == 1, -1.0, 1.0)
        return sign[:, None] * self.grad_decision(x)

    def jacobian_target(self, x, target_class=0):
        self.n_grad_calls += 1
        g = self.grad_decision(x)
        return -g if target_class == 0 else g


def verify_rbfsvm(fast, svc, X):
    """Abort unless the re-implementation matches sklearn.

    Uses its OWN generator so it never touches the replayed stream.
    """
    vr = np.random.default_rng(12345)
    d_sk = svc.decision_function(X[:2000])
    d_me = fast.decision(X[:2000])
    err = float(np.abs(d_sk - d_me).max())
    agree = float((svc.predict(X[:20000]) ==
                   (fast.decision(X[:20000]) > 0).astype(int)).mean())
    pts = X[vr.choice(len(X), 6, replace=False)]
    g = fast.grad_decision(pts)
    h, worst = 1e-5, 0.0
    for r in range(len(pts)):
        for j in vr.choice(X.shape[1], 8, replace=False):
            e = np.zeros(X.shape[1]); e[j] = h
            fd = (fast.decision((pts[r] + e)[None])[0]
                  - fast.decision((pts[r] - e)[None])[0]) / (2 * h)
            worst = max(worst, abs(fd - g[r, j]) / (abs(fd) + 1e-8))
    print(f"    decision |diff| {err:.2e}   agreement {agree:.6f}   "
          f"gradient rel err {worst:.2e}")
    if err > 1e-6 or agree < 0.99999 or worst > 1e-3:
        raise SystemExit("RBFSVM does not match sklearn. Stopping.")


# ===========================================================================
# Load
# ===========================================================================
print("=" * 72)
print("STAGE 0 — load")
print("=" * 72)

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)
mut   = s.mutable_mask()

Xtr = np.load(f"{R}/processed/x_train.npy")
ytr = np.load(f"{R}/processed/y_train.npy")
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)

for p in (f"{OUT_DIR}/SVM.joblib", f"{R}/processed/adv_train_SVM.npy"):
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}. This script needs the hardened model "
                         "and the saved pool from the earlier run.")

base   = joblib.load(f"{R}/models/SVM.joblib")
svm_h  = joblib.load(f"{OUT_DIR}/SVM.joblib")
pool   = np.load(f"{R}/processed/adv_train_SVM.npy")
orig_fast = RBFSVM(base)
hard_fast = RBFSVM(svm_h)
pinned_gamma = orig_fast.gamma
print(f"  train {Xtr.shape}  test {Xte.shape}  pool {pool.shape}")
print(f"  original n_SV {int(base.n_support_.sum())}   "
      f"hardened n_SV {int(svm_h.n_support_.sum())}   gamma {pinned_gamma:.6f}")
print("  verifying numpy SVM against sklearn:")
verify_rbfsvm(orig_fast, base, Xte)
verify_rbfsvm(hard_fast, svm_h, Xte)


# ===========================================================================
# 1. Rebuild the exact clean subset the hardened model was fitted on
# ===========================================================================
def replay_subset_indices():
    """Replay, in order, every draw from the original run's shared stream.

    The original run consumed `rng = default_rng(42)` in this sequence:
      MLP:  clean subset, then one attack-flow draw per round
      SVM:  verify_rbfsvm (1 point draw + 6 coordinate draws),
            the adversarial-pool draw,
            then the per-class clean subset draws.
    """
    r = np.random.default_rng(SEED)
    r.choice(len(Xtr), MLP_N_CLEAN, replace=False)
    att = np.where(ytr == 1)[0]
    for _ in range(MLP_ROUNDS):
        r.choice(att, MLP_N_GEN, replace=False)
    r.choice(len(Xte), VERIFY_PTS, replace=False)
    for _ in range(VERIFY_PTS):
        r.choice(Xte.shape[1], VERIFY_COORDS, replace=False)
    r.choice(att, SVM_N_GEN, replace=False)
    idx = []
    for cls in (0, 1):
        ci = np.where(ytr == cls)[0]
        n = int(round(SVM_N_TOTAL * len(ci) / len(ytr)))
        idx.append(r.choice(ci, n, replace=False))
    return np.concatenate(idx)


def support_vector_coverage(svc, X_clean, X_pool):
    """Fraction of the hardened model's SVs found among the rebuilt rows.

    A support vector is stored as an exact float64 copy of a training row, so
    a correct reconstruction gives 1.0 and a wrong one gives roughly the
    sampling overlap (about 0.14 here).
    """
    rows_clean = {np.ascontiguousarray(r).tobytes() for r in X_clean}
    rows_pool = {np.ascontiguousarray(r).tobytes() for r in X_pool}
    in_clean = in_pool = missing = 0
    for v in np.asarray(svc.support_vectors_, dtype=np.float64):
        b = np.ascontiguousarray(v).tobytes()
        if b in rows_clean:
            in_clean += 1
        elif b in rows_pool:
            in_pool += 1
        else:
            missing += 1
    n = in_clean + in_pool + missing
    return in_clean / n, in_pool / n, missing / n


print("\n" + "=" * 72)
print("STAGE 1 — reconstruct and PROVE the clean subset")
print("=" * 72)
idx = replay_subset_indices()
Xs = Xtr[idx].astype(np.float64)
ys = ytr[idx]
print(f"  rebuilt subset: {len(Xs):,} rows, attack fraction {ys.mean():.4f} "
      f"(earlier run printed 0.2178)")

c_frac, p_frac, m_frac = support_vector_coverage(
    svm_h, Xs, pool.astype(np.float64))
print(f"  hardened support vectors found in: clean subset {c_frac:.4f}   "
      f"adversarial pool {p_frac:.4f}   NOT FOUND {m_frac:.4f}")
if m_frac > 0.001:
    raise SystemExit(
        f"{m_frac:.1%} of the hardened SVM's support vectors are not in the "
        "rebuilt subset, so it is not the subset the hardened model was "
        "fitted on. A control on it would be invalid. Check that the "
        "constants at the top match the original run (MLP_N_CLEAN, "
        "MLP_N_GEN, MLP_ROUNDS, SVM_N_GEN, SVM_N_TOTAL).")
print("  subset PROVEN identical to the hardened fit's clean rows.")


# ===========================================================================
# 2. Fit the control
# ===========================================================================
print("\n" + "=" * 72)
print("STAGE 2 — fit the clean control")
print("=" * 72)

ctrl_path = f"{OUT_DIR}/SVM_control.joblib"
ctrl_prob = True
if os.path.exists(ctrl_path):
    print(f"  found {ctrl_path}, reloading instead of refitting")
    svm_c = joblib.load(ctrl_path)
else:
    # Does probability=True change the decision function? Test small first.
    sub = np.random.default_rng(5).choice(len(Xs), 4000, replace=False)
    a = clone(base).set_params(gamma=pinned_gamma, probability=True).fit(Xs[sub], ys[sub])
    b = clone(base).set_params(gamma=pinned_gamma, probability=False).fit(Xs[sub], ys[sub])
    dd = float(np.abs(a.decision_function(Xs[:2000]) - b.decision_function(Xs[:2000])).max())
    print(f"  probability flag changes the decision function by {dd:.2e}")
    ctrl_prob = dd > 1e-8
    if ctrl_prob:
        print("  it DOES change it here. Keeping probability=True; expect ~85 min.")
    else:
        print("  it does not. Dropping probability=True for the control; the")
        print("  hardened fit used True, which only adds the Platt calibration.")

    m = clone(base).set_params(gamma=pinned_gamma, cache_size=2000,
                               probability=ctrl_prob)
    print(f"  fitting control on {len(Xs):,} clean rows ...")
    t0 = time.time()
    m.fit(Xs, ys)
    joblib.dump(m, ctrl_path)
    svm_c = m
    print(f"  fitted in {(time.time()-t0)/60:.0f} min, n_SV={int(m.n_support_.sum())}")

ctrl_fast = RBFSVM(svm_c)
verify_rbfsvm(ctrl_fast, svm_c, Xte)


# ===========================================================================
# 3. Evaluate: same sample, same seeds, same attacks as the earlier run
# ===========================================================================
def pgd_on(model, x0, y0, proj, seed):
    return A.pgd(model, x0, y0, proj, eps=PGD_EPS, steps=PGD_STEPS, seed=seed)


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


def clean_metrics(model):
    p = model.predict(Xte)
    return dict(accuracy=float(accuracy_score(yte, p)),
                recall=float(recall_score(yte, p)),
                precision=float(precision_score(yte, p, zero_division=0)),
                n_errors=int((p != yte).sum()))


print("\n" + "=" * 72)
print("STAGE 3 — evaluation")
print("=" * 72)

# identical sample to the earlier run (same function, n, cap and seed)
sel_eval, comp_eval = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL,
                                                 cap=120, seed=SEED + 11)
xq, yq = Xte[sel_eval], yte[sel_eval]


def evaluate_variant(tag, model):
    out = {"clean": clean_metrics(model)}
    print(f"\n  [{tag}] clean acc={out['clean']['accuracy']:.4f} "
          f"rec={out['clean']['recall']:.4f} errors={out['clean']['n_errors']}")
    for k in K_EVAL:
        proj = A.make_projector("consistent", s, B, space,
                                budget=C.RelativeBudget(s, k=k))
        base_q = space.to_raw(proj(xq, xq))

        adv = pgd_on(model, xq, yq, proj, SEED)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        r = A.attack_success_rate(model, adv, xq, yq, valid)
        rel = np.abs(space.to_raw(adv) - base_q) / np.maximum(np.abs(base_q), 1e-9)
        r["moved"] = float((rel > 0.01).any(axis=1).mean())
        out[f"pgd_k{k}"] = r

        adv = A.jsma(model, xq, yq, proj, s, theta=0.1, max_features=6)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        out[f"jsma_k{k}"] = A.attack_success_rate(model, adv, xq, yq, valid)

        found, evas = find_evasions(model, xq, yq, proj, N_DRAWS, SEED)
        valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
        out[f"random_k{k}"] = A.attack_success_rate(model, evas, xq, yq,
                                                    valid & found)
        print(f"    k={k:<5} PGD {out[f'pgd_k{k}']['asr']:.4f} "
              f"(moved {out[f'pgd_k{k}']['moved']:.2f})   "
              f"JSMA {out[f'jsma_k{k}']['asr']:.4f}   "
              f"random {out[f'random_k{k}']['asr']:.4f}")
    return out


res = {"original": evaluate_variant("original", orig_fast),
       "hardened": evaluate_variant("hardened", hard_fast),
       "control":  evaluate_variant("control", ctrl_fast)}


# ===========================================================================
# 4. Verdict
# ===========================================================================
print("\n" + "=" * 72)
print("REPRODUCIBILITY — do original and hardened match the earlier run?")
print("=" * 72)
worst = 0.0
for v, d in EARLIER.items():
    for key, ref in d.items():
        got = res[v][key]["asr"]
        worst = max(worst, abs(got - ref))
        print(f"  {v:9s} {key:12s} earlier {ref:.4f}   now {got:.4f}")
print(f"  largest difference {worst:.4f}  ->  "
      f"{'reproduces' if worst < 0.0006 else 'DOES NOT reproduce; investigate before trusting the control'}")

print("\n" + "=" * 72)
print("SUMMARY — SVM attack success rate, original / control / hardened")
print("=" * 72)
print("  " + "attack".ljust(16) + "".join(f"{('k='+str(k)):>26}" for k in K_EVAL))
for atk, label in (("pgd", "PGD (seen)"), ("jsma", "JSMA (unseen)"),
                   ("random", "random (unseen)")):
    row = "  " + label.ljust(16)
    for k in K_EVAL:
        cell = " ".join(f"{res[v][f'{atk}_k{k}']['asr']:>7.4f}"
                        for v in ("original", "control", "hardened"))
        row += f"{cell:>26}"
    print(row)

print("\n  How much of the original -> hardened gain does the control already deliver?")
print("  (random search, the strongest attack on the SVM)")
attribution = {}
for k in K_EVAL:
    o = res["original"][f"random_k{k}"]["asr"]
    c = res["control"][f"random_k{k}"]["asr"]
    h = res["hardened"][f"random_k{k}"]["asr"]
    share = (o - c) / (o - h) if abs(o - h) > 1e-9 else float("nan")
    attribution[f"k{k}"] = float(share)
    print(f"    k={k:<5} original {o:.4f}  control {c:.4f}  hardened {h:.4f}"
          f"   control explains {share:+.0%}")

o, c, h = (res[v]["random_k1.5"]["asr"] for v in ("original", "control", "hardened"))
den = o
print(f"\n  reduction vs original at k=1.5 (random): hardened {1-h/den:.0%}, "
      f"control {1-c/den:.0%}")

json.dump({"config": {"seed": SEED, "k_eval": K_EVAL, "n_eval": N_EVAL,
                      "n_draws": N_DRAWS, "svm_n_total": SVM_N_TOTAL,
                      "svm_n_gen": SVM_N_GEN, "pinned_gamma": pinned_gamma,
                      "control_probability_flag": ctrl_prob,
                      "subset_check": {"clean": c_frac, "pool": p_frac,
                                       "missing": m_frac},
                      "eval_composition": comp_eval},
           "results": res, "control_attribution_random": attribution},
          open(f"{R}/svm_control_summary.json", "w"), indent=2, default=float)
print(f"\nwrote {R}/svm_control_summary.json   [total {(time.time()-t_start)/60:.0f} min]")