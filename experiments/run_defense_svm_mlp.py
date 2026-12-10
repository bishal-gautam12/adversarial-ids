"""
run_defense_svm_mlp.py — adversarial training for the MLP and the SVM.

Run from the repo root:   python experiments/run_defense_svm_mlp.py

Companion to run_defense.py, which hardened RandomForest and XGBoost. The
design differs because these two models differ from the trees in the one way
that matters here: THEY ARE DIFFERENTIABLE.

WHY PGD ON THE MODEL'S OWN GRADIENTS
------------------------------------
For the trees, random search generated the training data because gradient
attacks cannot see a piecewise-constant function. The MLP and the RBF-kernel
SVM have usable gradients, and the defender owns the model, so white-box
access is a legitimate way to generate training data. This is standard
adversarial training and it is cheap.

The consequence is the evaluation design. The training attack is PGD on the
model itself. The attacks the model has NEVER seen are JSMA and the
gradient-free random-search oracle. The oracle is the important one:

    GRADIENT MASKING. A model can learn to make its gradients uninformative
    without becoming robust. PGD then fails against it and the model looks
    hardened, while a gradient-free attack walks straight through. If PGD
    success collapses but random-search success does not, the defence has
    masked gradients and has not removed evasions. That outcome is not
    hypothetical: Section 5.3 already showed random search beating PGD on
    the undefended MLP (0.51 vs 0.40).

CONTROLS (built in from the start, not retrofitted)
---------------------------------------------------
MLP   fine-tuned from the original weights. The control is fine-tuned for the
      identical rounds/epochs/learning rate on the identical clean subset
      with no adversarial rows. Class weights come from the FULL training
      set in both cases (the tree experiment recomputed them from the
      subset, which was an uncontrolled difference).
      Residual confound: the hardened run takes more optimizer steps per
      epoch because it has more rows. State it.

SVM   the original SVM was already fitted on a 200,000-row subsample, so
      keeping the hardened fit at ~200k rows removes the training-set-size
      confound that explained half the tree gains. The remaining difference
      from the original is a fresh random draw, which is why an optional
      size-matched clean control exists (RUN_SVM_CONTROL, one more fit).
      gamma is PINNED to the original's resolved value: with gamma="scale"
      it would silently change when adversarial rows alter the data variance.

SPEED
-----
sklearn's SVC.predict is single-threaded libsvm: ~1 ms per row at ~4,600
support vectors. RBFSVM below re-implements the decision function with one
BLAS matmul, about 30x faster, and provides the analytic gradient. It is
verified against sklearn in Stage 0 and the script aborts if they disagree.
The only slow step left is the refit itself (~1 hour, not resumable). The
adversarial pool is saved before the fit and an existing hardened model is
reloaded rather than refitted, so an interruption does not cost the pool.

REPEATING WITH OTHER TRAINING SEEDS
-----------------------------------
    python experiments/run_defense_svm_mlp.py --seed 7 --only svm --svm-control

--seed changes only the TRAINING randomness (which training attack flows
are PGD'd into the pool, the 200k clean subset, the PGD start points). The
evaluation sample and the evaluation attacks stay on seed 42, so differences
between seeds reflect training alone and the "original" column must
reproduce the seed-42 run. Any non-default run writes to its own files
(models_adv/SVM_s7.joblib, processed/adv_train_SVM_s7.npy,
defense_svm_mlp_summary_s7.json) and never touches the main results.
An --only mlp run writes defense_mlp_summary_s7.json instead, so it cannot
overwrite the SVM summary of the same seed, and no non-default run
overwrites an existing summary:
    python experiments/run_defense_svm_mlp.py --seed 7 --only mlp
compare_svm_seeds.py and compare_tree_mlp_seeds.py put the seeds side by side.
--svm-control fits the size-matched control on the same in-process subset
as the hardened model. An interrupted run can simply be restarted: the saved
pool and any finished model are reused, and the random stream stays aligned,
so the same clean subset is rebuilt (the log prints its fingerprint). In
non-default runs probability=False is used for both fits: it only adds Platt
calibration, leaves the decision function unchanged (checked in
run_svm_control.py) and halves the fit time.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import argparse
import hashlib
import os
import time

import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, precision_score

from src.config import load_config
from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

# ---------------------------------------------------------------------------
R              = "results/cicids2017"
OUT_DIR        = f"{R}/models_adv"
K_GEN          = 5.0          # budget the training adversarials are made at
K_EVAL         = [1.5, 5.0, 20.0]
PGD_EPS        = 1.0          # eps unbound, so k is the only constraint
PGD_STEPS      = 40
ap = argparse.ArgumentParser(description="Adversarial training for the MLP and the SVM.")
ap.add_argument("--seed", type=int, default=42, help="training seed (evaluation stays on 42)")
ap.add_argument("--only", choices=["all", "mlp", "svm"], default="all")
ap.add_argument("--svm-control", action="store_true", help="also fit the size-matched SVM control")
args = ap.parse_args()

SEED           = args.seed    # training randomness
EVAL_SEED      = 42           # evaluation sample and evaluation attacks: fixed
DEFAULT_RUN    = (args.seed == 42 and args.only == "all" and not args.svm_control)
TAG            = "" if DEFAULT_RUN else f"_s{args.seed}"   # non-default runs never overwrite

OUT_JSON       = (f"{R}/defense_mlp_summary_s{args.seed}.json" if args.only == "mlp"
                  and not DEFAULT_RUN else f"{R}/defense_svm_mlp_summary{TAG}.json")
if not DEFAULT_RUN and os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run seed {args.seed}.")

RUN_MLP        = args.only in ("all", "mlp")
RUN_SVM        = args.only in ("all", "svm")
RUN_MLP_CONTROL = RUN_MLP
RUN_SVM_CONTROL = args.svm_control    # +1 SVM fit. See header for why optional.

# MLP
MLP_ROUNDS     = 3            # generate against the CURRENT model each round
MLP_N_GEN      = 20000        # training attack flows PGD'd per round
MLP_N_CLEAN    = 200000       # clean rows in every fine-tune
MLP_EPOCHS     = 3            # epochs per round
MLP_LR_SCALE   = 0.3          # fine-tune lr = config lr * this (both arms)

# SVM
SVM_N_TOTAL    = 200000       # clean rows in the fit (matches the original)
SVM_N_GEN      = 10000        # training attack flows PGD'd, one round only

# evaluation (same sample for every variant of every model)
N_EVAL         = 1000
N_DRAWS        = 1500
# ---------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
t_start = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# RBF SVM: exact numpy decision function + analytic gradient
# ===========================================================================
class RBFSVM:
    """Fast, differentiable re-implementation of a fitted binary RBF SVC.

        f(x) = sum_i  a_i * exp(-gamma * ||x - sv_i||^2)  +  b
        grad f(x) = -2 gamma * [ x * sum_i w_i  -  sum_i w_i sv_i ],
                    w_i = a_i * K(x, sv_i)

    Class 1 (attack) when f(x) > 0, matching sklearn for classes_ == [0, 1].
    """

    def __init__(self, svc, batch=4096):
        if not isinstance(svc, SVC) or svc.kernel != "rbf":
            raise TypeError(f"expected an RBF SVC, got {type(svc).__name__}"
                            f" kernel={getattr(svc, 'kernel', None)}")
        if list(svc.classes_) != [0, 1]:
            raise ValueError(f"classes_ = {svc.classes_}, expected [0, 1]")
        self.sv = np.asarray(svc.support_vectors_, dtype=np.float64)
        self.coef = np.asarray(svc.dual_coef_, dtype=np.float64).ravel()
        self.b = float(np.asarray(svc.intercept_).ravel()[0])
        g = getattr(svc, "_gamma", None)
        if g is None:
            g = svc.gamma
        if isinstance(g, str):
            raise ValueError("cannot resolve gamma; refit with a numeric gamma")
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
        """Ascent direction toward the wrong side of the boundary."""
        self.n_grad_calls += 1
        sign = np.where(np.asarray(y) == 1, -1.0, 1.0)
        return sign[:, None] * self.grad_decision(x)

    def jacobian_target(self, x, target_class=0):
        """d(score of target_class)/dx, for JSMA. Scores are (-f, +f)."""
        self.n_grad_calls += 1
        g = self.grad_decision(x)
        return -g if target_class == 0 else g


def verify_rbfsvm(fast, svc, X, y, n_grad_pts=6):
    """Abort unless the re-implementation matches sklearn."""
    d_sk = svc.decision_function(X[:2000])
    d_me = fast.decision(X[:2000])
    err = float(np.abs(d_sk - d_me).max())
    p_sk = svc.predict(X[:20000])
    p_me = (fast.decision(X[:20000]) > 0).astype(int)
    agree = float((p_sk == p_me).mean())
    print(f"    decision max |diff| vs sklearn : {err:.3e}")
    print(f"    prediction agreement (20k rows): {agree:.6f}")

    # analytic gradient vs central finite differences
    pts = X[rng.choice(len(X), n_grad_pts, replace=False)]
    g = fast.grad_decision(pts)
    h, worst = 1e-5, 0.0
    for r in range(n_grad_pts):
        for j in rng.choice(X.shape[1], 8, replace=False):
            e = np.zeros(X.shape[1]); e[j] = h
            fd = (fast.decision((pts[r] + e)[None])[0]
                  - fast.decision((pts[r] - e)[None])[0]) / (2 * h)
            worst = max(worst, abs(fd - g[r, j]) / (abs(fd) + 1e-8))
    print(f"    gradient max rel err vs finite diff: {worst:.3e}")
    if err > 1e-6 or agree < 0.99999 or worst > 1e-3:
        raise SystemExit("RBFSVM does not match sklearn. Do not proceed — every "
                         "SVM number below would be wrong.")
    print("    RBFSVM verified")


# ===========================================================================
# Load
# ===========================================================================
print("=" * 72)
print("STAGE 0 — load and verify")
print("=" * 72)

cfg = load_config()
pm = cfg["models"]["mlp"]

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)
mut   = s.mutable_mask()

Xtr = np.load(f"{R}/processed/x_train.npy")            # float32 on disk
ytr = np.load(f"{R}/processed/y_train.npy")
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)

proj_gen = A.make_projector("consistent", s, B, space,
                            budget=C.RelativeBudget(s, k=K_GEN))

sel_eval, comp_eval = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL,
                                                 cap=120, seed=EVAL_SEED + 11)
xq, yq, fq = Xte[sel_eval], yte[sel_eval], fam[sel_eval]

print(f"\n  train {Xtr.shape}  test {Xte.shape}  device {dev}")
print(f"  generation k={K_GEN}   evaluation k={K_EVAL}   eval flows={N_EVAL}")


def pgd_on(model, x0, y0, proj, seed):
    return A.pgd(model, x0, y0, proj, eps=PGD_EPS, steps=PGD_STEPS, seed=seed)


def find_evasions(model, x0, y0, proj, n_draws, seed):
    """Gradient-free random search inside the feasible box (the oracle)."""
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
                precision=float(precision_score(yte, p, zero_division=0)))


def evaluate_variant(tag, model):
    """Adaptive PGD, JSMA and the gradient-free oracle at every budget.

    PGD is crafted ON THIS MODEL. Attacking a hardened model with examples
    made against the original would be a transfer test, not an adaptive one,
    and would flatter the defence.
    """
    out = {"clean": clean_metrics(model)}
    print(f"\n  [{tag}] clean acc={out['clean']['accuracy']:.4f} "
          f"rec={out['clean']['recall']:.4f}")
    for k in K_EVAL:
        proj = A.make_projector("consistent", s, B, space,
                                budget=C.RelativeBudget(s, k=k))
        base = proj(xq, xq)
        raw_base = space.to_raw(base)

        adv = pgd_on(model, xq, yq, proj, EVAL_SEED)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        r = A.attack_success_rate(model, adv, xq, yq, valid)
        rel = np.abs(space.to_raw(adv) - raw_base) / np.maximum(np.abs(raw_base), 1e-9)
        r["moved"] = float((rel > 0.01).any(axis=1).mean())
        out[f"pgd_k{k}"] = r

        adv = A.jsma(model, xq, yq, proj, s, theta=0.1, max_features=6)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        out[f"jsma_k{k}"] = A.attack_success_rate(model, adv, xq, yq, valid)

        found, evas = find_evasions(model, xq, yq, proj, N_DRAWS, EVAL_SEED)
        valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
        out[f"random_k{k}"] = A.attack_success_rate(model, evas, xq, yq,
                                                    valid & found)
        print(f"    k={k:<5} PGD {out[f'pgd_k{k}']['asr']:.4f} "
              f"(moved {out[f'pgd_k{k}']['moved']:.2f})   "
              f"JSMA {out[f'jsma_k{k}']['asr']:.4f}   "
              f"random {out[f'random_k{k}']['asr']:.4f}")
    return out


def drr(orig, var):
    """Defence Recovery Rate on the attack the defence was trained against.

    CAUTION: this mixes populations (full-test clean accuracy times 1 - ASR on
    the evaluation flows). The report and dashboard use the one-population DRR
    from scripts/export_dashboard_summary.py instead; do not quote this value.
    """
    ac0, ac1 = orig["clean"]["accuracy"], var["clean"]["accuracy"]
    a0 = ac0 * (1 - orig["pgd_k1.5"]["asr"])
    a1 = ac1 * (1 - var["pgd_k1.5"]["asr"])
    den = ac0 - a0
    return float((a1 - a0) / den) if den > 1e-9 else None


results = {}

# ===========================================================================
# MLP
# ===========================================================================
if RUN_MLP:
    print("\n" + "=" * 72)
    print("MLP — adversarial training (PGD on the current model, multi-round)")
    print("=" * 72)

    arch = json.load(open(f"{R}/models/MLP_arch.json"))
    counts = np.bincount(ytr, minlength=2).astype(np.float32)
    weights_t = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)),
                             dtype=torch.float32, device=dev)
    print(f"  class weights from the FULL training set: {weights_t.cpu().numpy()}")

    def load_mlp():
        net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]),
                  arch["dropout"]).to(dev)
        net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
        return net.eval()

    clean_idx = rng.choice(len(Xtr), MLP_N_CLEAN, replace=False)
    Xc = Xtr[clean_idx].astype(np.float32)
    yc = ytr[clean_idx]
    att_idx = np.where(ytr == 1)[0]

    def finetune(net, X, y, tag, seed):
        g = np.random.default_rng(seed)
        opt = torch.optim.Adam(net.parameters(), lr=pm["lr"] * MLP_LR_SCALE,
                               weight_decay=pm["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(weight=weights_t)
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
        bs = pm["batch_size"]
        net.train()
        for ep in range(MLP_EPOCHS):
            perm = torch.tensor(g.permutation(len(X)))
            tot = 0.0
            for i in range(0, len(X), bs):
                idx = perm[i:i + bs]
                xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            print(f"      {tag} epoch {ep+1}/{MLP_EPOCHS}  loss={tot/len(X):.4f}")
        net.eval()

    # ---- hardened ---------------------------------------------------------
    net_h = load_mlp()
    pool = []
    gen_log = []
    for rd in range(MLP_ROUNDS):
        sel = rng.choice(att_idx, MLP_N_GEN, replace=False)
        xa = Xtr[sel].astype(np.float64)
        ya = ytr[sel]
        wrapper = A.TorchModel(net_h, dev)
        t0 = time.time()
        adv = pgd_on(wrapper, xa, ya, proj_gen, SEED + rd)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xa), s, B)
        evaded = float((wrapper.predict(adv) != ya).mean())
        pool.append(adv[valid].astype(np.float32))
        gen_log.append({"round": rd + 1, "evaded_current_model": evaded,
                        "valid_fraction": float(valid.mean()),
                        "pool_size": int(sum(len(p) for p in pool))})
        print(f"  round {rd+1}/{MLP_ROUNDS}: PGD evades the CURRENT model on "
              f"{evaded:.4f} of training flows, valid {valid.mean():.4f}, "
              f"pool {gen_log[-1]['pool_size']:,}  [{time.time()-t0:.0f}s]")
        Xp = np.vstack(pool)
        X_all = np.vstack([Xc, Xp])
        y_all = np.concatenate([yc, np.ones(len(Xp), dtype=int)])
        finetune(net_h, X_all, y_all, f"hardened r{rd+1}", SEED + 100 + rd)

    torch.save(net_h.state_dict(), f"{OUT_DIR}/MLP{TAG}.pt")
    np.save(f"{R}/processed/adv_train_MLP{TAG}.npy", np.vstack(pool))

    # ---- control: same schedule, no adversarial rows ----------------------
    net_c = None
    if RUN_MLP_CONTROL:
        print("\n  control: identical rounds/epochs/lr/clean subset, NO adversarial rows")
        net_c = load_mlp()
        for rd in range(MLP_ROUNDS):
            finetune(net_c, Xc, yc, f"control r{rd+1}", SEED + 100 + rd)
        torch.save(net_c.state_dict(), f"{OUT_DIR}/MLP_control{TAG}.pt")

    print("\n" + "-" * 72)
    print("  MLP evaluation")
    print("-" * 72)
    res = {"original": evaluate_variant("original", A.TorchModel(load_mlp(), dev)),
           "hardened": evaluate_variant("hardened", A.TorchModel(net_h, dev))}
    if net_c is not None:
        res["control"] = evaluate_variant("control", A.TorchModel(net_c, dev))
    res["DRR_pgd_k1.5"] = drr(res["original"], res["hardened"])
    res["generation_log"] = gen_log
    results["MLP"] = res


# ===========================================================================
# SVM
# ===========================================================================
if RUN_SVM:
    print("\n" + "=" * 72)
    print("SVM — adversarial training (analytic-gradient PGD, one round)")
    print("=" * 72)

    base = joblib.load(f"{R}/models/SVM.joblib")
    print(f"  loaded {type(base).__name__}: kernel={getattr(base,'kernel',None)}  "
          f"n_SV={int(np.sum(base.n_support_)) if hasattr(base,'n_support_') else '?'}  "
          f"gamma={getattr(base,'_gamma',getattr(base,'gamma',None))}  "
          f"class_weight={getattr(base,'class_weight',None)}  "
          f"probability={getattr(base,'probability',None)}")
    orig_fast = RBFSVM(base)
    print("  verifying the numpy re-implementation against sklearn:")
    verify_rbfsvm(orig_fast, base, Xte, yte)
    pinned_gamma = orig_fast.gamma

    # ---- adversarial pool, generated against the ORIGINAL SVM -------------
    pool_path = f"{R}/processed/adv_train_SVM{TAG}.npy"
    # Draw the pool's training rows even when the pool is reused, so the
    # random stream (and therefore the clean fit subset below) is the same
    # as in a fresh run. Skipping this draw on a restart silently gave the
    # hardened model and a later control different clean subsets.
    att_idx = np.where(ytr == 1)[0]
    sel = rng.choice(att_idx, SVM_N_GEN, replace=False)
    if os.path.exists(pool_path):
        pool_svm = np.load(pool_path)
        print(f"\n  reusing saved adversarial pool: {len(pool_svm):,} rows")
    else:
        xa, ya = Xtr[sel].astype(np.float64), ytr[sel]
        g0 = orig_fast.grad_decision(xa[:2000])
        zero = float((np.abs(g0).max(axis=1) == 0).mean())
        print(f"\n  gradient check on training attacks: {zero:.4f} of rows have an "
              f"all-zero gradient (kernel underflow)")
        t0 = time.time()
        adv = pgd_on(orig_fast, xa, ya, proj_gen, SEED)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xa), s, B)
        evaded = float((orig_fast.predict(adv) != ya).mean())
        print(f"  PGD on the SVM evades {evaded:.4f} of training attack flows at "
              f"k={K_GEN}; valid {valid.mean():.4f}  [{time.time()-t0:.0f}s]")
        pool_svm = adv[valid].astype(np.float32)
        np.save(pool_path, pool_svm)
        print(f"  pool saved: {len(pool_svm):,} rows -> {pool_path}")

    # ---- the fit subset: same size as the original, stratified ------------
    idx = []
    for cls in (0, 1):
        ci = np.where(ytr == cls)[0]
        n = int(round(SVM_N_TOTAL * len(ci) / len(ytr)))
        idx.append(rng.choice(ci, n, replace=False))
    idx = np.concatenate(idx)
    Xs, ys = Xtr[idx].astype(np.float64), ytr[idx]
    subset_sha1 = hashlib.sha1(np.sort(idx).tobytes()).hexdigest()[:12]
    print(f"\n  clean fit subset: {len(Xs):,} rows, attack fraction {ys.mean():.4f}, "
          f"fingerprint {subset_sha1}")

    def fit_svm(X, y, path, label):
        if os.path.exists(path):
            print(f"  {label}: found {path}, reloading instead of refitting")
            return joblib.load(path)
        m = clone(base)
        # gamma pinned so it cannot drift with the data variance; a larger
        # kernel cache speeds the fit without changing the solution.
        m.set_params(gamma=pinned_gamma, cache_size=2000)
        if not DEFAULT_RUN:
            m.set_params(probability=False)   # decision function unchanged; ~2x faster
        print(f"  {label}: fitting on {len(X):,} rows. ~1 hour. Not resumable.")
        t0 = time.time()
        m.fit(X, y)
        joblib.dump(m, path)
        print(f"  {label}: fitted in {(time.time()-t0)/60:.0f} min, "
              f"n_SV={int(m.n_support_.sum())}")
        return m

    X_h = np.vstack([Xs, pool_svm.astype(np.float64)])
    y_h = np.concatenate([ys, np.ones(len(pool_svm), dtype=int)])
    svm_h = fit_svm(X_h, y_h, f"{OUT_DIR}/SVM{TAG}.joblib", "hardened")
    hard_fast = RBFSVM(svm_h)
    verify_rbfsvm(hard_fast, svm_h, Xte, yte)

    ctrl_fast = None
    if RUN_SVM_CONTROL:
        svm_c = fit_svm(Xs, ys, f"{OUT_DIR}/SVM_control{TAG}.joblib", "control")
        ctrl_fast = RBFSVM(svm_c)
        verify_rbfsvm(ctrl_fast, svm_c, Xte, yte)

    print("\n" + "-" * 72)
    print("  SVM evaluation")
    print("-" * 72)
    res = {"original": evaluate_variant("original", orig_fast),
           "hardened": evaluate_variant("hardened", hard_fast)}
    if ctrl_fast is not None:
        res["control"] = evaluate_variant("control", ctrl_fast)
    res["DRR_pgd_k1.5"] = drr(res["original"], res["hardened"])
    res["pool_size"] = int(len(pool_svm))
    res["subset_sha1"] = subset_sha1
    res["pinned_gamma"] = pinned_gamma
    results["SVM"] = res


# ===========================================================================
# Summary and the gradient-masking verdict
# ===========================================================================
print("\n" + "=" * 72)
print("SUMMARY — attack success rate, original / [control] / hardened")
print("=" * 72)
for model_name, res in results.items():
    variants = [v for v in ("original", "control", "hardened") if v in res]
    print(f"\n  {model_name}   clean acc: " + "   ".join(
        f"{v} {res[v]['clean']['accuracy']:.4f}" for v in variants))
    print("  " + "attack".ljust(14) + "".join(f"{('k='+str(k)):>{9*len(variants)+3}}"
                                             for k in K_EVAL))
    for atk, label in (("pgd", "PGD (seen)"), ("jsma", "JSMA (unseen)"),
                       ("random", "random (unseen)")):
        row = "  " + label.ljust(14)
        for k in K_EVAL:
            cell = " ".join(f"{res[v][f'{atk}_k{k}']['asr']:>7.4f}" for v in variants)
            row += f"{cell:>{9*len(variants)+3}}"
        print(row)
    print(f"  DRR vs PGD at k=1.5: {res['DRR_pgd_k1.5']}")

    # gradient-masking guard
    o, h = res["original"], res["hardened"]
    pgd_drop = 1 - h["pgd_k5.0"]["asr"] / max(o["pgd_k5.0"]["asr"], 1e-9)
    rnd_drop = 1 - h["random_k5.0"]["asr"] / max(o["random_k5.0"]["asr"], 1e-9)
    print(f"\n  gradient-masking check at k=5: PGD success fell {pgd_drop:.0%}, "
          f"random-search success fell {rnd_drop:.0%}")
    if pgd_drop > 0.5 and rnd_drop < 0.5 * pgd_drop:
        print("    -> PGD collapsed but the gradient-free oracle did not. This is")
        print("       the signature of GRADIENT MASKING, not robustness. Do not")
        print("       report the PGD reduction as a robustness gain.")
    elif pgd_drop > 0.5 and rnd_drop > 0.5:
        print("    -> both fell. The defence removed evasions, not just gradients.")
    else:
        print("    -> modest reduction. Report as is.")

out_json = OUT_JSON
json.dump({"config": {"k_gen": K_GEN, "k_eval": K_EVAL, "seed": SEED,
                      "eval_seed": EVAL_SEED, "only": args.only,
                      "svm_control": RUN_SVM_CONTROL, "default_run": DEFAULT_RUN,
                      "pgd_eps": PGD_EPS, "pgd_steps": PGD_STEPS,
                      "mlp": {"rounds": MLP_ROUNDS, "n_gen": MLP_N_GEN,
                              "n_clean": MLP_N_CLEAN, "epochs": MLP_EPOCHS,
                              "lr_scale": MLP_LR_SCALE},
                      "svm": {"n_total": SVM_N_TOTAL, "n_gen": SVM_N_GEN},
                      "n_eval": N_EVAL, "n_draws": N_DRAWS,
                      "eval_composition": comp_eval},
           "results": results},
          open(out_json, "w"), indent=2, default=float)
print(f"\nwrote {out_json}   "
      f"[total {(time.time()-t_start)/60:.0f} min]")