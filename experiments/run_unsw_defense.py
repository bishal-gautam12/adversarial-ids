"""
run_unsw_defense.py — UNSW-NB15: adversarial training for the tree models,
with a size-matched clean control.

THE QUESTION
------------
The UNSW-NB15 counterpart of run_defense.py and run_control.py (CICIDS2017):
does retraining on evasions found by random search make Random Forest and
XGBoost harder to evade, and how much of any gain comes from the adversarial
rows rather than from retraining on a smaller sample?

Two starting points ("variants"):

    original   the saved models (scripts/02_train_baseline.py), all 41 features
    no_ttl     the models without sttl, dttl and ct_state_ttl
               (models_ablation/, run_ttl_ablation.py), the counterpart of the
               CICIDS2017 ablated-tree defence (run_shortcut_defense.py)

The MLP and the SVM are left out: with the TTLs frozen, no attack evades
the saved MLP at k <= 5 and random search finds no evasion of either at
k = 1.5 (Sections 10.5-10.6 of the report), so there is nothing to train on.

WHAT CHANGED FROM CICIDS2017
----------------------------
  * The random search reaches both ends of the budget. The search used on
    CICIDS2017 (and in run_ttl_ablation.py) scales a feature by (1 + n),
    n ~ N(0, s), s up to 0.6: it reaches x/k often but x*k almost never at
    k >= 5 (check_attacker_models.py). Here an upward draw scales by
    1 / (1 - n) instead, the mirror image of the downward step, so a draw
    reaches x*k exactly as often as x/k. Downward draws are unchanged and
    the random stream is the same, so with the same seed the downward moves
    are identical to the old search. This search generates the training
    evasions and makes the evaluation attack.
  * Control and hardened models are fitted on the SAME clean rows (on
    CICIDS2017 the tree control used a different random draw of the same
    size, see run_control.py). Both are clones of the undefended model, so
    every hyperparameter matches it, including XGBoost's scale_pos_weight
    from the full training set (as on CICIDS2017).
  * UNSW-NB15 has 60,036 training attack flows, fewer than the 100,000
    flows run_defense.py searched, so all of them are searched.

THE DESIGN
----------
For each model and variant:
  1. Search every training attack flow for evasions of the undefended model
     at k_gen = 5 (1,500 draws). Keep the evasions that pass the validity
     check and the budget check.
  2. control  = clone fitted on 100,000 clean training rows (seeded draw)
     hardened = clone fitted on the same rows plus the evasions (label 1)
  3. Evaluate undefended, control and hardened on the test set:
       clean     accuracy, recall, false alarms, mixed-TTL slice and the rest
       random    this random search at k = 1.5, 5, 20 on the 998-flow tree
                 sample of run_ttl_ablation.py (seed 42, 120 per category)
       transfer  PGD crafted on the saved MLP at k = 1.5 for every test
                 attack flow (eps 1, 40 steps), as in run_ttl_ablation.py
An evasion counts only if it passes C.validate with the budget, which
allows the half packet or byte by which the projector's rounding of counts
can cross it. The projector keeps every flow inside the budget (before that
fix, a step that lowered Spkts could cut sbytes below x/k to keep at most
1,504 bytes per packet), so the budget check is a guard; the summary counts
the evasions that need the rounding allowance.

CHECKS (in the output)
  * the saved and the TTL-ablation models reproduce their recorded clean
    accuracy and transfer results; the tree sample is the one of
    run_ttl_ablation.py
  * the projector is row-wise (the search projects only unfound rows)
  * the step reaches x*k as often as x/k
  * every training evasion and every counted evasion is valid and in budget

RUNNING
-------
    python experiments/run_unsw_defense.py              # about 3 h
    python experiments/run_unsw_defense.py --smoke DIR  # minutes; tiny settings,
                                                        # writes only under DIR
    python experiments/run_unsw_defense.py --seed 7     # other training seed

--seed changes only the training randomness (the clean rows, the search
draws that generate the training evasions, random_state); the evaluation
stays on seed 42. Pools and models go to results/unsw_nb15/models_adv/ and
are reused if present, so an interrupted run resumes; the summary,
results/unsw_nb15/defense_summary.json (_s<seed> for other seeds), is never
overwritten.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import gc
import hashlib
import json
import math
import os
import time

import joblib
import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from src import attacks as A
from src import constraints as C
from src.models_neural import MLP
from src.schema import Schema

# ---------------------------------------------------------------------------
R = "results/unsw_nb15"
TTL = ["sttl", "dttl", "ct_state_ttl"]
MODELS = ("XGBoost", "RandomForest")
N_CLEAN = 100000
K_GEN = 5.0
K_EVAL = [1.5, 5.0, 20.0]
N_EVAL = 1000
N_DRAWS = 1500
SCALES = [0.02, 0.05, 0.1, 0.3, 0.6]
EVAL_SEED = 42
PGD_EPS, PGD_STEPS = 1.0, 40
K_TRANSFER = 1.5

ap = argparse.ArgumentParser(description="UNSW-NB15 adversarial training for the trees, with a control.")
ap.add_argument("--seed", type=int, default=42, help="training seed (evaluation stays on 42)")
ap.add_argument("--variants", default="original,no_ttl", help="comma-separated: original, no_ttl")
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
args = ap.parse_args()
SEED = args.seed
VARIANTS = tuple(v for v in args.variants.split(",") if v)
if not VARIANTS or any(v not in ("original", "no_ttl") for v in VARIANTS):
    raise SystemExit(f"--variants must name original and/or no_ttl, got {args.variants!r}")
TAG = "" if SEED == 42 else f"_s{SEED}"
SMOKE = args.smoke is not None
N_ATT_SMOKE, N_TRANSFER_SMOKE = 1500, 200
MIN_ADV = 5 if SMOKE else 50          # fewer training evasions than this: skip the model
if SMOKE:
    WORK = args.smoke
    OUT_JSON = os.path.join(WORK, "defense_summary.json")
    N_CLEAN, N_EVAL, N_DRAWS, K_EVAL, PGD_STEPS = 5000, 60, 100, [1.5], 5
else:
    WORK = f"{R}/models_adv"
    OUT_JSON = f"{R}/defense_summary{TAG}.json"
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


print(f"{stamp()} training seed {SEED}, evaluation seed {EVAL_SEED}, variants {VARIANTS}, "
      f"outputs in {WORK}{' (SMOKE)' if SMOKE else ''}")

# ---------------------------------------------------------------------------
# Features, constraints, data
# ---------------------------------------------------------------------------
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
if s.dataset != "unsw_nb15":
    raise SystemExit(f"expected the UNSW-NB15 schema, got {s.dataset}")
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
KEEP = {"original": np.arange(len(names)),
        "no_ttl": np.array([i for i, n in enumerate(names) if n not in TTL])}
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
TA = np.array([s.idx[f] for f in s.tier_a])
dev = torch.device("cpu")
recorded_clean = json.load(open(f"{R}/clean_summary.json"))["clean"]
ttl_ab = json.load(open(f"{R}/ttl_ablation.json"))

Xtr = np.load(f"{R}/processed/x_train.npy", mmap_mode="r")      # float32 on disk
ytr = np.load(f"{R}/processed/y_train.npy")
n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
att_tr = np.where(ytr == 1)[0]
if SMOKE:
    att_tr = np.sort(np.random.default_rng(0).choice(att_tr, N_ATT_SMOKE, replace=False))
rng = np.random.default_rng(SEED)
clean_idx = np.sort(rng.choice(len(ytr), min(N_CLEAN, len(ytr)), replace=False))
clean_sha1 = hashlib.sha1(clean_idx.tobytes()).hexdigest()[:12]
X_clean = np.asarray(Xtr[clean_idx], dtype=np.float64)
y_clean = ytr[clean_idx]
X_att = np.asarray(Xtr[att_tr], dtype=np.float64)
y_att = ytr[att_tr]
del Xtr
print(f"{stamp()} training rows {len(ytr):,} ({n_pos:,} attack); searching {len(att_tr):,} attack flows; "
      f"clean subset {len(clean_idx):,} rows ({int(y_clean.sum()):,} attack), fingerprint {clean_sha1}")

Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
CATS = [str(f) for f in np.unique(fam[yte == 1])]
j = s.idx["sttl"]
sttl_te = np.rint(Xte[:, j] * sc.data_range_[j] + sc.data_min_[j])
MIXED = json.load(open(f"{R}/clean_breakdown.json"))["mixed_sttl_values"]
in_mixed = np.isin(sttl_te, MIXED)


class Cols:
    """Give a fitted model only some columns of the full 41-feature flow."""

    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x):
        return self.model.predict(np.asarray(x)[:, self.cols])

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.cols])


def wrap(m, variant, name):
    return A.SklearnModel(m if variant == "original" else Cols(m, KEEP[variant]), name)


def load_undefended(name, variant):
    path = f"{R}/models/{name}.joblib" if variant == "original" else f"{R}/models_ablation/{name}_{variant}.joblib"
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Metrics (as in run_ttl_ablation.py)
# ---------------------------------------------------------------------------
def metrics(yt, p):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": int(len(yt)), "accuracy": float((p == yt).mean()), "precision": float(prec),
            "recall": float(rec), "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_alarms": int(fp), "missed": int(fn)}


def clean_eval(w):
    p = w.predict(Xte)
    out = metrics(yte, p)
    out["mixed_ttl_slice"] = metrics(yte[in_mixed], p[in_mixed])
    out["rest"] = metrics(yte[~in_mixed], p[~in_mixed])
    out["per_family"] = {f: {"n": int((fam == f).sum()),
                             "detection_rate": float((p[fam == f] == 1).mean())} for f in CATS}
    return out


def importance(m, cols):
    fn = [names[i] for i in cols]
    imp = np.asarray(m.feature_importances_, dtype=float)
    imp = imp / imp.sum()
    return {"tier_share": {t: float(sum(v for n, v in zip(fn, imp) if TIER[n] == t)) for t in "ABC"},
            "ttl_share": float(sum(v for n, v in zip(fn, imp) if n in TTL)),
            "top10": [[fn[i], TIER[fn[i]], float(imp[i])] for i in np.argsort(-imp)[:10]]}


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def asr(w, adv, x0, y0, ok, f0=None):
    """Valid evasions / flows detected before the attack, with a Wilson 95%
    interval and, if f0 is given, [evaded, detected] per category."""
    det = w.predict(x0) == y0
    ev = (w.predict(adv) != y0) & det & ok
    n = int(det.sum())
    r = {"asr": float(ev.sum() / n) if n else None, "evaded": int(ev.sum()), "denominator": n,
         "ci95": wilson(int(ev.sum()), n)}
    if f0 is not None:
        r["per_family"] = {str(f): [int((ev & (f0 == f)).sum()), int((det & (f0 == f)).sum())]
                           for f in np.unique(f0)}
    return r


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------
def step(n):
    """Two-sided step that reaches both ends of the budget. Downward as before,
    x * (1 + n) for n <= 0; upward x / (1 - n) for 0 < n < 1 and the budget
    limit for n >= 1 (1e6 is clamped to x*k). So a draw reaches x*k exactly
    when -n would reach x/k: P(n >= 1 - 1/k) = P(n <= -(1 - 1/k))."""
    up = np.where(n < 1, 1 / np.maximum(1 - n, 1e-12), 1e6) - 1
    return np.where(n > 0, up, n)


def find_evasions(w, x0, y0, proj, k, n_draws, seed, label=""):
    """Random search in the feasible box. The noise is drawn for every row,
    so the random stream does not depend on what has been found, but only the
    rows still unfound are projected and predicted (the projector is row-wise,
    checked below). A candidate counts only if it is inside the budget, which
    the projector guarantees; the check is a guard."""
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    t0 = time.time()
    for i in range(n_draws // 50):
        scale = SCALES[i % len(SCALES)]
        for _ in range(50):
            noise = step(r.normal(0, scale, x0.shape))
            todo = np.flatnonzero(~found)
            if not len(todo):
                break
            xs = x0[todo]
            cand = proj(xs * (1 + noise[todo] * mut), xs)
            hit = (w.predict(cand) != y0[todo]) & in_budget(cand, xs, k)
            best[todo[hit]] = cand[hit]
            found[todo[hit]] = True
        if found.all():
            break
        if label and (i + 1) % 6 == 0:
            print(f"{stamp()}    {label}: {found.sum():,}/{len(x0):,} found after {(i + 1) * 50} draws "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    return found, best


def budget_status(adv, ref, k):
    """(in budget, in budget only thanks to rounding). The budget keeps each
    Tier A feature in [x/k - u, x*k + u], u one unit. The projector rounds
    packet and byte counts to the nearest whole number after clamping, which
    can cross that interval by up to half a unit (2 packets where the limit is
    2.2), so RelativeBudget.within allows half a unit for the integer
    features; the second mask marks the rows that need it."""
    a, o = space.to_raw(adv), space.to_raw(ref)
    budget = C.RelativeBudget(s, k=k)
    d = np.abs(budget.clamp(a, o, B) - a)[:, TA]
    strict = np.all(d <= 1e-9 + 1e-6 * np.abs(a[:, TA]), axis=1)
    ok = budget.within(a, o, B)
    return ok, ok & ~strict


def in_budget(adv, ref, k):
    return budget_status(adv, ref, k)[0]


def limits_used(adv, ref, k):
    """Per Tier A feature with a positive original: share of rows at the upper
    limit x*k, at the lower limit x/k, and the largest and smallest ratio."""
    a, o = space.to_raw(adv), space.to_raw(ref)
    out = {}
    for f in s.tier_a:
        jj = s.idx[f]
        m = o[:, jj] > 0
        if not m.any():
            continue
        ratio = a[m, jj] / o[m, jj]
        out[f] = {"rows": int(m.sum()), "at_upper": float((ratio >= k * (1 - 1e-6)).mean()),
                  "at_lower": float((ratio <= (1 / k) * (1 + 1e-6)).mean()),
                  "max_ratio": float(ratio.max()), "min_ratio": float(ratio.min())}
    return out


projectors = {k: A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=k))
              for k in sorted(set(K_EVAL) | {K_GEN, K_TRANSFER})}
checks = {}

# the step reaches x*k as often as x/k
z = np.random.default_rng(0).normal(0, max(SCALES), 2_000_000)
mult = 1 + step(z)
reach = {str(k): {"upper": float((mult >= k).mean()), "lower": float((mult <= 1 / k).mean())} for k in (1.5, 5.0, 20.0)}
checks["step_reaches_upper_and_lower_limit_equally"] = all(abs(v["upper"] - v["lower"]) < 0.002 for v in reach.values())
print(f"{stamp()} step reach at s = {max(SCALES)}: " + ", ".join(
    f"k={k}: x*k {100 * v['upper']:.1f}% / x/k {100 * v['lower']:.1f}%" for k, v in reach.items()))
del z, mult

# the projector is row-wise, so projecting only the unfound rows changes nothing
xr = Xte[yte == 1][:500]
cand = xr * (1 + step(np.random.default_rng(1).normal(0, 0.3, xr.shape)) * mut)
sub = np.arange(0, 500, 3)
checks["projector_is_row_wise"] = bool(np.array_equal(projectors[K_GEN](cand, xr)[sub],
                                                      projectors[K_GEN](cand[sub], xr[sub])))
del xr, cand

# evaluation sample: the tree sample of run_ttl_ablation.py
sel, comp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
xq, yq, fq = Xte[sel], yte[sel], fam[sel]
if not SMOKE:
    checks["tree_sample_matches_ttl_ablation"] = comp == ttl_ab["config"]["tree_sample_composition"]

# transfer set: PGD on the saved MLP, every test attack flow
att_te = np.where(yte == 1)[0]
if SMOKE:
    att_te = att_te[:N_TRANSFER_SMOKE]
x_t, y_t, f_t = Xte[att_te], yte[att_te], fam[att_te]
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
t = time.time()
adv_t = A.pgd(A.TorchModel(net.eval(), dev), x_t, y_t, projectors[K_TRANSFER], eps=PGD_EPS, steps=PGD_STEPS, seed=EVAL_SEED)
ok_t, _ = C.validate(space.to_raw(adv_t), space.to_raw(x_t), s, B, budget=C.RelativeBudget(s, k=K_TRANSFER))
rnd_t = budget_status(adv_t, x_t, K_TRANSFER)[1]
checks["transfer_set_valid_and_in_budget"] = bool(ok_t.all())
print(f"{stamp()} transfer set: {len(att_te):,} flows, valid and in budget {ok_t.mean():.4f} "
      f"[{time.time() - t:.0f}s]", flush=True)
del net


def evaluate(w, fitted, cols, label):
    out = clean_eval(w)
    out["importance"] = importance(fitted, cols)
    print(f"{stamp()}    {label:10s} acc {out['accuracy']:.5f}  recall {out['recall']:.5f}  "
          f"false alarms {out['false_alarms']:>6} ({100 * out['false_alarm_rate']:.2f}%)", flush=True)
    for k in K_EVAL:
        t = time.time()
        found, evas = find_evasions(w, xq, yq, projectors[k], k, N_DRAWS, EVAL_SEED)
        valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B, budget=C.RelativeBudget(s, k=k))
        rnd = budget_status(evas, xq, k)[1]
        r = out[f"random_k{k}"] = asr(w, evas, xq, yq, found & valid, fq)
        r["found_valid_and_in_budget"] = float(valid[found].mean()) if found.any() else None
        ev = found & valid & (w.predict(xq) == yq) & (w.predict(evas) != yq)
        r["counted_only_with_rounding_allowance"] = int((ev & rnd).sum())
        print(f"{stamp()}      random k={k:<5} ASR {100 * r['asr']:5.1f}% ({r['evaded']}/{r['denominator']})"
              f"  [{time.time() - t:.0f}s]", flush=True)
    r = out[f"transfer_k{K_TRANSFER}"] = asr(w, adv_t, x_t, y_t, ok_t, f_t)
    print(f"{stamp()}      transfer k={K_TRANSFER} ASR {100 * r['asr']:5.1f}% ({r['evaded']}/{r['denominator']})",
          flush=True)
    return out


def fit(base, X, y, path, label):
    if os.path.exists(path):
        print(f"{stamp()}    reusing {path}")
        return joblib.load(path), None
    m = clone(base)
    if SEED != 42:
        m.set_params(random_state=SEED)
    if SMOKE:
        m.set_params(n_estimators=5)
    t = time.time()
    m.fit(X, y)
    secs = round(time.time() - t, 1)
    joblib.dump(m, path)
    print(f"{stamp()}    {label}: fitted on {len(X):,} rows x {X.shape[1]} features in {secs:.0f}s "
          f"({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)
    return m, secs


# ===========================================================================
# Per model and variant: generate, fit, evaluate
# ===========================================================================
results = {m: {} for m in MODELS}
for name in MODELS:
    for variant in VARIANTS:
        print("\n" + "=" * 72 + f"\n{stamp()} {name} / {variant}\n" + "=" * 72, flush=True)
        cols = KEEP[variant]
        base = load_undefended(name, variant)
        w0 = wrap(base, variant, name)
        res = results[name][variant] = {}

        # ---- 1. training evasions ------------------------------------------
        pool = f"{WORK}/adv_pool_{name}_{variant}{TAG}.npz"
        if os.path.exists(pool):
            z = np.load(pool)
            x_adv, src = z["x_adv"], z["src"]
            gen = json.loads(str(z["info"]))
            print(f"{stamp()}  reusing {pool}: {len(x_adv):,} evasions")
        else:
            t = time.time()
            found, best = find_evasions(w0, X_att, y_att, projectors[K_GEN], K_GEN, N_DRAWS, SEED,
                                        label=f"{name}/{variant}")
            valid, rep = C.validate(space.to_raw(best[found]), space.to_raw(X_att[found]), s, B,
                                    budget=C.RelativeBudget(s, k=K_GEN))
            inb, rnd = budget_status(best[found], X_att[found], K_GEN)
            keep = np.flatnonzero(found)[valid]
            x_adv, src = best[keep], att_tr[keep]
            gen = {"searched": int(len(X_att)), "detected_before": int((w0.predict(X_att) == y_att).sum()),
                   "found": int(found.sum()), "valid": int(valid.sum()), "in_budget": int(inb.sum()),
                   "kept": int(len(keep)), "kept_only_with_rounding_allowance": int((valid & rnd).sum()),
                   "seconds": round(time.time() - t, 1),
                   "limits_used": limits_used(x_adv, X_att[keep], K_GEN)}
            np.savez(pool, x_adv=x_adv, src=src, info=json.dumps(gen))
            print(f"{stamp()}  {gen['found']:,}/{gen['searched']:,} training attack flows evaded at k={K_GEN}; "
                  f"{gen['kept']:,} valid and in budget [{gen['seconds']:.0f}s]", flush=True)
        res["training_evasions"] = gen
        checks[f"{name}_{variant}_training_evasions_valid_and_in_budget"] = gen["kept"] == gen["found"]
        if len(x_adv) < MIN_ADV:
            print(f"{stamp()}  too few evasions to train on; skipping")
            continue

        # ---- 2. control and hardened -----------------------------------------
        X_aug = np.vstack([X_clean, x_adv])
        y_aug = np.concatenate([y_clean, np.ones(len(x_adv), dtype=y_clean.dtype)])
        ctrl, s_c = fit(base, np.ascontiguousarray(X_clean[:, cols]), y_clean,
                        f"{WORK}/{name}_{variant}_control{TAG}.joblib", "control")
        hard, s_h = fit(base, np.ascontiguousarray(X_aug[:, cols]), y_aug,
                        f"{WORK}/{name}_{variant}_hardened{TAG}.joblib", "hardened")
        res["training_set"] = {"clean_rows": int(len(X_clean)), "clean_attacks": int(y_clean.sum()),
                               "adversarial_rows": int(len(x_adv)),
                               "attack_share_control": float(y_clean.mean()),
                               "attack_share_hardened": float(y_aug.mean()),
                               "fit_seconds": {"control": s_c, "hardened": s_h}}
        del X_aug, y_aug

        # ---- 3. evaluate --------------------------------------------------------
        for label, m in (("undefended", base), ("control", ctrl), ("hardened", hard)):
            res[label] = evaluate(wrap(m, variant, name), m, cols, label)
        u = res["undefended"]
        if variant == "original":
            checks[f"{name}_original_clean_accuracy_matches_clean_summary"] = bool(
                abs(u["accuracy"] - recorded_clean[name]["accuracy"]) < 1e-9)
        elif not SMOKE:
            checks[f"{name}_{variant}_clean_accuracy_matches_ttl_ablation"] = bool(
                abs(u["accuracy"] - ttl_ab["results"][name][variant]["accuracy"]) < 1e-9)
        if not SMOKE:
            rec = ttl_ab["results"][name][variant][f"transfer_k{K_TRANSFER}"]
            mine = u[f"transfer_k{K_TRANSFER}"]
            checks[f"{name}_{variant}_transfer_matches_ttl_ablation"] = (
                mine["evaded"] == rec["evaded"] and mine["denominator"] == rec["denominator"])
        del base, ctrl, hard, w0, x_adv, src
        gc.collect()

# ===========================================================================
# Summary
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — ASR undefended / control / hardened\n" + "=" * 72)
for name in MODELS:
    for variant in VARIANTS:
        res = results[name].get(variant, {})
        if "hardened" not in res:
            continue
        print(f"\n  {name} / {variant}: {res['training_evasions']['kept']:,} training evasions; clean accuracy "
              + "  ".join(f"{lab} {100 * res[lab]['accuracy']:.3f}%" for lab in ("undefended", "control", "hardened")))
        for key in [k for k in res["undefended"] if k.startswith(("random_k", "transfer_k"))]:
            print(f"    {key:14s} " + "  ".join(
                f"{lab} {100 * res[lab][key]['asr']:5.1f}%" if res[lab][key]["asr"] is not None else f"{lab} n/a"
                for lab in ("undefended", "control", "hardened")))
checks["every_counted_evasion_valid_and_in_budget"] = True   # by construction: asr() counts only those
print("\n  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "smoke": SMOKE, "seed": SEED, "eval_seed": EVAL_SEED, "variants": list(VARIANTS),
        "variant_models": {"original": "results/unsw_nb15/models/<model>.joblib (scripts/02_train_baseline.py)",
                           "no_ttl": "results/unsw_nb15/models_ablation/<model>_no_ttl.joblib (run_ttl_ablation.py)"},
        "dropped": {"no_ttl": TTL},
        "searched_training_attack_flows": int(len(att_tr)), "train_rows": int(n_pos + n_neg),
        "n_clean": int(len(clean_idx)), "clean_subset_sha1": clean_sha1,
        "control": "clone of the undefended model fitted on the clean rows only",
        "hardened": "clone of the undefended model fitted on the same clean rows plus the training evasions (label 1)",
        "k_gen": K_GEN, "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS, "scales": SCALES,
        "search_step": "n ~ N(0, s); x * (1 + n) for n <= 0, x / (1 - n) for 0 < n < 1, the budget limit x*k "
                       "for n >= 1; s cycles through the scales, 50 draws each",
        "step_reach_at_largest_scale": reach,
        "tree_sample_composition": comp,
        "transfer": {"surrogate": "saved MLP (results/unsw_nb15/models/MLP.pt)", "k": K_TRANSFER,
                     "eps": PGD_EPS, "steps": PGD_STEPS, "n_flows": int(len(att_te)),
                     "valid_and_in_budget": float(ok_t.mean()),
                     "in_budget_only_with_rounding_allowance": int((ok_t & rnd_t).sum())},
        "counting": "evasion = found AND valid AND every Tier A feature inside the budget "
                    "(C.validate with budget=); ASR = evasions / flows detected before the attack",
        "budget_check": "each Tier A feature in [x/k - u, x*k + u], u one unit (1 packet, 1 byte, 1 microsecond); "
                        "the projector rounds sbytes and Spkts to whole numbers after clamping, which can cross "
                        "this by up to half a unit, so half a unit is allowed for them; the "
                        "'only_with_rounding_allowance' counts give the rows that need it",
        "per_family_attack_counts": "[evaded, detected before the attack] per attack category",
        "importance": "RandomForest: mean decrease in impurity; XGBoost: gain (both normalised to 1)",
        "mixed_ttl_slice": {"sttl_values": MIXED, "n": int(in_mixed.sum()),
                            "attacks": int((in_mixed & (yte == 1)).sum())},
    },
    "checks": checks,
    "results": results,
    "producer": "experiments/run_unsw_defense.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
