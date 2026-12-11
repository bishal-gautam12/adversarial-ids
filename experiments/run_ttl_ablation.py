"""
run_ttl_ablation.py — UNSW-NB15: do the models need the TTL features?

THE QUESTION
------------
The source TTL (sttl) alone separates attacks from normal traffic in
UNSW-NB15 with 98.9% balanced accuracy (results/unsw_nb15/audit.json): in the
testbed, normal hosts send with TTL 31 and the attack hosts with 254 or 62.
The baseline models lean on it. XGBoost puts 97% of its importance on sttl,
dttl and ct_state_ttl, and almost every clean-data error falls on the flows
whose sttl is 62, 254 or 255 (clean_breakdown.json). These features are
Tier C (frozen) in the constraint model, so a model that relies on them may
be hard to evade for that reason alone. This is the UNSW-NB15 counterpart of
run_shortcut_ablation.py (CICIDS2017):

  1. Detection: without the TTL features, do the models still detect attacks,
     and at what false-alarm cost?
  2. Robustness: under the same constraints, are they easier to evade?

THE DESIGN
----------
Two ablations, each retrained with the settings of scripts/02_train_baseline.py:

    no_ttl       drops sttl, dttl and ct_state_ttl (computed from the TTLs)
    no_ttl_tcp   also drops swin, dwin, stcpb and dtcpb: the TCP window and
                 initial sequence numbers, values the host sets, like the
                 CICIDS2017 Init Win Bytes that run_shortcut_ablation.py drops

All seven are Tier C. The baseline models ("original") were trained on this
machine by the same code, so unlike on CICIDS2017 no "full" retrain is
needed; a retrain of the full XGBoost checks that the code here reproduces
the saved model.

An ablated model still receives the full 41-feature flow and reads only the
kept columns, so attacks, constraints and validity checks are unchanged: the
dropped features stay in the flow and stay immutable.

Evaluation (the protocol of run_shortcut_ablation.py):
  clean     accuracy, precision, recall, F1, false alarms, missed attacks and
            detection per attack category on the whole test set, plus the
            same on the mixed-TTL slice of clean_breakdown.json (sttl 62, 254,
            255) and on the rest of the test set
  trees     random search in the feasible box at k = 1.5, 5, 20 (1,500
            draws) on the 1,000-flow stratified sample (seed 42; every
            category capped at 120, so 998 flows on UNSW-NB15)
  MLP       PGD (eps 1, 40 steps), JSMA (6 features) and random search at
            k = 1.5, 5, 20 on the sample with seed 53
  transfer  PGD crafted on the saved (original) MLP at k = 1.5 over every
            test attack flow, replayed against each tree variant

The SVM is left out, as in run_shortcut_ablation.py.

RUNNING
-------
    python experiments/run_ttl_ablation.py              # about 1.5 h
    python experiments/run_ttl_ablation.py --smoke DIR  # minutes; tiny settings,
                                                        # writes only under DIR

Models go to results/unsw_nb15/models_ablation/ (reused if present, so an
interrupted run resumes after the last finished fit); results to
results/unsw_nb15/ttl_ablation.json, which is never overwritten.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import json
import math
import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from src import attacks as A
from src import constraints as C
from src.config import load_config
from src.models_classical import build_classical_models
from src.models_neural import MLP, train_mlp
from src.schema import Schema
from src.utils import set_seed

# ---------------------------------------------------------------------------
R = "results/unsw_nb15"
TTL = ["sttl", "dttl", "ct_state_ttl"]
TCP = ["swin", "dwin", "stcpb", "dtcpb"]
DROP = {"no_ttl": TTL, "no_ttl_tcp": TTL + TCP}
VARIANTS = ("original",) + tuple(DROP)
MODELS = ("RandomForest", "XGBoost", "MLP")
K_EVAL = [1.5, 5.0, 20.0]
N_EVAL = 1000
N_DRAWS = 1500
EVAL_SEED = 42
PGD_EPS, PGD_STEPS = 1.0, 40
K_TRANSFER = 1.5

ap = argparse.ArgumentParser(description="Retrain UNSW-NB15 models without the TTL features and compare.")
ap.add_argument("--smoke", metavar="DIR",
                help="tiny settings to test the code path; writes only under DIR")
args = ap.parse_args()
SMOKE = args.smoke is not None
cfg = load_config()
pm = cfg["models"]["mlp"]
if SMOKE:
    WORK = args.smoke
    OUT_JSON = os.path.join(WORK, "ttl_ablation.json")
    N_EVAL, N_DRAWS, K_EVAL, PGD_STEPS = 60, 100, [1.5], 5
    pm["epochs"] = 1
else:
    WORK = f"{R}/models_ablation"
    OUT_JSON = f"{R}/ttl_ablation.json"
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
if s.dataset != "unsw_nb15":
    raise SystemExit(f"expected the UNSW-NB15 schema, got {s.dataset}")
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
for tag, feats in DROP.items():
    missing = [f for f in feats if f not in names]
    not_c = [f for f in feats if TIER.get(f) != "C"]
    if missing or not_c:
        raise SystemExit(f"{tag}: drop list does not match the schema: missing {missing}, not Tier C {not_c}")
KEEP = {tag: np.array([i for i, n in enumerate(names) if n not in feats]) for tag, feats in DROP.items()}
for tag in DROP:
    print(f"{stamp()} {tag}: dropping {DROP[tag]}, keeping {len(KEEP[tag])} of {len(names)}")

sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
dev = torch.device("cpu")


class Cols:
    """Give a fitted model only some columns of the full 41-feature flow."""

    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x):
        return self.model.predict(np.asarray(x)[:, self.cols])

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.cols])


class ColsNet(nn.Module):
    """The same for the MLP, keeping gradients (zero on the dropped columns)."""

    def __init__(self, net, cols):
        super().__init__()
        self.net = net
        self.register_buffer("cols", torch.as_tensor(cols, dtype=torch.long))

    def forward(self, x):
        return self.net(x.index_select(1, self.cols))


# ===========================================================================
# 1. Train the ablated models (and one full XGBoost, as a reproduction check)
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 1 — train\n" + "=" * 72)
Xtr = np.load(f"{R}/processed/x_train.npy")            # float32 on disk, kept as is
ytr = np.load(f"{R}/processed/y_train.npy")
if SMOKE:
    pick = np.sort(np.random.default_rng(0).choice(len(Xtr), 20000, replace=False))
    Xtr, ytr = Xtr[pick], ytr[pick]
n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
print(f"  training rows {len(Xtr):,} ({n_pos:,} attack, {n_neg:,} benign)")
fit_seconds = {}


def fit_tree(name, X, tag):
    path = f"{WORK}/{name}_{tag}.joblib"
    if os.path.exists(path):
        print(f"{stamp()}  {name} {tag}: reusing {path}")
        return
    m = build_classical_models(cfg, n_pos, n_neg)[name]
    if SMOKE:
        m.set_params(n_estimators=5)
    t = time.time()
    m.fit(X, ytr)
    fit_seconds[f"{name}_{tag}"] = round(time.time() - t, 1)
    joblib.dump(m, path)
    print(f"{stamp()}  {name} {tag}: fitted on {X.shape[1]} features in {time.time() - t:.0f}s", flush=True)


def fit_mlp(X, tag):
    """src.models_neural.train_mlp, seeded as in scripts/02_train_baseline.py."""
    path = f"{WORK}/MLP_{tag}.pt"
    if os.path.exists(path):
        print(f"{stamp()}  MLP {tag}: reusing {path}")
        return
    set_seed(cfg["seed"])
    t = time.time()
    net = train_mlp(X, ytr, cfg)
    fit_seconds[f"MLP_{tag}"] = round(time.time() - t, 1)
    torch.save(net.state_dict(), path)
    print(f"{stamp()}  MLP {tag}: fitted on {X.shape[1]} features in {time.time() - t:.0f}s", flush=True)


if not SMOKE:
    fit_tree("XGBoost", Xtr, "full")
for tag in DROP:
    Xab = np.ascontiguousarray(Xtr[:, KEEP[tag]])
    for name in ("RandomForest", "XGBoost"):
        fit_tree(name, Xab, tag)
    fit_mlp(Xab, tag)
    del Xab
del Xtr                            # free the training array before evaluation


def load(name, tag):
    """A query interface on the full 41-feature flow, and the fitted model."""
    if name == "MLP":
        if tag == "original":
            arch = json.load(open(f"{R}/models/MLP_arch.json"))
            net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
            net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
            return A.TorchModel(net.eval(), dev), net
        net = MLP(len(KEEP[tag]), 2, tuple(pm["hidden"]), pm["dropout"])
        net.load_state_dict(torch.load(f"{WORK}/MLP_{tag}.pt", map_location=dev))
        return A.TorchModel(ColsNet(net.eval(), KEEP[tag]), dev), net
    if tag == "original":
        m = joblib.load(f"{R}/models/{name}.joblib")
        return A.SklearnModel(m, name), m
    m = joblib.load(f"{WORK}/{name}_{tag}.joblib")
    return A.SklearnModel(Cols(m, KEEP[tag]), name), m


# ===========================================================================
# 2-3. Per model and variant: clean detection, then the attacks
# ===========================================================================
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
CATS = [str(f) for f in np.unique(fam[yte == 1])]
j = s.idx["sttl"]
sttl = np.rint(Xte[:, j] * sc.data_range_[j] + sc.data_min_[j])
MIXED = json.load(open(f"{R}/clean_breakdown.json"))["mixed_sttl_values"]
in_mixed = np.isin(sttl, MIXED)
print(f"\n  test rows {len(Xte):,}; mixed-TTL slice (sttl in {MIXED}): {in_mixed.sum():,} rows, "
      f"{(in_mixed & (yte == 1)).sum():,} of {(yte == 1).sum():,} attacks")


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
    return p, out


def importance(m, cols):
    fn = [names[i] for i in cols]
    imp = np.asarray(m.feature_importances_, dtype=float)
    imp = imp / imp.sum()
    return {
        "tier_share": {t: float(sum(v for n, v in zip(fn, imp) if TIER[n] == t)) for t in "ABC"},
        "ttl_share": float(sum(v for n, v in zip(fn, imp) if n in TTL)),
        "tcp_share": float(sum(v for n, v in zip(fn, imp) if n in TCP)),
        "top10": [[fn[i], TIER[fn[i]], float(imp[i])] for i in np.argsort(-imp)[:10]],
    }


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def asr(w, adv, x0, y0, valid, f0=None):
    """attacks.attack_success_rate (valid evasions / detected before), with a
    Wilson 95% interval and, if f0 is given, [evaded, detected] per category."""
    det = w.predict(x0) == y0
    ev = (w.predict(adv) != y0) & det & valid
    n = int(det.sum())
    r = {"asr": float(ev.sum() / n) if n else None, "evaded": int(ev.sum()), "denominator": n,
         "ci95": wilson(int(ev.sum()), n)}
    if f0 is not None:
        r["per_family"] = {str(f): [int((ev & (f0 == f)).sum()), int((det & (f0 == f)).sum())]
                           for f in np.unique(f0)}
    return r


def find_evasions(model, x0, y0, proj, n_draws, seed):
    """Random search in the feasible box (identical to run_shortcut_ablation.py)."""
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


projectors = {k: A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=k))
              for k in sorted(set(K_EVAL) | {K_TRANSFER})}
sel_tree, comp_tree = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
sel_mlp, comp_mlp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED + 11)

# transfer set: PGD on the saved MLP (the attacker's surrogate), every test attack flow
att = np.where(yte == 1)[0]
if SMOKE:
    att = att[:200]
x_t, y_t, f_t = Xte[att], yte[att], fam[att]
t = time.time()
adv_t = A.pgd(load("MLP", "original")[0], x_t, y_t, projectors[K_TRANSFER],
              eps=PGD_EPS, steps=PGD_STEPS, seed=EVAL_SEED)
valid_t, rep_t = C.validate(space.to_raw(adv_t), space.to_raw(x_t), s, B,
                            budget=C.RelativeBudget(s, k=K_TRANSFER))
print(f"{stamp()}  transfer set: PGD on the saved MLP, k={K_TRANSFER}, {len(att):,} attack flows, "
      f"valid {valid_t.mean():.4f} [{time.time() - t:.0f}s]", flush=True)

results, checks = {m: {} for m in MODELS}, {}
recorded = json.load(open(f"{R}/clean_summary.json"))["clean"]
checks["transfer_set_valid"] = bool(valid_t.all())
for name in MODELS:
    print("\n" + "=" * 72 + f"\n{stamp()} {name}\n" + "=" * 72)
    for tag in VARIANTS:
        w, fitted = load(name, tag)
        pred, c = clean_eval(w)
        results[name][tag] = c
        sl = c["mixed_ttl_slice"]
        print(f"{stamp()}  {tag:10s} acc {c['accuracy']:.5f}  recall {c['recall']:.5f}  "
              f"false alarms {c['false_alarms']:>6} ({100 * c['false_alarm_rate']:.2f}%)  "
              f"| slice FAR {100 * sl['false_alarm_rate']:.1f}%  rest FAR "
              f"{100 * c['rest']['false_alarm_rate']:.3f}%", flush=True)
        if tag == "original":
            checks[f"{name}_original_clean_accuracy_matches_clean_summary"] = bool(
                abs(c["accuracy"] - recorded[name]["accuracy"]) < 1e-9)
        if name != "MLP":
            c["importance"] = importance(fitted, KEEP[tag] if tag in KEEP else np.arange(len(names)))
            if name == "XGBoost" and tag == "original" and not SMOKE:
                full = joblib.load(f"{WORK}/XGBoost_full.joblib")
                agree = float((full.predict(Xte) == pred).mean())
                c["full_retrain_prediction_agreement"] = agree
                checks["XGBoost_full_retrain_reproduces_saved_model"] = bool(agree == 1.0)
                del full

            xq, yq, fq = Xte[sel_tree], yte[sel_tree], fam[sel_tree]
            for k in K_EVAL:
                t = time.time()
                found, evas = find_evasions(w, xq, yq, projectors[k], N_DRAWS, EVAL_SEED)
                valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B, budget=C.RelativeBudget(s, k=k))
                r = c[f"random_k{k}"] = asr(w, evas, xq, yq, valid & found, fq)
                r["found_valid"] = float(valid[found].mean()) if found.any() else None
                print(f"{stamp()}    random k={k:<5} ASR {100 * r['asr']:5.1f}% "
                      f"({r['evaded']}/{r['denominator']})  [{time.time() - t:.0f}s]", flush=True)
            r = c[f"transfer_k{K_TRANSFER}"] = asr(w, adv_t, x_t, y_t, valid_t, f_t)
            print(f"{stamp()}    transfer k={K_TRANSFER} ASR {100 * r['asr']:5.1f}% "
                  f"({r['evaded']}/{r['denominator']})", flush=True)
        else:
            xq, yq, fq = Xte[sel_mlp], yte[sel_mlp], fam[sel_mlp]
            for k in K_EVAL:
                t = time.time()
                proj = projectors[k]
                raw_base = space.to_raw(proj(xq, xq))
                budget = C.RelativeBudget(s, k=k)
                adv = A.pgd(w, xq, yq, proj, eps=PGD_EPS, steps=PGD_STEPS, seed=EVAL_SEED)
                valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B, budget=budget)
                r = c[f"pgd_k{k}"] = asr(w, adv, xq, yq, valid, fq)
                rel = np.abs(space.to_raw(adv) - raw_base) / np.maximum(np.abs(raw_base), 1e-9)
                r["moved"] = float((rel > 0.01).any(axis=1).mean())
                adv = A.jsma(w, xq, yq, proj, s, theta=0.1, max_features=6)
                valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B, budget=budget)
                c[f"jsma_k{k}"] = asr(w, adv, xq, yq, valid, fq)
                found, evas = find_evasions(w, xq, yq, proj, N_DRAWS, EVAL_SEED)
                valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B, budget=budget)
                r = c[f"random_k{k}"] = asr(w, evas, xq, yq, valid & found, fq)
                r["found_valid"] = float(valid[found].mean()) if found.any() else None
                print(f"{stamp()}    k={k:<5} " + "   ".join(
                    f"{a} {100 * c[f'{a}_k{k}']['asr']:5.1f}%" if c[f"{a}_k{k}"]["asr"] is not None
                    else f"{a} n/a" for a in ("pgd", "jsma", "random")) + f"  [{time.time() - t:.0f}s]",
                    flush=True)
        del w, fitted


# ===========================================================================
# 4. Summary
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — original vs ablated (Wilson 95% intervals)\n" + "=" * 72)


def pct(r):
    if r["asr"] is None:
        return "   n/a          "
    lo, hi = r["ci95"]
    return f"{100 * r['asr']:5.1f}% ({100 * lo:.1f}-{100 * hi:.1f})"


for name in MODELS:
    o = results[name]["original"]
    print(f"\n  {name}")
    for tag in VARIANTS:
        c = results[name][tag]
        print(f"    {tag:10s} recall {100 * c['recall']:6.2f}%  false alarms {c['false_alarms']:>6} "
              f"({100 * c['false_alarm_rate']:.2f}%)  slice FAR {100 * c['mixed_ttl_slice']['false_alarm_rate']:5.1f}%"
              f"  rest FAR {100 * c['rest']['false_alarm_rate']:.3f}%")
    for key in [k for k in o if "_k" in k]:
        line = f"    {key:14s}"
        for tag in VARIANTS:
            line += f"  {tag} {pct(results[name][tag][key])}"
        for tag in DROP:
            ro, ra = o[key], results[name][tag][key]
            if ro["ci95"] and ra["ci95"]:
                verdict = ("higher" if ra["ci95"][0] > ro["ci95"][1] else
                           "lower" if ra["ci95"][1] < ro["ci95"][0] else "overlap")
                line += f"  [{tag}: {verdict}]"
        print(line)
print("\n  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "dropped": {tag: [[f, TIER[f]] for f in feats] for tag, feats in DROP.items()},
        "n_features_kept": {tag: int(len(KEEP[tag])) for tag in DROP},
        "variants": {"original": "saved model (scripts/02_train_baseline.py)",
                     **{tag: f"retrained here without {', '.join(feats)}" for tag, feats in DROP.items()}},
        "train_rows": int(n_pos + n_neg), "smoke": SMOKE,
        "rf": cfg["models"]["rf"], "xgb": cfg["models"]["xgb"],
        "mlp": {k: pm[k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch_size", "epochs")}
               | {"device": "cpu"},
        "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS, "eval_seed": EVAL_SEED,
        "tree_sample_seed": EVAL_SEED, "mlp_sample_seed": EVAL_SEED + 11,
        "pgd_eps": PGD_EPS, "pgd_steps": PGD_STEPS, "jsma": {"theta": 0.1, "max_features": 6},
        "transfer": {"surrogate": "saved MLP (results/unsw_nb15/models/MLP.pt)", "k": K_TRANSFER,
                     "eps": PGD_EPS, "steps": PGD_STEPS, "n_flows": int(len(att)),
                     "valid": float(valid_t.mean())},
        "tree_sample_composition": comp_tree, "mlp_sample_composition": comp_mlp,
        "mixed_ttl_slice": {"sttl_values": MIXED, "n": int(in_mixed.sum()),
                            "attacks": int((in_mixed & (yte == 1)).sum())},
        "importance": "RandomForest: mean decrease in impurity; XGBoost: gain (both normalised to 1)",
        "per_family_attack_counts": "[evaded, detected before the attack] per attack category",
        "fit_seconds": fit_seconds,
    },
    "checks": checks,
    "results": results,
    "producer": "experiments/run_ttl_ablation.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
