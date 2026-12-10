"""
run_shortcut_ablation.py — do the models need the "shortcut" features?

THE QUESTION
------------
Most of what the tree models rely on is Tier C (immutable) features: 61% of
the saved Random Forest's importance and 95% of XGBoost's gain, with RST Flag
Count alone carrying 70% of XGBoost's. Features such as the destination port,
the TCP initial window sizes and the TCP flag counts can identify an attack
through properties of the attack tool or the testbed rather than through its
behaviour ("shortcut learning"). Two questions follow:

  1. Detection: do the models still detect attacks without these features,
     and which attack families depend on them?
  2. Robustness: the attacker cannot change these features, so a model that
     leans on them may be hard to evade for that reason alone. Without them,
     is the model easier to evade under the same constraints?

THE DESIGN
----------
SHORTCUT below: 16 features, all Tier C: Dst Port, FWD/Bwd Init Win Bytes,
the eight "<X> Flag Count" features and the directional Fwd/Bwd RST, Bwd PSH
and Fwd/Bwd URG Flags. Fwd PSH Flags is kept: it is Tier A (attacker-set), so
dropping it would shrink the attack surface instead of removing a shortcut.

Three variants of each model (RandomForest, XGBoost, MLP):

    original   the saved model (trained on Kaggle)
    full       retrained here on all 83 features with the original settings
    ablated    retrained here the same way without the 16 features

'ablated vs full' is the comparison to quote: both are trained by this
script, so the only difference is the dropped columns. The originals were
trained on a GPU in checkpointed chunks, which a local retrain does not
reproduce bit for bit (XGBoost, MLP). The original's attack results must
reproduce the recorded ones (control_ablation.json for the trees,
defense_svm_mlp_summary.json for the MLP); the script checks this.

The ablated model still receives the full 83-feature flow and reads only the
kept columns. Attacks, constraints and validity checks are therefore those of
the main experiments: the 16 features stay in the flow and stay immutable.

Evaluation (the same protocol as the defence experiments):
  clean    accuracy, precision, recall, F1, false alarms, missed attacks and
           detection rate per attack family, on the full test set
  trees    random search in the feasible box at k = 1.5, 5, 20 (1,500 draws)
           on the 1,000-flow sample of run_control.py (sample seed 42)
  MLP      PGD (eps 1, 40 steps), JSMA (6 features) and random search at
           k = 1.5, 5, 20 on the 1,000-flow sample of run_defense_svm_mlp.py
           (sample seed 53)

The SVM is not included: one fit on 200,000 rows plus its attacks would add
about two hours.

RUNNING
-------
    python experiments/run_shortcut_ablation.py            # about 1.5 h on 12 cores
    python experiments/run_shortcut_ablation.py --smoke D  # minutes; tiny settings,
                                                           # writes only under D

Models go to results/cicids2017/models_ablation/ (reused if present, so an
interrupted run resumes after the last finished fit); results to
results/cicids2017/shortcut_ablation.json, which is never overwritten.

experiments/run_shortcut_defense.py then repeats the tree defence (adversarial
training and its control) on the ablated models.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import json
import math
import os
import time

import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from src.config import load_config
from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_classical import build_classical_models
from src.models_neural import MLP
from src.utils import set_seed

# ---------------------------------------------------------------------------
R = "results/cicids2017"
SHORTCUT = [
    "Dst Port",
    "FWD Init Win Bytes", "Bwd Init Win Bytes",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWR Flag Count", "ECE Flag Count",
    "Fwd RST Flags", "Bwd RST Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags",
]
VARIANTS = ("original", "full", "ablated")
K_EVAL = [1.5, 5.0, 20.0]
N_EVAL = 1000
N_DRAWS = 1500
EVAL_SEED = 42
PGD_EPS, PGD_STEPS = 1.0, 40

ap = argparse.ArgumentParser(description="Retrain without the shortcut features and compare.")
ap.add_argument("--smoke", metavar="DIR",
                help="tiny settings to test the code path; writes only under DIR")
args = ap.parse_args()
SMOKE = args.smoke is not None
if SMOKE:
    WORK = args.smoke
    OUT_JSON = os.path.join(WORK, "shortcut_ablation.json")
    N_EVAL, N_DRAWS, K_EVAL = 60, 100, [1.5]
else:
    WORK = f"{R}/models_ablation"
    OUT_JSON = f"{R}/shortcut_ablation.json"
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
cfg = load_config()
pm = cfg["models"]["mlp"]
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
missing = [f for f in SHORTCUT if f not in names]
not_c = [f for f in SHORTCUT if TIER.get(f) != "C"]
if missing or not_c:
    raise SystemExit(f"shortcut list does not match the schema: missing {missing}, not Tier C {not_c}")
KEEP = np.array([i for i, n in enumerate(names) if n not in SHORTCUT])
print(f"{stamp()} dropping {len(SHORTCUT)} Tier C features, keeping {len(KEEP)} of {len(names)}")

sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
dev = torch.device("cpu")


class Cols:
    """Give a fitted model only some columns of the full 83-feature flow."""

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
# 1. Train full and ablated models
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 1 — train (full = 83 features, ablated = {len(KEEP)})\n" + "=" * 72)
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
        return joblib.load(path)
    m = build_classical_models(cfg, n_pos, n_neg)[name]
    if SMOKE:
        m.set_params(n_estimators=5)
    t = time.time()
    m.fit(X, ytr)
    fit_seconds[f"{name}_{tag}"] = round(time.time() - t, 1)
    joblib.dump(m, path)
    print(f"{stamp()}  {name} {tag}: fitted on {X.shape[1]} features in {time.time() - t:.0f}s")
    return m


def fit_mlp(X, tag):
    """kaggle_train.py's MLP loop (same seed, order, weights, schedule) on CPU."""
    path = f"{WORK}/MLP_{tag}.pt"
    set_seed(cfg["seed"])
    net = MLP(X.shape[1], 2, tuple(pm["hidden"]), pm["dropout"])
    if os.path.exists(path):
        print(f"{stamp()}  MLP {tag}: reusing {path}")
        net.load_state_dict(torch.load(path, map_location=dev))
        return net.eval()
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(ytr.astype(np.int64))),
        batch_size=pm["batch_size"], shuffle=True)
    counts = np.bincount(ytr, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=pm["lr"], weight_decay=pm["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    t = time.time()
    epochs = 1 if SMOKE else pm["epochs"]
    for ep in range(epochs):
        net.train()
        total = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"{stamp()}  MLP {tag}: epoch {ep + 1}/{epochs} loss {total / len(dl.dataset):.4f}")
    fit_seconds[f"MLP_{tag}"] = round(time.time() - t, 1)
    torch.save(net.state_dict(), path)
    return net.eval()


models = {m: {} for m in ("RandomForest", "XGBoost", "MLP")}
for name in ("RandomForest", "XGBoost"):
    models[name]["full"] = fit_tree(name, Xtr, "full")
models["MLP"]["full"] = fit_mlp(Xtr, "full")
Xab = np.ascontiguousarray(Xtr[:, KEEP])
for name in ("RandomForest", "XGBoost"):
    models[name]["ablated"] = fit_tree(name, Xab, "ablated")
models["MLP"]["ablated"] = fit_mlp(Xab, "ablated")
del Xab, Xtr                       # free the training arrays before evaluation

for name in ("RandomForest", "XGBoost"):
    models[name]["original"] = joblib.load(f"{R}/models/{name}.joblib")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
models["MLP"]["original"] = net.eval()


def predictor(name, tag):
    """A query interface on the full 83-feature flow, for every variant."""
    m = models[name][tag]
    if name == "MLP":
        return A.TorchModel(ColsNet(m, KEEP) if tag == "ablated" else m, dev)
    return A.SklearnModel(Cols(m, KEEP) if tag == "ablated" else m, name)


# ===========================================================================
# 2. Clean detection, per family, and what the trees rely on
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 2 — clean detection on the test set\n" + "=" * 72)
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
FAMILIES = [f for f in np.unique(fam) if f != "BENIGN"]


def clean_eval(w):
    p = w.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    return p, {
        "accuracy": float((p == yte).mean()), "precision": float(prec), "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "false_alarms": int(fp), "missed": int(fn),
        "per_family": {str(f): {"n": int((fam == f).sum()),
                                "detection_rate": float((p[fam == f] == 1).mean())} for f in FAMILIES},
    }


def importance(m, cols):
    fn = [names[i] for i in cols]
    imp = np.asarray(m.feature_importances_, dtype=float)
    imp = imp / imp.sum()
    return {
        "tier_share": {t: float(sum(v for n, v in zip(fn, imp) if TIER[n] == t)) for t in "ABC"},
        "shortcut_share": float(sum(v for n, v in zip(fn, imp) if n in SHORTCUT)),
        "top10": [[fn[i], TIER[fn[i]], float(imp[i])] for i in np.argsort(-imp)[:10]],
    }


results, preds, checks = {}, {}, {}
for name in models:
    results[name] = {}
    for tag in VARIANTS:
        preds[name, tag], results[name][tag] = clean_eval(predictor(name, tag))
        c = results[name][tag]
        print(f"  {name:13s} {tag:9s} acc {c['accuracy']:.5f}  recall {c['recall']:.5f}  "
              f"precision {c['precision']:.5f}  false alarms {c['false_alarms']:>4}  missed {c['missed']:>5}")
        if name != "MLP":
            cols = KEEP if tag == "ablated" else np.arange(len(names))
            results[name][tag]["importance"] = importance(models[name][tag], cols)
    results[name]["full_vs_original_prediction_agreement"] = float(
        (preds[name, "full"] == preds[name, "original"]).mean())
    print(f"  {name:13s} full retrain agrees with the saved model on "
          f"{100 * results[name]['full_vs_original_prediction_agreement']:.4f}% of test flows")

recorded = json.load(open(f"{R}/clean_summary.json"))["clean"]
for name in models:
    checks[f"{name}_original_clean_accuracy_matches_clean_summary"] = bool(
        abs(results[name]["original"]["accuracy"] - recorded[name]["accuracy"]) < 1e-9)

print("\n  detection rate per family (full -> ablated)")
for f in FAMILIES:
    line = f"    {str(f):24s} n={int((fam == f).sum()):6d}"
    for name in models:
        a, b = (results[name][t]["per_family"][str(f)]["detection_rate"] for t in ("full", "ablated"))
        line += f"   {name[:3]} {100 * a:6.2f} -> {100 * b:6.2f}"
    print(line)
for name in ("RandomForest", "XGBoost"):
    for tag in ("full", "ablated"):
        imp = results[name][tag]["importance"]
        print(f"  {name} {tag}: importance by tier "
              + "  ".join(f"{t} {100 * v:.1f}%" for t, v in imp["tier_share"].items())
              + f"   top: {', '.join(f'{n} ({100 * v:.1f}%)' for n, _, v in imp['top10'][:4])}")


# ===========================================================================
# 3. Attacks: same flows, same constraints, every variant
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 3 — attacks\n" + "=" * 72)


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def asr(w, adv, x0, y0, valid):
    r = A.attack_success_rate(w, adv, x0, y0, valid)
    r["ci95"] = wilson(r["evaded"], r["denominator"])
    return r


def find_evasions(model, x0, y0, proj, n_draws, seed):
    """Random search in the feasible box (identical to run_control.py)."""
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
              for k in K_EVAL}
sel_tree, comp_tree = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
sel_mlp, comp_mlp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED + 11)

for name in ("RandomForest", "XGBoost"):
    xq, yq = Xte[sel_tree], yte[sel_tree]
    for k in K_EVAL:
        line = f"  {name:13s} random k={k:<5}"
        for tag in VARIANTS:
            w = predictor(name, tag)
            found, evas = find_evasions(w, xq, yq, projectors[k], N_DRAWS, EVAL_SEED)
            valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
            r = results[name][tag][f"random_k{k}"] = asr(w, evas, xq, yq, valid & found)
            line += f"   {tag} {100 * r['asr']:5.1f}% ({r['evaded']}/{r['denominator']})"
        print(f"{stamp()}{line}")

xq, yq = Xte[sel_mlp], yte[sel_mlp]
for k in K_EVAL:
    proj = projectors[k]
    raw_base = space.to_raw(proj(xq, xq))
    for tag in VARIANTS:
        w = predictor("MLP", tag)
        adv = A.pgd(w, xq, yq, proj, eps=PGD_EPS, steps=PGD_STEPS, seed=EVAL_SEED)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        r = asr(w, adv, xq, yq, valid)
        rel = np.abs(space.to_raw(adv) - raw_base) / np.maximum(np.abs(raw_base), 1e-9)
        r["moved"] = float((rel > 0.01).any(axis=1).mean())
        results["MLP"][tag][f"pgd_k{k}"] = r
        adv = A.jsma(w, xq, yq, proj, s, theta=0.1, max_features=6)
        valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B)
        results["MLP"][tag][f"jsma_k{k}"] = asr(w, adv, xq, yq, valid)
        found, evas = find_evasions(w, xq, yq, proj, N_DRAWS, EVAL_SEED)
        valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
        results["MLP"][tag][f"random_k{k}"] = asr(w, evas, xq, yq, valid & found)
        print(f"{stamp()}  MLP {tag:9s} k={k:<5} "
              + "   ".join(f"{a} {100 * results['MLP'][tag][f'{a}_k{k}']['asr']:5.1f}%"
                         for a in ("pgd", "jsma", "random")))

# the original models must reproduce the recorded attack results
if not SMOKE:
    ctl = json.load(open(f"{R}/control_ablation.json"))["results"]
    for name in ("RandomForest", "XGBoost"):
        checks[f"{name}_original_reproduces_control_ablation"] = all(
            (results[name]["original"][f"random_k{k}"]["evaded"],
             results[name]["original"][f"random_k{k}"]["denominator"])
            == (ctl[f"{name}_original_k{k}"]["evaded"], ctl[f"{name}_original_k{k}"]["denominator"])
            for k in K_EVAL)
    rec = json.load(open(f"{R}/defense_svm_mlp_summary.json"))["results"]["MLP"]["original"]
    checks["MLP_original_reproduces_defense_svm_mlp_summary"] = all(
        (results["MLP"]["original"][key]["evaded"], results["MLP"]["original"][key]["denominator"])
        == (rec[key]["evaded"], rec[key]["denominator"])
        for key in rec if key != "clean")


# ===========================================================================
# 4. Summary
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — full vs ablated (Wilson 95% intervals)\n" + "=" * 72)
for name in models:
    f, a = results[name]["full"], results[name]["ablated"]
    print(f"\n  {name}: recall {100 * f['recall']:.2f}% -> {100 * a['recall']:.2f}%   "
          f"false alarms {f['false_alarms']} -> {a['false_alarms']}")
    drops = sorted(((f["per_family"][g]["detection_rate"] - a["per_family"][g]["detection_rate"], g)
                    for g in f["per_family"]), reverse=True)
    worst = ", ".join(
        f"{g} {100 * f['per_family'][g]['detection_rate']:.1f}% -> {100 * a['per_family'][g]['detection_rate']:.1f}%"
        for d, g in drops[:3] if d > 0.001)
    print(f"    largest detection drops: {worst}" if worst else "    no family lost more than 0.1 points")
    for key in [k for k in a if "_k" in k]:
        rf, ra = f[key], a[key]
        lo_f, hi_f = rf["ci95"]
        lo_a, hi_a = ra["ci95"]
        verdict = ("higher" if lo_a > hi_f else "lower" if hi_a < lo_f else "intervals overlap")
        print(f"    {key:12s} full {100 * rf['asr']:5.1f}% ({100 * lo_f:.1f}-{100 * hi_f:.1f})   "
              f"ablated {100 * ra['asr']:5.1f}% ({100 * lo_a:.1f}-{100 * hi_a:.1f})   {verdict}")
print("\n  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "dropped": [[f, TIER[f]] for f in SHORTCUT], "n_features_kept": int(len(KEEP)),
        "kept_but_flag": [["Fwd PSH Flags", TIER["Fwd PSH Flags"]]],
        "variants": {"original": "saved model (Kaggle)",
                     "full": "retrained here on all 83 features, original settings",
                     "ablated": f"retrained here without the {len(SHORTCUT)} dropped features"},
        "train_rows": int(n_pos + n_neg), "smoke": SMOKE,
        "rf": cfg["models"]["rf"], "xgb": cfg["models"]["xgb"],
        "mlp": {k: pm[k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch_size")}
               | {"epochs": 1 if SMOKE else pm["epochs"], "device": "cpu"},
        "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS, "eval_seed": EVAL_SEED,
        "tree_sample_seed": EVAL_SEED, "mlp_sample_seed": EVAL_SEED + 11,
        "pgd_eps": PGD_EPS, "pgd_steps": PGD_STEPS, "jsma": {"theta": 0.1, "max_features": 6},
        "tree_sample_composition": comp_tree, "mlp_sample_composition": comp_mlp,
        "importance": "RandomForest: mean decrease in impurity; XGBoost: gain (both normalised to 1)",
        "fit_seconds": fit_seconds,
    },
    "checks": checks,
    "results": results,
    "producer": "experiments/run_shortcut_ablation.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
