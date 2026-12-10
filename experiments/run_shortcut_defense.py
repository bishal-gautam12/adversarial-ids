"""
run_shortcut_defense.py — does adversarial training still work without the
shortcut features?

THE QUESTION
------------
run_shortcut_ablation.py retrained Random Forest and XGBoost without 16 Tier C
"shortcut" features (Dst Port, the initial TCP window sizes and the TCP flag
features). Without them both trees became far easier to evade: random search at
k = 1.5 succeeds on 53.8% (Random Forest) and 52.4% (XGBoost) of detected flows,
against 5.3% and 28.9% for the retrains on all 83 features. With all features,
adversarial training cut random-search evasion to about 1% (run_defense.py).
Does the same defence work when the trees cannot lean on those features?

THE DESIGN
----------
The seed-42 tree defence (run_defense.py) and its control (run_control.py),
applied to the ablated models that run_shortcut_ablation.py saved:

  ablated    the ablated model as saved (67 features, all training rows)
  control    clone of the ablated model refitted on 100,000 clean rows, no
             adversarial rows (run_control.py)
  hardened   refitted on 100,000 clean rows plus the random-search evasions of
             the ablated model found at k_gen = 5 on 100,000 training attack
             flows, with run_defense.py's estimator settings

The random draws follow run_defense.py and run_control.py step by step (same
generator, same order), so these models are fitted on the same clean rows, and
searched from the same training attack flows, as the full-feature control and
hardened models in models_adv/. Only the 16 columns, and therefore the
evasions found, differ. The clean-row fingerprints are saved.

One change, for speed: during generation each random draw is projected and
classified only for the training flows not yet evaded. The draws are the same
as in run_defense.py (noise is still drawn for every flow, so the generator
stream does not change). The projection is row by row except for its
convergence test, which looks at the whole batch, so a flow's candidate can
differ from run_defense.py's by at most the 1e-9 tolerance of that test.
Evaluation uses run_control.py's search unchanged.

Evaluation (every variant, the same flows as before):
  clean     accuracy, precision, recall, F1, false alarms, missed attacks and
            detection per attack family on the full test set
  random    random search in the feasible box at k = 1.5, 5, 20 (1,500 draws,
            seed 42) on run_control.py's 1,000 flows: the attack family the
            defence was trained on
  transfer  run_defense.py's unseen attack: PGD crafted on the saved MLP at
            k = 1.5 (eps 1, 40 steps), replayed against the trees

Checks (all must pass):
  - the ablated model reproduces shortcut_ablation.json (clean accuracy and
    every random-search count)
  - the transfer samples reproduce defense_summary.json for the saved and the
    hardened full-feature models (evaded and detected counts)

RUNNING
-------
    python experiments/run_shortcut_defense.py            # about 70 min on 12 cores
    python experiments/run_shortcut_defense.py --smoke D  # minutes; tiny settings,
                                                          # writes only under D

Models and adversarial pools go to results/cicids2017/models_ablation/ (reused
if present, so an interrupted run resumes after the last finished stage);
results to results/cicids2017/shortcut_defense.json, which is never
overwritten.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import joblib
import torch
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

# ---------------------------------------------------------------------------
R = "results/cicids2017"
ABL = f"{R}/models_ablation"           # the ablated base models (read in every mode)
TREES = ("RandomForest", "XGBoost")
VARIANTS = ("ablated", "control", "hardened")
SEED = 42                # training randomness, as in the seed-42 defence and control
EVAL_SEED = 42           # evaluation sample and attacks
N_ADV_TRAIN = 100000     # training attack flows searched (run_defense.py)
N_CLEAN = 100000         # clean rows in the control and the hardened model
K_GEN = 5.0              # generation budget (run_defense.py)
K_EVAL = [1.5, 5.0, 20.0]
K_TRANSFER = 1.5
N_EVAL = 1000
N_DRAWS = 1500

ap = argparse.ArgumentParser(description="Adversarial training of the ablated tree models.")
ap.add_argument("--smoke", metavar="DIR",
                help="tiny settings to test the code path; writes only under DIR")
args = ap.parse_args()
SMOKE = args.smoke is not None
if SMOKE:
    WORK = args.smoke
    OUT_JSON = os.path.join(WORK, "shortcut_defense.json")
    N_ADV_TRAIN, N_CLEAN, N_EVAL, N_DRAWS, K_EVAL = 2000, 5000, 60, 100, [1.5]
else:
    WORK = ABL
    OUT_JSON = f"{R}/shortcut_defense.json"
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
for _n in TREES:
    if not os.path.exists(f"{ABL}/{_n}_ablated.joblib"):
        raise SystemExit(f"missing {ABL}/{_n}_ablated.joblib: run experiments/run_shortcut_ablation.py first.")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


# ---------------------------------------------------------------------------
# Features, data
# ---------------------------------------------------------------------------
ablation = json.load(open(f"{R}/shortcut_ablation.json"))
SHORTCUT = [f for f, _ in ablation["config"]["dropped"]]
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
KEEP = np.array([i for i, n in enumerate(names) if n not in SHORTCUT])
assert len(KEEP) == ablation["config"]["n_features_kept"], "feature list differs from the ablation"
print(f"{stamp()} ablated models use {len(KEEP)} of {len(names)} features "
      f"({len(SHORTCUT)} shortcut features dropped)")

sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()

# The training matrix is float32 on disk. It is memory-mapped and only the rows
# in use are read and converted to float64, which gives the same values as
# run_defense.py's np.load(...).astype(np.float64) without holding 1 GB.
Xtr = np.load(f"{R}/processed/x_train.npy", mmap_mode="r")
ytr = np.load(f"{R}/processed/y_train.npy")
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
FAMILIES = [f for f in np.unique(fam) if f != "BENIGN"]
print(f"  train {Xtr.shape} (memory-mapped)  test {Xte.shape}")


def train_rows(idx):
    return np.asarray(Xtr[idx], dtype=np.float64)


def sha(idx):
    return hashlib.sha1(np.sort(idx).tobytes()).hexdigest()[:12]


class Cols:
    """Give a fitted model only the kept columns of the full 83-feature flow."""

    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x):
        return self.model.predict(np.asarray(x)[:, self.cols])

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.cols])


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


def generate(model, x0, y0, proj, n_draws, seed, label):
    """run_defense.py's generator, projecting and classifying only flows not yet evaded.

    The noise is drawn for every flow, as in run_defense.py, so each flow sees
    the same draws; flows already evaded keep their first evasion either way.
    """
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    t0 = time.time()
    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            noise = r.normal(0, scale, x0.shape)
            todo = np.flatnonzero(~found)
            if len(todo):
                cand = proj(x0[todo] * (1 + noise[todo] * mut), x0[todo])
                hit = model.predict(cand) != y0[todo]
                best[todo[hit]] = cand[hit]
                found[todo[hit]] = True
        if found.all():
            break
        if (i + 1) % 6 == 0:
            print(f"{stamp()}    {label}: {found.sum():,}/{len(x0):,} found "
                  f"({(i + 1) * 50} draws, {time.time() - t0:.0f}s)")
    return found, best


def clean_eval(w):
    p = w.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    return {
        "accuracy": float((p == yte).mean()), "precision": float(prec), "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "false_alarms": int(fp), "missed": int(fn),
        "per_family": {str(f): {"n": int((fam == f).sum()),
                                "detection_rate": float((p[fam == f] == 1).mean())} for f in FAMILIES},
    }


def importance(m):
    fn = [names[i] for i in KEEP]
    imp = np.asarray(m.feature_importances_, dtype=float)
    imp = imp / imp.sum()
    return {
        "tier_share": {t: float(sum(v for n, v in zip(fn, imp) if TIER[n] == t)) for t in "ABC"},
        "top10": [[fn[i], TIER[fn[i]], float(imp[i])] for i in np.argsort(-imp)[:10]],
    }


sel, comp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
xq, yq = Xte[sel], yte[sel]
checks, results, generation, fit_seconds, reference = {}, {}, {}, {}, {}

# ===========================================================================
# 1. The unseen attack: PGD on the saved MLP, replayed against the trees
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 1 — transfer samples (run_defense.py's unseen attack)\n" + "=" * 72)
dev = torch.device("cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
proj_t = A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=K_TRANSFER))
# run_defense.py attacks every test attack flow in one batch (PGD's random
# start depends on the batch), so the full batch is repeated here; validity is
# row by row, so checking only these rows gives the same mask.
att_idx = sel if SMOKE else np.where(yte == 1)[0]
adv_t = A.pgd(A.TorchModel(net, dev), Xte[att_idx], yte[att_idx], proj_t,
              eps=1.0, steps=40, seed=EVAL_SEED)
valid_t, _ = C.validate(space.to_raw(adv_t), space.to_raw(Xte[att_idx]), s, B)
pos = np.searchsorted(att_idx, sel)
assert (att_idx[pos] == sel).all()
T_ADV, T_VALID = adv_t[pos], valid_t[pos]
del adv_t, valid_t, net
print(f"{stamp()}  transfer samples ready, validity on the evaluation flows {T_VALID.mean():.4f}")

if not SMOKE:
    rec = json.load(open(f"{R}/defense_summary.json"))["results"]
    for name in TREES:
        reference[name] = {}
        for tag, path, key in (("original", f"{R}/models/{name}.joblib", "undefended"),
                               ("hardened_full", f"{R}/models_adv/{name}.joblib", "defended")):
            m = joblib.load(path)
            r = asr(m, T_ADV, xq, yq, T_VALID)
            reference[name][f"{tag}_transfer_pgd_k{K_TRANSFER}"] = r
            want = rec[name][key]["asr_unseen"]
            checks[f"{name}_{tag}_transfer_reproduces_defense_summary"] = (
                (r["evaded"], r["denominator"]) == (want["evaded"], want["denominator"]))
            print(f"  {name:13s} {tag:13s} transfer {100 * r['asr']:5.1f}% "
                  f"({r['evaded']}/{r['denominator']}; recorded {want['evaded']}/{want['denominator']})")
            del m

# ===========================================================================
# 2. Control and hardened models, with run_defense.py's and run_control.py's draws
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 2 — control and adversarial training (seed {SEED})\n" + "=" * 72)
base = {name: joblib.load(f"{ABL}/{name}_ablated.joblib") for name in TREES}
for name in TREES:
    assert base[name].n_features_in_ == len(KEEP), f"{name}_ablated.joblib does not use {len(KEEP)} features"

# run_control.py: the control subset is the first draw of default_rng(seed)
ctl_idx = np.random.default_rng(SEED).choice(len(ytr), min(N_CLEAN, len(ytr)), replace=False)
print(f"  control subset: {len(ctl_idx):,} rows, attack fraction {(ytr[ctl_idx] == 1).mean():.4f}, "
      f"fingerprint {sha(ctl_idx)}")
models = {name: {"ablated": base[name]} for name in TREES}
for name in TREES:
    path = f"{WORK}/{name}_ablated_control.joblib"
    if os.path.exists(path):
        models[name]["control"] = joblib.load(path)
        print(f"{stamp()}  {name} control: reusing {path}")
        continue
    ctrl = clone(base[name])                          # same settings, fresh fit
    t = time.time()
    ctrl.fit(train_rows(ctl_idx)[:, KEEP], ytr[ctl_idx])
    fit_seconds[f"{name}_control"] = round(time.time() - t, 1)
    joblib.dump(ctrl, path)
    models[name]["control"] = ctrl
    print(f"{stamp()}  {name} control: fitted in {time.time() - t:.0f}s -> {path}")

# run_defense.py: one generator for both models; per model, the attack flows
# to search first, then the clean rows
rng = np.random.default_rng(SEED)
att_tr = np.where(ytr == 1)[0]
proj_gen = A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=K_GEN))
for name in TREES:
    pick = rng.choice(att_tr, min(N_ADV_TRAIN, len(att_tr)), replace=False)
    pool = f"{WORK}/{name}_ablated_adv_pool.npz"
    if os.path.exists(pool):
        z = np.load(pool)
        assert (z["pick"] == pick).all(), f"{pool} was made from other training flows"
        found, x_adv, y_adv, n_valid, gen_s = z["found"], z["x_adv"], z["y_adv"], int(z["n_valid"]), float(z["seconds"])
        print(f"{stamp()}  {name}: reusing {pool} ({found.sum():,} evasions found, {len(x_adv):,} valid)")
    else:
        print(f"{stamp()}  {name}: searching {len(pick):,} training attack flows at k = {K_GEN} "
              f"({N_DRAWS:,} draws per flow) ...")
        x0, y0 = train_rows(pick), ytr[pick]
        t = time.time()
        found, adv = generate(Cols(base[name], KEEP), x0, y0, proj_gen, N_DRAWS, SEED, name)
        gen_s = round(time.time() - t, 1)
        x_adv, y_adv = adv[found], y0[found]
        if found.sum() >= 50:
            v, _ = C.validate(space.to_raw(x_adv), space.to_raw(x0[found]), s, B)
            x_adv, y_adv = x_adv[v], y_adv[v]
            n_valid = int(v.sum())
            np.savez_compressed(pool, pick=pick, found=found, x_adv=x_adv, y_adv=y_adv,
                                n_valid=n_valid, seconds=gen_s)
        else:
            n_valid = 0
        del x0, adv
        print(f"{stamp()}  {name}: {found.sum():,}/{len(pick):,} evasions found in {gen_s:.0f}s, "
              f"{n_valid:,} valid")
    generation[name] = {"n_searched": int(len(pick)), "search_flows_sha1": sha(pick),
                        "n_found": int(found.sum()), "found_fraction": float(found.mean()),
                        "n_valid": int(n_valid), "seconds": gen_s}
    if found.sum() < 50:                              # run_defense.py's guard, same draws
        print(f"  {name}: too few evasions to train on; skipping")
        continue

    clean_idx = rng.choice(len(ytr), min(N_CLEAN, len(ytr)), replace=False)
    generation[name].update({"clean_subset_sha1": sha(clean_idx), "n_clean": int(len(clean_idx)),
                             "augmented_rows": int(len(clean_idx) + len(x_adv)),
                             "adversarial_share": float(len(x_adv) / (len(clean_idx) + len(x_adv)))})
    path = f"{WORK}/{name}_ablated_hardened.joblib"
    if os.path.exists(path):
        models[name]["hardened"] = joblib.load(path)
        print(f"{stamp()}  {name} hardened: reusing {path}")
        continue
    X_aug = np.vstack([train_rows(clean_idx), x_adv])[:, KEEP]
    y_aug = np.concatenate([ytr[clean_idx], y_adv])
    print(f"  {name}: clean subset fingerprint {sha(clean_idx)}; augmented set "
          f"{len(clean_idx):,} clean + {len(x_adv):,} adversarial = {len(y_aug):,}")
    if name == "RandomForest":                        # run_defense.py's settings
        from sklearn.ensemble import RandomForestClassifier
        b = base[name]
        m = RandomForestClassifier(n_estimators=b.n_estimators, max_depth=b.max_depth,
                                   min_samples_leaf=b.min_samples_leaf, class_weight="balanced",
                                   n_jobs=-1, random_state=SEED)
    else:
        from xgboost import XGBClassifier
        p = base[name].get_params()
        m = XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                          learning_rate=p["learning_rate"],
                          scale_pos_weight=p.get("scale_pos_weight", 1),
                          n_jobs=-1, random_state=SEED, eval_metric="logloss")
    t = time.time()
    m.fit(X_aug, y_aug)
    fit_seconds[f"{name}_hardened"] = round(time.time() - t, 1)
    joblib.dump(m, path)
    models[name]["hardened"] = m
    del X_aug, y_aug
    print(f"{stamp()}  {name} hardened: fitted in {time.time() - t:.0f}s -> {path}")

# ===========================================================================
# 3. Evaluate every variant
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 3 — evaluation\n" + "=" * 72)
projectors = {k: A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=k))
              for k in K_EVAL}
for name in TREES:
    results[name] = {}
    for tag in VARIANTS:
        if tag not in models[name]:
            continue
        w = A.SklearnModel(Cols(models[name][tag], KEEP), name)
        res = results[name][tag] = clean_eval(w)
        res["importance"] = importance(models[name][tag])
        line = (f"{stamp()}  {name:13s} {tag:9s} acc {res['accuracy']:.5f}  recall {res['recall']:.5f}  "
                f"false alarms {res['false_alarms']:>3}  missed {res['missed']:>4}")
        for k in K_EVAL:
            found, evas = find_evasions(w, xq, yq, projectors[k], N_DRAWS, EVAL_SEED)
            valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B)
            r = res[f"random_k{k}"] = asr(w, evas, xq, yq, valid & found)
            line += f"  rs k={k:g} {100 * r['asr']:5.1f}%"
        r = res[f"transfer_pgd_k{K_TRANSFER}"] = asr(w, T_ADV, xq, yq, T_VALID)
        print(line + f"  transfer {100 * r['asr']:5.1f}%")

    # share of the ablated -> hardened gain that the control already gives
    if {"control", "hardened"} <= set(results[name]):
        results[name]["control_share"] = {}
        for key in [f"random_k{k}" for k in K_EVAL] + [f"transfer_pgd_k{K_TRANSFER}"]:
            o, c, h = (results[name][t][key]["asr"] for t in VARIANTS)
            results[name]["control_share"][key] = (o - c) / (o - h) if abs(o - h) > 1e-9 else None

if not SMOKE:
    want = ablation["results"]
    for name in TREES:
        got, rec_ = results[name]["ablated"], want[name]["ablated"]
        checks[f"{name}_ablated_reproduces_shortcut_ablation"] = (
            abs(got["accuracy"] - rec_["accuracy"]) < 1e-12
            and all((got[f"random_k{k}"]["evaded"], got[f"random_k{k}"]["denominator"])
                    == (rec_[f"random_k{k}"]["evaded"], rec_[f"random_k{k}"]["denominator"])
                    for k in K_EVAL))

# ===========================================================================
# 4. Summary
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — ablated / control / hardened (Wilson 95% intervals)\n" + "=" * 72)
for name in TREES:
    g = generation[name]
    print(f"\n  {name}: {g['n_found']:,} of {g['n_searched']:,} training flows evaded at k = {K_GEN} "
          f"({100 * g['found_fraction']:.1f}%), {g['n_valid']:,} valid adversarial rows")
    for key in [f"random_k{k}" for k in K_EVAL] + [f"transfer_pgd_k{K_TRANSFER}"]:
        cells = []
        for tag in VARIANTS:
            if tag in results[name]:
                r = results[name][tag][key]
                lo, hi = r["ci95"] or (float("nan"), float("nan"))
                cells.append(f"{tag} {100 * r['asr']:5.1f}% ({100 * lo:.1f}-{100 * hi:.1f})")
        share = results[name].get("control_share", {}).get(key)
        print(f"    {key:16s} " + "   ".join(cells)
              + (f"   control share {100 * share:.0f}%" if share is not None else ""))
    for tag in VARIANTS:
        if tag in results[name]:
            c = results[name][tag]
            print(f"    clean {tag:9s} accuracy {100 * c['accuracy']:.3f}%  recall {100 * c['recall']:.3f}%  "
                  f"false alarms {c['false_alarms']}")
print("\n  checks: " + (", ".join(f"{k}={v}" for k, v in checks.items()) or "none (smoke run)"))

json.dump({
    "config": {
        "dropped": ablation["config"]["dropped"], "n_features_kept": int(len(KEEP)),
        "variants": {"ablated": "ablated model from run_shortcut_ablation.py (all training rows)",
                     "control": "clone of the ablated model refitted on the control's clean rows (run_control.py)",
                     "hardened": "clean rows plus valid random-search evasions found at k_gen (run_defense.py)"},
        "seed": SEED, "eval_seed": EVAL_SEED, "smoke": SMOKE,
        "n_adv_train": N_ADV_TRAIN, "n_clean": N_CLEAN, "k_gen": K_GEN, "n_draws": N_DRAWS,
        "k_eval": K_EVAL, "n_eval": N_EVAL, "sample_seed": EVAL_SEED, "sample_composition": comp,
        "transfer": {"surrogate": "saved MLP (results/cicids2017/models/MLP.pt)", "k": K_TRANSFER,
                     "eps": 1.0, "steps": 40, "seed": EVAL_SEED},
        "control_subset_sha1": sha(ctl_idx),
        "generator_note": ("run_defense.py's random search with the same draws; each draw is projected "
                           "and classified only for flows not yet evaded"),
        "importance": "RandomForest: mean decrease in impurity; XGBoost: gain (both normalised to 1)",
        "fit_seconds": fit_seconds,
    },
    "checks": checks,
    "generation": generation,
    "results": results,
    "reference_full_features": reference,
    "producer": "experiments/run_shortcut_defense.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
