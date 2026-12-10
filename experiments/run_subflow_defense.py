"""
run_subflow_defense.py — re-harden the ablated XGBoost with evasions found
under the Subflow rule.

THE QUESTION
------------
check_subflow_attacker.py showed that the hardened XGBoost without the 16
shortcut features (run_shortcut_defense.py) owes much of its robustness to the
frozen Subflow Fwd Bytes (53.5% of its importance): when the forward Subflow
features follow the attacker, random search evades it on 17.5 / 26.3 / 42.9%
of flows at k = 1.5 / 5 / 20, against 3.1 / 5.1 / 6.9% when they are frozen.
That model was trained on evasions found with the Subflow features frozen.
Does adversarial training recover when the training evasions follow the
same rule as the attack?

THE DESIGN
----------
run_shortcut_defense.py's XGBoost defence, step by step, with one change: the
generation projector applies the Subflow rule of check_subflow_attacker.py
(Subflow Fwd Bytes and Subflow Fwd Packets scale with the attacker's forward
totals, rounded; backward Subflow features frozen). The random draws follow
run_shortcut_defense.py (one generator; Random Forest's training flows and
clean rows are drawn first and skipped), so the searched training flows and
the clean rows are the same as for the earlier hardened model; their
fingerprints are checked against shortcut_defense.json. The estimator
settings are run_defense.py's.

Evaluated, as in check_subflow_attacker.py, on the same 1,000 flows:
  hardened_subflow   the new model: clean metrics, per-family detection,
                     importance, random search at k = 1.5, 5, 20 and transfer
                     PGD at k = 1.5, each with the Subflow rule on and off
  control            the saved control (run_shortcut_defense.py) with the rule
                     on, for the control's share of the gain
Checks: the training flows and clean rows match shortcut_defense.json, and the
ablated XGBoost under the rule reproduces subflow_attacker_check.json.

    python experiments/run_subflow_defense.py     # about 65 min on 12 cores

Pool and model go to results/cicids2017/models_ablation/ (reused if present);
results to results/cicids2017/subflow_defense.json, never overwritten.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import hashlib
import json
import math
import os
import time

import numpy as np
import joblib
import torch
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

R = "results/cicids2017"
ABL = f"{R}/models_ablation"
OUT_JSON = f"{R}/subflow_defense.json"
NAME = "XGBoost"
SEED, EVAL_SEED = 42, 42
N_ADV_TRAIN, N_CLEAN, K_GEN = 100000, 100000, 5.0
K_EVAL, K_TRANSFER, N_EVAL, N_DRAWS = [1.5, 5.0, 20.0], 1.5, 1000, 1500
FOLLOW = [("Subflow Fwd Bytes", "Total Length of Fwd Packet"),
          ("Subflow Fwd Packets", "Total Fwd Packet")]
POOL = f"{ABL}/{NAME}_ablated_subflow_adv_pool.npz"
MODEL = f"{ABL}/{NAME}_ablated_hardened_subflow.joblib"
SMOKE = os.environ.get("SUBFLOW_SMOKE")      # a directory: tiny settings, everything written there
if SMOKE:
    POOL, MODEL = f"{SMOKE}/pool.npz", f"{SMOKE}/model.joblib"
    OUT_JSON, N_DRAWS, K_EVAL = f"{SMOKE}/subflow_defense.json", 100, [1.5]
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
ix = {n: i for i, n in enumerate(names)}
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
SF = np.array([ix[f] for f, _ in FOLLOW])
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
ablation = json.load(open(f"{R}/shortcut_ablation.json"))
SHORTCUT = {f for f, _ in ablation["config"]["dropped"]}
KEEP = np.array([i for i, n in enumerate(names) if n not in SHORTCUT])
rec_def = json.load(open(f"{R}/shortcut_defense.json"))
rec_sfc = json.load(open(f"{R}/subflow_attacker_check.json"))

Xtr = np.load(f"{R}/processed/x_train.npy", mmap_mode="r")
ytr = np.load(f"{R}/processed/y_train.npy")
Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
FAMILIES = [f for f in np.unique(fam) if f != "BENIGN"]
sel, comp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
xq, yq = Xte[sel], yte[sel]


def train_rows(idx):
    return np.asarray(Xtr[idx], dtype=np.float64)


def sha(idx):
    return hashlib.sha1(np.sort(idx).tobytes()).hexdigest()[:12]


# --- the Subflow rule (as in check_subflow_attacker.py) ----------------------
def follow_raw(raw, raw_orig):
    out = np.array(raw, copy=True)
    for f, t in FOLLOW:
        j, jt = ix[f], ix[t]
        o, to, tn = raw_orig[:, j], raw_orig[:, jt], raw[:, jt]
        ratio = np.where(to > 0, tn / np.where(to > 0, to, 1.0), 1.0)
        out[:, j] = np.where(to > 0, np.minimum(np.rint(o * ratio), np.maximum(tn, 0.0)), o)
    return out


def follow_scaled(x, x0):
    new = space.to_scaled(follow_raw(space.to_raw(x), space.to_raw(x0)))
    out = np.array(x, copy=True)
    out[:, SF] = new[:, SF]
    return out


def make_proj(k, follow):
    base = A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=k))
    return (lambda xa, xo: follow_scaled(base(xa, xo), xo)) if follow else base


def validate(adv, x0, follow):
    ra, ro = space.to_raw(adv), space.to_raw(x0)
    if not follow:
        return C.validate(ra, ro, s, B)[0]
    rule_ok = np.isclose(ra[:, SF], follow_raw(ra, ro)[:, SF], rtol=1e-6, atol=1e-6).all(axis=1)
    frozen = np.array(ra, copy=True)
    frozen[:, SF] = ro[:, SF]
    return C.validate(frozen, ro, s, B)[0] & rule_ok


# --- shared helpers (as in run_shortcut_defense.py) --------------------------
class Cols:
    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x):
        return self.model.predict(np.asarray(x)[:, self.cols])


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def asr(w, adv, valid):
    r = A.attack_success_rate(w, adv, xq, yq, valid)
    r["ci95"] = wilson(r["evaded"], r["denominator"])
    return r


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


def generate(model, x0, y0, proj, n_draws, seed):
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
            print(f"{stamp()}    {found.sum():,}/{len(x0):,} found ({(i + 1) * 50} draws, "
                  f"{time.time() - t0:.0f}s)")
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


def attacks(w, follow, label):
    out, line = {}, f"{stamp()}  {label:28s}"
    for k in K_EVAL:
        found, evas = find_evasions(w, xq, yq, make_proj(k, follow), N_DRAWS, EVAL_SEED)
        r = out[f"random_k{k}"] = asr(w, evas, validate(evas, xq, follow) & found)
        line += f"  rs k={k:g} {100 * r['asr']:5.1f}%"
    r = out[f"transfer_pgd_k{K_TRANSFER}"] = asr(w, *(T_FOL if follow else T_STD))
    print(line + f"  transfer {100 * r['asr']:5.1f}%")
    return out


checks = {}
# ---------------------------------------------------------------------------
print("=" * 72 + f"\n{stamp()} STAGE 1 — training flows and clean rows (run_shortcut_defense.py's draws)\n" + "=" * 72)
rng = np.random.default_rng(SEED)
att_tr = np.where(ytr == 1)[0]
rng.choice(att_tr, N_ADV_TRAIN, replace=False)          # Random Forest's searched flows
rng.choice(len(ytr), N_CLEAN, replace=False)            # Random Forest's clean rows
pick = rng.choice(att_tr, N_ADV_TRAIN, replace=False)
clean_idx = rng.choice(len(ytr), N_CLEAN, replace=False)
g_rec = rec_def["generation"][NAME]
checks["search_flows_match_shortcut_defense"] = sha(pick) == g_rec["search_flows_sha1"]
checks["clean_rows_match_shortcut_defense"] = sha(clean_idx) == g_rec["clean_subset_sha1"]
print(f"  search flows {sha(pick)} (recorded {g_rec['search_flows_sha1']}), "
      f"clean rows {sha(clean_idx)} (recorded {g_rec['clean_subset_sha1']})")
assert checks["search_flows_match_shortcut_defense"] and checks["clean_rows_match_shortcut_defense"]
if SMOKE:
    pick, clean_idx = pick[:2000], clean_idx[:5000]

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 2 — transfer samples\n" + "=" * 72)
dev = torch.device("cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
att_idx = np.where(yte == 1)[0] if not SMOKE else np.sort(sel)
adv_t = A.pgd(A.TorchModel(net, dev), Xte[att_idx], yte[att_idx], make_proj(K_TRANSFER, False),
              eps=1.0, steps=40, seed=EVAL_SEED)
pos = np.searchsorted(att_idx, sel)
t_std = adv_t[pos]
t_fol = follow_scaled(t_std, xq)
T_STD, T_FOL = (t_std, validate(t_std, xq, False)), (t_fol, validate(t_fol, xq, True))
del adv_t, net
print(f"{stamp()}  valid: rule off {T_STD[1].mean():.4f}, rule on {T_FOL[1].mean():.4f}")

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 3 — evasions of the ablated {NAME} under the Subflow rule (k = {K_GEN})\n" + "=" * 72)
base = joblib.load(f"{ABL}/{NAME}_ablated.joblib")
if os.path.exists(POOL):
    z = np.load(POOL)
    assert (z["pick"] == pick).all(), f"{POOL} was made from other training flows"
    found, x_adv, y_adv, n_valid, gen_s = z["found"], z["x_adv"], z["y_adv"], int(z["n_valid"]), float(z["seconds"])
    print(f"{stamp()}  reusing {POOL}")
else:
    x0, y0 = train_rows(pick), ytr[pick]
    t = time.time()
    found, adv = generate(Cols(base, KEEP), x0, y0, make_proj(K_GEN, True), N_DRAWS, SEED)
    gen_s = round(time.time() - t, 1)
    v = validate(adv[found], x0[found], True)
    x_adv, y_adv, n_valid = adv[found][v], y0[found][v], int(v.sum())
    sf_moved = float((np.abs(space.to_raw(adv[found])[:, SF] - space.to_raw(x0[found])[:, SF]) > 0.5).any(axis=1).mean())
    np.savez_compressed(POOL, pick=pick, found=found, x_adv=x_adv, y_adv=y_adv, n_valid=n_valid,
                        seconds=gen_s, sf_moved=sf_moved)
    del x0, adv
z_moved = float(np.load(POOL)["sf_moved"])
generation = {"n_searched": int(len(pick)), "search_flows_sha1": sha(pick), "n_found": int(found.sum()),
              "found_fraction": float(found.mean()), "n_valid": int(n_valid), "seconds": gen_s,
              "subflow_changed_fraction_of_evasions": z_moved,
              "clean_subset_sha1": sha(clean_idx), "n_clean": int(len(clean_idx)),
              "augmented_rows": int(len(clean_idx) + len(x_adv)),
              "adversarial_share": float(len(x_adv) / (len(clean_idx) + len(x_adv))),
              "frozen_rule_reference": {k: g_rec[k] for k in ("n_found", "n_valid", "adversarial_share")}}
print(f"{stamp()}  {found.sum():,}/{len(pick):,} evaded, {n_valid:,} valid "
      f"(frozen Subflow: {g_rec['n_found']:,} evaded, {g_rec['n_valid']:,} valid); "
      f"Subflow moved in {100 * z_moved:.0f}% of the evasions")

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 4 — fit\n" + "=" * 72)
fit_s = None
if os.path.exists(MODEL):
    model = joblib.load(MODEL)
    print(f"{stamp()}  reusing {MODEL}")
else:
    p = base.get_params()
    model = XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                          learning_rate=p["learning_rate"], scale_pos_weight=p.get("scale_pos_weight", 1),
                          n_jobs=-1, random_state=SEED, eval_metric="logloss")
    X_aug = np.vstack([train_rows(clean_idx), x_adv])[:, KEEP]
    y_aug = np.concatenate([ytr[clean_idx], y_adv])
    t = time.time()
    model.fit(X_aug, y_aug)
    fit_s = round(time.time() - t, 1)
    joblib.dump(model, MODEL)
    del X_aug, y_aug
    print(f"{stamp()}  fitted in {fit_s:.0f}s on {len(clean_idx):,} clean + {len(x_adv):,} adversarial rows -> {MODEL}")

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 5 — evaluation\n" + "=" * 72)
results = {}
abl_rule = attacks(Cols(base, KEEP), True, "ablated, rule on (check)")
want = rec_sfc["results"][NAME]["ablated"]
checks["ablated_rule_on_reproduces_subflow_attacker_check"] = bool(SMOKE) or all(
    (abl_rule[k]["evaded"], abl_rule[k]["denominator"]) == (want[k]["evaded"], want[k]["denominator"]) for k in abl_rule)
w = Cols(model, KEEP)
res = results["hardened_subflow"] = clean_eval(w)
res["importance"] = importance(model)
print(f"{stamp()}  hardened_subflow: acc {res['accuracy']:.5f}  recall {res['recall']:.5f}  "
      f"false alarms {res['false_alarms']}  missed {res['missed']}")
res["rule_on"] = attacks(w, True, "hardened_subflow, rule on")
res["rule_off"] = attacks(w, False, "hardened_subflow, rule off")
ctrl = joblib.load(f"{ABL}/{NAME}_ablated_control.joblib")
results["control"] = {"rule_on": attacks(Cols(ctrl, KEEP), True, "control, rule on")}
results["ablated"] = {"rule_on": abl_rule}
results["hardened_frozen"] = {"rule_on": rec_sfc["results"][NAME]["ablated_hard"],
                              "rule_off": {k: v for k, v in rec_def["results"][NAME]["hardened"].items()
                                           if k.startswith(("random", "transfer"))},
                              "clean": {k: rec_def["results"][NAME]["hardened"][k]
                                        for k in ("accuracy", "recall", "false_alarms", "missed")},
                              "note": "recorded: subflow_attacker_check.json (rule on), shortcut_defense.json (rule off)"}
results["control_share_rule_on"] = {}
for key in res["rule_on"]:
    o, c, h = abl_rule[key]["asr"], results["control"]["rule_on"][key]["asr"], res["rule_on"][key]["asr"]
    results["control_share_rule_on"][key] = (o - c) / (o - h) if abs(o - h) > 1e-9 else None

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — ablated {NAME}, attack success rate\n" + "=" * 72)
rows = [("ablated (rule on)", abl_rule), ("control (rule on)", results["control"]["rule_on"]),
        ("hardened, frozen gen. (rule on)", results["hardened_frozen"]["rule_on"]),
        ("hardened, frozen gen. (rule off)", results["hardened_frozen"]["rule_off"]),
        ("hardened, rule gen. (rule on)", res["rule_on"]), ("hardened, rule gen. (rule off)", res["rule_off"])]
for lab, r in rows:
    print(f"  {lab:34s} " + "  ".join(f"{k}: {100 * r[k]['asr']:5.1f}%" for k in res["rule_on"]))
hf = results["hardened_frozen"]["clean"]
print(f"\n  clean: rule-generated hardened acc {100 * res['accuracy']:.3f}%, recall {100 * res['recall']:.3f}%, "
      f"false alarms {res['false_alarms']}; frozen-generated {100 * hf['accuracy']:.3f}%, {100 * hf['recall']:.3f}%, "
      f"{hf['false_alarms']}")
print(f"  top features: " + ", ".join(f"{f} {100 * x:.1f}%" for f, _, x in res["importance"]["top10"][:4]))
print("  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "model": NAME, "rule": {f: f"scales with {t}" for f, t in FOLLOW},
        "frozen": ["Subflow Bwd Bytes", "Subflow Bwd Packets"],
        "seed": SEED, "eval_seed": EVAL_SEED, "n_adv_train": N_ADV_TRAIN, "n_clean": N_CLEAN,
        "k_gen": K_GEN, "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS, "sample_composition": comp,
        "transfer": {"surrogate": "saved MLP", "k": K_TRANSFER, "eps": 1.0, "steps": 40, "seed": EVAL_SEED,
                     "valid_rule_on": float(T_FOL[1].mean()), "valid_rule_off": float(T_STD[1].mean())},
        "fit_seconds": fit_s,
        "importance": "gain, normalised to 1",
    },
    "checks": checks,
    "generation": generation,
    "results": results,
    "producer": "experiments/run_subflow_defense.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
