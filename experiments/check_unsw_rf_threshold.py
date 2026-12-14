"""
check_unsw_rf_threshold.py — UNSW-NB15: is the hardened Random Forest more
robust, or does it just flag more flows?

THE QUESTION
------------
In run_unsw_defense.py adversarial training cuts random-search evasion of the
Random Forest from 81.7% to 1.2% at k = 20, but the hardened model also raises
four times as many false alarms (1.03% of benign test flows against 0.26%) and
flags 69% of the benign flows in the mixed-TTL slice (17% before). A model
that flags more flows is harder to evade by construction. This check asks how
much of the gain that alone explains.

THE DESIGN
----------
For each variant (all features; without the TTL features):
  1. Take the control Random Forest of run_unsw_defense.py (fitted on the same
     100,000 clean rows as the hardened model, without the evasions).
  2. Lower its decision threshold until it raises about as many false alarms
     on the benign test flows as the hardened model (the model calls a flow an
     attack when its attack probability is above the threshold; the default,
     0.5, is sklearn's predict).
  3. Attack the thresholded control exactly as run_unsw_defense.py attacked
     every model: the same two-sided random search at k = 1.5, 5 and 20
     (1,500 draws, seed 42) on the same 998 test attack flows, and the same
     transfer PGD from the saved MLP at k = 1.5. An evasion counts only if it
     passes C.validate with the budget.
If the thresholded control is about as hard to evade as the hardened model,
the gain is mostly a shift towards flagging; if it stays much easier to evade,
the adversarial rows taught the model more than that.

The threshold is chosen on the test set, so the thresholded control is the
most favourable version of "flag as much"; it is a diagnostic, not a model to
deploy.

Output: results/unsw_nb15/rf_threshold_check.json (refuses to overwrite).
Needs results/unsw_nb15/models_adv/ from run_unsw_defense.py.
Runtime: about 20 minutes.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src import attacks as A
from src import constraints as C
from src.models_neural import MLP
from src.schema import Schema

R = "results/unsw_nb15"
OUT_JSON = f"{R}/rf_threshold_check.json"
TTL = ["sttl", "dttl", "ct_state_ttl"]
VARIANTS = ("original", "no_ttl")
K_EVAL = [1.5, 5.0, 20.0]
N_EVAL, N_DRAWS, EVAL_SEED = 1000, 1500, 42
SCALES = [0.02, 0.05, 0.1, 0.3, 0.6]
PGD_EPS, PGD_STEPS, K_TRANSFER = 1.0, 40, 1.5

ap = argparse.ArgumentParser(description="UNSW-NB15: thresholded control Random Forest vs the hardened one.")
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
args = ap.parse_args()
SMOKE = args.smoke is not None
if SMOKE:
    os.makedirs(args.smoke, exist_ok=True)
    OUT_JSON = os.path.join(args.smoke, "rf_threshold_check.json")
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
defense = json.load(open(f"{R}/defense_summary.json"))
if defense["config"]["smoke"] or defense["config"]["n_draws"] != N_DRAWS or defense["config"]["scales"] != SCALES:
    raise SystemExit("defense_summary.json was not made with the settings this check repeats")
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


# ---------------------------------------------------------------------------
# Data and constraints (as in run_unsw_defense.py)
# ---------------------------------------------------------------------------
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
assert s.dataset == "unsw_nb15"
KEEP = {"original": np.arange(len(names)),
        "no_ttl": np.array([i for i, n in enumerate(names) if n not in TTL])}
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
TA = np.array([s.idx[f] for f in s.tier_a])
dev = torch.device("cpu")

Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
j = s.idx["sttl"]
sttl_te = np.rint(Xte[:, j] * sc.data_range_[j] + sc.data_min_[j])
in_mixed = np.isin(sttl_te, json.load(open(f"{R}/clean_breakdown.json"))["mixed_sttl_values"])
benign = yte == 0


class Thresholded:
    """Attack when P(attack) > t; t = 0.5 is the model's own predict."""

    def __init__(self, model, cols, t):
        self.model, self.cols, self.t = model, cols, t

    def proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.cols])[:, 1]

    def predict(self, x):
        return (self.proba(x) > self.t).astype(yte.dtype)


def metrics(yt, p):
    tn, fp, fn, tp = confusion_matrix(yt, p, labels=[0, 1]).ravel()
    return {"n": int(len(yt)), "accuracy": float((p == yt).mean()),
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
            "false_alarm_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_alarms": int(fp), "missed": int(fn)}


def clean_eval(p):
    out = metrics(yte, p)
    out["mixed_ttl_slice"] = metrics(yte[in_mixed], p[in_mixed])
    return out


def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def asr(w, adv, x0, y0, ok):
    det = w.predict(x0) == y0
    ev = (w.predict(adv) != y0) & det & ok
    n = int(det.sum())
    return {"asr": float(ev.sum() / n) if n else None, "evaded": int(ev.sum()), "denominator": n,
            "ci95": wilson(int(ev.sum()), n)}


# the search of run_unsw_defense.py, unchanged
def step(n):
    up = np.where(n < 1, 1 / np.maximum(1 - n, 1e-12), 1e6) - 1
    return np.where(n > 0, up, n)


def in_budget(adv, ref, k):
    return C.RelativeBudget(s, k=k).within(space.to_raw(adv), space.to_raw(ref), B)


def find_evasions(w, x0, y0, proj, k, n_draws, seed):
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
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
    return found, best


projectors = {k: A.make_projector("consistent", s, B, space, budget=C.RelativeBudget(s, k=k))
              for k in sorted(set(K_EVAL) | {K_TRANSFER})}
checks = {}

sel, comp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
checks["evaluation_sample_matches_defence"] = comp == defense["config"]["tree_sample_composition"]
att_te = np.where(yte == 1)[0]
if SMOKE:
    sel, att_te, N_DRAWS, K_EVAL = sel[:60], att_te[:200], 100, [1.5]
xq, yq = Xte[sel], yte[sel]

x_t, y_t = Xte[att_te], yte[att_te]
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
adv_t = A.pgd(A.TorchModel(net.eval(), dev), x_t, y_t, projectors[K_TRANSFER], eps=PGD_EPS, steps=PGD_STEPS,
              seed=EVAL_SEED)
ok_t, _ = C.validate(space.to_raw(adv_t), space.to_raw(x_t), s, B, budget=C.RelativeBudget(s, k=K_TRANSFER))
checks["transfer_set_valid_and_in_budget"] = bool(ok_t.all())
del net
print(f"{stamp()} evaluation sample {len(sel)} flows; transfer set {len(att_te):,} flows, "
      f"valid and in budget {ok_t.mean():.4f}", flush=True)

results = {}
for variant in VARIANTS:
    cols = KEEP[variant]
    rec = defense["results"]["RandomForest"][variant]
    print(f"\n{stamp()} RandomForest / {variant}", flush=True)
    ctrl = joblib.load(f"{R}/models_adv/RandomForest_{variant}_control.joblib")
    hard = joblib.load(f"{R}/models_adv/RandomForest_{variant}_hardened.joblib")

    # the hardened model's false alarms, recomputed: the target
    p_h = hard.predict(Xte[:, cols])
    target = int((p_h[benign] == 1).sum())
    checks[f"{variant}_hardened_false_alarms_match_defence"] = target == rec["hardened"]["false_alarms"]
    del hard, p_h

    w = Thresholded(ctrl, cols, 0.5)
    sc_te = w.proba(Xte)
    checks[f"{variant}_threshold_0.5_is_predict"] = bool(
        np.array_equal((sc_te > 0.5).astype(yte.dtype), ctrl.predict(Xte[:, cols])))
    checks[f"{variant}_control_false_alarms_match_defence"] = \
        int((sc_te[benign] > 0.5).sum()) == rec["control"]["false_alarms"]

    # threshold: the benign score whose "above it" count is closest to the target
    ub = np.unique(sc_te[benign])
    above = len(sc_te[benign]) - np.searchsorted(np.sort(sc_te[benign]), ub, side="right")
    i = int(np.argmin(np.abs(above - target)))
    w.t = float(ub[i])
    clean = clean_eval(w.predict(Xte))
    print(f"{stamp()}    threshold {w.t:.4f}: false alarms {clean['false_alarms']:,} "
          f"(hardened {target:,}), recall {clean['recall']:.4f} (hardened {rec['hardened']['recall']:.4f}), "
          f"mixed-slice false-alarm rate {100 * clean['mixed_ttl_slice']['false_alarm_rate']:.1f}% "
          f"(hardened {100 * rec['hardened']['mixed_ttl_slice']['false_alarm_rate']:.1f}%)", flush=True)

    out = {"threshold": w.t, "target_false_alarms": target, "clean": clean}
    for k in K_EVAL:
        t = time.time()
        found, evas = find_evasions(w, xq, yq, projectors[k], k, N_DRAWS, EVAL_SEED)
        valid, _ = C.validate(space.to_raw(evas), space.to_raw(xq), s, B, budget=C.RelativeBudget(s, k=k))
        r = out[f"random_k{k}"] = asr(w, evas, xq, yq, found & valid)
        r["found_valid_and_in_budget"] = float(valid[found].mean()) if found.any() else None
        print(f"{stamp()}      random k={k:<5} ASR {100 * r['asr']:5.1f}% ({r['evaded']}/{r['denominator']})"
              f"   control {100 * rec['control'][f'random_k{k}']['asr']:5.1f}%"
              f"   hardened {100 * rec['hardened'][f'random_k{k}']['asr']:5.1f}%  [{time.time() - t:.0f}s]", flush=True)
    r = out[f"transfer_k{K_TRANSFER}"] = asr(w, adv_t, x_t, y_t, ok_t)
    print(f"{stamp()}      transfer k={K_TRANSFER} ASR {100 * r['asr']:5.2f}% ({r['evaded']}/{r['denominator']})"
          f"   control {100 * rec['control'][f'transfer_k{K_TRANSFER}']['asr']:5.2f}%"
          f"   hardened {100 * rec['hardened'][f'transfer_k{K_TRANSFER}']['asr']:5.2f}%", flush=True)
    out["recorded"] = {v: {key: rec[v][key] for key in ["recall", "false_alarm_rate", "false_alarms"]}
                       | {"mixed_ttl_slice_false_alarm_rate": rec[v]["mixed_ttl_slice"]["false_alarm_rate"]}
                       | {key: rec[v][key]["asr"] for key in rec[v] if key.startswith(("random_k", "transfer_k"))}
                       for v in ("undefended", "control", "hardened")}
    results[variant] = out
    del ctrl, w

summary = {
    "config": {"smoke": SMOKE, "variants": list(VARIANTS), "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS,
               "scales": SCALES, "eval_seed": EVAL_SEED, "evaluation_sample": comp,
               "transfer": {"k": K_TRANSFER, "eps": PGD_EPS, "steps": PGD_STEPS, "n_flows": int(len(att_te))},
               "threshold_rule": "attack when P(attack) > t; t is the benign test score whose count of benign "
                                 "flows above it is closest to the hardened model's false alarms",
               "models": "results/unsw_nb15/models_adv/RandomForest_<variant>_{control,hardened}.joblib"},
    "checks": checks,
    "results": results,
    "producer": "experiments/check_unsw_rf_threshold.py",
}
json.dump(summary, open(OUT_JSON, "w"), indent=2)
print(f"\n{stamp()} checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))
print(f"{stamp()} wrote {OUT_JSON}")
