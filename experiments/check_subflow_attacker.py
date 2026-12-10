"""
check_subflow_attacker.py — does tree robustness survive when the forward
Subflow features follow the attacker's changes?

THE QUESTION
------------
The constraint model freezes the four Subflow features (Tier C) because they
cannot be recomputed: they depend on an internal subflow count that is not
among the features (src/schema.py, NOT_RECOMPUTABLE). In a real flow,
padding or adding forward packets would change Subflow Fwd Bytes and Subflow
Fwd Packets. Freezing them is optimistic for the defender, and the hardened
XGBoost without shortcut features puts 53.5% of its importance on Subflow Fwd
Bytes (shortcut_defense.json). This script re-tests the tree models with an
attacker whose changes carry over to the forward Subflow features.

THE RULE
--------
Assume the attacker keeps the flow's subflow structure (it pads or adds
traffic but does not change the idle gaps that split a flow into subflows).
Then the per-subflow averages scale with the totals:

    Subflow Fwd Bytes   = round(orig x new Total Length of Fwd Packet / orig total)
    Subflow Fwd Packets = round(orig x new Total Fwd Packet / orig total)

(unchanged when the original total is 0, and never above the new total; in
the test data both features are integers and never exceed the totals). The
backward Subflow features stay frozen: they describe the victim's traffic,
like every other backward feature. The rule is applied after the usual
consistent projection, so every other feature is projected exactly as before,
and a sample is valid when it passes C.validate with the forward Subflow
features exempt from the immutability check and they equal the rule.

WHAT IS RE-TESTED
-----------------
Random Forest and XGBoost, four versions each:
  original        the saved model (all 83 features)
  hardened        the seed-42 hardened model of run_defense.py
  ablated         without the 16 shortcut features (run_shortcut_ablation.py)
  ablated_hard    its hardened version (run_shortcut_defense.py)
with random search at k = 1.5, 5, 20 (1,500 draws, seed 42) on run_control.py's
1,000 flows, and run_defense.py's transfer PGD at k = 1.5 with the rule applied
to its samples. Check: with the rule switched off, the same code reproduces
the recorded random-search counts (XGBoost original and ablated_hard).

    python experiments/check_subflow_attacker.py     # about 30 min on 12 cores
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import math
import os
import time

import numpy as np
import joblib
import torch

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

R = "results/cicids2017"
OUT_JSON = f"{R}/subflow_attacker_check.json"
TREES = ("RandomForest", "XGBoost")
K_EVAL = [1.5, 5.0, 20.0]
K_TRANSFER = 1.5
N_EVAL, N_DRAWS, EVAL_SEED = 1000, 1500, 42
FOLLOW = [("Subflow Fwd Bytes", "Total Length of Fwd Packet"),
          ("Subflow Fwd Packets", "Total Fwd Packet")]
SMOKE = os.environ.get("SUBFLOW_SMOKE")       # a directory: tiny settings, output there, no checks
if SMOKE:
    OUT_JSON, N_DRAWS = os.path.join(SMOKE, "subflow_attacker_check.json"), 100
if os.path.exists(OUT_JSON):
    raise SystemExit(f"{OUT_JSON} already exists; move it away to re-run.")
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
ix = {n: i for i, n in enumerate(names)}
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
assert all(TIER[f] == "C" and TIER[t] == "A" for f, t in FOLLOW), "tiers differ from the assumption"
SF = np.array([ix[f] for f, _ in FOLLOW])
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
ablation = json.load(open(f"{R}/shortcut_ablation.json"))
SHORTCUT = {f for f, _ in ablation["config"]["dropped"]}
KEEP = np.array([i for i, n in enumerate(names) if n not in SHORTCUT])

Xte = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
yte = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
sel, comp = A.stratified_attack_sample(Xte, yte, fam, n_total=N_EVAL, cap=120, seed=EVAL_SEED)
xq, yq = Xte[sel], yte[sel]


def follow_raw(raw, raw_orig):
    """Forward Subflow features of `raw` set by the rule, from its totals."""
    out = np.array(raw, copy=True)
    for f, t in FOLLOW:
        j, jt = ix[f], ix[t]
        o, to, tn = raw_orig[:, j], raw_orig[:, jt], raw[:, jt]
        ratio = np.where(to > 0, tn / np.where(to > 0, to, 1.0), 1.0)
        out[:, j] = np.where(to > 0, np.minimum(np.rint(o * ratio), np.maximum(tn, 0.0)), o)
    return out


def follow_scaled(x, x0):
    """Apply the rule in scaled space, changing only the forward Subflow columns."""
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
    frozen[:, SF] = ro[:, SF]                  # exempt from the immutability check only
    return C.validate(frozen, ro, s, B)[0] & rule_ok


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


class Cols:
    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, x):
        return self.model.predict(np.asarray(x)[:, self.cols])


VERSIONS = {
    "original": (lambda n: f"{R}/models/{n}.joblib", False),
    "hardened": (lambda n: f"{R}/models_adv/{n}.joblib", False),
    "ablated": (lambda n: f"{R}/models_ablation/{n}_ablated.joblib", True),
    "ablated_hard": (lambda n: f"{R}/models_ablation/{n}_ablated_hardened.joblib", True),
}


def load(name, version):
    path, ablated = VERSIONS[version]
    m = joblib.load(path(name))
    return m, (Cols(m, KEEP) if ablated else m), (KEEP if ablated else np.arange(len(names)))


# ---------------------------------------------------------------------------
print("=" * 72 + f"\n{stamp()} transfer samples (run_defense.py) with the rule applied\n" + "=" * 72)
dev = torch.device("cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
att_idx = np.where(yte == 1)[0] if not SMOKE else np.sort(sel)
adv_t = A.pgd(A.TorchModel(net, dev), Xte[att_idx], yte[att_idx], make_proj(K_TRANSFER, False),
              eps=1.0, steps=40, seed=EVAL_SEED)
pos = np.searchsorted(att_idx, sel)
T_STD = adv_t[pos]
T_FOL = follow_scaled(T_STD, xq)
T_VALID = validate(T_FOL, xq, True)
moved = (np.abs(space.to_raw(T_FOL)[:, SF] - space.to_raw(xq)[:, SF]) > 0.5).any(axis=1)
del adv_t, net
print(f"{stamp()}  valid {T_VALID.mean():.4f}; forward Subflow changed on {moved.mean():.3f} of the flows")

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} checks: rule off reproduces the recorded counts\n" + "=" * 72)
checks = {}
if not SMOKE:
    rec_t = json.load(open(f"{R}/defense_summary.json"))["results"]
    for name in TREES:
        r = A.attack_success_rate(joblib.load(f"{R}/models/{name}.joblib"), T_STD, xq, yq, validate(T_STD, xq, False))
        want = rec_t[name]["undefended"]["asr_unseen"]
        checks[f"{name}_original_transfer_rule_off_reproduces_recorded"] = (
            (r["evaded"], r["denominator"]) == (want["evaded"], want["denominator"]))
rec_ctl = json.load(open(f"{R}/control_ablation.json"))["results"]
rec_def = json.load(open(f"{R}/shortcut_defense.json"))["results"]
for version, want in (("original", lambda k: rec_ctl[f"XGBoost_original_k{k}"]),
                      ("ablated_hard", lambda k: rec_def["XGBoost"]["hardened"][f"random_k{k}"])) if not SMOKE else ():
    _, w, _ = load("XGBoost", version)
    ok = True
    for k in K_EVAL:
        found, evas = find_evasions(w, xq, yq, make_proj(k, False), N_DRAWS, EVAL_SEED)
        r = A.attack_success_rate(w, evas, xq, yq, validate(evas, xq, False) & found)
        ok &= (r["evaded"], r["denominator"]) == (want(k)["evaded"], want(k)["denominator"])
    checks[f"XGBoost_{version}_rule_off_reproduces_recorded"] = bool(ok)
    print(f"{stamp()}  XGBoost {version}: {ok}")

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} re-test with the forward Subflow features following the attacker\n" + "=" * 72)
results, moved_frac = {}, {}
projs = {k: make_proj(k, True) for k in K_EVAL}
for name in TREES:
    results[name] = {}
    for version in VERSIONS:
        m, w, cols = load(name, version)
        imp = np.asarray(m.feature_importances_, dtype=float)
        imp = imp / imp.sum()
        fn = [names[i] for i in cols]
        res = results[name][version] = {
            "subflow_importance": {f: float(imp[fn.index(f)]) for f in
                                   ("Subflow Fwd Bytes", "Subflow Fwd Packets", "Subflow Bwd Bytes", "Subflow Bwd Packets")
                                   if f in fn}}
        line = f"{stamp()}  {name:13s} {version:12s}"
        for k in K_EVAL:
            found, evas = find_evasions(w, xq, yq, projs[k], N_DRAWS, EVAL_SEED)
            valid = validate(evas, xq, True)
            r = res[f"random_k{k}"] = asr(w, evas, valid & found)
            line += f"  rs k={k:g} {100 * r['asr']:5.1f}%"
        r = res[f"transfer_pgd_k{K_TRANSFER}"] = asr(w, T_FOL, T_VALID)
        print(line + f"  transfer {100 * r['asr']:5.1f}%   (Subflow Fwd Bytes importance "
              f"{100 * res['subflow_importance']['Subflow Fwd Bytes']:.1f}%)")
        del m, w

# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — frozen (recorded) vs following Subflow\n" + "=" * 72)
recorded = {
    "original": lambda n, key: (rec_ctl[f"{n}_original_k{key[8:]}"] if key.startswith("random")
                                else json.load(open(f"{R}/defense_summary.json"))["results"][n]["undefended"]["asr_unseen"]),
    "hardened": lambda n, key: (rec_ctl[f"{n}_hardened_k{key[8:]}"] if key.startswith("random")
                                else json.load(open(f"{R}/defense_summary.json"))["results"][n]["defended"]["asr_unseen"]),
    "ablated": lambda n, key: rec_def[n]["ablated"][key],
    "ablated_hard": lambda n, key: rec_def[n]["hardened"][key],
}
keys = [f"random_k{k}" for k in K_EVAL] + [f"transfer_pgd_k{K_TRANSFER}"]
for name in TREES:
    for version in VERSIONS:
        cells = [f"{key}: {100 * recorded[version](name, key)['asr']:.1f} -> "
                 f"{100 * results[name][version][key]['asr']:.1f}%" for key in keys]
        print(f"  {name:13s} {version:12s} " + "   ".join(cells))
print("\n  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "rule": {f: f"scales with {t} (rounded, unchanged when the original total is 0, at most the new total)"
                 for f, t in FOLLOW},
        "frozen": ["Subflow Bwd Bytes", "Subflow Bwd Packets"],
        "versions": {"original": "models/<model>.joblib", "hardened": "models_adv/<model>.joblib (seed 42)",
                     "ablated": "models_ablation/<model>_ablated.joblib",
                     "ablated_hard": "models_ablation/<model>_ablated_hardened.joblib"},
        "k_eval": K_EVAL, "n_eval": N_EVAL, "n_draws": N_DRAWS, "eval_seed": EVAL_SEED,
        "sample_composition": comp,
        "transfer": {"surrogate": "saved MLP", "k": K_TRANSFER, "eps": 1.0, "steps": 40, "seed": EVAL_SEED,
                     "note": "run_defense.py's samples with the rule applied afterwards",
                     "valid_fraction": float(T_VALID.mean()), "subflow_changed_fraction": float(moved.mean())},
        "recorded_frozen_results": "control_ablation.json, defense_summary.json, shortcut_defense.json",
    },
    "checks": checks,
    "results": results,
    "producer": "experiments/check_subflow_attacker.py",
}, open(OUT_JSON, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT_JSON}")
