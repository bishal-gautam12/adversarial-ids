"""
Does evasion depend on SHRINKING flows?

The relative budget lets every Tier A feature move anywhere in [x/k, x*k].
A real attacker usually cannot remove packets, bytes or time from its own
attack: it can pad packets, inject extra packets and add delay. This check
re-runs the white-box attacks under two stricter attacker models and compares
them with the standard two-sided budget.

  both directions - the standard budget used everywhere else (sanity check:
                    must reproduce attack_summary.json)
  add-only        - totals and maxima may only grow; minima may move either
                    way within the budget, because injecting a small packet or
                    a short gap lowers a minimum while padding or delay raises
                    it. This is the realistic "add traffic" attacker.
  increase-only   - every Tier A feature may only grow (strictest; minima can
                    only rise).

The consistent projection's repair step can lower a feature after the budget
clamp (for example, capping Fwd IAT Total so the flow's IAT ordering holds).
make_projector now pulls such a flow back inside the attacker's own budget,
direction rule included, because RelativeBudget.within follows the
subclass's clamp. The realised flow is still checked after the attack, as a
guard: a sample counts as a success only if it is valid, inside the two-sided
budget, AND respects the direction rule. ASR uses the project-wide definition
(evaded / detected before the attack).

Same sample, eps, steps and seed as experiments/run_attacks.py.
Writes results/cicids2017/increase_only_check.json.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import time
import numpy as np
import joblib
import torch

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

R, EPS, STEPS, SEED, SLICE = "results/cicids2017", 1, 40, 42, 5000
K_VALUES = [1.5, 2.0, 5.0, 20.0]
MIN_FEATURES = {"Fwd Packet Length Min", "Fwd IAT Min", "Fwd Seg Size Min"}

names = json.load(open(f"{R}/processed/feature_names.json"))
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
s = Schema(names)
space = A.Space(sc)
X = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
mlp = A.TorchModel(net, dev)

sel, comp = A.stratified_attack_sample(X, y, fam, n_total=SLICE, cap=600, seed=SEED)
x0, y0, f0, n0 = X[sel], y[sel], fam[sel], nov[sel]
x0_raw = space.to_raw(x0)
thr = float(np.nanmedian(nov[y == 1]))

missing = MIN_FEATURES - set(s.tier_a)
if missing:
    raise SystemExit(f"expected minimum features not in Tier A: {missing}")
GROW_ADD = [f for f in s.tier_a if f not in MIN_FEATURES]   # add-only: these may not shrink
GROW_ALL = list(s.tier_a)                                     # increase-only: none may shrink


class DirectionalBudget(C.RelativeBudget):
    """Two-sided budget, except `grow` features may not go below the original."""

    def __init__(self, schema, k, grow):
        super().__init__(schema, k=k)
        self.grow = set(grow)

    def clamp(self, x_adv, x_orig, bounds):
        out = super().clamp(x_adv, x_orig, bounds)
        for f in self.grow:
            j = self.schema.idx[f]
            out[:, j] = np.maximum(out[:, j], x_orig[:, j])
        return out


def direction_ok(adv_raw, grow):
    """Realised check: no `grow` feature ended below its original value."""
    if not grow:
        return np.ones(len(adv_raw), dtype=bool)
    c = s.cols(grow)
    o = x0_raw[:, c]
    return (adv_raw[:, c] >= o - (1e-4 * np.abs(o) + 1e-6)).all(axis=1)


MODELS = {
    "both directions": lambda k: C.RelativeBudget(s, k=k),
    "add-only": lambda k: DirectionalBudget(s, k, GROW_ADD),
    "increase-only": lambda k: DirectionalBudget(s, k, GROW_ALL),
}
GROW = {"both directions": [], "add-only": GROW_ADD, "increase-only": GROW_ALL}

ref = json.load(open(f"{R}/attack_summary.json"))["results"]
results = {}
print(f"\n{'attack':5s} {'k':>5s}  {'model':16s} {'ASR':>7s} {'valid':>7s} "
      f"{'dir. ok':>8s} {'novel ASR':>10s}   reference")
for attack in ("PGD", "FGSM"):
    for k in K_VALUES:
        for label, make in MODELS.items():
            t0 = time.time()
            proj = A.make_projector("consistent", s, B, space, budget=make(k))
            if attack == "PGD":
                adv = A.pgd(mlp, x0, y0, proj, eps=EPS, steps=STEPS, seed=SEED)
            else:
                adv = A.fgsm(mlp, x0, y0, proj, eps=EPS)
            adv_raw = space.to_raw(adv)
            # magnitude budget here; the direction rule is checked separately
            valid, _ = C.validate(adv_raw, x0_raw, s, B, budget=C.RelativeBudget(s, k=k))
            dir_ok = direction_ok(adv_raw, GROW[label])
            ok = valid & dir_ok
            overall = A.attack_success_rate(mlp, adv, x0, y0, ok)
            split = {}
            for name, m in (("memorised", n0 < thr), ("novel", n0 >= thr)):
                split[name] = A.attack_success_rate(mlp, adv[m], x0[m], y0[m], ok[m])
            per_family = {}
            for f in np.unique(f0):
                m = f0 == f
                if m.sum() >= 10:
                    per_family[str(f)] = A.attack_success_rate(mlp, adv[m], x0[m], y0[m], ok[m])
            key = f"{attack}_{label.replace(' ', '_')}_k{k}"
            results[key] = {
                "attack": attack, "k": k, "attacker_model": label,
                "overall": overall, **split, "per_family": per_family,
                "valid_fraction": float(valid.mean()),
                "direction_ok_fraction": float(dir_ok.mean()),
                "asr_ignoring_direction": A.attack_success_rate(mlp, adv, x0, y0, valid)["asr"],
                "seconds": round(time.time() - t0, 1),
            }
            r_ref = ref.get(f"{attack}_consistent_k{k}", {}).get("overall", {}).get("asr")
            refs = f"{r_ref:.4f}" if (label == "both directions" and r_ref is not None) else ""
            print(f"{attack:5s} {k:>5}  {label:16s} {overall['asr']:>7.4f} {valid.mean():>7.4f} "
                  f"{dir_ok.mean():>8.4f} {split['novel']['asr']:>10.4f}   {refs}", flush=True)

# sanity: the two-sided run must match the main white-box results
mism = []
for attack in ("PGD", "FGSM"):
    for k in K_VALUES:
        a = results[f"{attack}_both_directions_k{k}"]["overall"]["asr"]
        b = ref[f"{attack}_consistent_k{k}"]["overall"]["asr"]
        if abs(a - b) > 1e-9:
            mism.append((attack, k, a, b))
print("\nreproduces attack_summary.json:", "YES" if not mism else f"NO {mism}")

json.dump({
    "config": {"eps": EPS, "steps": STEPS, "seed": SEED, "n_samples": int(len(x0)),
               "k_values": K_VALUES, "sample_composition": comp,
               "grow_add_only": GROW_ADD, "grow_increase_only": GROW_ALL,
               "minimum_features": sorted(MIN_FEATURES),
               "reproduces_attack_summary": not mism,
               "counting": "success = valid AND direction rule holds on the "
                           "realised flow; ASR = successes / detected before attack",
               "producer": "experiments/check_increase_only.py"},
    "results": results,
}, open(f"{R}/increase_only_check.json", "w"), indent=1)
print(f"wrote {R}/increase_only_check.json")
