"""
Feasible-box oracle: how much evasion exists inside the attacker's budget?

Random search over the consistent feasible set, with no gradients and no
query-efficiency tricks. It answers one question: when a black-box attack
fails, is the model robust, or is the attack weak? If simple random search
inside the same budget finds evasions that HopSkipJump/ZOO did not, the
failure belongs to the attack.

This script replaces the one that produced the original
feasible_box_oracle.json, which was not kept. It follows the configuration
recorded in that file (200 stratified attack flows, k = 1.5, seed 42,
3,000 random + 512 corner + 40 axis-step draws per Tier A feature). The
original also listed a "seeded" method that never found anything and drew
no candidates (it is absent from the recorded total of 3,952 draws), so it is
not reproduced here.

Methods, tried in this order; a flow is credited to the first that evades:
  random  - multiplicative Gaussian noise on Tier A, scale cycling through
            0.02 / 0.05 / 0.1 / 0.3 / 0.6, then consistent projection
  corners - every Tier A feature at its lower (x/k) or upper (x*k) budget
            edge, chosen at random, then consistent projection
  axis    - one Tier A feature at a time swept over 40 geometric steps from
            x/k to x*k, others unchanged, then consistent projection

Every counted evasion must pass C.validate(); ASR = valid evasions divided by
flows the model detected before the attack (the project-wide definition).

    python experiments/run_oracle.py                         # CICIDS2017
    python experiments/run_oracle.py --dataset unsw_nb15
    python experiments/run_oracle.py --dataset unsw_nb15 --smoke DIR   # tiny, writes under DIR

Writes results/<dataset>/feasible_box_oracle.json (refused if it exists,
unless --force).
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import argparse
import json
import os
import time
import numpy as np
import joblib
import torch

from src.schema import Schema
from src import constraints as C
from src import attacks as A
from src.models_neural import MLP

ap = argparse.ArgumentParser(description="Random-search oracle inside the feasible box.")
ap.add_argument("--dataset", default="cicids2017", choices=["cicids2017", "unsw_nb15"])
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
ap.add_argument("--force", action="store_true", help="overwrite an existing feasible_box_oracle.json")
args = ap.parse_args()

R = f"results/{args.dataset}"
K, SEED, N, CAP = 1.5, 42, 200, 40
N_RANDOM, N_CORNERS, N_AXIS = 3000, 512, 40
SCALES = [0.02, 0.05, 0.1, 0.3, 0.6]
BATCH = 50                       # draws per round, as in the original
OUT = f"{R}/feasible_box_oracle.json"
if args.smoke:
    N, N_RANDOM, N_CORNERS, N_AXIS = 20, 100, 20, 5
    os.makedirs(args.smoke, exist_ok=True)
    OUT = os.path.join(args.smoke, "feasible_box_oracle.json")
if os.path.exists(OUT) and not args.force:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite it.")

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)

X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)

sel, comp = A.stratified_attack_sample(X, y, fam, n_total=N, cap=CAP, seed=SEED)
x0, y0, f0 = X[sel], y[sel], fam[sel]
x0_raw = space.to_raw(x0)

budget = C.RelativeBudget(s, k=K)
proj   = A.make_projector("consistent", s, B, space, budget=budget)
mut    = s.mutable_mask()
acols  = s.cols(s.tier_a)

# ---- models ---------------------------------------------------------------
dev  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net  = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
models = {"MLP": A.TorchModel(net, dev)}
for name in ("RandomForest", "XGBoost", "SVM"):
    models[name] = A.SklearnModel(joblib.load(f"{R}/models/{name}.joblib"), name)


# ---- candidate generators (raw space in, scaled + projected out) ----------
def random_rounds(rng):
    for i in range(N_RANDOM // BATCH):
        scale = SCALES[i % len(SCALES)]
        for _ in range(BATCH):
            yield proj(x0 * (1 + rng.normal(0, scale, x0.shape) * mut), x0)


def corner_draws(rng):
    for _ in range(N_CORNERS):
        raw = x0_raw.copy()
        up = rng.random((len(x0), len(acols))) < 0.5
        orig = x0_raw[:, acols]
        raw[:, acols] = np.where(up, orig * K, orig / K)
        yield proj(space.to_scaled(raw), x0)


def axis_draws():
    mult = np.geomspace(1 / K, K, N_AXIS)
    for j in acols:
        for m in mult:
            raw = x0_raw.copy()
            raw[:, j] = x0_raw[:, j] * m
            yield proj(space.to_scaled(raw), x0)


def run(name, model):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    detected = model.predict(x0) == y0
    found = np.zeros(len(x0), dtype=bool)
    best = x0.copy()
    by_method = {}
    draws = {}

    for method, gen in (("random", random_rounds(rng)),
                        ("corners", corner_draws(rng)),
                        ("axis", axis_draws())):
        hits_before = found.sum()
        n = 0
        for cand in gen:
            n += 1
            todo = detected & ~found
            if not todo.any():
                continue          # keep the generator's RNG use identical
            idx = np.where(todo)[0]
            ev = model.predict(cand[idx]) != y0[idx]
            if ev.any():
                hit = idx[ev]
                # count only evasions that are valid flows
                v, _ = C.validate(space.to_raw(cand[hit]), x0_raw[hit], s, B, budget=budget)
                hit = hit[v]
                best[hit] = cand[hit]
                found[hit] = True
        by_method[method] = int(found.sum() - hits_before)
        draws[method] = n

    # (no evasion found: nothing to validate, and inverse_transform rejects 0 rows)
    v_all = C.validate(space.to_raw(best[found]), x0_raw[found], s, B, budget=budget)[0] if found.any() else None
    per_family = {}
    for f in np.unique(f0):
        m = f0 == f
        d = int((m & detected).sum())
        per_family[str(f)] = {"n": int(m.sum()), "detected": d,
                              "found": int((m & found).sum()),
                              "rate": float((m & found).sum() / d) if d else None}
    out = {
        "oracle_asr": float(found.sum() / detected.sum()),
        "n_found": int(found.sum()),
        "n_detected": int(detected.sum()),
        "validity_found": float(v_all.mean()) if found.any() else None,
        "by_method": by_method,
        "draws_per_flow": draws,
        "per_family": per_family,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  {name:13s} ASR {out['oracle_asr']:.4f}  "
          f"({out['n_found']}/{out['n_detected']})  by method {by_method}  "
          f"valid {out['validity_found']}  [{out['seconds']:.0f}s]", flush=True)
    return out


print(f"\nfeasible-box oracle: k={K}, {N_RANDOM} random + {N_CORNERS} corner + "
      f"{N_AXIS}x{len(acols)} axis draws per flow\n")
results = {name: run(name, m) for name, m in models.items()}

old_path = OUT
try:
    old = json.load(open(old_path))["results"]
    print("\n  compared with the previous file (earlier constraint model):")
    for name in results:
        if name in old:
            print(f"    {name:13s} {old[name]['oracle_asr']:.4f} -> "
                  f"{results[name]['oracle_asr']:.4f}")
except (OSError, KeyError, ValueError):
    pass

json.dump({
    "config": {
        "dataset": args.dataset, "smoke": bool(args.smoke),
        "n_samples": int(len(x0)), "k": K, "seed": SEED,
        "n_random": N_RANDOM, "n_corners": N_CORNERS, "n_axis_steps": N_AXIS,
        "total_draws_per_flow": N_RANDOM + N_CORNERS + N_AXIS * len(acols),
        "random_scales": SCALES,
        "tier_a": s.tier_a, "tier_b": s.tier_b,
        "sample_composition": comp,
        "counting": "valid evasions / flows detected before the attack; "
                    "by_method credits each flow to the first method that "
                    "evaded it (detected flows only)",
        "producer": "experiments/run_oracle.py",
    },
    "results": results,
}, open(old_path, "w"), indent=1)
print(f"\nwrote {old_path}")
