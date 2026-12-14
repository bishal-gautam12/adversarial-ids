"""
run_blackbox.py — black-box attack driver.

Run from the repo root:
    python experiments/run_blackbox.py                        # CICIDS2017
    python experiments/run_blackbox.py --dataset unsw_nb15
    python experiments/run_blackbox.py --dataset unsw_nb15 --smoke DIR  # tiny, writes under DIR

Writes results/<dataset>/blackbox_summary.json (refused if it exists, unless
--force).

The realistic attacker cannot see inside the deployed model. Three settings,
cheapest first:

  A  TRANSFER      craft on the MLP surrogate, replay against RF/XGB/SVM.
                   No access to the target at all. Most realistic.
  B  HOPSKIPJUMP   decision-based: the attacker sees only the label, and
                   probes the boundary. Thousands of queries per sample.
  C  ZOO           score-based: the attacker sees probabilities and estimates
                   gradients numerically. Also query-hungry.

Stages are gated. Stage 2 is a 20-sample smoke test of the ART wrapper — the
least-tested code in attacks.py — and aborts if the constraint projection is
not being applied per query. Do not skip it: a wrapper that silently ignores
the projection would produce invalid samples and inflated ASR.

Cost warning: SVM prediction is single-threaded LIBSVM over ~4,600 support
vectors. Query-based attacks against it are slow. N_QUERY starts small on
purpose; scale it only after seeing the timing Stage 3 prints.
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

ap = argparse.ArgumentParser(description="Transfer and query-based black-box attacks.")
ap.add_argument("--dataset", default="cicids2017", choices=["cicids2017", "unsw_nb15"])
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
ap.add_argument("--force", action="store_true", help="overwrite an existing blackbox_summary.json")
args = ap.parse_args()

# ---------------------------------------------------------------------------
R          = f"results/{args.dataset}"
N_TRANSFER = 5000      # transfer is cheap
N_QUERY    = 200       # query-based; raise ONLY after checking Stage 3 timing
EPS        = 0.1
STEPS      = 40
SEED       = 42
K_MAIN     = 1.5       # headline budget
K_VALUES   = [1.5, 20.0]
RUN_ZOO    = True     # turn on once HopSkipJump timing is known
# ---------------------------------------------------------------------------
OUT = f"{R}/blackbox_summary.json"
if args.smoke:
    N_TRANSFER, N_QUERY, STEPS, K_VALUES = 60, 4, 5, [1.5]
    os.makedirs(args.smoke, exist_ok=True)
    OUT = os.path.join(args.smoke, "blackbox_summary.json")
if os.path.exists(OUT) and not args.force:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite it.")

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================ 0. load ======================================
print("=" * 72)
print("STAGE 0 — load")
print("=" * 72)

names = json.load(open(f"{R}/processed/feature_names.json"))
sc    = joblib.load(f"{R}/processed/scaler.joblib")
B     = joblib.load(f"{R}/processed/bounds.joblib")
s     = Schema(names)
space = A.Space(sc)

X   = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y   = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")
thr = float(np.nanmedian(nov[y == 1]))

dev  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net  = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
mlp  = A.TorchModel(net, dev)

targets = {}
for name in ("RandomForest", "XGBoost", "SVM"):
    targets[name] = A.SklearnModel(joblib.load(f"{R}/models/{name}.joblib"), name)

if "ICMP Code" in s.idx:
    j = s.idx["ICMP Code"]
    assert B.lo[j] <= B.hi[j], "bounds.joblib is STALE — rebuild before running."
assert (B.lo <= B.hi).all(), "bounds.joblib has lo > hi somewhere; rebuild it."
print(f"  dataset   : {args.dataset}")
print(f"  surrogate : MLP        targets: {list(targets)}")
print(f"  tiers     : A={len(s.tier_a)} B={len(s.tier_b)} C={len(s.tier_c)}")

# clean recall per target — the ASR denominators
print("\n  clean recall on the attack pool (ASR denominator source):")
att_all = np.where(y == 1)[0]
for name, t in targets.items():
    print(f"    {name:14s} {(t.predict(X[att_all[:20000]]) == 1).mean():.4f}")


# ==================== 1. TRANSFER (cheap, most realistic) ==================
print("\n" + "=" * 72)
print("STAGE 1 — TRANSFER: craft on MLP, replay against the deployed models")
print("=" * 72)
print("  The attacker never touches the target. This is the threat model an")
print("  operator actually faces, and it is the cheapest to run.\n")

sel_t, comp_t = A.stratified_attack_sample(X, y, fam, n_total=N_TRANSFER,
                                           cap=600, seed=SEED)
xt, yt, ft, nt = X[sel_t], y[sel_t], fam[sel_t], nov[sel_t]

transfer_results = {}
for k in K_VALUES:
    budget = C.RelativeBudget(s, k=k)
    for mode in ("naive", "consistent"):
        proj = A.make_projector(mode, s, B, space, budget=budget)
        adv = A.pgd(mlp, xt, yt, proj, eps=EPS, steps=STEPS, seed=SEED)

        raw_adv, raw_orig = space.to_raw(adv), space.to_raw(xt)
        valid, _ = C.validate(raw_adv, raw_orig, s, B, budget=budget)

        # surrogate ASR, for reference
        r_mlp = A.attack_success_rate(mlp, adv, xt, yt, valid)
        print(f"  k={k:<5} {mode:11s} MLP(surrogate) ASR={r_mlp['asr']:.4f}  "
              f"valid={valid.mean():.4f}")

        for name, t in targets.items():
            r = A.attack_success_rate(t, adv, xt, yt, valid)
            transfer_results[f"{name}_{mode}_k{k}"] = r
            print(f"        -> {name:14s} ASR={r['asr']:.4f} "
                  f"({r['evaded']}/{r['denominator']})")
        print()

print("  transfer ASR summary (consistent mode)")
print("  " + "target".ljust(16) + "".join(f"{('k='+str(k)):>10}" for k in K_VALUES))
for name in targets:
    row = "  " + name.ljust(16)
    for k in K_VALUES:
        row += f"{transfer_results[f'{name}_consistent_k{k}']['asr']:>10.4f}"
    print(row)


# ============ 2. SMOKE TEST the ART wrapper before spending hours =========
print("\n" + "=" * 72)
print("STAGE 2 — ART wrapper smoke test (20 samples)")
print("=" * 72)
print("  _art_classifier applies the constraint projection inside every query")
print("  ART makes. If that is not happening, the query attacks explore")
print("  infeasible space and every number after this point is worthless.\n")

sel_s = A.stratified_attack_sample(X, y, fam, n_total=20, cap=3, seed=SEED)[0]
xs, ys = X[sel_s], y[sel_s]
smoke_target = targets["RandomForest"]          # fastest to query

budget = C.RelativeBudget(s, k=K_MAIN)
proj_s = A.make_projector("consistent", s, B, space, budget=budget)

t0 = time.time()
q0 = smoke_target.n_queries
adv_s = A.hopskipjump(smoke_target, xs, ys, proj_s,
                      max_iter=5, max_eval=200, init_eval=10)
dt = time.time() - t0
queries = smoke_target.n_queries - q0

raw_s = space.to_raw(adv_s)
valid_s, rep_s = C.validate(raw_s, space.to_raw(xs), s, B, budget=budget)
print(f"  {len(xs)} samples in {dt:.1f}s  ({queries:,} queries, "
      f"{dt/len(xs):.2f}s per sample)")
print(f"  validity: {valid_s.mean():.4f}")
for kk, vv in rep_s.items():
    if vv < 0.999:
        print(f"    FAIL {kk:32s} {vv:.4f}")

if valid_s.mean() < 0.99:
    raise SystemExit(
        "ART wrapper is producing invalid samples — the projection is not "
        "being applied per query. Fix _art_classifier before proceeding.")
print("  wrapper OK\n")

est = dt / len(xs) * N_QUERY
print(f"  projected cost for N_QUERY={N_QUERY} on RandomForest: {est/60:.1f} min")
print(f"  SVM will be substantially slower (single-threaded LIBSVM).")


# ==================== 3. HOPSKIPJUMP on the real subset ===================
print("\n" + "=" * 72)
print(f"STAGE 3 — HopSkipJump, {N_QUERY} samples, k={K_MAIN}")
print("=" * 72)
print("  Run TWICE per target:")
print("    unseeded  ART's own random initialisation. Almost always fails to")
print("              find a feasible adversarial start under domain")
print("              constraints — reported as a finding, not as robustness.")
print("    seeded    started from the surrogate's PGD adversarial, which is")
print("              already feasible. This is the real measurement, and the")
print("              realistic attacker: someone with a surrogate uses it.\n")

sel_q, comp_q = A.stratified_attack_sample(X, y, fam, n_total=N_QUERY,
                                           cap=40, seed=SEED)
xq, yq, fq, nq = X[sel_q], y[sel_q], fam[sel_q], nov[sel_q]

# the seed: PGD on the surrogate, same budget the black-box attacker faces
proj_seed = A.make_projector("consistent", s, B, space,
                             budget=C.RelativeBudget(s, k=K_MAIN))
x_seed = A.pgd(mlp, xq, yq, proj_seed, eps=EPS, steps=STEPS, seed=SEED)
print(f"  seed prepared: PGD on surrogate, evades MLP on "
      f"{(mlp.predict(x_seed) != yq).mean():.4f} of samples\n")

query_results = {}
for name, t in targets.items():
    for tag, init in (("unseeded", None), ("seeded", x_seed)):
        print(f"  {name} — {tag} ...")
        t0, q0 = time.time(), t.n_queries
        budget = C.RelativeBudget(s, k=K_MAIN)
        proj = A.make_projector("consistent", s, B, space, budget=budget)
        adv = A.hopskipjump(t, xq, yq, proj, max_iter=10, max_eval=500,
                            init_eval=10, verbose=False, x_init=init)

        raw_adv = space.to_raw(adv)
        valid, _ = C.validate(raw_adv, space.to_raw(xq), s, B, budget=budget)
        r = A.attack_success_rate(t, adv, xq, yq, valid)
        r["seconds"] = round(time.time() - t0, 1)
        r["queries"] = int(t.n_queries - q0)
        r["valid_fraction"] = float(valid.mean())

        # did the attack actually move anything? compare against the
        # PROJECTED original, since projection alone changes the vector.
        base = proj(xq, xq)
        rel = np.abs(space.to_raw(adv) - space.to_raw(base)) / \
              np.maximum(np.abs(space.to_raw(base)), 1e-9)
        r["frac_moved"] = float((rel > 0.01).any(axis=1).mean())
        r["median_max_rel_change"] = float(np.median(rel.max(axis=1)))

        r["per_family"] = {}
        for f in np.unique(fq):
            m = fq == f
            if m.sum() < 5:
                continue
            rf = A.attack_success_rate(t, adv[m], xq[m], yq[m], valid[m])
            rf["n"] = int(m.sum())
            r["per_family"][str(f)] = rf

        query_results[f"HopSkipJump_{name}_{tag}"] = r
        print(f"    ASR={r['asr']:.4f} ({r['evaded']}/{r['denominator']})  "
              f"valid={r['valid_fraction']:.4f}  moved={r['frac_moved']:.4f}  "
              f"med_change={r['median_max_rel_change']:.6f}  "
              f"{r['queries']:,}q  [{r['seconds']}s]")

    # per-family for the seeded run only
    rs = query_results[f"HopSkipJump_{name}_seeded"]
    for f, v in sorted(rs["per_family"].items(), key=lambda kv: -kv[1]["n"]):
        asr = "n/a " if v["denominator"] == 0 else f"{v['asr']:.4f}"
        note = "  (undetected before attack)" if v["denominator"] == 0 else ""
        print(f"      {f:26s} n={v['n']:>4}  ASR={asr}{note}")
    print()

print("=" * 72)
print("  HopSkipJump: unseeded vs seeded")
print("=" * 72)
print("  " + "target".ljust(16) + f"{'unseeded':>12}{'moved':>9}"
      f"{'seeded':>12}{'moved':>9}")
for name in targets:
    u = query_results[f"HopSkipJump_{name}_unseeded"]
    sd = query_results[f"HopSkipJump_{name}_seeded"]
    print("  " + name.ljust(16) + f"{u['asr']:>12.4f}{u['frac_moved']:>9.3f}"
          f"{sd['asr']:>12.4f}{sd['frac_moved']:>9.3f}")
print("\n  'moved' = fraction of samples the attack actually changed by >1%")
print("  on any feature. A low value means the attack did not run, so the")
print("  corresponding ASR is not a robustness measurement.")


# ============================ 4. ZOO (optional) ===========================
if RUN_ZOO:
    print("\n" + "=" * 72)
    print(f"STAGE 4 — ZOO, {N_QUERY} samples, k={K_MAIN}")
    print("=" * 72)
    for name, t in targets.items():
        print(f"\n  {name} ...")
        t0, q0 = time.time(), t.n_queries
        budget = C.RelativeBudget(s, k=K_MAIN)
        proj = A.make_projector("consistent", s, B, space, budget=budget)
        adv = A.zoo(t, xq, yq, proj, max_iter=30, verbose=True)
        raw_adv = space.to_raw(adv)
        valid, _ = C.validate(raw_adv, space.to_raw(xq), s, B, budget=budget)
        r = A.attack_success_rate(t, adv, xq, yq, valid)
        r["seconds"] = round(time.time() - t0, 1)
        r["queries"] = int(t.n_queries - q0)
        r["valid_fraction"] = float(valid.mean())
        query_results[f"ZOO_{name}"] = r
        print(f"    ASR={r['asr']:.4f}  valid={r['valid_fraction']:.4f}  "
              f"{r['queries']:,} queries  [{r['seconds']}s]")
else:
    print("\n  ZOO skipped (RUN_ZOO=False). Enable once HopSkipJump timing is known.")


# ============================ 5. persist ==================================
out = {
    "config": {
        "dataset": args.dataset, "smoke": bool(args.smoke),
        "n_transfer": N_TRANSFER, "n_query": N_QUERY,
        "eps": EPS, "steps": STEPS, "seed": SEED,
        "k_main": K_MAIN, "k_values": K_VALUES, "ran_zoo": RUN_ZOO,
        "transfer_composition": comp_t,
        "query_composition": comp_q,
        "note": ("Query-based attacks use a small stratified subsample because "
                 "each sample costs thousands of model queries. The subsample "
                 "size is reported so the ASR is reproducible."),
    },
    "transfer": transfer_results,
    "query_based": query_results,
}
json.dump(out, open(OUT, "w"), indent=2, default=float)
print(f"\nwrote {OUT}")


