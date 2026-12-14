"""
check_attacker_models.py — UNSW-NB15: two checks on the attacker model

THE QUESTIONS
-------------
1. Increase-only. The budget k lets each Tier A feature (dur, sbytes, Spkts,
   ackdat) move anywhere between x/k and x*k. A real attacker can add bytes,
   packets and delay to its own flow, but it usually cannot remove them and
   keep a working attack. All four Tier A features are totals or delays, so
   the "add traffic" attacker of check_increase_only.py (CICIDS2017) is the
   increase-only attacker here. Does evasion survive when no Tier A feature
   may shrink?

2. An attacker that sets its own TTL. sttl, the TTL of the source's packets,
   is frozen (Tier C) although the source host picks its initial TTL. In the
   testbed the normal hosts send with sttl 31 and the attack hosts with 62 or
   254, and the saved models lean on it (XGBoost puts 78% of its importance
   on sttl; ttl_ablation.json). If the attacker may set sttl, do those models
   still resist?

THE DESIGN
----------
Same models, samples, draws and seeds as run_attacks.py and
run_ttl_ablation.py, so every two-sided result must reproduce those files
(checked below):

  1a  white-box on the saved MLP: PGD and FGSM with the consistent projection
      at k = 1.5, 2, 5, 20 and without a budget, on the run_attacks.py sample;
      two-sided vs increase-only, as check_increase_only.py.
  1b  random search in the feasible box (1,500 draws) at k = 1.5, 5, 20 on
      the saved models and on the no-TTL models of run_ttl_ablation.py: the
      Random Forest and XGBoost on its seed-42 sample, the MLP on its seed-53
      sample, where the MLP also gets PGD. The increase-only search takes only
      upward steps, the mirror image of the two-sided search's downward ones
      (see step()), so each attacker spends all its draws inside its own
      feasible region and reaches its budget limit equally often.
  2   the saved models, which see the TTL, against an attacker that may also
      set sttl: sttl alone (every allowed value, Tier A unchanged), then the
      attacks of 1b with a TTL drawn for every candidate (random search) or
      with each allowed TTL in turn (PGD). The attacker may also keep its TTL,
      so its result is the union with the frozen-TTL result of 1b.

ct_state_ttl is computed by the dataset from state, sttl and dttl, so it
changes with sttl. The rule is not published; the training data give it.
(state, sttl, dttl) fixes ct_state_ttl in almost every combination (the few
ambiguous ones take their most common value), and ct_state_ttl is 0 on every
training flow whose sttl is not one of the testbed's attack TTLs. So a new
sttl is allowed when its ct_state_ttl is known: always for the TTLs that
always give 0, otherwise only when (state, sttl, dttl) occurs in training.
The candidate TTLs are the sttl values of the training data except 0, which
no IP packet arrives with. dttl, set by the destination, stays frozen. The
rule's agreement with the test set is recorded as a check.

A success must be valid and inside the two-sided budget (C.validate with
budget=, against the flow with its new TTL) and, for increase-only, no Tier A
feature may end below its original value. The projector keeps both: when its
repair step moves a feature outside the attacker's budget (or below the
original, for increase-only), make_projector pulls the flow back inside, so
the realised checks are guards. ASR uses the project-wide definition (valid
evasions / flows detected before the attack).

RUNNING
-------
    python experiments/check_attacker_models.py              # about 40 min
    python experiments/check_attacker_models.py --smoke DIR  # minutes; tiny
                                                             # settings, writes only under DIR
Writes results/unsw_nb15/attacker_checks.json; refuses to overwrite it
without --force.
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

from src import attacks as A
from src import constraints as C
from src.config import load_config
from src.models_neural import MLP
from src.schema import Schema

# ---------------------------------------------------------------------------
R = "results/unsw_nb15"
TTL = ["sttl", "dttl", "ct_state_ttl"]          # what the no_ttl models drop
K_WB = [1.5, 2.0, 5.0, 20.0, None]              # run_attacks.py budgets (None = no budget)
K_EVAL = [1.5, 5.0, 20.0]                       # run_ttl_ablation.py budgets
N_WB, CAP_WB = 5000, 600                        # run_attacks.py sample
N_EVAL, CAP_EVAL = 1000, 120                    # run_ttl_ablation.py samples
N_DRAWS = 1500
SEED = 42
EPS, STEPS = 1.0, 40
DIRECTIONS = ("both", "increase")
VARIANTS = ("original", "no_ttl")
MODELS = ("RandomForest", "XGBoost", "MLP")

ap = argparse.ArgumentParser(description="UNSW-NB15: an increase-only attacker, and an attacker that sets its TTL.")
ap.add_argument("--smoke", metavar="DIR", help="tiny settings to test the code path; writes only under DIR")
ap.add_argument("--force", action="store_true", help="overwrite an existing result file")
args = ap.parse_args()
SMOKE = args.smoke is not None
if SMOKE:
    os.makedirs(args.smoke, exist_ok=True)
    OUT = os.path.join(args.smoke, "attacker_checks.json")
    N_WB, N_EVAL, N_DRAWS, STEPS = 120, 60, 100, 5
    K_WB, K_EVAL = [1.5, None], [1.5]
else:
    OUT = f"{R}/attacker_checks.json"
if os.path.exists(OUT) and not args.force:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite it.")
T0 = time.time()


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f} min]"


def kkey(k):
    return f"k{k}"                                # k1.5 ... k20.0, kNone (as run_attacks.py)


# ---------------------------------------------------------------------------
# Data, constraint model, models
# ---------------------------------------------------------------------------
cfg = load_config()
pm = cfg["models"]["mlp"]
names = json.load(open(f"{R}/processed/feature_names.json"))
s = Schema(names)
if s.dataset != "unsw_nb15":
    raise SystemExit(f"expected the UNSW-NB15 schema, got {s.dataset}")
TIER = {**{n: "A" for n in s.tier_a}, **{n: "B" for n in s.tier_b}, **{n: "C" for n in s.tier_c}}
if any(TIER.get(f) != "C" for f in TTL):
    raise SystemExit(f"expected {TTL} to be Tier C")
sc = joblib.load(f"{R}/processed/scaler.joblib")
B = joblib.load(f"{R}/processed/bounds.joblib")
space = A.Space(sc)
mut = s.mutable_mask()
ACOLS = s.cols(s.tier_a)
J = {c: s.idx[c] for c in ("state", "sttl", "dttl", "ct_state_ttl")}
KEEP = np.array([i for i, n in enumerate(names) if n not in TTL])
dev = torch.device("cpu")

X = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")
ablation = json.load(open(f"{R}/ttl_ablation.json"))
if ablation["config"]["n_features_kept"]["no_ttl"] != len(KEEP):
    raise SystemExit("the no_ttl column set differs from run_ttl_ablation.py")
attack_ref = json.load(open(f"{R}/attack_summary.json"))["results"]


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


def load(name, variant):
    """The saved model ("original") or run_ttl_ablation.py's no-TTL model,
    as a query interface on the full 41-feature flow."""
    if name == "MLP":
        if variant == "original":
            arch = json.load(open(f"{R}/models/MLP_arch.json"))
            net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"])
            net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev))
            return A.TorchModel(net.eval(), dev)
        net = MLP(len(KEEP), 2, tuple(pm["hidden"]), pm["dropout"])
        net.load_state_dict(torch.load(f"{R}/models_ablation/MLP_no_ttl.pt", map_location=dev))
        return A.TorchModel(ColsNet(net.eval(), KEEP), dev)
    if variant == "original":
        return A.SklearnModel(joblib.load(f"{R}/models/{name}.joblib"), name)
    return A.SklearnModel(Cols(joblib.load(f"{R}/models_ablation/{name}_no_ttl.joblib"), KEEP), name)


# ---------------------------------------------------------------------------
# Attacker models
# ---------------------------------------------------------------------------
class IncreaseOnly(C.RelativeBudget):
    """No Tier A feature below its original value; with k, also at most k
    times it (plus RelativeBudget's one-unit slack). A RelativeBudget, so the
    projector's within() check follows this clamp."""

    def __init__(self, k):
        super().__init__(s, k=k if k else 1.0)
        self.limited = bool(k)

    def clamp(self, x_adv, x_orig, bounds):
        out = (super().clamp(x_adv, x_orig, bounds) if self.limited
               else np.array(x_adv, dtype=np.float64, copy=True))
        out[:, ACOLS] = np.maximum(out[:, ACOLS], np.asarray(x_orig, dtype=np.float64)[:, ACOLS])
        return out


def two_sided(k):
    """The magnitude budget every success is validated against (the
    direction rule of increase-only is checked separately)."""
    return C.RelativeBudget(s, k=k) if k else None


_PROJ = {}


def projector(k, direction):
    """Consistent projection with the two-sided budget of run_attacks.py /
    run_ttl_ablation.py, or with the increase-only one."""
    if (k, direction) not in _PROJ:
        if direction == "both":
            budget = C.RelativeBudget(s, k=k) if k else None
        else:
            budget = IncreaseOnly(k)
        _PROJ[k, direction] = A.make_projector("consistent", s, B, space, budget=budget)
    return _PROJ[k, direction]


def direction_ok(adv, x0):
    """Realised check: no Tier A feature ended below its original value."""
    a, o = space.to_raw(adv)[:, ACOLS], space.to_raw(x0)[:, ACOLS]
    return (a >= o - (1e-4 * np.abs(o) + 1e-6)).all(axis=1)


def raw_cols(x, cols):
    """Raw integer values of a few columns, without inverting the whole flow."""
    j = [J[c] for c in cols]
    return np.rint(np.asarray(x[:, j], dtype=np.float64) * sc.data_range_[j] + sc.data_min_[j]).astype(np.int64)


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------
def wilson(e, n, z=1.96):
    if not n:
        return None
    p = e / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def summarise(ev, det, f0):
    """ASR = valid evasions among the flows detected before the attack, with a
    Wilson 95% interval and [evaded, detected] per attack category."""
    ev = ev & det
    n, e = int(det.sum()), int(ev.sum())
    return {"asr": e / n if n else None, "evaded": e, "denominator": n, "ci95": wilson(e, n),
            "per_family": {str(f): [int((ev & (f0 == f)).sum()), int((det & (f0 == f)).sum())]
                           for f in np.unique(f0)}}


def pct(r):
    return "  n/a " if r["asr"] is None else f"{100 * r['asr']:5.1f}%"


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def step(noise, increase):
    """The relative change one random-search draw applies to Tier A.

    Two-sided: n itself (x -> x * (1 + n)), as in run_ttl_ablation.py.
    Increase-only: the mirror image of a two-sided downward step: where the
    two-sided search would scale by (1 - |n|) it scales by 1 / (1 - |n|), and
    |n| >= 1 goes to the budget's upper limit. So the search reaches x*k at
    least as often as the two-sided search reaches x/k. (A plain |n| step
    rarely exceeds 3x, which left k = 5 and k = 20 identical. The two-sided
    search has that limit upwards: at the largest noise scale it reaches x/k
    on 9% of draws at k = 5, but x*k on none.)"""
    if not increase:
        return noise
    a = np.abs(noise)
    return np.where(a < 1, 1 / np.maximum(1 - a, 1e-12), 1e6) - 1


def find_evasions(model, x0, y0, proj, n_draws, seed, increase=False):
    """Random search in the feasible box. Two-sided, it is run_ttl_ablation.py's
    search unchanged (same draws). Increase-only takes upward steps (step())
    and accepts a candidate only if no Tier A feature ended below its
    original value."""
    r = np.random.default_rng(seed)
    found = np.zeros(len(x0), dtype=bool)
    best = np.array(x0, copy=True)
    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            noise = step(r.normal(0, scale, x0.shape), increase)
            cand = proj(x0 * (1 + noise * mut), x0)
            hit = (model.predict(cand) != y0) & ~found
            if increase:
                hit &= direction_ok(cand, x0)
            best[hit] = cand[hit]
            found |= hit
        if found.all():
            break
    return found, best


def find_evasions_ttl(model, x0, y0, proj, n_draws, seed, allowed, xv, increase):
    """The same search, with an allowed TTL drawn for every candidate. Returns
    the flow each evasion started from (its reference for validation) and the
    index of the TTL it used."""
    r = np.random.default_rng(seed)
    n = len(x0)
    rows = np.arange(n)
    found = np.zeros(n, dtype=bool)
    best, ref = np.array(x0, copy=True), np.array(x0, copy=True)
    used = np.full(n, -1)
    for i in range(n_draws // 50):
        scale = [0.02, 0.05, 0.1, 0.3, 0.6][i % 5]
        for _ in range(50):
            keys = r.random(allowed.shape)
            keys[~allowed] = -1.0
            pick = keys.argmax(axis=1)
            base = xv[pick, rows]
            noise = step(r.normal(0, scale, x0.shape), increase)
            cand = proj(base * (1 + noise * mut), base)
            hit = (model.predict(cand) != y0) & ~found
            if increase:
                hit &= direction_ok(cand, x0)
            best[hit], ref[hit], used[hit] = cand[hit], base[hit], pick[hit]
            found |= hit
        if found.all():
            break
    return found, best, ref, used


# ===========================================================================
# 0. The ct_state_ttl rule and the TTLs the attacker may choose
# ===========================================================================
print("=" * 72 + f"\n{stamp()} STAGE 0 — the ct_state_ttl rule\n" + "=" * 72)
Xtr = np.load(f"{R}/processed/x_train.npy", mmap_mode="r")
tr_cols = [J[c] for c in ("state", "sttl", "dttl", "ct_state_ttl")]
tr_scaled = np.asarray(Xtr[:, tr_cols], dtype=np.float32)        # as preprocessing stored them
del Xtr
tr_raw = np.rint(tr_scaled.astype(np.float64) * sc.data_range_[tr_cols] + sc.data_min_[tr_cols]).astype(np.int64)


def stored_values(c):
    """raw value -> its scaled value exactly as stored, so a changed flow
    carries the same number a real flow with that value would."""
    vals = np.unique(tr_scaled[:, c])
    raw = np.rint(vals.astype(np.float64) * sc.data_range_[tr_cols[c]] + sc.data_min_[tr_cols[c]]).astype(int)
    if len(set(raw)) != len(raw):
        raise SystemExit("two stored values for one raw value")
    return {int(a): float(b) for a, b in zip(raw, vals.astype(np.float64))}


ST_SCALED, CT_SCALED = stored_values(1), stored_values(3)
key_tr = tr_raw[:, 0] * 1_000_000 + tr_raw[:, 1] * 1_000 + tr_raw[:, 2]
UK, inv = np.unique(key_tr, return_inverse=True)
counts = np.zeros((len(UK), int(tr_raw[:, 3].max()) + 1), dtype=np.int64)
np.add.at(counts, (inv, tr_raw[:, 3]), 1)
MODE = counts.argmax(axis=1)                       # ties -> the smaller value
TABLE = {(int(k // 1_000_000), int(k // 1_000 % 1_000), int(k % 1_000)): int(m) for k, m in zip(UK, MODE)}
n_ambiguous = int(((counts > 0).sum(axis=1) > 1).sum())
rows_ambiguous = int(counts[(counts > 0).sum(axis=1) > 1].sum())
uk_ttl = UK // 1_000 % 1_000
ZERO = sorted(int(v) for v in np.unique(uk_ttl) if counts[uk_ttl == v][:, 1:].sum() == 0)
NONZERO = sorted(int(v) for v in np.unique(uk_ttl) if int(v) not in ZERO)
CAND = [v for v in sorted(ST_SCALED) if v != 0]
del tr_scaled, tr_raw, key_tr, inv


def ct_rule(state, ttl, dttl):
    """ct_state_ttl for (state, sttl, dttl), or None if the data do not fix it."""
    c = TABLE.get((state, ttl, dttl))
    if c is not None:
        return c
    return 0 if ttl in ZERO else None


# how well the rule (fitted on train) reproduces the test set
st_te, tt_te, dt_te, ct_te = raw_cols(X, ["state", "sttl", "dttl", "ct_state_ttl"]).T
key_te = st_te * 1_000_000 + tt_te * 1_000 + dt_te
pos = np.clip(np.searchsorted(UK, key_te), 0, len(UK) - 1)
known = UK[pos] == key_te
pred_ct = np.where(known, MODE[pos], np.where(np.isin(tt_te, ZERO), 0, -1))
covered = pred_ct >= 0
rule = {
    "combinations": int(len(UK)), "ambiguous_combinations": n_ambiguous,
    "training_rows_in_ambiguous_combinations": rows_ambiguous,
    "ttl_values_always_zero": ZERO, "ttl_values_with_nonzero": NONZERO,
    "candidate_ttls": CAND,
    "test_rows_covered": float(covered.mean()),
    "test_agreement": float((pred_ct[covered] == ct_te[covered]).mean()),
    "test_zero_rule_holds": float((ct_te[np.isin(tt_te, ZERO)] == 0).mean()),
}
print(f"  {len(UK)} (state, sttl, dttl) combinations in training, {n_ambiguous} ambiguous "
      f"({rows_ambiguous:,} rows); ct_state_ttl is 0 for every sttl in {ZERO}")
print(f"  candidate TTLs {CAND}")
print(f"  on the test set the rule covers {100 * rule['test_rows_covered']:.3f}% of rows and agrees on "
      f"{100 * rule['test_agreement']:.3f}%; zero rule holds on {100 * rule['test_zero_rule_holds']:.3f}%")


def ttl_options(x):
    """For each flow and candidate TTL: may the attacker use it, and the flow
    with sttl and ct_state_ttl changed accordingly (nothing else changes)."""
    raw = raw_cols(x, ["state", "sttl", "dttl", "ct_state_ttl"])
    n, V = len(x), len(CAND)
    allowed = np.zeros((n, V), dtype=bool)
    xv = np.repeat(np.asarray(x, dtype=np.float64)[None, :, :], V, axis=0)
    for a, v in enumerate(CAND):
        for i in range(n):
            state, ttl, dttl, _ = (int(t) for t in raw[i])
            if ttl == v:                           # its own TTL: the flow as it is
                allowed[i, a] = True
                continue
            c = ct_rule(state, v, dttl)
            if c is None:
                continue
            allowed[i, a] = True
            xv[a, i, J["sttl"]] = ST_SCALED[v]
            xv[a, i, J["ct_state_ttl"]] = CT_SCALED[c]
    other = np.ones(x.shape[1], dtype=bool)
    other[[J["sttl"], J["ct_state_ttl"]]] = False
    if not (xv[:, :, other] == np.asarray(x)[None, :, other]).all():
        raise SystemExit("ttl_options changed a column other than sttl and ct_state_ttl")
    return allowed, xv


def unseen_combination(x, used):
    """Evasions whose (state, new sttl, dttl) never occurs in training: a flow
    a simple consistency check could flag."""
    raw = raw_cols(x, ["state", "dttl"])
    return np.array([u >= 0 and (int(raw[i, 0]), CAND[u], int(raw[i, 1])) not in TABLE
                     for i, u in enumerate(used)], dtype=bool)


# ===========================================================================
# 1a. White-box on the saved MLP: two-sided vs increase-only
# ===========================================================================
print("\n" + "=" * 72 + f"\n{stamp()} STAGE 1a — white-box on the saved MLP\n" + "=" * 72)
sel_wb, comp_wb = A.stratified_attack_sample(X, y, fam, n_total=N_WB, cap=CAP_WB, seed=SEED)
x0, y0, f0, n0 = X[sel_wb], y[sel_wb], fam[sel_wb], nov[sel_wb]
thr = float(np.nanmedian(nov[y == 1]))
mlp = load("MLP", "original")
det0 = mlp.predict(x0) == y0
whitebox = {}
for attack in ("PGD", "FGSM"):
    for k in K_WB:
        for d in DIRECTIONS:
            t = time.time()
            proj = projector(k, d)
            if attack == "PGD":
                adv = A.pgd(mlp, x0, y0, proj, eps=EPS, steps=STEPS, seed=SEED)
            else:
                adv = A.fgsm(mlp, x0, y0, proj, eps=EPS)
            valid, _ = C.validate(space.to_raw(adv), space.to_raw(x0), s, B, budget=two_sided(k))
            dir_ok = direction_ok(adv, x0)
            ok = valid & (dir_ok if d == "increase" else True)
            ev = (mlp.predict(adv) != y0) & ok
            r = whitebox[f"{attack}_{d}_{kkey(k)}"] = summarise(ev, det0, f0)
            for label, m in (("memorised", n0 < thr), ("novel", n0 >= thr)):
                r[label] = {key: summarise(ev[m], det0[m], f0[m])[key] for key in ("asr", "evaded", "denominator")}
            r["valid_fraction"] = float(valid.mean())
            r["direction_ok_fraction"] = float(dir_ok.mean())
            ref = attack_ref.get(f"{attack}_consistent_{kkey(k)}", {}).get("overall", {})
            r["seconds"] = round(time.time() - t, 1)
            print(f"{stamp()}  {attack:4s} k={str(k):5s} {d:8s} ASR {pct(r)} ({r['evaded']}/{r['denominator']})"
                  f"  valid {valid.mean():.4f}  dir ok {dir_ok.mean():.4f}"
                  + (f"  [attack_summary: {ref.get('evaded')}/{ref.get('denominator')}]" if d == "both" else ""),
                  flush=True)
del mlp

# ===========================================================================
# 1b + 2. Random search (and PGD on the MLP); the TTL attacker on the saved models
# ===========================================================================
sel_tree, comp_tree = A.stratified_attack_sample(X, y, fam, n_total=N_EVAL, cap=CAP_EVAL, seed=SEED)
sel_mlp, comp_mlp = A.stratified_attack_sample(X, y, fam, n_total=N_EVAL, cap=CAP_EVAL, seed=SEED + 11)
results = {m: {} for m in MODELS}
allowed_share = {}
for name in MODELS:
    print("\n" + "=" * 72 + f"\n{stamp()} {name}\n" + "=" * 72)
    sel = sel_mlp if name == "MLP" else sel_tree
    xq, yq, fq = X[sel], y[sel], fam[sel]
    allowed, xv = ttl_options(xq)
    allowed_share[name] = {str(v): float(allowed[:, a].mean()) for a, v in enumerate(CAND)}
    for variant in VARIANTS:
        w = load(name, variant)
        det = w.predict(xq) == yq
        c = results[name][variant] = {"n": int(len(xq)), "detected": int(det.sum())}
        if variant == "original":
            # sttl alone: every allowed TTL, Tier A unchanged
            ev_t0 = np.zeros(len(xq), dtype=bool)
            seen_hit = np.zeros(len(xq), dtype=bool)   # evaded with a TTL whose combination occurs in training
            per_value = {}
            for a, v in enumerate(CAND):
                rows = np.where(allowed[:, a])[0]
                per_value[str(v)] = 0
                if not len(rows):
                    continue
                cand = projector(K_EVAL[0], "both")(xv[a][rows], xv[a][rows])   # Tier A unchanged
                valid, _ = C.validate(space.to_raw(cand), space.to_raw(xv[a][rows]), s, B,
                                      budget=two_sided(K_EVAL[0]))
                hit_rows = rows[valid & (w.predict(cand) != yq[rows]) & det[rows]]
                ev_t0[hit_rows] = True
                if len(hit_rows):
                    seen_hit[hit_rows[~unseen_combination(xq[hit_rows], np.full(len(hit_rows), a))]] = True
                per_value[str(v)] = int(len(hit_rows))
            seen_only = summarise(seen_hit, det, fq)
            c["ttl_only"] = {**summarise(ev_t0, det, fq), "evaded_per_ttl": per_value,
                             "evaded_only_with_unseen_combination": int((ev_t0 & det & ~seen_hit).sum()),
                             "seen_combinations_only": {key: seen_only[key] for key in
                                                        ("asr", "evaded", "denominator", "ci95")}}
            print(f"{stamp()}  {variant:8s} sttl alone       ASR {pct(c['ttl_only'])} "
                  f"({c['ttl_only']['evaded']}/{c['ttl_only']['denominator']})  per TTL "
                  + ", ".join(f"{v}:{n}" for v, n in per_value.items() if n), flush=True)
        for d in DIRECTIONS:
            for k in K_EVAL:
                t = time.time()
                proj = projector(k, d)
                found, best = find_evasions(w, xq, yq, proj, N_DRAWS, SEED, increase=(d == "increase"))
                valid, _ = C.validate(space.to_raw(best), space.to_raw(xq), s, B, budget=two_sided(k))
                ev_r = found & valid & (w.predict(best) != yq)
                r = c[f"random_{d}_k{k}"] = summarise(ev_r, det, fq)
                r["found_valid"] = float(valid[found].mean()) if found.any() else None
                line = f"{stamp()}  {variant:8s} {d:8s} k={k:<5} random {pct(r)} ({r['evaded']}/{r['denominator']})"
                ev_p = None
                if name == "MLP":
                    adv = A.pgd(w, xq, yq, proj, eps=EPS, steps=STEPS, seed=SEED)
                    valid, _ = C.validate(space.to_raw(adv), space.to_raw(xq), s, B, budget=two_sided(k))
                    ev_p = valid & (w.predict(adv) != yq) & (direction_ok(adv, xq) if d == "increase" else True)
                    r = c[f"pgd_{d}_k{k}"] = summarise(ev_p, det, fq)
                    line += f"  pgd {pct(r)} ({r['evaded']})"
                if variant == "original":
                    f_t, b_t, r_t, u_t = find_evasions_ttl(w, xq, yq, proj, N_DRAWS, SEED + 1, allowed, xv,
                                                           d == "increase")
                    v_t, _ = C.validate(space.to_raw(b_t), space.to_raw(r_t), s, B, budget=two_sided(k))
                    ev_tr = f_t & v_t & (w.predict(b_t) != yq)
                    union = ev_r | ev_t0 | ev_tr
                    r = c[f"ttl+random_{d}_k{k}"] = summarise(union, det, fq)
                    r["found_valid"] = float(v_t[f_t].mean()) if f_t.any() else None
                    r["ttl_search_evaded"] = int((ev_tr & det).sum())
                    r["ttl_of_ttl_search_evasions"] = {str(v): int(((u_t == a) & ev_tr & det).sum())
                                                       for a, v in enumerate(CAND)}
                    r["ttl_search_evasions_with_unseen_combination"] = int(
                        (ev_tr & det & unseen_combination(xq, np.where(ev_tr, u_t, -1))).sum())
                    line += f"  | +TTL random {pct(r)} ({r['evaded']})"
                    if name == "MLP":
                        ev_tp = np.zeros(len(xq), dtype=bool)
                        per_value = {}
                        for a, v in enumerate(CAND):
                            rows = np.where(allowed[:, a])[0]
                            per_value[str(v)] = 0
                            if not len(rows):
                                continue
                            base = xv[a][rows]
                            adv = A.pgd(w, base, yq[rows], proj, eps=EPS, steps=STEPS, seed=SEED)
                            valid, _ = C.validate(space.to_raw(adv), space.to_raw(base), s, B,
                                                  budget=two_sided(k))
                            ok = valid & (w.predict(adv) != yq[rows]) & det[rows]
                            if d == "increase":
                                ok &= direction_ok(adv, xq[rows])
                            ev_tp[rows[ok]] = True
                            per_value[str(v)] = int(ok.sum())
                        r = c[f"ttl+pgd_{d}_k{k}"] = summarise(ev_p | ev_t0 | ev_tp, det, fq)
                        r["evaded_per_ttl"] = per_value
                        line += f"  +TTL pgd {pct(r)} ({r['evaded']})"
                print(line + f"  [{time.time() - t:.0f}s]", flush=True)
        del w

# ===========================================================================
# 3. Checks and summary
# ===========================================================================
checks = {
    "ct_state_ttl_rule_agrees_with_test_set": bool(rule["test_agreement"] >= 0.99),
    "zero_rule_holds_on_test_set": bool(rule["test_zero_rule_holds"] >= 0.999),
}
if not SMOKE:
    mism = []
    for attack in ("PGD", "FGSM"):
        for k in K_WB:
            mine, ref = whitebox[f"{attack}_both_{kkey(k)}"], attack_ref[f"{attack}_consistent_{kkey(k)}"]["overall"]
            if (mine["evaded"], mine["denominator"]) != (ref["evaded"], ref["denominator"]):
                mism.append([attack, k, mine["evaded"], ref["evaded"]])
    checks["whitebox_two_sided_reproduces_attack_summary"] = not mism
    mism2 = []
    for name in MODELS:
        for variant in VARIANTS:
            for k in K_EVAL:
                for a in ("random", "pgd") if name == "MLP" else ("random",):
                    mine, ref = results[name][variant][f"{a}_both_k{k}"], ablation["results"][name][variant][f"{a}_k{k}"]
                    if (mine["evaded"], mine["denominator"]) != (ref["evaded"], ref["denominator"]):
                        mism2.append([name, variant, a, k, mine["evaded"], ref["evaded"]])
    checks["two_sided_reproduces_ttl_ablation"] = not mism2
    if mism or mism2:
        print("  MISMATCHES:", mism, mism2)
fv = [r["found_valid"] for res in results.values() for c in res.values() for r in c.values()
      if isinstance(r, dict) and r.get("found_valid") is not None]
checks["every_found_evasion_valid"] = bool(all(v == 1.0 for v in fv))

print("\n" + "=" * 72 + f"\n{stamp()} SUMMARY — ASR, two-sided vs increase-only; TTL attacker\n" + "=" * 72)
for key in [k for k in whitebox if "_both_" in k]:
    a, b = whitebox[key], whitebox[key.replace("_both_", "_increase_")]
    print(f"  MLP white-box {key.replace('_both_', ' '):12s} both {pct(a)} ({a['evaded']:>4})   "
          f"increase-only {pct(b)} ({b['evaded']:>4})")
for name in MODELS:
    for variant in VARIANTS:
        c = results[name][variant]
        for a in ("random", "pgd") if name == "MLP" else ("random",):
            for k in K_EVAL:
                line = (f"  {name:12s} {variant:8s} {a:6s} k={k:<5} both {pct(c[f'{a}_both_k{k}'])}   "
                        f"increase-only {pct(c[f'{a}_increase_k{k}'])}")
                if variant == "original":
                    line += (f"   | TTL attacker: both {pct(c[f'ttl+{a}_both_k{k}'])}   "
                             f"increase-only {pct(c[f'ttl+{a}_increase_k{k}'])}")
                print(line)
        if variant == "original":
            print(f"  {name:12s} {variant:8s} sttl alone {pct(c['ttl_only'])}")
print("\n  checks: " + ", ".join(f"{k}={v}" for k, v in checks.items()))

json.dump({
    "config": {
        "smoke": SMOKE, "seed": SEED, "eps": EPS, "steps": STEPS, "n_draws": N_DRAWS,
        "k_whitebox": K_WB, "k_eval": K_EVAL,
        "whitebox_sample": {"n_total": N_WB, "cap": CAP_WB, "seed": SEED, "n": int(len(sel_wb)),
                            "composition": comp_wb, "same_as": "experiments/run_attacks.py"},
        "tree_sample": {"n_total": N_EVAL, "cap": CAP_EVAL, "seed": SEED, "n": int(len(sel_tree)),
                        "composition": comp_tree, "same_as": "run_ttl_ablation.py (trees)"},
        "mlp_sample": {"n_total": N_EVAL, "cap": CAP_EVAL, "seed": SEED + 11, "n": int(len(sel_mlp)),
                       "composition": comp_mlp, "same_as": "run_ttl_ablation.py (MLP)"},
        "variants": {"original": "saved model (scripts/02_train_baseline.py)",
                     "no_ttl": f"run_ttl_ablation.py model without {', '.join(TTL)}"},
        "attacker_models": {
            "both": "two-sided budget: each Tier A feature in [x/k, x*k] (run_attacks.py, run_ttl_ablation.py)",
            "increase": "each Tier A feature in [x, x*k]; on UNSW-NB15 the add-only attacker of "
                        "check_increase_only.py is the same, since all four Tier A features are totals or delays",
            "ttl+": "the attacker may also set sttl to any candidate TTL whose ct_state_ttl the rule fixes; "
                    "union of the frozen-TTL attack, sttl alone, and the attack with a TTL per candidate "
                    "(random search: drawn per candidate; PGD: each allowed TTL in turn)",
        },
        "random_search_steps": {
            "both": "x * (1 + n), n ~ N(0, s), s cycling 0.02, 0.05, 0.1, 0.3, 0.6 (run_ttl_ablation.py)",
            "increase": "x / (1 - |n|) for |n| < 1, else the budget limit: the mirror image of the "
                        "two-sided downward step",
        },
        "tier_a": list(s.tier_a),
        "novelty_threshold": thr,
        "ttl_seed_random_search": SEED + 1,
        "counting": "success = valid AND (increase-only) no Tier A feature below its original after projection; "
                    "ASR = successes / detected before the attack",
        "per_family_attack_counts": "[evaded, detected before the attack] per attack category",
        "candidate_ttl_allowed_share": allowed_share,
    },
    "ct_state_ttl_rule": rule,
    "checks": checks,
    "whitebox_mlp": whitebox,
    "results": results,
    "producer": "experiments/check_attacker_models.py",
}, open(OUT, "w"), indent=1, default=float)
print(f"\n{stamp()} wrote {OUT}")
