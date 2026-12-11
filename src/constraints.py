"""
constraints.py — the realistic attacker constraint model.

Operates in RAW feature space. Every identity in schema.DERIVED was verified
on raw CICIDS2017 values; none of them hold on MinMax-scaled values. Gradient
attacks work in scaled space, so the caller must convert:

    raw     = scaler.inverse_transform(x_scaled)
    raw_adv = project_consistent(raw, raw_original, schema, bounds)
    x_adv   = np.clip(scaler.transform(raw_adv), 0, 1)

Round-trip error through that conversion was measured at 1.1e-16, so the
conversion itself is lossless for these purposes.

Three functions matter:

    project_naive       Tier A AND Tier B written directly. The strawman.
                        Produces internally inconsistent vectors.
    project_consistent  Tier A written, Tier B recomputed. The realistic
                        attacker.
    sanitize            The defender's input-sanitization: recompute Tier B
                        and clip to valid ranges. Consistent attacks pass
                        through it unchanged. It does NOT defeat naive
                        attacks: measured on the MLP, it turns them into
                        valid flows that still evade about as often as a
                        consistent attack (PGD at k=1.5: 46.9% after
                        sanitizing vs 47.5% consistent; attack_summary.json).
"""
from __future__ import annotations

import numpy as np

from .schema import (
    Schema, PROFILES, detect_dataset, UNSW_SRC_BYTES_PER_PACKET,
    MICROSECONDS_PER_SECOND,
)


def _profile(schema: Schema):
    """The schema's dataset profile (Schema objects pickled before profiles
    existed, e.g. inside an old bounds.joblib, are given theirs by name)."""
    p = getattr(schema, "profile", None)
    return p if p is not None else PROFILES[detect_dataset(schema.names)]


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------
class Bounds:
    """Per-feature valid range, learned from the TRAINING data only.

    Using test data here would leak. Percentile clipping avoids letting a
    single outlier flow define a range the attacker can hide inside.
    """

    def __init__(self, x_raw_train, schema: Schema, lo_pct=0.0, hi_pct=100.0):
        lo = np.percentile(x_raw_train, lo_pct, axis=0)
        hi = np.percentile(x_raw_train, hi_pct, axis=0)

        # Always contain the observed data. A percentile bound that excludes
        # real training rows makes validate() fail on unperturbed flows.
        lo = np.minimum(lo, x_raw_train.min(axis=0))
        hi = np.maximum(hi, np.percentile(x_raw_train, 100.0, axis=0)
                        if hi_pct >= 100.0 else hi)

        # DO NOT force lo >= 0. ICMP Code and ICMP Type use -1 as a sentinel
        # for "not an ICMP flow"; clamping to 0 produced lo=0, hi=-1 — an
        # empty interval that failed every single row.

        # Integer features: widen to whole numbers, because enforce_types()
        # rounds AFTER clipping. Clipping to 485.9999 then rounding to 486
        # puts the value back outside the bound.
        for f in _profile(schema).integer:
            j = schema.idx.get(f)
            if j is not None:
                lo[j] = np.floor(lo[j])
                hi[j] = np.ceil(hi[j])

        if (lo > hi).any():
            bad = [schema.names[j] for j in np.where(lo > hi)[0]]
            raise ValueError(f"empty bound interval for: {bad}")

        self.lo, self.hi = lo, hi
        self.schema = schema

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def to_dict(self):
        return {n: [float(self.lo[i]), float(self.hi[i])]
                for n, i in self.schema.idx.items()}


# ---------------------------------------------------------------------------
# Tier B recomputation
# ---------------------------------------------------------------------------
def recompute_derived(x, schema: Schema):
    """Rewrite every Tier B column as the function of its inputs.

    Applied in dict insertion order, so a formula may depend on an earlier
    one (Fwd Segment Size Avg reads Fwd Packet Length Mean, which is computed
    two lines above it).
    """
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim == 1:
        x = x[None, :]

    col = {n: x[:, i] for n, i in schema.idx.items()}

    for target, (inputs, fn) in _profile(schema).derived.items():
        if target not in schema.idx:
            continue
        val = fn(col)
        x[:, schema.idx[target]] = val
        col[target] = x[:, schema.idx[target]]   # visible to later formulas

    return x


def recompute_scaled(x, x_orig, schema: Schema):
    """Apply the ratio rule to the profile's scaled_derived features.

    new = original * ref(new inputs) / ref(original inputs). A flow whose
    inputs did not change keeps its exact original value. When the reference
    is 0 for the original flow (e.g. one packet, so no inter-packet gap) the
    reference value itself is used. CICIDS2017 has no such features, so this
    returns x unchanged there.
    """
    scaled = _profile(schema).scaled_derived
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim == 1:
        x = x[None, :]
    if not scaled:
        return x
    xo = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))
    col = {n: x[:, i] for n, i in schema.idx.items()}
    col_o = {n: xo[:, i] for n, i in schema.idx.items()}
    for target, (inputs, ref) in scaled.items():
        if target not in schema.idx:
            continue
        j = schema.idx[target]
        r_new, r_old = np.asarray(ref(col), np.float64), np.asarray(ref(col_o), np.float64)
        ratio = np.divide(r_new, r_old, out=np.ones_like(r_new), where=r_old > 0)
        val = np.where(r_old > 0, xo[:, j] * ratio, r_new)
        x[:, j] = np.where(r_new == r_old, xo[:, j], val)
        col[target] = x[:, j]
    return x


# ---------------------------------------------------------------------------
# Type constraints
# ---------------------------------------------------------------------------
def enforce_types(x, schema: Schema):
    """Round integer-valued features and clamp binary flags.

    A flow cannot contain 4.7 packets. Skipping this produces adversarial
    vectors that no packet capture could ever generate.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    p = _profile(schema)
    for f in p.integer:
        if f in schema.idx:
            j = schema.idx[f]
            x[:, j] = np.rint(x[:, j])
    for f in p.binary:
        if f in schema.idx:
            j = schema.idx[f]
            x[:, j] = np.clip(np.rint(x[:, j]), 0, 1)
    # A flow has at least one forward (CICIDS2017) / source (UNSW-NB15) packet.
    for f in p.min_one:
        if f in schema.idx:
            j = schema.idx[f]
            x[:, j] = np.maximum(x[:, j], 1)
    return x


# ---------------------------------------------------------------------------
# Inequality repair
# ---------------------------------------------------------------------------
def repair_inequalities(x, schema: Schema):
    """Fix physically impossible combinations by adjusting Tier A features.

    The important case: perturbing Total Length of Fwd Packet changes
    Fwd Packet Length Mean (Tier B), which can push it outside
    [Fwd Packet Length Min, Fwd Packet Length Max]. Range checks do not catch
    this — every individual value is still inside its own range.

    Repair strategy: adjust the BYTE TOTAL, not the bounds. An attacker
    controls how many bytes they send more directly than they control the
    observed min/max of packet sizes.
    """
    if _profile(schema).name == "unsw_nb15":
        return _repair_unsw(x, schema)
    x = np.array(x, dtype=np.float64, copy=True)
    I = schema.idx

    # 1. Fwd Min <= Max  (swap if the perturbation inverted them)
    if {"Fwd Packet Length Min", "Fwd Packet Length Max"} <= set(I):
        lo, hi = I["Fwd Packet Length Min"], I["Fwd Packet Length Max"]
        bad = x[:, lo] > x[:, hi]
        x[bad, lo], x[bad, hi] = x[bad, hi], x[bad, lo]

    # 1b. The forward packet-size bounds are Tier A (the attacker chooses its
    #     own packet sizes) but the whole-flow Packet Length Min/Max are Tier C
    #     and frozen. A gradient step can push Fwd Packet Length Min ABOVE the
    #     frozen Packet Length Max, at which point no byte total can satisfy
    #     mean <= Packet Length Max — the constraint set becomes unsatisfiable
    #     and the byte-total clamp below chases an empty interval. That was the
    #     residual ~9% failure on pkt_len_min<=mean<=max.
    #
    #     The forward sizes must nest inside the whole-flow envelope: every
    #     forward packet is a packet of the flow, so its size cannot be smaller
    #     than the flow's smallest packet nor larger than the flow's largest.
    if {"Fwd Packet Length Min", "Fwd Packet Length Max",
        "Packet Length Min", "Packet Length Max"} <= set(I):
        # VERIFIED on 347,389 real test rows:
        #   Fwd Packet Length Max <= Packet Length Max   100.0000%
        #   Fwd Packet Length Min >= Packet Length Min    79.6473%  <- FALSE
        #
        # Only the upper half is a real constraint. Packet Length Min is the
        # minimum over BOTH directions, so when the smallest packet in the
        # flow is a backward one, the forward minimum legitimately sits above
        # it — and nothing requires the forward minimum to stay above the
        # flow minimum. Enforcing that (an earlier version did) would impose
        # a rule 20% of real flows violate.
        pmax = x[:, I["Packet Length Max"]]
        x[:, I["Fwd Packet Length Max"]] = np.minimum(
            x[:, I["Fwd Packet Length Max"]], pmax)
        x[:, I["Fwd Packet Length Min"]] = np.minimum(
            x[:, I["Fwd Packet Length Min"]], pmax)
        # re-establish min <= max after the two independent clips
        lo_c, hi_c = I["Fwd Packet Length Min"], I["Fwd Packet Length Max"]
        bad = x[:, lo_c] > x[:, hi_c]
        x[bad, lo_c], x[bad, hi_c] = x[bad, hi_c], x[bad, lo_c]

    # 2. Total Length of Fwd Packet is constrained TWICE and the two
    #    intervals must be INTERSECTED, not applied one after the other.
    #    Applying them sequentially let the second clamp push the value back
    #    outside the first (fwd_bytes>=packets*min_len dropped to 66.7%).
    #
    #      (a) forward-only:  n_fwd*minFwd <= len_fwd <= n_fwd*maxFwd
    #      (b) whole-flow:    the recomputed Packet Length Mean must stay
    #                         inside the FROZEN [Packet Length Min, Max]
    if {"Total Length of Fwd Packet", "Total Fwd Packet",
        "Fwd Packet Length Min", "Fwd Packet Length Max"} <= set(I):
        n = x[:, I["Total Fwd Packet"]]
        lo_a = n * x[:, I["Fwd Packet Length Min"]]
        hi_a = n * x[:, I["Fwd Packet Length Max"]]

        lo_b = np.full_like(lo_a, -np.inf)
        hi_b = np.full_like(hi_a, np.inf)
        if {"Total Length of Bwd Packet", "Total Bwd packets",
            "Packet Length Min", "Packet Length Max"} <= set(I):
            tot_pkt = n + x[:, I["Total Bwd packets"]]
            len_bwd = x[:, I["Total Length of Bwd Packet"]]
            lo_b = x[:, I["Packet Length Min"]] * tot_pkt - len_bwd
            hi_b = x[:, I["Packet Length Max"]] * tot_pkt - len_bwd

        # NO MARGIN. An earlier version padded the interval by n bytes to
        # absorb float32 rounding. That inverts the interval whenever the
        # forward packet size has zero spread (fwdMin == fwdMax), which makes
        # n*size the ONLY feasible byte total: adding n to the floor and
        # subtracting n from the ceiling leaves an empty set, and the fallback
        # then clamped to the floor — 2n bytes above the true maximum. That
        # was 5.24% of samples, every one of them a constant-packet-size flow.
        # Rounding slack now lives in schema._tol(), where it belongs.
        lo_t = np.maximum(np.maximum(lo_a, lo_b), 0.0)
        hi_t = np.minimum(hi_a, hi_b)

        # CONFLICT CASE. When n packets of at least minFwd bytes each already
        # exceed what the frozen whole-flow Packet Length Max permits, no byte
        # total satisfies both constraints. Clamping to lo_t (the old
        # behaviour) silently broke the upper one — that was the 7.7% failure
        # on pkt_len_min<=mean<=max.
        #
        # Resolve it by reducing the PACKET COUNT, which is Tier A and
        # therefore the attacker's to give up. Sending fewer packets is always
        # possible; violating the frozen maximum packet size is not.
        conflict = lo_t > hi_t
        if conflict.any():
            min_fwd = np.maximum(x[:, I["Fwd Packet Length Min"]], 1.0)
            n_max = np.floor(np.maximum(hi_t, 0.0) / min_fwd)
            n_new = np.maximum(np.minimum(n, n_max), 1.0)
            x[conflict, I["Total Fwd Packet"]] = n_new[conflict]
            # recompute the interval against the reduced packet count
            n = x[:, I["Total Fwd Packet"]]
            lo_a = n * x[:, I["Fwd Packet Length Min"]]
            hi_a = n * x[:, I["Fwd Packet Length Max"]]
            if {"Total Length of Bwd Packet", "Total Bwd packets",
                "Packet Length Min", "Packet Length Max"} <= set(I):
                tot_pkt = n + x[:, I["Total Bwd packets"]]
                len_bwd = x[:, I["Total Length of Bwd Packet"]]
                lo_b = x[:, I["Packet Length Min"]] * tot_pkt - len_bwd
                hi_b = x[:, I["Packet Length Max"]] * tot_pkt - len_bwd
            lo_t = np.maximum(np.maximum(lo_a, lo_b), 0.0)
            hi_t = np.minimum(hi_a, hi_b)

        hi_t = np.maximum(hi_t, lo_t)                     # never inverted
        x[:, I["Total Length of Fwd Packet"]] = np.clip(
            x[:, I["Total Length of Fwd Packet"]], lo_t, hi_t)

    # 3. Fwd IAT Min <= Max
    if {"Fwd IAT Min", "Fwd IAT Max"} <= set(I):
        lo, hi = I["Fwd IAT Min"], I["Fwd IAT Max"]
        bad = x[:, lo] > x[:, hi]
        x[bad, lo], x[bad, hi] = x[bad, hi], x[bad, lo]

    # 4. Duration must cover the IAT features. Extending duration is the
    #    attacker-realistic move (waiting longer is always possible).
    if "Flow Duration" in I:
        d = x[:, I["Flow Duration"]]
        for f in ("Fwd IAT Total", "Fwd IAT Max", "Flow IAT Max"):
            if f in I:
                d = np.maximum(d, x[:, I[f]])
        x[:, I["Flow Duration"]] = d

    # 4b. Flow IAT Mean (Tier B) = duration / (n - 1), n = packets in both
    #     directions, must stay inside the FROZEN [Flow IAT Min, Flow IAT Max]
    #     (holds on 100% of 300k real rows). That is a window on duration:
    #         (n-1)*Min <= duration <= (n-1)*Max
    #     Duration must also cover Fwd IAT Total / Fwd IAT Max / Flow IAT Max
    #     (step 4). Flow IAT Max <= (n-1)*Max always, so cap the two Tier A
    #     IAT features at the window's top first; then the window and the
    #     coverage floor always intersect. Bounds are rounded inward (duration
    #     is an integer) with the same relative slack as schema._tol, because
    #     float32 storage moves Min/Max off their true integer values.
    if {"Flow Duration", "Flow IAT Min", "Flow IAT Max",
        "Total Fwd Packet", "Total Bwd packets"} <= set(I):
        tol = lambda v: 1e-4 * np.abs(v) + 1e-6
        gaps = x[:, I["Total Fwd Packet"]] + x[:, I["Total Bwd packets"]] - 1
        m = gaps >= 1
        lo_w = np.ceil(gaps * x[:, I["Flow IAT Min"]] - tol(gaps * x[:, I["Flow IAT Min"]]))
        hi_w = np.floor(gaps * x[:, I["Flow IAT Max"]] + tol(gaps * x[:, I["Flow IAT Max"]]))
        for f in ("Fwd IAT Total", "Fwd IAT Max"):
            if f in I:
                x[m, I[f]] = np.minimum(x[m, I[f]], hi_w[m])
        if {"Fwd IAT Min", "Fwd IAT Max"} <= set(I):
            x[m, I["Fwd IAT Min"]] = np.minimum(x[m, I["Fwd IAT Min"]], x[m, I["Fwd IAT Max"]])
        need = np.zeros_like(lo_w)
        for f in ("Fwd IAT Total", "Fwd IAT Max", "Flow IAT Max"):
            if f in I:
                need = np.maximum(need, np.ceil(x[:, I[f]] - tol(x[:, I[f]])))
        lo_d = np.minimum(np.maximum(lo_w, need), hi_w)   # never inverted
        d = x[:, I["Flow Duration"]]
        x[m, I["Flow Duration"]] = np.clip(d[m], lo_d[m], hi_w[m])

    # 5. Packets carrying data <= total packets
    if {"Fwd Act Data Pkts", "Total Fwd Packet"} <= set(I):
        x[:, I["Fwd Act Data Pkts"]] = np.minimum(
            x[:, I["Fwd Act Data Pkts"]], x[:, I["Total Fwd Packet"]])

    return x


def _repair_unsw(x, schema: Schema):
    """UNSW-NB15 repair: make the Tier A values a physically possible flow.

    1. at least as many source packets as were lost (sloss <= Spkts)
    2. source bytes between 28 and 1,504 per packet (clip the BYTE TOTAL,
       as for CICIDS2017)
    3. no handshake ACK delay without a SYN-ACK (ackdat = 0 when synack = 0)
    4. the flow lasts at least its TCP round trip (dur >= synack + ackdat)
    """
    x = np.array(x, dtype=np.float64, copy=True)
    I = schema.idx
    if {"Spkts", "sloss"} <= set(I):
        x[:, I["Spkts"]] = np.maximum(x[:, I["Spkts"]], np.ceil(x[:, I["sloss"]] - 1e-6))
    if {"sbytes", "Spkts"} <= set(I):
        n = x[:, I["Spkts"]]
        lo, hi = UNSW_SRC_BYTES_PER_PACKET
        sb = x[:, I["sbytes"]]
        x[:, I["sbytes"]] = np.where(n > 0, np.clip(sb, lo * n, hi * n), sb)
    if {"synack", "ackdat"} <= set(I):
        a = I["ackdat"]
        x[:, a] = np.where(x[:, I["synack"]] > 1e-7, x[:, a], 0.0)
    if {"dur", "synack", "ackdat"} <= set(I):
        d = I["dur"]
        x[:, d] = np.maximum(x[:, d], x[:, I["synack"]] + x[:, I["ackdat"]])
    return x


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------
def project_naive(x_adv, x_orig, schema: Schema, bounds: Bounds):
    """NAIVE attacker: writes Tier A and Tier B directly; Tier C frozen.

    This is the standard feature-space attack from the literature. It produces
    vectors where the derived features contradict their own inputs — e.g.
    Packet Length Variance no longer equals Packet Length Std squared. Such a
    flow cannot be produced by any packet capture. Sanitization repairs it into
    a valid flow, but the repaired flow often still evades (see sanitize()).
    """
    x_adv = np.atleast_2d(np.asarray(x_adv, dtype=np.float64))
    x_orig = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))

    m = schema.naive_mask()
    out = np.where(m[None, :], x_adv, x_orig)
    # Clip ONLY the columns the attacker wrote. Clipping frozen Tier C would
    # modify immutable features whenever a real test value sits outside the
    # training percentile — which validate() then correctly flags as illegal.
    out = np.where(m[None, :], bounds.clip(out), out)
    return enforce_types(out, schema)


def project_consistent(x_adv, x_orig, schema: Schema, bounds: Bounds):
    """REALISTIC attacker: writes Tier A only, recomputes Tier B, freezes C.

    MUST be called INSIDE the PGD iteration loop, not once at the end.
    Gradient steps taken against stale derived values point in the wrong
    direction, producing a weaker attack even though the final vector is
    valid — which would understate the realistic threat.

    Order matters:
      1. keep only Tier A changes
      2. clip to valid ranges
      3. enforce integrality
      4. repair inequalities  (may move Tier A again)
      5. recompute Tier B from the final Tier A values
    Recomputation is last so the derived values match what was actually kept.
    """
    x_adv = np.atleast_2d(np.asarray(x_adv, dtype=np.float64))
    x_orig = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))

    m = schema.mutable_mask()
    out = np.where(m[None, :], x_adv, x_orig)

    # Clipping and inequality repair fight each other: the clip can shrink
    # Flow Duration back below Flow IAT Max, undoing the repair that had just
    # widened it. Iterate to a fixed point instead of ordering them once.
    # Three passes is empirically enough; the loop exits early when stable.
    for _ in range(3):
        prev = out
        out = np.where(m[None, :], bounds.clip(out), out)
        out = enforce_types(out, schema)
        out = repair_inequalities(out, schema)
        if np.allclose(out, prev, rtol=0, atol=1e-9):
            break

    # Final pass: repair wins over the bound, and runs AFTER rounding.
    # enforce_types rounds the byte total, which can shift the recomputed
    # packet-length mean by up to half a unit and push it outside the frozen
    # [Min, Max]. Repairing after rounding removes that slip.
    out = enforce_types(out, schema)
    out = repair_inequalities(out, schema)
    out = recompute_derived(out, schema)
    out = recompute_scaled(out, x_orig, schema)
    return out


def sanitize(x, schema: Schema, bounds: Bounds, squeeze_bits=None):
    """DEFENDER's input sanitization: constraint projection + optional squeezing.

    Recomputes every Tier B feature from its inputs and clips to valid ranges.
    A naive adversarial vector loses its inconsistent derived values here; a
    consistent one is already a fixed point and passes through unchanged.

    Measured effect (MLP, attack_summary.json "defended" entries): this is not
    an effective defence. The repaired naive flows still evade on 46.9% (PGD,
    k=1.5) to 98.2% (PGD, no budget) of detected attacks, about the same as a
    consistent attack, and for JSMA at k=1.5 evasion rose (3.9% -> 19.9%).

    squeeze_bits: optional feature-squeezing (Xu et al. 2018) — quantise each
    feature to 2^bits levels within its range to remove small perturbations.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    keep = schema.mutable_mask() | schema.derived_mask()
    x = np.where(keep[None, :], bounds.clip(x), x)
    x = enforce_types(x, schema)
    x = repair_inequalities(x, schema)
    x = np.where(keep[None, :], bounds.clip(x), x)
    x = recompute_derived(x, schema)

    if squeeze_bits is not None:
        span = np.maximum(bounds.hi - bounds.lo, 1e-12)
        levels = 2 ** squeeze_bits - 1
        x = bounds.lo + np.rint((x - bounds.lo) / span * levels) / levels * span
        x = recompute_derived(x, schema)   # squeezing breaks the identities

    return x


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(x, x_orig, schema: Schema, bounds: Bounds,
             rtol=1e-4, atol=1e-6, verbose=False, budget=None):
    """Check that x is a legal perturbation of x_orig. Returns (mask, report).

    mask[i] is True if row i satisfies every constraint. The report gives the
    pass rate per check, so a failure tells you WHICH constraint broke rather
    than just that something did.

    budget: a RelativeBudget. When given, every Tier A feature must also be
    inside it (RelativeBudget.within). Without it the budget is not checked.

    Every adversarial sample must pass this before it is counted in an attack
    success rate. Counting invalid samples inflates ASR — that is precisely
    the overstatement this project exists to correct.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    x_orig = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))
    n = len(x)
    ok = np.ones(n, dtype=bool)
    report = {}

    # 1. immutable features untouched
    imm = ~schema.mutable_mask() & ~schema.derived_mask()
    same = np.isclose(x[:, imm], x_orig[:, imm], rtol=rtol, atol=atol).all(axis=1)
    report["immutable_unchanged"] = float(same.mean())
    ok &= same

    # 2. inside valid ranges — TIER A ONLY.
    #    Tier B is not chosen by the attacker: it is whatever the verified
    #    formula yields from the inputs, so a bound on it is meaningless
    #    (Down/Up Ratio legitimately reached 16.9 against a 99.9-percentile
    #    bound of 2.57). Tier C is frozen and inherits whatever the original
    #    flow had, which may itself sit outside the training percentile.
    #    Flow Duration is exempt from the UPPER bound: repair_inequalities
    #    may widen it so the flow stays physically possible (duration must
    #    cover its own IAT values). A long flow is real; an IAT longer than
    #    its flow is not. The lower bound still applies.
    EXEMPT_UPPER = _profile(schema).exempt_upper
    acols = schema.cols(schema.tier_a)
    lo_ok = (x[:, acols] >= bounds.lo[acols] - atol)
    hi_ok = (x[:, acols] <= bounds.hi[acols] + atol)
    for k, f in enumerate(schema.tier_a):
        if f in EXEMPT_UPPER:
            hi_ok[:, k] = True
    inr = (lo_ok & hi_ok).all(axis=1)
    report["within_bounds_tierA"] = float(inr.mean())
    ok &= inr

    # 3. Tier B consistent with its inputs
    recomp = recompute_derived(x, schema)
    dcols = schema.cols(schema.tier_b)
    cons = np.isclose(x[:, dcols], recomp[:, dcols], rtol=rtol, atol=atol).all(axis=1)
    #    ... and ratio-rule features consistent with the original flow
    if _profile(schema).scaled_derived:
        scl = recompute_scaled(x, x_orig, schema)
        cons &= np.isclose(x[:, dcols], scl[:, dcols], rtol=rtol, atol=atol).all(axis=1)
    report["derived_consistent"] = float(cons.mean())
    ok &= cons

    # 4. integrality
    icols = schema.cols([f for f in _profile(schema).integer if f in schema.idx])
    integral = np.isclose(x[:, icols], np.rint(x[:, icols]), atol=1e-6).all(axis=1)
    report["integral"] = float(integral.mean())
    ok &= integral

    # 5. inequalities
    col = {nm: x[:, i] for nm, i in schema.idx.items()}
    for label, feats, pred in _profile(schema).inequalities:
        if not set(feats) <= set(schema.idx):
            continue
        holds = np.asarray(pred(col), dtype=bool)
        report[f"ineq:{label}"] = float(holds.mean())
        ok &= holds

    # 6. inside the attacker's relative budget
    if budget is not None:
        inb = budget.within(x, x_orig, bounds)
        report["within_budget"] = float(inb.mean())
        ok &= inb

    report["ALL"] = float(ok.mean())

    if verbose:
        for k, v in report.items():
            flag = "OK  " if v > 0.999 else "FAIL"
            print(f"  {flag} {k:34s} {v:8.4%}")

    return ok, report


# ---------------------------------------------------------------------------
# Perturbation accounting
# ---------------------------------------------------------------------------
def perturbation_report(x_adv, x_orig, schema: Schema):
    """How much moved, and where. Report this alongside every ASR.

    An ASR without a perturbation budget is uninterpretable — an attack that
    doubles the flow duration is not the same threat as one that adds three
    bytes of padding.
    """
    x_adv = np.atleast_2d(np.asarray(x_adv, dtype=np.float64))
    x_orig = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))
    d = x_adv - x_orig
    changed = ~np.isclose(d, 0, atol=1e-9)

    per_feat = {}
    for f in schema.tier_a:
        j = schema.idx[f]
        frac = float(changed[:, j].mean())
        if frac > 0:
            rel = np.abs(d[:, j]) / np.maximum(np.abs(x_orig[:, j]), 1e-9)
            per_feat[f] = {
                "frac_rows_changed": frac,
                "median_abs_change": float(np.median(np.abs(d[changed[:, j], j]))),
                "median_rel_change": float(np.median(rel[changed[:, j]])),
            }

    return {
        "l0_median": float(np.median(changed.sum(axis=1))),
        "l0_max": int(changed.sum(axis=1).max()),
        "linf_median": float(np.median(np.abs(d).max(axis=1))),
        "per_feature": per_feat,
    }

# ===========================================================================
# Relative perturbation budget
# ===========================================================================
class RelativeBudget:
    """Caps each Tier A feature to a MULTIPLE of its own original value.

    WHY THIS EXISTS
    ---------------
    An L-infinity budget in MinMax-scaled space is meaningless for network
    flows, because feature ranges differ by orders of magnitude. Measured on
    a real PGD run with eps=0.1 (i.e. "10% of the range"):

        Total Fwd Packet        median relative change  2747x
        Fwd IAT Min             median relative change  3,000,000x
        Fwd Packet Length Min   median relative change  9e10

    An attacker permitted to send 2747 times more packets is not perturbing
    a flow, it is sending a different attack. Any ASR measured under that
    budget describes the budget, not the model.

    This class expresses the budget the way an operator would: each mutable
    quantity may be scaled by at most `k`. Doubling your packet count or your
    padding is cheap; multiplying it by a thousand is not.

    Parameters
    ----------
    k     : multiplier. 2.0 means "at most double, at least half".
    floor : additive slack for features whose original value is 0, since a
            multiplicative bound around 0 is degenerate. Expressed in units
            of the feature's training-range width.
    """

    def __init__(self, schema: Schema, k=2.0, floor=0.0):
        # floor is now a fraction of the training RANGE and defaults to ZERO.
        # An earlier default of 0.01 made the cap non-binding: 1% of the
        # Flow Duration range is 1.2 MILLION microseconds, which swamps any
        # multiplicative limit. ASR then barely moved between k=1.5 and
        # unlimited, because the additive slack was doing all the work.
        # Features whose original value is 0 get one unit of absolute slack
        # instead (one packet, one byte, one microsecond), which is the
        # smallest meaningful change and is scale-free.
        self.schema = schema
        self.k = float(k)
        self.floor = float(floor)

    def clamp(self, x_adv, x_orig, bounds: Bounds):
        """Pull every Tier A column back inside [orig/k, orig*k]."""
        out = np.array(x_adv, dtype=np.float64, copy=True)
        width = np.maximum(bounds.hi - bounds.lo, 1e-12)
        unit = _profile(self.schema).budget_unit

        for f in self.schema.tier_a:
            j = self.schema.idx[f]
            o = x_orig[:, j]
            # One unit of absolute slack, so a feature sitting at exactly 0
            # is not frozen forever by a multiplicative bound. Plus the
            # optional range-relative floor, which defaults to 0. The unit is
            # the profile's (UNSW-NB15: 1 microsecond for durations in seconds).
            slack = unit.get(f, 1.0) + self.floor * width[j]
            lo = np.minimum(o / self.k, o) - slack
            hi = np.maximum(o * self.k, o) + slack
            # negative originals would invert the interval; order defensively
            lo_, hi_ = np.minimum(lo, hi), np.maximum(lo, hi)
            out[:, j] = np.clip(out[:, j], lo_, hi_)

        return out

    def within(self, x_adv, x_orig, bounds: Bounds, rtol=1e-6, atol=1e-9):
        """Rows whose every Tier A feature is inside the budget.

        A value is inside if clamp() leaves it where it is, so a subclass
        that narrows clamp() (an increase-only attacker, say) is checked
        against its own rule. Integer features may sit half a unit outside:
        clamp() allows one unit of slack and enforce_types() then rounds, so
        a value at the limit can round 0.5 past it. The tolerance absorbs the
        scaled/raw round trip.

        Needed because clamping is not the last step of a projection: the
        repair that follows can move a feature well past its limit (CICIDS2017:
        adding packets forces Flow Duration up so Flow IAT Mean stays inside
        the frozen Min/Max; UNSW-NB15: fewer packets cap the byte total).
        """
        x_adv = np.atleast_2d(np.asarray(x_adv, dtype=np.float64))
        x_orig = np.atleast_2d(np.asarray(x_orig, dtype=np.float64))
        cols = self.schema.cols(self.schema.tier_a)
        a = x_adv[:, cols]
        moved = np.abs(self.clamp(x_adv, x_orig, bounds)[:, cols] - a)
        integer = set(_profile(self.schema).integer)
        allow = np.array([0.5 if f in integer else 0.0 for f in self.schema.tier_a])
        return (moved <= allow + atol + rtol * np.abs(a)).all(axis=1)

    def report(self, x_adv, x_orig):
        """Realised multiplier per Tier A feature. Put this in the thesis."""
        rep = {}
        for f in self.schema.tier_a:
            j = self.schema.idx[f]
            o, a = x_orig[:, j], x_adv[:, j]
            m = np.abs(o) > 1e-9
            if m.sum() == 0:
                continue
            ratio = np.abs(a[m]) / np.abs(o[m])
            rep[f] = {
                "median_multiplier": float(np.median(ratio)),
                "p95_multiplier": float(np.percentile(ratio, 95)),
                "max_multiplier": float(ratio.max()),
            }
        return rep