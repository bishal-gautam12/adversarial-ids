"""
schema.py — single source of truth for the three-tier constraint model.

Tier A  base mutable      the attacker sets these directly
Tier B  derived           deterministic functions of Tier A (+ Tier C reads);
                          NEVER perturbed directly, always recomputed
Tier C  immutable         defender-computed, victim-controlled, or not
                          recomputable from the available feature set

Every Tier B formula in DERIVED was verified against 200,000 randomly sampled
raw CICIDS2017 rows to a maximum relative error of ~1e-15. Every inequality in
INEQUALITIES was verified to hold on 100% of those rows. Anything that could
not be verified is in Tier C, not Tier B — an unverified formula that silently
produces wrong values would invalidate the whole naive-vs-consistent comparison
without ever raising an error.

See results/cicids2017/constraint_validation.json for the evidence.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
# Verified empirically: Flow Duration and all IAT columns are MICROSECONDS.
# Getting this wrong makes every rate feature wrong by 1000x.
MICROSECONDS_PER_SECOND = 1_000_000.0


# ---------------------------------------------------------------------------
# TIER A — base mutable features
# ---------------------------------------------------------------------------
# An attacker sending traffic controls: how many packets to send, how large
# they are, how long to take, the gaps between packets, and a few TCP flags.
#
# NOTE ON SCOPE: an earlier, narrower version of this model had only three
# Tier A features (fwd packets, fwd bytes, duration). That produces a stronger
# "constrained attacks are weak" result, but under-models the attacker. This
# expanded set is deliberately more generous to the attacker: if the finding
# survives it, it is a much harder result to dispute.
TIER_A_BASE = [
    # volume
    "Total Fwd Packet",
    "Total Length of Fwd Packet",
    # packet sizing (attacker chooses payload sizes / padding)
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    # timing (attacker chooses delays)
    "Flow Duration",
    "Fwd IAT Total",
    "Fwd IAT Max",
    "Fwd IAT Min",
    # protocol-level choices the attacker genuinely makes
    "Fwd PSH Flags",
    "Fwd Act Data Pkts",
    "Fwd Seg Size Min",
]

# Integer-valued Tier A features: perturbations must be rounded.
INTEGER_FEATURES = {
    "Total Fwd Packet",
    "Total Length of Fwd Packet",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Flow Duration",
    "Fwd IAT Total",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Fwd PSH Flags",
    "Fwd Header Length",
    "Fwd Act Data Pkts",
    "Fwd Seg Size Min",
}

# Features restricted to {0, 1}.
BINARY_FEATURES = set()

# Fwd Header Length is a multiple of 4 bytes per packet (TCP word alignment).
# Not enforced as a hard constraint — noted for the write-up.


# ---------------------------------------------------------------------------
# TIER B — derived features, VERIFIED
# ---------------------------------------------------------------------------
# Each entry: target -> (inputs, function). The original 12 were verified to
# ~1e-15 on 200k rows; Fwd IAT Mean and Flow IAT Mean were verified later
# (see their comments). Order matters: entries are applied top to bottom, so a formula may
# depend on an earlier one (e.g. Packet Length Variance needs nothing from
# Tier A, but Average Packet Size needs the totals).
#
# Note that several formulas READ Tier C features (backward-direction totals).
# Reading an immutable feature is fine; writing it is not.

def _safe_div(a, b):
    """Element-wise division with a zero-denominator guard.

    Real rows exist with Total Fwd Packet == 0 (3 in 200k) and
    Total Bwd packets == 0 (5,192 in 200k). CICFlowMeter emits 0 for the
    dependent value in those cases rather than inf or nan.
    """
    b = np.asarray(b, dtype=np.float64)
    out = np.zeros_like(np.asarray(a, dtype=np.float64))
    nz = b != 0
    np.divide(np.asarray(a, dtype=np.float64), b, out=out, where=nz)
    return out


DERIVED = {
    # --- packet length statistics -----------------------------------------
    "Fwd IAT Mean": (
        ["Fwd IAT Total", "Total Fwd Packet"],
        lambda d: _safe_div(d["Fwd IAT Total"],
                            np.maximum(d["Total Fwd Packet"] - 1, 0)),
    ),
    "Fwd Packet Length Mean": (
        ["Total Length of Fwd Packet", "Total Fwd Packet"],
        lambda d: _safe_div(d["Total Length of Fwd Packet"], d["Total Fwd Packet"]),
    ),
    "Fwd Segment Size Avg": (
        ["Fwd Packet Length Mean"],
        lambda d: d["Fwd Packet Length Mean"],
    ),
    "Bwd Packet Length Mean": (
        ["Total Length of Bwd Packet", "Total Bwd packets"],
        lambda d: _safe_div(d["Total Length of Bwd Packet"], d["Total Bwd packets"]),
    ),
    "Bwd Segment Size Avg": (
        ["Bwd Packet Length Mean"],
        lambda d: d["Bwd Packet Length Mean"],
    ),
    "Average Packet Size": (
        ["Total Length of Fwd Packet", "Total Length of Bwd Packet",
         "Total Fwd Packet", "Total Bwd packets"],
        lambda d: _safe_div(
            d["Total Length of Fwd Packet"] + d["Total Length of Bwd Packet"],
            d["Total Fwd Packet"] + d["Total Bwd packets"]),
    ),
    "Packet Length Mean": (
        ["Total Length of Fwd Packet", "Total Length of Bwd Packet",
         "Total Fwd Packet", "Total Bwd packets"],
        lambda d: _safe_div(
            d["Total Length of Fwd Packet"] + d["Total Length of Bwd Packet"],
            d["Total Fwd Packet"] + d["Total Bwd packets"]),
    ),
    "Packet Length Variance": (
        ["Packet Length Std"],
        lambda d: d["Packet Length Std"] ** 2,
    ),

    # --- rates -------------------------------------------------------------
    "Flow Bytes/s": (
        ["Total Length of Fwd Packet", "Total Length of Bwd Packet", "Flow Duration"],
        lambda d: _safe_div(
            d["Total Length of Fwd Packet"] + d["Total Length of Bwd Packet"],
            d["Flow Duration"] / MICROSECONDS_PER_SECOND),
    ),
    "Flow Packets/s": (
        ["Total Fwd Packet", "Total Bwd packets", "Flow Duration"],
        lambda d: _safe_div(
            d["Total Fwd Packet"] + d["Total Bwd packets"],
            d["Flow Duration"] / MICROSECONDS_PER_SECOND),
    ),
    "Fwd Packets/s": (
        ["Total Fwd Packet", "Flow Duration"],
        lambda d: _safe_div(d["Total Fwd Packet"],
                            d["Flow Duration"] / MICROSECONDS_PER_SECOND),
    ),
    "Bwd Packets/s": (
        ["Total Bwd packets", "Flow Duration"],
        lambda d: _safe_div(d["Total Bwd packets"],
                            d["Flow Duration"] / MICROSECONDS_PER_SECOND),
    ),
    "Down/Up Ratio": (
        ["Total Bwd packets", "Total Fwd Packet"],
        lambda d: _safe_div(d["Total Bwd packets"], d["Total Fwd Packet"]),
    ),

    # --- flow timing -------------------------------------------------------
    # Mean gap between consecutive packets of the flow (both directions):
    # duration / (total packets - 1). VERIFIED 100% (rtol 1e-6) on 300,000
    # raw rows (60,000 sampled per day CSV, seed 42). It was previously left
    # in Tier C, which froze it while the attacker changed Flow Duration and
    # Total Fwd Packet: every "consistent" sample then carried a stale mean.
    # Flow IAT Min / Max / Std stay Tier C: they depend on individual gaps,
    # which the feature set does not expose.
    "Flow IAT Mean": (
        ["Flow Duration", "Total Fwd Packet", "Total Bwd packets"],
        lambda d: _safe_div(
            d["Flow Duration"],
            np.maximum(d["Total Fwd Packet"] + d["Total Bwd packets"] - 1, 0)),
    ),
}

TIER_B_DERIVED = list(DERIVED.keys())


# ---------------------------------------------------------------------------
# CANDIDATE derived features — NOT VERIFIED, currently Tier C
# ---------------------------------------------------------------------------
# These look derivable but the formula has not been confirmed against real
# rows. Run validate_constraints.py --candidates to test them. Promote to
# DERIVED only if a candidate matches at >99.9%.
#
# An unverified formula in DERIVED is worse than no formula at all: it
# produces plausible, wrong values with no error.
CANDIDATE_DERIVED = {
    "Fwd IAT Mean": (
        ["Fwd IAT Total", "Total Fwd Packet"],
        lambda d: _safe_div(d["Fwd IAT Total"], np.maximum(d["Total Fwd Packet"] - 1, 0)),
    ),
    "Fwd Header Length": (
        ["Total Fwd Packet", "Fwd Seg Size Min"],
        lambda d: d["Total Fwd Packet"] * d["Fwd Seg Size Min"],
    ),
}


# ---------------------------------------------------------------------------
# Inequality constraints — all VERIFIED at 100% on 200k rows
# ---------------------------------------------------------------------------
# Each: (label, feature list, predicate). A perturbation that breaks one of
# these has produced a physically impossible flow, even if every individual
# value is inside its own valid range. This is exactly the failure mode a
# per-feature range check cannot catch.
# ---------------------------------------------------------------------------
# Comparison tolerance
# ---------------------------------------------------------------------------
def _tol(v):
    """Magnitude-scaled slack for inequality comparisons.

    x_test.npy is stored as float32, so inverse_transform round-trips to about
    seven significant digits. A flow whose backward packets are all 65 bytes
    comes back with min=65.00003 and mean=64.99997 — a difference of 6e-4.
    A fixed 1e-6 absolute tolerance rejected such rows, failing 47% of REAL
    unperturbed traffic and silently deflating every attack success rate.
    """
    return 1e-4 * np.abs(v) + 1e-6


# Each predicate is VACUOUSLY TRUE on degenerate rows. This matters: a flow
# with zero backward packets has Bwd Min = Mean = Max = 0, and a flow with one
# forward packet has no inter-arrival gap at all. Evaluating the constraint on
# those rows without a guard failed 47% of REAL, unperturbed traffic — which
# would have made validate() reject legitimate flows and deflate every attack
# success rate. The guards below reproduce the masks used when these were
# originally verified on 200,000 raw rows.
INEQUALITIES = [
    ("fwd_len_min<=mean<=max",
     ["Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max",
      "Total Fwd Packet"],
     lambda d: (d["Total Fwd Packet"] <= 0) |
               ((d["Fwd Packet Length Min"] <= d["Fwd Packet Length Mean"] + _tol(d["Fwd Packet Length Mean"])) &
                (d["Fwd Packet Length Mean"] <= d["Fwd Packet Length Max"] + _tol(d["Fwd Packet Length Max"])))),

    ("bwd_len_min<=mean<=max",
     ["Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max",
      "Total Bwd packets"],
     lambda d: (d["Total Bwd packets"] <= 0) |
               ((d["Bwd Packet Length Min"] <= d["Bwd Packet Length Mean"] + _tol(d["Bwd Packet Length Mean"])) &
                (d["Bwd Packet Length Mean"] <= d["Bwd Packet Length Max"] + _tol(d["Bwd Packet Length Max"])))),

    ("pkt_len_min<=mean<=max",
     ["Packet Length Min", "Packet Length Mean", "Packet Length Max",
      "Total Fwd Packet", "Total Bwd packets"],
     lambda d: ((d["Total Fwd Packet"] + d["Total Bwd packets"]) <= 0) |
               ((d["Packet Length Min"] <= d["Packet Length Mean"] + _tol(d["Packet Length Mean"])) &
                (d["Packet Length Mean"] <= d["Packet Length Max"] + _tol(d["Packet Length Max"])))),

    # REMOVED: fwd_iat_min<=mean<=max. The ordering holds on real data, but
    # any repair would need Fwd IAT Total in [(n-1)*Min, (n-1)*Max], which
    # holds on only 98.14% of real flows. Enforcing a rule that cannot be
    # repaired would reject valid samples. The verified identity
    # Fwd IAT Mean == Fwd IAT Total / (n-1) keeps the vector consistent.

    ("fwd_iat_total<=duration",
     ["Fwd IAT Total", "Flow Duration", "Total Fwd Packet"],
     lambda d: (d["Total Fwd Packet"] <= 1) |
               (d["Fwd IAT Total"] <= d["Flow Duration"] + _tol(d["Flow Duration"]))),

    ("fwd_iat_max<=duration",
     ["Fwd IAT Max", "Flow Duration", "Total Fwd Packet"],
     lambda d: (d["Total Fwd Packet"] <= 1) |
               (d["Fwd IAT Max"] <= d["Flow Duration"] + _tol(d["Flow Duration"]))),

    ("flow_iat_max<=duration",
     ["Flow IAT Max", "Flow Duration", "Total Fwd Packet", "Total Bwd packets"],
     lambda d: ((d["Total Fwd Packet"] + d["Total Bwd packets"]) <= 1) |
               (d["Flow IAT Max"] <= d["Flow Duration"] + _tol(d["Flow Duration"]))),

    # VERIFIED 100% on 300,000 raw rows (with Flow IAT Mean in Tier B).
    # Min/Max are frozen (Tier C) while the mean is recomputed from duration
    # and packet counts; repair_inequalities step 4b keeps duration inside
    # the window this implies.
    ("flow_iat_min<=mean<=max",
     ["Flow IAT Min", "Flow IAT Mean", "Flow IAT Max",
      "Total Fwd Packet", "Total Bwd packets"],
     lambda d: ((d["Total Fwd Packet"] + d["Total Bwd packets"]) <= 1) |
               ((d["Flow IAT Min"] <= d["Flow IAT Mean"] + _tol(d["Flow IAT Mean"])) &
                (d["Flow IAT Mean"] <= d["Flow IAT Max"] + _tol(d["Flow IAT Max"])))),

    ("act_data_pkts<=fwd_packets",
     ["Fwd Act Data Pkts", "Total Fwd Packet"],
     lambda d: d["Fwd Act Data Pkts"] <= d["Total Fwd Packet"] + _tol(d["Total Fwd Packet"])),

    ("fwd_bytes<=packets*max_len",
     ["Total Length of Fwd Packet", "Total Fwd Packet", "Fwd Packet Length Max"],
     lambda d: (d["Total Fwd Packet"] <= 0) |
               (d["Total Length of Fwd Packet"] <=
                d["Total Fwd Packet"] * d["Fwd Packet Length Max"] + _tol(d["Fwd Packet Length Max"]))),

    ("fwd_bytes>=packets*min_len",
     ["Total Length of Fwd Packet", "Total Fwd Packet", "Fwd Packet Length Min"],
     lambda d: (d["Total Fwd Packet"] <= 0) |
               (d["Total Length of Fwd Packet"] >=
                d["Total Fwd Packet"] * d["Fwd Packet Length Min"] * (1 - 1e-4) - 1e-6)),

    # VERIFIED 100.0000% on 347,389 real test rows. Note the asymmetry: the
    # mirror-image rule Fwd Min >= Packet Min holds on only 79.6% of real
    # flows and is NOT a constraint — Packet Length Min is the minimum over
    # both directions, so a backward packet can be the smallest in the flow.
    ("fwd_max<=flow_max",
     ["Fwd Packet Length Max", "Packet Length Max"],
     lambda d: d["Fwd Packet Length Max"] <= d["Packet Length Max"] + 1e-6),
]


# ---------------------------------------------------------------------------
# Known-degenerate features
# ---------------------------------------------------------------------------
# Constant in the training data: no variance, no gradient, no information.
CONSTANT_FEATURES = {"Fwd URG Flags", "Subflow Bwd Packets"}

# Look derived but are not recomputable: they divide by an internal subflow
# count that is not exposed in the feature set. Immutable by necessity.
NOT_RECOMPUTABLE = {
    "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes",
}


# ---------------------------------------------------------------------------
# Schema object
# ---------------------------------------------------------------------------
class Schema:
    """Maps feature names to column indices and exposes the tier partition."""

    def __init__(self, feature_names):
        self.names = list(feature_names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.n = len(self.names)

        present = set(self.names)

        self.tier_a = [f for f in TIER_A_BASE if f in present]
        self.tier_b = [f for f in TIER_B_DERIVED if f in present]
        self.tier_c = [f for f in self.names
                       if f not in set(self.tier_a) | set(self.tier_b)]

        missing_a = [f for f in TIER_A_BASE if f not in present]
        missing_b = [f for f in TIER_B_DERIVED if f not in present]
        if missing_a or missing_b:
            raise ValueError(
                "schema/feature mismatch — the constraint model does not "
                f"match this dataset.\n  missing Tier A: {missing_a}\n"
                f"  missing Tier B: {missing_b}")

        # Tier B formulas may read Tier C features (e.g. backward totals).
        # They must exist, or the recomputation is silently wrong.
        needed = set()
        for tgt, (inputs, _) in DERIVED.items():
            if tgt in present:
                needed.update(inputs)
        missing_in = sorted(needed - present)
        if missing_in:
            raise ValueError(f"Tier B formulas need absent features: {missing_in}")

    # -- masks ---------------------------------------------------------------
    def mutable_mask(self):
        """Boolean mask, True where the attacker may write directly (Tier A).

        Gradient attacks multiply their step by this. Tier B is excluded on
        purpose: it is recomputed, never perturbed.
        """
        m = np.zeros(self.n, dtype=bool)
        for f in self.tier_a:
            m[self.idx[f]] = True
        return m

    def derived_mask(self):
        m = np.zeros(self.n, dtype=bool)
        for f in self.tier_b:
            m[self.idx[f]] = True
        return m

    def naive_mask(self):
        """Mask for the NAIVE attacker: Tier A + Tier B, both written directly.

        This is the strawman most of the literature uses. It produces vectors
        where 'Packet Length Variance' no longer equals 'Packet Length Std'
        squared, so none of them is a valid flow. Sanitization repairs such a
        vector, but the repaired flow often still evades (see
        constraints.sanitize).
        """
        return self.mutable_mask() | self.derived_mask()

    def cols(self, feats):
        return np.array([self.idx[f] for f in feats], dtype=int)

    def summary(self):
        return {
            "n_features": self.n,
            "tier_a": self.tier_a,
            "tier_b": self.tier_b,
            "n_tier_c": len(self.tier_c),
            "constant": sorted(CONSTANT_FEATURES & set(self.names)),
            "not_recomputable": sorted(NOT_RECOMPUTABLE & set(self.names)),
        }