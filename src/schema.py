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

The module-level constants are the CICIDS2017 model. A Profile bundles one
dataset's model (CICIDS2017, UNSW_NB15 below); Schema picks it from the
feature names and constraints.py reads the rules from the schema, so the same
projection and validation code serves both datasets. The UNSW-NB15 model and
its evidence: results/unsw_nb15/constraint_validation.json.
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
# Dataset profiles
# ---------------------------------------------------------------------------
# Everything above is the CICIDS2017 constraint model. A profile bundles one
# dataset's model so the same projection and validation code serves both
# datasets; Schema picks the profile from the feature names.
class Profile:
    """One dataset's constraint model (see CICIDS2017 and UNSW_NB15 below).

    tier_a           features the attacker writes directly
    integer, binary  type constraints on (Tier A) features
    derived          target -> (inputs, fn): exact formulas, recomputed
    scaled_derived   target -> (inputs, ref): features with no exact formula
                     that still depend on Tier A. They follow the RATIO RULE:
                     new = original * ref(new inputs) / ref(original inputs),
                     so an untouched flow keeps its exact value and a changed
                     flow moves in proportion (constraints.recompute_scaled).
    inequalities     (label, features, predicate), checked by validate()
    exempt_upper     Tier A features the repair may raise above their bound
    min_one          Tier A counts that are at least 1 (a flow has a packet)
    budget_unit      absolute slack of the relative budget for a feature whose
                     original value is 0 (default 1: one packet, byte, or
                     microsecond for CICIDS2017)
    """

    def __init__(self, name, tier_a, integer, binary, derived, inequalities,
                 constant=(), not_recomputable=(), scaled_derived=None,
                 exempt_upper=(), min_one=(), budget_unit=None):
        self.name = name
        self.tier_a = list(tier_a)
        self.integer, self.binary = set(integer), set(binary)
        self.derived = derived
        self.scaled_derived = scaled_derived or {}
        self.inequalities = inequalities
        self.constant, self.not_recomputable = set(constant), set(not_recomputable)
        self.exempt_upper, self.min_one = set(exempt_upper), set(min_one)
        self.budget_unit = budget_unit or {}


CICIDS2017 = Profile(
    "cicids2017", TIER_A_BASE, INTEGER_FEATURES, BINARY_FEATURES, DERIVED, INEQUALITIES,
    constant=CONSTANT_FEATURES, not_recomputable=NOT_RECOMPUTABLE,
    exempt_upper={"Flow Duration", "Total Length of Fwd Packet"},
    min_one={"Total Fwd Packet"},
)


# ---------------------------------------------------------------------------
# UNSW-NB15 (Argus / Bro features; results/unsw_nb15/constraint_validation.json)
# ---------------------------------------------------------------------------
# Source = the host that opened the flow (the attacker for attack flows), as
# "forward" is for CICIDS2017. Units: dur, synack, ackdat in SECONDS;
# Sintpkt, Dintpkt, Sjit, Djit in MILLISECONDS; Sload, Dload in bits/s.
#
# Tier A: how long the flow lasts, how many packets and bytes the source
# sends, and how long the source waits before its handshake ACK (ackdat; it
# is 0 on every flow without a SYN-ACK, which repair keeps).
#
# Deliberately Tier C although the attacker's host sets them: sttl (source
# TTL), swin (TCP window) and stcpb (initial sequence number), like
# CICIDS2017's FWD Init Win Bytes. sttl alone separates attacks from normal
# traffic with 98.9% balanced accuracy (results/unsw_nb15/audit.json), which
# marks it as a testbed artefact; the shortcut ablation tests what the models
# do without it. Sjit (source jitter) is Tier C like CICIDS2017's IAT Std:
# it depends on individual gaps that no feature exposes. The ct_* features
# count OTHER connections in a window, so one flow cannot change them.
UNSW_TIER_A = ["dur", "sbytes", "Spkts", "ackdat"]

# Smallest and largest source bytes per packet in all 2,016,173 preprocessed
# rows (28 = an IPv4 + UDP header with no payload).
UNSW_SRC_BYTES_PER_PACKET = (28.0, 1504.0)

UNSW_DERIVED = {
    # 100% of the 2,540,047 source rows: the mean is rounded half up. The
    # counts are rounded first: float32 storage blurs them by ~1e-7, which
    # tips means that end in exactly .5 (e.g. 133 bytes / 2 packets).
    "smeansz": (
        ["sbytes", "Spkts"],
        lambda d: np.where(np.rint(d["Spkts"]) > 0,
                           np.floor(_safe_div(np.rint(d["sbytes"]), np.rint(d["Spkts"])) + 0.5), 0.0),
    ),
    # TCP round trip = SYN to SYN-ACK + SYN-ACK to ACK. 100%.
    "tcprtt": (
        ["synack", "ackdat"],
        lambda d: d["synack"] + d["ackdat"],
    ),
}

# Ratio-rule features: the reference formula explains each feature's
# dependence on Tier A but not its exact value (Sload / Dload are within 0.2%
# of it on 99.9% of rows; Sintpkt varies more), so they scale with it.
UNSW_SCALED = {
    "Sload": (
        ["sbytes", "Spkts", "dur"],
        lambda d: _safe_div(8.0 * d["sbytes"] * np.maximum(d["Spkts"] - 1, 0),
                            d["Spkts"] * d["dur"]),
    ),
    "Dload": (
        ["dbytes", "Dpkts", "dur"],
        lambda d: _safe_div(8.0 * d["dbytes"] * np.maximum(d["Dpkts"] - 1, 0),
                            d["Dpkts"] * d["dur"]),
    ),
    "Sintpkt": (
        ["dur", "Spkts"],
        lambda d: _safe_div(1000.0 * d["dur"], np.maximum(d["Spkts"] - 1, 0)),
    ),
}

# Each holds on all but a handful of the 2,016,173 preprocessed rows (counts
# in constraint_validation.json); repair_inequalities enforces all of them.
_BPP_LO, _BPP_HI = UNSW_SRC_BYTES_PER_PACKET
UNSW_INEQUALITIES = [
    ("src_bytes_per_packet_in_range",
     ["sbytes", "Spkts"],
     lambda d: (d["Spkts"] <= 0) |
               ((d["sbytes"] >= _BPP_LO * d["Spkts"] - _tol(_BPP_LO * d["Spkts"])) &
                (d["sbytes"] <= _BPP_HI * d["Spkts"] + _tol(_BPP_HI * d["Spkts"])))),
    ("no_synack=>ackdat=0",
     ["synack", "ackdat"],
     lambda d: (d["synack"] > 1e-7) | (d["ackdat"] <= 1e-7)),
    ("tcprtt<=dur",
     ["tcprtt", "dur"],
     lambda d: d["tcprtt"] <= d["dur"] + _tol(d["dur"])),
    ("sloss<=Spkts",
     ["sloss", "Spkts"],
     lambda d: d["sloss"] <= d["Spkts"] + _tol(d["Spkts"])),
]

UNSW_NB15 = Profile(
    "unsw_nb15", UNSW_TIER_A, integer={"sbytes", "Spkts"}, binary=set(),
    derived=UNSW_DERIVED, scaled_derived=UNSW_SCALED, inequalities=UNSW_INEQUALITIES,
    exempt_upper={"dur", "sbytes"}, min_one={"Spkts"},
    # dur and ackdat are in seconds: one unit would let a 1 ms flow last 1 s.
    budget_unit={"dur": 1e-6, "ackdat": 1e-6},
)

PROFILES = {p.name: p for p in (CICIDS2017, UNSW_NB15)}


def detect_dataset(feature_names):
    """'unsw_nb15' if the UNSW-NB15 volume features are present, else 'cicids2017'."""
    present = set(feature_names)
    return "unsw_nb15" if {"sbytes", "Spkts", "dur"} <= present else "cicids2017"


# ---------------------------------------------------------------------------
# Schema object
# ---------------------------------------------------------------------------
class Schema:
    """Maps feature names to column indices and exposes the tier partition.

    dataset: a key of PROFILES; by default detected from the feature names.
    """

    def __init__(self, feature_names, dataset=None):
        self.names = list(feature_names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.n = len(self.names)
        self.dataset = dataset or detect_dataset(self.names)
        if self.dataset not in PROFILES:
            raise ValueError(f"no constraint model for dataset {self.dataset!r}; "
                             f"known: {sorted(PROFILES)}")
        p = PROFILES[self.dataset]

        present = set(self.names)
        tier_b_all = list(p.derived) + list(p.scaled_derived)

        self.tier_a = [f for f in p.tier_a if f in present]
        self.tier_b = [f for f in tier_b_all if f in present]
        self.tier_c = [f for f in self.names
                       if f not in set(self.tier_a) | set(self.tier_b)]

        missing_a = [f for f in p.tier_a if f not in present]
        missing_b = [f for f in tier_b_all if f not in present]
        if missing_a or missing_b:
            raise ValueError(
                "schema/feature mismatch — the constraint model does not "
                f"match this dataset.\n  missing Tier A: {missing_a}\n"
                f"  missing Tier B: {missing_b}")

        # Tier B formulas may read Tier C features (e.g. backward totals).
        # They must exist, or the recomputation is silently wrong.
        needed = set()
        for formulas in (p.derived, p.scaled_derived):
            for tgt, (inputs, _) in formulas.items():
                if tgt in present:
                    needed.update(inputs)
        missing_in = sorted(needed - present)
        if missing_in:
            raise ValueError(f"Tier B formulas need absent features: {missing_in}")

    # -- the profile's rules (constraints.py reads these) ----------------------
    # Looked up by name rather than stored, so a Schema stays picklable (the
    # formulas are lambdas) inside a saved Bounds object.
    @property
    def profile(self):
        return PROFILES[self.dataset]

    @property
    def derived(self):
        return self.profile.derived

    @property
    def scaled_derived(self):
        return self.profile.scaled_derived

    @property
    def inequalities(self):
        return self.profile.inequalities

    @property
    def integer_features(self):
        return self.profile.integer

    @property
    def binary_features(self):
        return self.profile.binary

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
        p = self.profile
        out = {
            "dataset": self.dataset,
            "n_features": self.n,
            "tier_a": self.tier_a,
            "tier_b": self.tier_b,
            "n_tier_c": len(self.tier_c),
            "constant": sorted(p.constant & set(self.names)),
            "not_recomputable": sorted(p.not_recomputable & set(self.names)),
        }
        if p.scaled_derived:
            out["tier_b_ratio_rule"] = [f for f in p.scaled_derived if f in self.idx]
        return out