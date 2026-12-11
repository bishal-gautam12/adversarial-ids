"""
attacks.py — constrained adversarial evasion attacks against the IDS models.

DESIGN NOTE (read this before changing anything)
------------------------------------------------
Gradients are computed in SCALED space, because that is the space the MLP was
trained in. Constraints are enforced in RAW space, because every identity in
schema.DERIVED was verified on raw CICFlowMeter values and none of them hold
after MinMax scaling. Each iteration therefore does:

    scaled step -> inverse_transform -> project -> transform -> clip[0,1]

The round-trip was measured at 1.1e-16 error, so the conversion is lossless
for these purposes. It is, however, the expensive part of the loop.

WHY PGD IS HAND-ROLLED
----------------------
ART's ProjectedGradientDescent DOES project onto the epsilon-ball and clip to
clip_values at every iteration — the common claim that it is "post-hoc only"
is wrong. What it has no hook for is recomputing DERIVED features between
steps. Our constraint model requires 13 features to be recomputed from their
inputs after every perturbation. A gradient computed at a point where
Flow Bytes/s contradicts its own inputs points toward a vector that cannot
exist, so the projection has to live inside the loop.

That is the only reason for the custom implementation, and it is a necessity
argument, not a preference. `validate_against_art()` at the bottom of this
file discharges the obligation that creates: with constraints disabled, this
implementation must reproduce ART's attack success rate. If it does not, the
loop has a bug and every downstream number is wrong.

ART is still used for the gradient-free black-box attacks, where the
projection is applied per-query inside the model wrapper.

THE HEADLINE COMPARISON
-----------------------
Every attack is run in two modes:

    naive       perturbs Tier A AND Tier B directly (the literature standard).
                Produces internally inconsistent flows: high raw evasion,
                but no sample is a valid flow.
    consistent  perturbs Tier A only, recomputes Tier B every step.
                Produces deployable flows and is a fixed point of sanitize().

The original hypothesis was that sanitization would push naive ASR to near
zero. The results do not support it: sanitized naive flows still evade about
as often as consistent ones (PGD at k=1.5: 46.9% vs 47.5%). The finding is
that valid, constraint-respecting attacks still evade at high rates, not
that sanitization separates naive from consistent attacks.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from .schema import Schema
from .constraints import (
    Bounds, project_naive, project_consistent, sanitize, validate,
    perturbation_report,
)


# ===========================================================================
# Space conversion
# ===========================================================================
class Space:
    """Converts between the scaled space the model sees and the raw space
    the constraint model operates in.

    Kept as one object so no call site can accidentally use a different
    scaler, which would silently corrupt every projection.
    """

    def __init__(self, scaler, clip_scaled=True):
        self.scaler = scaler
        self.clip_scaled = clip_scaled

    def to_raw(self, x_scaled):
        return self.scaler.inverse_transform(
            np.asarray(x_scaled, dtype=np.float64))

    def to_scaled(self, x_raw):
        # NO CLIPPING. preprocess.py clipped x_test into [0,1] once, at build
        # time, and the scaler was fitted on train. Clipping again here is
        # lossy: 6.3% of projected rows exceeded 1.0, and truncating them made
        # to_raw(to_scaled(x)) != x, which broke every validity check
        # downstream. Bounds already constrain the physically meaningful
        # range; the MLP handles inputs outside [0,1] without difficulty.
        return self.scaler.transform(np.asarray(x_raw, dtype=np.float64))


BISECT_STEPS = 10   # halvings of the segment; 2^-10 of the step is left unused


def make_projector(mode, schema: Schema, bounds: Bounds, space: Space,
                   budget=None):
    """Return f(x_adv_scaled, x_orig_scaled) -> x_scaled, enforcing `mode`.

    mode = "naive"      -> Tier A + Tier B written directly
    mode = "consistent" -> Tier A written, Tier B recomputed
    mode = "none"       -> no domain constraints (for ART validation only)

    With a budget, every output is a valid flow AND inside the budget.
    Clamping first is not enough on its own: the repair that follows can move
    a feature past its limit (adding packets forces Flow Duration up on
    CICIDS2017; fewer packets cap the byte total on UNSW-NB15). Rows that end
    outside are bisected along the segment from the original flow to the
    clamped candidate, keeping the largest step whose projection stays
    inside; a row with no such step returns the original flow. Rows that end
    inside are returned exactly as before this check existed.

    The bisection shrinks every feature's change by the same factor, so it
    can give up more of the step than a dataset-specific repair would. That
    only makes the attack weaker, never invalid.
    """
    if mode == "none":
        # Used only by validate_against_art(), where ART itself applies
        # clip_values=(0,1). Keep the clip there for parity with ART.
        return lambda xa, xo: np.clip(xa, 0.0, 1.0)

    proj = project_naive if mode == "naive" else project_consistent

    def _budgeted(cand, raw_orig):
        out = proj(cand, raw_orig, schema, bounds)
        out = budget.clamp(out, raw_orig, bounds)
        return proj(out, raw_orig, schema, bounds)

    def _bisect(cand, raw_orig):
        lo = np.zeros(len(cand))            # largest step known to stay inside
        hi = np.ones(len(cand))             # smallest step known to leave
        best = raw_orig.copy()              # step 0: the original flow
        for _ in range(BISECT_STEPS):
            t = (lo + hi) / 2
            out = _budgeted(raw_orig + t[:, None] * (cand - raw_orig), raw_orig)
            ok = budget.within(out, raw_orig, bounds)
            best[ok] = out[ok]
            lo = np.where(ok, t, lo)
            hi = np.where(ok, hi, t)
        return best

    def _project(x_adv_scaled, x_orig_scaled):
        raw_adv = space.to_raw(x_adv_scaled)
        raw_orig = space.to_raw(x_orig_scaled)
        if budget is None:
            return space.to_scaled(proj(raw_adv, raw_orig, schema, bounds))
        # One original row may serve a batch of queries (black-box attacks).
        raw_orig = np.broadcast_to(raw_orig, raw_adv.shape)
        # Relative budget FIRST: cap each mutable feature to a multiple of its
        # own original value, before the constraint machinery runs. Applying
        # it afterwards would let repair_inequalities re-inflate the vector.
        cand = budget.clamp(raw_adv, raw_orig, bounds)
        raw_out = _budgeted(cand, raw_orig)
        out_of_budget = ~budget.within(raw_out, raw_orig, bounds)
        if out_of_budget.any():
            raw_out[out_of_budget] = _bisect(cand[out_of_budget],
                                             raw_orig[out_of_budget])
        return space.to_scaled(raw_out)

    return _project


# ===========================================================================
# Model wrappers — one interface for gradient and query access
# ===========================================================================
class TorchModel:
    """Differentiable target. Provides gradients for the white-box attacks."""

    def __init__(self, model, device, batch=8192):
        self.model = model.eval()
        self.device = device
        self.batch = batch
        self.loss_fn = nn.CrossEntropyLoss(reduction="sum")
        self.n_grad_calls = 0

    def predict(self, x_scaled):
        out = []
        with torch.no_grad():
            for i in range(0, len(x_scaled), self.batch):
                xb = torch.tensor(x_scaled[i:i + self.batch],
                                  dtype=torch.float32, device=self.device)
                out.append(self.model(xb).argmax(1).cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, x_scaled):
        out = []
        with torch.no_grad():
            for i in range(0, len(x_scaled), self.batch):
                xb = torch.tensor(x_scaled[i:i + self.batch],
                                  dtype=torch.float32, device=self.device)
                out.append(torch.softmax(self.model(xb), 1).cpu().numpy())
        return np.concatenate(out)

    def loss_grad(self, x_scaled, y):
        """d(loss)/dx. Ascending this direction pushes AWAY from label y."""
        self.n_grad_calls += 1
        g = np.empty_like(x_scaled, dtype=np.float64)
        for i in range(0, len(x_scaled), self.batch):
            xb = torch.tensor(x_scaled[i:i + self.batch],
                              dtype=torch.float32, device=self.device,
                              requires_grad=True)
            yb = torch.tensor(y[i:i + self.batch], dtype=torch.long,
                              device=self.device)
            loss = self.loss_fn(self.model(xb), yb)
            loss.backward()
            g[i:i + self.batch] = xb.grad.detach().cpu().numpy()
        return g

    def jacobian_target(self, x_scaled, target_class=0):
        """d(logit[target])/dx — used by JSMA saliency."""
        self.n_grad_calls += 1
        g = np.empty_like(x_scaled, dtype=np.float64)
        for i in range(0, len(x_scaled), self.batch):
            xb = torch.tensor(x_scaled[i:i + self.batch],
                              dtype=torch.float32, device=self.device,
                              requires_grad=True)
            logits = self.model(xb)
            logits[:, target_class].sum().backward()
            g[i:i + self.batch] = xb.grad.detach().cpu().numpy()
        return g


class SklearnModel:
    """Query-only target for black-box attacks and transfer evaluation."""

    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.n_queries = 0

    def predict(self, x_scaled):
        self.n_queries += len(x_scaled)
        return self.model.predict(x_scaled)

    def predict_proba(self, x_scaled):
        self.n_queries += len(x_scaled)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(x_scaled)
        d = self.model.decision_function(x_scaled)
        p = 1.0 / (1.0 + np.exp(-d))
        return np.column_stack([1 - p, p])


# ===========================================================================
# White-box: PGD (hand-rolled, projection inside the loop)
# ===========================================================================
def pgd(model: TorchModel, x_scaled, y, project, eps=0.1, alpha=None,
        steps=40, random_start=True, seed=42, verbose=False):
    """L-infinity PGD with a domain projection applied after every step.

    eps    : perturbation budget in SCALED space (features are in [0,1], so
             eps=0.1 means at most 10% of each feature's training range).
    alpha  : step size. Defaults to 2.5*eps/steps, the standard heuristic.
    y      : TRUE labels. We ascend the loss on the true label (untargeted).

    The order inside each step matters:
      1. gradient ascent step
      2. clip to the epsilon-ball around the original  (attack budget)
      3. domain projection                             (physical realism)
    The domain projection comes last because it is a hard requirement; the
    epsilon-ball is a reporting convention. This means the FINAL perturbation
    may slightly exceed eps for some features after inequality repair, which
    is why perturbation_report() measures the realised budget rather than
    assuming it.
    """
    if alpha is None:
        alpha = 2.5 * eps / max(steps, 1)

    x0 = np.asarray(x_scaled, dtype=np.float64)
    x = x0.copy()

    if random_start:
        rng = np.random.default_rng(seed)
        x = x + rng.uniform(-eps, eps, x.shape)
        x = np.clip(x, x0 - eps, x0 + eps)
        x = project(x, x0)

    for t in range(steps):
        g = model.loss_grad(x, y)
        x = x + alpha * np.sign(g)              # 1. ascend
        x = np.clip(x, x0 - eps, x0 + eps)      # 2. budget
        x = project(x, x0)                      # 3. realism  <-- the point
        if verbose and (t + 1) % 10 == 0:
            ev = (model.predict(x) != y).mean()
            print(f"    step {t+1:>3}/{steps}  evaded={ev:.4f}")

    return x


def fgsm(model: TorchModel, x_scaled, y, project, eps=0.1):
    """Single-step FGSM. Identical machinery to PGD with steps=1."""
    return pgd(model, x_scaled, y, project, eps=eps, alpha=eps,
               steps=1, random_start=False)


# ===========================================================================
# White-box: JSMA (hand-rolled — ART's has no feature restriction)
# ===========================================================================
def jsma(model: TorchModel, x_scaled, y, project, schema: Schema,
         theta=0.1, max_features=6, target_class=0, verbose=False):
    """Sparse attack: change only a few features, chosen by saliency.

    Restricted to Tier A columns. This is the attack whose shape best matches
    the threat model — a real attacker has a handful of knobs, not 83.

    theta        : step size per selected feature (scaled space)
    max_features : L0 budget — how many distinct features may be touched
    """
    x0 = np.asarray(x_scaled, dtype=np.float64)
    x = x0.copy()
    n, d = x.shape

    allowed = schema.mutable_mask()
    touched = np.zeros((n, d), dtype=bool)
    active = np.ones(n, dtype=bool)          # rows not yet evading

    for it in range(max_features):
        active &= (model.predict(x) == y)
        if not active.any():
            break

        # saliency: how much each feature raises the BENIGN logit
        sal = model.jacobian_target(x, target_class=target_class)
        sal[:, ~allowed] = -np.inf
        sal[touched] = -np.inf               # respect the L0 budget

        pick = np.argmax(sal, axis=1)
        rows = np.where(active)[0]
        cols = pick[rows]

        step = np.zeros_like(x)
        step[rows, cols] = theta * np.sign(sal[rows, cols])
        x = x + step
        touched[rows, cols] = True

        x = project(x, x0)
        if verbose:
            print(f"    feature {it+1}/{max_features}  "
                  f"still detected={active.sum()}")

    return x


# ===========================================================================
# Black-box: ART wrappers
# ===========================================================================
def _art_classifier(sk_model, n_features, project, x_orig_ref):
    """Wrap an sklearn model so ART sees a constrained classifier.

    The projection is applied to every batch ART submits, so query-based
    attacks explore only the feasible region. x_orig_ref must be the matching
    original rows — black-box attacks query one sample at a time, so this is
    set per call by hopskipjump()/zoo() below.
    """
    from art.estimators.classification import BlackBoxClassifierNeuralNetwork

    def _predict(x):
        xp = project(np.atleast_2d(x), x_orig_ref[:len(np.atleast_2d(x))])
        return sk_model.predict_proba(xp)

    return BlackBoxClassifierNeuralNetwork(
        _predict, input_shape=(n_features,), nb_classes=2,
        clip_values=(0.0, 1.0))


def hopskipjump(sk_model: SklearnModel, x_scaled, y, project,
                max_iter=20, max_eval=1000, init_eval=10, verbose=False,
                x_init=None):
    """Decision-based black-box attack. Expensive: budget the sample count.

    THE INITIALISATION PROBLEM
    --------------------------
    HopSkipJump was designed for images. It starts by drawing RANDOM inputs
    until one is classified differently, then walks along the boundary toward
    the original. In a constrained 83-dimensional tabular space that first
    step almost always fails: a random draw is not a feasible flow, so the
    projection pulls it back to within the budget of the original, which
    restores the original class.

    Measured without seeding, on 200 samples against RandomForest:
        "Failed to draw a random image that is adversarial"  on most samples
        median max relative change                           0.000000
        samples genuinely moved                              42.5%

    Over half the outputs were bit-identical to the input. The resulting ASR
    measured the failure rate of the initialisation step, not the robustness
    of the model.

    x_init supplies a starting point that is already feasible AND already
    adversarial — in practice, the PGD adversarial crafted on the surrogate.
    This is also the realistic attacker: someone with a surrogate model uses
    it to bootstrap their queries rather than guessing at random.

    Pass x_init=None to reproduce the unseeded behaviour, which is worth
    reporting as a finding in its own right.
    """
    from art.attacks.evasion import HopSkipJump

    x0 = np.asarray(x_scaled, dtype=np.float64)
    out = x0.copy()
    t0 = time.time()
    n_seeded = n_seed_useless = 0

    for i in range(len(x0)):
        ref = x0[i:i + 1]
        clf = _art_classifier(sk_model, x0.shape[1], project, ref)
        atk = HopSkipJump(classifier=clf, targeted=False, max_iter=max_iter,
                          max_eval=max_eval, init_eval=init_eval, verbose=False)

        init_ref = None
        if x_init is not None:
            cand = np.asarray(x_init[i:i + 1], dtype=np.float64)
            # ART requires the seed to already be adversarial. Handing it a
            # non-adversarial seed makes it fall back to random search, which
            # is the failure we are trying to avoid — so check first.
            if sk_model.predict(cand)[0] != y[i]:
                init_ref = cand
                n_seeded += 1
            else:
                n_seed_useless += 1

        try:
            adv = atk.generate(x=ref, x_adv_init=init_ref)
        except Exception:
            adv = ref  # ART occasionally throws on degenerate rows
        out[i] = project(adv, ref)[0]

        if verbose and (i + 1) % 100 == 0:
            print(f"    HSJ {i+1}/{len(x0)}  ({time.time()-t0:.0f}s, "
                  f"{sk_model.n_queries:,} queries, {n_seeded} seeded)")

    if x_init is not None:
        print(f"    seeded {n_seeded}/{len(x0)}; "
              f"{n_seed_useless} seeds were not adversarial on this target "
              f"(HSJ fell back to random init for those)")
    return out


def zoo(sk_model: SklearnModel, x_scaled, y, project,
        max_iter=50, nb_parallel=16, verbose=False):
    """Zeroth-order optimisation attack — estimates gradients from scores."""
    from art.attacks.evasion import ZooAttack

    x0 = np.asarray(x_scaled, dtype=np.float64)
    out = x0.copy()

    for i in range(len(x0)):
        ref = x0[i:i + 1]
        clf = _art_classifier(sk_model, x0.shape[1], project, ref)
        atk = ZooAttack(classifier=clf, targeted=False, max_iter=max_iter,
                        nb_parallel=nb_parallel, batch_size=1, verbose=False)
        adv = atk.generate(x=ref)
        out[i] = project(adv, ref)[0]
        if verbose and (i + 1) % 100 == 0:
            print(f"    ZOO {i+1}/{len(x0)}")

    return out


def transfer(x_adv_scaled, target: SklearnModel):
    """Transfer attack: samples crafted on the MLP surrogate, replayed against
    a tree/SVM model with no further access. The most realistic attacker."""
    return target.predict(x_adv_scaled)


# ===========================================================================
# Evaluation
# ===========================================================================
def attack_success_rate(model, x_adv_scaled, x_orig_scaled, y,
                        valid_mask=None):
    """ASR = evaded / (correctly detected BEFORE the attack).

    Samples the model already missed are excluded from the denominator — they
    were never detected, so evading them is not an attack success. Invalid
    adversarial samples are excluded from the numerator: counting a
    physically impossible flow as a success is exactly the overstatement this
    project exists to correct.
    """
    detected = model.predict(x_orig_scaled) == y
    denom = int(detected.sum())
    if denom == 0:
        return dict(asr=float("nan"), evaded=0, denominator=0,
                    note="model detected none of these before attack")

    evaded = (model.predict(x_adv_scaled) != y) & detected
    if valid_mask is not None:
        evaded &= valid_mask

    return dict(asr=float(evaded.sum() / denom), evaded=int(evaded.sum()),
                denominator=denom)


def evaluate_attack(model, x_adv_scaled, x_orig_scaled, y, schema, bounds,
                    space, fam=None, novelty=None, novelty_threshold=None,
                    budget=None):
    """Full accounting for one attack run.

    Returns overall ASR, per-family ASR, and the memorised/novel split. The
    last one matters: 72% of test flows have a near-duplicate in training, so
    a low ASR could reflect memorisation rather than genuine robustness.
    Reporting both halves separates those explanations.

    budget: the attack's RelativeBudget; a sample outside it is not valid.
    """
    raw_adv = space.to_raw(x_adv_scaled)
    raw_orig = space.to_raw(x_orig_scaled)
    valid, vreport = validate(raw_adv, raw_orig, schema, bounds, budget=budget)

    res = {
        "overall": attack_success_rate(model, x_adv_scaled, x_orig_scaled,
                                       y, valid),
        "validity": vreport,
        "valid_fraction": float(valid.mean()),
        "perturbation": perturbation_report(raw_adv, raw_orig, schema),
    }

    if fam is not None:
        res["per_family"] = {}
        for f in np.unique(fam):
            m = fam == f
            if m.sum() < 10:
                continue
            r = attack_success_rate(model, x_adv_scaled[m], x_orig_scaled[m],
                                    y[m], valid[m])
            r["n"] = int(m.sum())
            res["per_family"][str(f)] = r

    if novelty is not None and novelty_threshold is not None:
        for label, m in (("memorised", novelty < novelty_threshold),
                         ("novel", novelty >= novelty_threshold)):
            if m.sum() >= 10:
                res[label] = attack_success_rate(
                    model, x_adv_scaled[m], x_orig_scaled[m], y[m], valid[m])
                res[label]["n"] = int(m.sum())

    return res


def evaluate_with_defense(model, x_adv_scaled, x_orig_scaled, y,
                          schema, bounds, space, squeeze_bits=None,
                          budget=None):
    """ASR after the defender applies input sanitization.

    Expected result — this is the headline:
      naive attack      ASR collapses (inconsistent features are repaired)
      consistent attack ASR essentially unchanged (already a fixed point)

    budget: the attack's RelativeBudget. The sanitizer's repair can move a
    flow outside it, so with a budget the result also counts only sanitized
    flows still inside ("in_budget"). "asr" stays the measure of the defence:
    the model sees the sanitized flow wherever the repair put it.
    """
    raw_adv = space.to_raw(x_adv_scaled)
    raw_orig = space.to_raw(x_orig_scaled)
    raw_san = sanitize(raw_adv, schema, bounds, squeeze_bits=squeeze_bits)
    x_san = space.to_scaled(raw_san)

    # Sanitized output is a fixed point of the constraint model by
    # construction, so validate it and apply the same mask used by
    # evaluate_attack(). Without this the two ASRs are not comparable —
    # an earlier version reported a HIGHER post-defense ASR than pre-defense
    # purely because one applied the mask and the other did not.
    valid, _ = validate(raw_san, raw_orig, schema, bounds)
    moved = float(np.abs(raw_san - raw_adv).max())
    r = attack_success_rate(model, x_san, x_orig_scaled, y, valid)
    r["sanitizer_displacement"] = moved
    r["valid_fraction"] = float(valid.mean())
    if budget is not None:
        inb = valid & budget.within(raw_san, raw_orig, bounds)
        r["in_budget"] = attack_success_rate(model, x_san, x_orig_scaled, y, inb)
        r["in_budget"]["valid_and_in_budget_fraction"] = float(inb.mean())
    return r


# ===========================================================================
# Correctness harness — run this BEFORE trusting any result
# ===========================================================================
def validate_against_art(model: TorchModel, x_scaled, y, eps=0.1, steps=40,
                         tol=0.02):
    """With constraints disabled, this PGD must reproduce ART's PGD.

    A custom optimisation loop is the first thing an examiner questions. If
    the two ASRs differ by more than `tol`, the loop has a bug and every
    downstream number is invalid. Report the measured agreement in the thesis.
    """
    from art.attacks.evasion import ProjectedGradientDescent
    from art.estimators.classification import PyTorchClassifier

    ours = pgd(model, x_scaled, y,
               project=lambda xa, xo: np.clip(xa, 0.0, 1.0),
               eps=eps, steps=steps, random_start=False)
    asr_ours = float((model.predict(ours) != y).mean())

    clf = PyTorchClassifier(
        model=model.model, loss=nn.CrossEntropyLoss(),
        input_shape=(x_scaled.shape[1],), nb_classes=2,
        clip_values=(0.0, 1.0), device_type=str(model.device))
    art_adv = ProjectedGradientDescent(
        estimator=clf, eps=eps, eps_step=2.5 * eps / steps,
        max_iter=steps, num_random_init=0, verbose=False
    ).generate(x=x_scaled.astype(np.float32))
    asr_art = float((model.predict(art_adv) != y).mean())

    gap = abs(asr_ours - asr_art)
    print(f"  ours={asr_ours:.4f}  ART={asr_art:.4f}  gap={gap:.4f}  "
          f"{'PASS' if gap <= tol else 'FAIL — do not proceed'}")
    return dict(ours=asr_ours, art=asr_art, gap=gap, passed=bool(gap <= tol))


# ===========================================================================
# Sampling
# ===========================================================================
def stratified_attack_sample(x_scaled, y, fam, n_total=3000, cap=500, seed=42):
    """Stratified subsample of ATTACK flows for the expensive black-box runs.

    Small families (Botnet=147, rare=31) are taken whole; large ones are
    capped so DoS Hulk does not consume the entire budget. Record the exact
    composition — an ASR computed on an unstated subsample is not reproducible.
    """
    rng = np.random.default_rng(seed)
    idx_all = np.where(y == 1)[0]
    fam_a = fam[idx_all]

    chosen = []
    for f in np.unique(fam_a):
        idx_f = idx_all[fam_a == f]
        k = min(len(idx_f), cap)
        chosen.append(rng.choice(idx_f, k, replace=False))
    chosen = np.concatenate(chosen)

    if len(chosen) > n_total:
        chosen = rng.choice(chosen, n_total, replace=False)

    chosen.sort()
    comp = {str(f): int((fam[chosen] == f).sum()) for f in np.unique(fam[chosen])}
    print(f"attack sample: {len(chosen)} flows")
    for k, v in sorted(comp.items(), key=lambda kv: -kv[1]):
        print(f"    {k:26s} {v:>5}")
    return chosen, comp