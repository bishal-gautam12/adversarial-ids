"""Export recorded experiment results into the dashboard's summary.json.

    python scripts/export_dashboard_summary.py            # results/cicids2017/summary.json

The dashboard (dashboard/app.py) reads ONE file per dataset,
results/<dataset>/summary.json. The experiments write several files in their own
formats. This script only REFORMATS numbers already recorded by those files; it
computes nothing new except the derived quantities named below, and every row
carries a `source` field naming the file and key it came from.

Sections written (the keys dashboard/app.py reads):

  clean_metrics     clean_summary.json, unchanged.
  attack_results    one row per attack scenario:
                      white-box FGSM/PGD/JSMA on the MLP   attack_summary.json
                      transfer + HopSkipJump + ZOO          blackbox_summary.json
                      random search in the feasible box     hardened_budget_sweep.json,
                                                            defense_svm_mlp_summary.json
                    valid_attack_success = the recorded ASR (evaded / detected before
                    the attack, invalid samples counted as failures).
                    raw_attack_success = evasion before the validity filter, where the
                    experiment recorded it (white-box only).
                    n_detected / n_evaded are the recorded counts behind the ASR, and
                    asr_ci95 is a Wilson 95% interval derived from them (also in
                    robustness_table as undefended_/defended_asr_ci95).
  robustness_table  undefended vs adversarially trained model on the SAME evaluation
                    sample of n attack flows. All three accuracies are malicious-flow
                    detection rates on that sample (src.metrics.accuracy_on_malicious):
                      clean      = detected_before / n          (undefended model)
                      attacked   = (detected_before - evaded) / n
                    DRR = (def_attacked - undef_attacked) / (clean - undef_attacked).
                    DRR is left empty (null) when the attack evaded fewer than
                    MIN_EVADED flows on the undefended model: the denominator is then
                    a handful of flows and DRR swings to values like -67 that mean
                    nothing. DRR can exceed 1 when the hardened model detects more
                    attack flows than the original even before the attack.
                    Using one population for all three is deliberate: mixing full-test
                    accuracy with attack-sample accuracy distorts DRR.
                    clean_accuracy_cost_of_defense = full-test accuracy drop.

  attacker_simulation
                    white-box attacks on the MLP replayed under three attacker models
                    (increase_only_check.json): "both directions" (the standard budget),
                    "add-only" (totals and maxima may only grow) and "increase-only"
                    (every attacker-controlled feature may only grow). One row per
                    attack x attacker model x budget k, with the per-family and
                    memorised/novel splits. asr_ci95 is a Wilson 95% interval derived
                    from the recorded evaded/denominator counts. These are recorded
                    results of simulated attacks, not estimates.

  svm_seed_variation
                    the SVM defence repeated with several training seeds
                    (svm_seed_summary.json, built by experiments/compare_svm_seeds.py
                    from svm_control_summary.json and defense_svm_mlp_summary_s*.json).
                    One row per seed x variant (original / control / hardened) x
                    attack x k, each naming the experiment file it came from, plus the
                    hardening and retraining effects per seed. The robustness_table's
                    SVM rows are seed 42 only; this section shows how far they move.

  tree_mlp_seed_variation
                    the same for the Random Forest, XGBoost and MLP defences
                    (tree_mlp_seed_summary.json, built by
                    experiments/compare_tree_mlp_seeds.py from control_ablation*.json,
                    defense_summary*.json, defense_svm_mlp_summary.json and
                    defense_mlp_summary_s*.json). Same row layout plus `model`; the
                    effects carry a three-way verdict, and control_share gives the
                    part of the hardened model's gain the retrained control already
                    gives, per seed.

Budgets: the experiments bound perturbations by a relative multiplier k (each
attacker-controlled feature within [x/k, x*k]), not an L-inf epsilon. k is put in
the attack name and in `budget_k`; the dashboard's "Epsilon" column is left empty
rather than show k under the wrong name.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import math
import os
from datetime import datetime, timezone

from src.config import load_config, results_dir

KS = (1.5, 5.0, 20.0)
MIN_EVADED = 10     # below this many undefended evasions, DRR is not reported


def _load(rdir, name):
    path = os.path.join(rdir, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run the experiment that writes it first")
    with open(path) as fh:
        return json.load(fh)


def _k(k):
    return "none" if k is None else f"{k:g}"


def _num(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def wilson(evaded, n, z=1.96):
    """Wilson 95% interval for evaded / n (derived from recorded counts)."""
    if not n:
        return None
    p = evaded / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _counts(rec):
    """n_detected / n_evaded / asr_ci95 from a recorded {asr, evaded, denominator}."""
    if not isinstance(rec, dict) or "denominator" not in rec:
        return {"n_detected": None, "n_evaded": None, "asr_ci95": None}
    return {"n_detected": rec["denominator"], "n_evaded": rec["evaded"],
            "asr_ci95": wilson(rec["evaded"], rec["denominator"])}


# --------------------------------------------------------------------------- #
def attack_rows(rdir):
    rows = []

    # White-box on the MLP: FGSM / PGD / JSMA x naive / consistent x budget.
    a = _load(rdir, "attack_summary.json")
    n = a["config"]["n_samples"]
    for key, v in a["results"].items():
        atk, mode, kpart = key.split("_")          # e.g. PGD, consistent, k1.5
        k = None if kpart == "kNone" else float(kpart[1:])
        rows.append({
            "model": "MLP", "attack": f"{atk.lower()}_{mode} (k={_k(k)})",
            "threat_model": "white-box (direct gradient)",
            "budget_k": k, "perturbation_budget": None,
            "n_attacked": n, "n_valid": round(v["valid_fraction"] * n),
            "raw_attack_success": _num(v.get("raw_evasion")),
            "valid_attack_success": _num(v["overall"]["asr"]), **_counts(v["overall"]),
            "source": f"attack_summary.json:results.{key}",
        })

    # Black-box: transfer of the MLP's PGD samples, and query-based attacks.
    b = _load(rdir, "blackbox_summary.json")
    bc = b["config"]
    for key, v in b["transfer"].items():
        model, mode, kpart = key.split("_")
        k = float(kpart[1:])
        rows.append({
            "model": model, "attack": f"pgd_transfer_{mode} (k={_k(k)})",
            "threat_model": "black-box (transfer from MLP surrogate)",
            "budget_k": k, "perturbation_budget": None,
            "n_attacked": bc["n_transfer"], "n_valid": None,
            "raw_attack_success": None, "valid_attack_success": _num(v["asr"]), **_counts(v),
            "source": f"blackbox_summary.json:transfer.{key}",
        })
    for key, v in b["query_based"].items():
        parts = key.split("_")                     # HopSkipJump_RF_seeded | ZOO_RF
        algo, model, variant = parts[0], parts[1], (parts[2] if len(parts) > 2 else "")
        name = algo.lower() + (f"_{variant}" if variant else "")
        threat = ("black-box (decision-based queries)" if algo == "HopSkipJump"
                  else "black-box (score-based queries)")
        vf = _num(v.get("valid_fraction"))
        rows.append({
            "model": model, "attack": f"{name}_consistent (k={_k(bc['k_main'])})",
            "threat_model": threat, "budget_k": bc["k_main"], "perturbation_budget": None,
            "n_attacked": bc["n_query"],
            "n_valid": round(vf * bc["n_query"]) if vf is not None else None,
            "raw_attack_success": None, "valid_attack_success": _num(v["asr"]), **_counts(v),
            "source": f"blackbox_summary.json:query_based.{key}",
        })

    # Random search inside the feasible box, against the UNDEFENDED models.
    sweep = _load(rdir, "hardened_budget_sweep.json")
    for model in ("RandomForest", "XGBoost"):
        for k in KS:
            key = f"{model}_undefended_k{k}_s42"
            if key in sweep["results"]:
                rows.append(_random_row(model, k, sweep["results"][key],
                                        sweep["config"]["n_eval"],
                                        f"hardened_budget_sweep.json:results.{key}"))
    dsm = _load(rdir, "defense_svm_mlp_summary.json")
    for model in ("MLP", "SVM"):
        for k in KS:
            key = f"random_k{k}"
            v = dsm["results"][model]["original"].get(key)
            if v is not None:
                rows.append(_random_row(model, k, v, dsm["config"]["n_eval"],
                                        f"defense_svm_mlp_summary.json:results.{model}.original.{key}"))
    return rows


def _random_row(model, k, v, n, source):
    return {
        "model": model, "attack": f"random_search_consistent (k={_k(k)})",
        "threat_model": "black-box (label queries, random search in feasible box)",
        "budget_k": k, "perturbation_budget": None, "n_attacked": n, "n_valid": None,
        "raw_attack_success": None, "valid_attack_success": _num(v["asr"]), **_counts(v),
        "source": source,
    }


# --------------------------------------------------------------------------- #
def _defense_row(model, attack, k, und, dfd, n, clean_cost, source, threat):
    """und / dfd: recorded {asr, evaded, denominator} for undefended / defended."""
    clean = und["denominator"] / n
    ua = (und["denominator"] - und["evaded"]) / n
    da = (dfd["denominator"] - dfd["evaded"]) / n
    drr = (da - ua) / (clean - ua) if und["evaded"] >= MIN_EVADED else None
    return {
        "model": model, "attack": f"{attack} (k={_k(k)})", "threat_model": threat,
        "budget_k": k, "perturbation_budget": None, "n_attacked": n,
        "clean_metric_accuracy": clean,
        "undefended_attacked_accuracy": ua,
        "defended_attacked_accuracy": da,
        "undefended_asr": _num(und["asr"]), "defended_asr": _num(dfd["asr"]),
        "undefended_asr_ci95": wilson(und["evaded"], und["denominator"]),
        "defended_asr_ci95": wilson(dfd["evaded"], dfd["denominator"]),
        "defense_recovery_rate": drr,
        "clean_accuracy_cost_of_defense": clean_cost,
        "defense": "adversarial training",
        "source": source,
    }


def robustness_rows(rdir):
    rows = []

    # Trees: hardened on random-search evasions (run_defense.py).
    ds = _load(rdir, "defense_summary.json")
    sweep = _load(rdir, "hardened_budget_sweep.json")
    n_tree = ds["config"]["n_eval"]
    for model in ("RandomForest", "XGBoost"):
        r = ds["results"].get(model)
        if not r or "defended" not in r:
            continue
        cost = r["undefended"]["clean_accuracy"] - r["defended"]["clean_accuracy"]
        for k in KS:
            u = sweep["results"].get(f"{model}_undefended_k{k}_s42")
            h = sweep["results"].get(f"{model}_hardened_k{k}_s42")
            if u and h:
                rows.append(_defense_row(
                    model, "random_search_consistent", k, u, h, sweep["config"]["n_eval"], cost,
                    f"hardened_budget_sweep.json:results.{model}_{{undefended,hardened}}_k{k}_s42",
                    "black-box (random search in feasible box) -- attack used to train the defence"))
        rows.append(_defense_row(
            model, "pgd_transfer_consistent", ds["config"]["k"],
            r["undefended"]["asr_unseen"], r["defended"]["asr_unseen"], n_tree, cost,
            f"defense_summary.json:results.{model}.{{undefended,defended}}.asr_unseen",
            "black-box (transfer from MLP surrogate) -- not seen in training"))

    # MLP + SVM: hardened on their own PGD (run_defense_svm_mlp.py).
    dsm = _load(rdir, "defense_svm_mlp_summary.json")
    n = dsm["config"]["n_eval"]
    for model in ("MLP", "SVM"):
        r = dsm["results"].get(model)
        if not r:
            continue
        cost = r["original"]["clean"]["accuracy"] - r["hardened"]["clean"]["accuracy"]
        for atk, label, threat in (
                ("pgd", "pgd_consistent", "white-box (gradient) -- attack used to train the defence"),
                ("jsma", "jsma_consistent", "white-box (sparse gradient) -- not seen in training"),
                ("random", "random_search_consistent", "black-box (random search) -- not seen in training")):
            for k in KS:
                key = f"{atk}_k{k}"
                if key in r["original"] and key in r["hardened"]:
                    rows.append(_defense_row(
                        model, label, k, r["original"][key], r["hardened"][key], n, cost,
                        f"defense_svm_mlp_summary.json:results.{model}.{{original,hardened}}.{key}",
                        threat))
    return rows


# --------------------------------------------------------------------------- #
ATTACKER_MODELS = {
    "both directions": "Standard budget: each attacker-controlled feature may move "
                       "anywhere in [x/k, x*k].",
    "add-only": "The attacker only adds traffic: totals and maxima may only grow; "
                "minima may move either way (an injected small packet or short gap "
                "lowers a minimum).",
    "increase-only": "Strictest: every attacker-controlled feature may only grow.",
}


def simulation_section(rdir):
    path = os.path.join(rdir, "increase_only_check.json")
    if not os.path.exists(path):
        return None                     # optional: the check may not have been run
    d = _load(rdir, "increase_only_check.json")
    cfg = d["config"]
    rows = []
    for key, v in d["results"].items():
        o = v["overall"]
        rows.append({
            "model": "MLP", "attack": v["attack"], "attacker_model": v["attacker_model"],
            "budget_k": v["k"], "n_attacked": cfg["n_samples"],
            "n_detected": o["denominator"], "n_evaded": o["evaded"],
            "asr": _num(o["asr"]), "asr_ci95": wilson(o["evaded"], o["denominator"]),
            "asr_memorised": _num(v["memorised"]["asr"]),
            "asr_novel": _num(v["novel"]["asr"]),
            "valid_fraction": _num(v["valid_fraction"]),
            "direction_ok_fraction": _num(v["direction_ok_fraction"]),
            "per_family": {f: {"asr": _num(r["asr"]), "evaded": r["evaded"],
                               "detected": r["denominator"]}
                           for f, r in v["per_family"].items()},
            "source": f"increase_only_check.json:results.{key}",
        })
    return {
        "title": "Attacker-model simulation (white-box, MLP)",
        "description": ("The white-box PGD and FGSM attacks on the MLP were re-run with "
                        "the attacker restricted in which direction it may change each "
                        "feature. A sample counts as an evasion only if the final flow is "
                        "valid and obeys the direction rule."),
        "attacker_models": ATTACKER_MODELS,
        "settings": {"eps": cfg["eps"], "steps": cfg["steps"], "seed": cfg["seed"],
                     "n_samples": cfg["n_samples"], "k_values": cfg["k_values"],
                     "reproduces_attack_summary": cfg["reproduces_attack_summary"]},
        "rows": rows,
    }


def seed_variation_section(rdir):
    if not os.path.exists(os.path.join(rdir, "svm_seed_summary.json")):
        return None                     # optional: extra seeds may not have been run
    d = _load(rdir, "svm_seed_summary.json")
    rows = []
    for seed, variants in d["per_seed"].items():
        for variant, recs in variants.items():
            for key, r in recs.items():
                atk, kpart = key.split("_k")
                src = (f"svm_control_summary.json:results.{variant}.{key}" if seed == "42"
                       else f"{d['sources'][seed]}:results.SVM.{variant}.{key}")
                rows.append({
                    "model": "SVM", "seed": int(seed), "variant": variant,
                    "attack": atk, "budget_k": float(kpart),
                    "asr": _num(r["asr"]), "n_evaded": r["evaded"],
                    "n_detected": r["denominator"], "asr_ci95": r["ci95"],
                    "source": src,
                })
    effects = []
    for variant, label in (("hardened", "hardened - original"), ("control", "control - original")):
        for key, e in d["effects"].get(variant, {}).items():
            atk, kpart = key.split("_k")
            effects.append({
                "comparison": label, "attack": atk, "budget_k": float(kpart),
                "points_by_seed": e["points_by_seed"], "mean_points": e["mean"],
                "consistent": e["consistent"],
            })
    return {
        "title": "SVM defence across training seeds",
        "description": ("The SVM's adversarial training was repeated with different "
                        "training seeds. Only the training randomness changes (which "
                        "attack flows are perturbed into the training pool and which "
                        "200,000 clean rows are used); the evaluation flows and attacks "
                        "are identical, so the original model scores the same in every run."),
        "seeds": d["seeds"],
        "original_identical_across_runs": d["original_identical_across_runs"],
        "rule": d["rule"],
        "rows": rows,
        "effects": effects,
        "source": "svm_seed_summary.json",
    }


def tree_mlp_seed_section(rdir):
    if not os.path.exists(os.path.join(rdir, "tree_mlp_seed_summary.json")):
        return None                     # optional: extra seeds may not have been run
    d = _load(rdir, "tree_mlp_seed_summary.json")
    rows = []
    for model, by_seed in d["per_seed"].items():
        for seed, variants in by_seed.items():
            for variant, recs in variants.items():
                for key, r in recs.items():
                    atk, kpart = key.rsplit("_k", 1)
                    rows.append({
                        "model": model, "seed": int(seed), "variant": variant,
                        "attack": atk, "budget_k": float(kpart),
                        "asr": _num(r["asr"]), "n_evaded": r["evaded"],
                        "n_detected": r["denominator"], "asr_ci95": r["ci95"],
                        "source": r["source"],
                    })
    effects = []
    for model, by_var in d["effects"].items():
        for variant, label in (("hardened", "hardened - original"), ("control", "control - original")):
            for key, e in by_var.get(variant, {}).items():
                atk, kpart = key.rsplit("_k", 1)
                effects.append({
                    "model": model, "comparison": label, "attack": atk, "budget_k": float(kpart),
                    "points_by_seed": e["points_by_seed"], "mean_points": e["mean"],
                    "consistent": e["consistent"], "same_sign": e["same_sign"],
                    "verdict": e["verdict"],
                })
    shares = []
    for model, by_key in d["control_share"].items():
        for key, by_seed in by_key.items():
            atk, kpart = key.rsplit("_k", 1)
            shares.append({"model": model, "attack": atk, "budget_k": float(kpart),
                           "share_by_seed": by_seed})
    return {
        "title": "Tree and MLP defences across training seeds",
        "description": ("The Random Forest, XGBoost and MLP adversarial training was repeated "
                        "with different training seeds. Only the training randomness changes "
                        "(which training attack flows are perturbed and which clean rows the "
                        "hardened model and its control are trained on); the evaluation flows "
                        "and attacks are identical, so each original model scores the same in "
                        "every run. Trees: random search at k = 1.5, 5, 20, plus PGD transferred "
                        "from the MLP at k = 1.5 (an attack the defence never saw; no control)."),
        "seeds": d["seeds"],
        "original_identical_across_runs": d["original_identical_across_runs"],
        "rule": d["rule"],
        "rows": rows,
        "effects": effects,
        "control_share": shares,
        "source": "tree_mlp_seed_summary.json",
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cicids2017")
    args = ap.parse_args()

    cfg = load_config()
    rdir = results_dir(cfg, args.dataset)
    clean = _load(rdir, "clean_summary.json")

    out_path = os.path.join(rdir, "summary.json")
    # Keep anything the pipeline (stage_clean_eval) or other tools wrote that
    # this exporter does not own.
    summary = {}
    if os.path.exists(out_path):
        with open(out_path) as fh:
            summary = json.load(fh)

    summary.update({
        "dataset": args.dataset,
        "status": "recorded",
        "seed": cfg["seed"],
        "split": clean.get("split"),
        "clean_metrics": clean["clean"],
        "attack_results": attack_rows(rdir),
        "robustness_table": robustness_rows(rdir),
        "attacker_simulation": simulation_section(rdir),
        "svm_seed_variation": seed_variation_section(rdir),
        "tree_mlp_seed_variation": tree_mlp_seed_section(rdir),
        "provenance": {
            "generated_by": "scripts/export_dashboard_summary.py",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rule": ("Every number is copied from the experiment output named in its "
                     "row's `source`; DRR and the detection-rate accuracies in "
                     "robustness_table are derived from recorded counts as documented "
                     "in the exporter's docstring. No value is simulated or estimated."),
            "budget": ("k = relative multiplier: each attacker-controlled feature is "
                       "kept within [x/k, x*k] of its original value."),
            "drr_rule": (f"defense_recovery_rate is null when the undefended model was "
                         f"evaded on fewer than {MIN_EVADED} flows (DRR undefined in practice)."),
        },
    })
    # The pipeline's own "clean" key would shadow nothing (the dashboard reads
    # clean_metrics first) but would duplicate it; drop it to keep one source.
    summary.pop("clean", None)

    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    sim = summary["attacker_simulation"]
    print(f"wrote {out_path}: {len(summary['clean_metrics'])} models, "
          f"{len(summary['attack_results'])} attack rows, "
          f"{len(summary['robustness_table'])} defence rows, "
          f"{len(sim['rows']) if sim else 0} simulation rows, "
          f"{len(summary['svm_seed_variation']['rows']) if summary['svm_seed_variation'] else 0} SVM seed rows, "
          f"{len(summary['tree_mlp_seed_variation']['rows']) if summary['tree_mlp_seed_variation'] else 0} tree/MLP seed rows")


if __name__ == "__main__":
    main()
