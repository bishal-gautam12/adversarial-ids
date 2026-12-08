"""Verify the constraint model against real, unperturbed rows.

Run this BEFORE any attack. It answers the question your examiner will ask --
"how do you know those features are derived?" -- with a number instead of an
opinion.

What it does:
  1. Loads real rows from the raw dataset (pre-scaling, original units).
  2. For every formula in the DERIVED registry, computes the predicted value
     and compares it against the value the flow extractor actually stored.
  3. For every structural predicate, measures how often it holds on real data.
  4. Writes a verdict file that build_constraint_spec() consumes, so unverified
     formulas are automatically dropped rather than silently trusted.

Reading the output:
  VERIFIED  >= 99% of rows within 1e-3 relative error. This is an identity.
            Recompute it. Never perturb it.
  APPROX    >= 90% of rows within 1e-2. Usable, but say so in the thesis and
            report the residual.
  FAILED    Your formula is wrong, or the extractor version differs, or the
            column means something else. Do NOT recompute it -- demote the
            column to immutable and move on.

A FAILED predicate is more serious than a FAILED formula. Predicates are
inequalities that must hold on real traffic by construction. If one fails on
real rows, the predicate is wrong and you must delete it, otherwise your
projection will "repair" valid flows into invalid ones.

Usage:
    python validate_constraints.py \
        --csv /path/to/cicids2017_clean.csv \
        --dataset cicids2017 \
        --sample 200000 \
        --out results/derived_verified.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.constraints import _REGISTRY, _resolve
except ImportError:
    from constraints import _REGISTRY, _resolve

VERIFIED_FRAC = 0.99
VERIFIED_RTOL = 1e-3
APPROX_FRAC = 0.90
APPROX_RTOL = 1e-2


def load_rows(csv_path: str, sample: int, seed: int = 42) -> pd.DataFrame:
    """Load rows in ORIGINAL units. Formulas are invalid in scaled space."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Keep only numeric columns; drop the artificial index if present.
    for junk in ("id", "Unnamed: 0", "Flow ID", "Src IP", "Dst IP", "Timestamp"):
        if junk in df.columns:
            df = df.drop(columns=[junk])

    df = df.replace([np.inf, -np.inf], np.nan)
    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=seed)
    return df


def relative_error(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Relative error with an absolute floor, so near-zero values do not blow up."""
    denom = np.maximum(np.abs(predicted), 1.0)
    return np.abs(actual - predicted) / denom


def check_formulas(df: pd.DataFrame, dataset: str) -> dict:
    reg = _REGISTRY[dataset]
    canon_idx, _ = _resolve(list(df.columns), reg["aliases"])
    cols = {c: df.iloc[:, i].to_numpy(dtype=np.float64) for c, i in canon_idx.items()}

    results = {}
    for spec in reg["derived"]:
        entry = {
            "exact_expected": spec.exact,
            "inputs": list(spec.inputs),
            "note": spec.note,
        }
        if spec.target not in cols:
            entry.update(verdict="MISSING", reason="target column not in dataset")
            results[spec.target] = entry
            continue
        missing_in = [i for i in spec.inputs if i not in cols]
        if missing_in:
            entry.update(verdict="MISSING", reason=f"inputs absent: {missing_in}")
            results[spec.target] = entry
            continue

        actual = cols[spec.target]
        try:
            predicted = np.asarray(spec.fn(cols), dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            entry.update(verdict="ERROR", reason=str(exc))
            results[spec.target] = entry
            continue

        finite = np.isfinite(actual) & np.isfinite(predicted)
        n = int(finite.sum())
        if n == 0:
            entry.update(verdict="ERROR", reason="no finite rows to compare")
            results[spec.target] = entry
            continue

        err = relative_error(actual[finite], predicted[finite])
        frac_tight = float((err <= VERIFIED_RTOL).mean())
        frac_loose = float((err <= APPROX_RTOL).mean())

        if frac_tight >= VERIFIED_FRAC:
            verdict = "VERIFIED"
        elif frac_loose >= APPROX_FRAC:
            verdict = "APPROX"
        else:
            verdict = "FAILED"

        # Systematic bias is the tell for a unit error or an integer cast.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.divide(
                actual[finite], predicted[finite],
                out=np.full(n, np.nan), where=np.abs(predicted[finite]) > 1e-9,
            )
        med_ratio = float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else float("nan")

        entry.update(
            verdict=verdict,
            n_rows=n,
            frac_within_1e_3=round(frac_tight, 5),
            frac_within_1e_2=round(frac_loose, 5),
            median_rel_error=round(float(np.median(err)), 8),
            p95_rel_error=round(float(np.percentile(err, 95)), 8),
            median_actual_over_predicted=round(med_ratio, 6),
        )
        results[spec.target] = entry
    return results


def check_predicates(df: pd.DataFrame, dataset: str) -> dict:
    reg = _REGISTRY[dataset]
    canon_idx, _ = _resolve(list(df.columns), reg["aliases"])
    cols = {c: df.iloc[:, i].to_numpy(dtype=np.float64) for c, i in canon_idx.items()}

    results = {}
    for p in reg["predicates"]:
        missing = [nm for nm in p.needs if nm not in cols]
        if missing:
            results[p.name] = {"verdict": "MISSING", "reason": f"absent: {missing}"}
            continue
        finite = np.ones(len(df), dtype=bool)
        for nm in p.needs:
            finite &= np.isfinite(cols[nm])
        sub = {k: v[finite] for k, v in cols.items()}
        if finite.sum() == 0:
            results[p.name] = {"verdict": "MISSING", "reason": "no finite rows"}
            continue
        ok = np.asarray(p.holds(sub), dtype=bool)
        rate = float(ok.mean())
        results[p.name] = {
            "verdict": "HOLDS" if rate >= 0.999 else ("MOSTLY" if rate >= 0.95 else "FAILED"),
            "holds_fraction": round(rate, 5),
            "n_rows": int(finite.sum()),
            "note": p.note,
        }
    return results


def check_duplicate_columns(df: pd.DataFrame) -> dict:
    """Find exact duplicate columns.

    Any pair here is a free win for the defender: perturb one, freeze the other,
    and a one-line sanitizer catches every sample. Confirm that none of your
    Tier A features has a duplicate you left frozen.
    """
    num = df.select_dtypes(include=[np.number])
    seen: dict = {}
    dups = []
    for c in num.columns:
        v = num[c].to_numpy(dtype=np.float64)
        key = hash(np.nan_to_num(v, nan=-9.87e30).tobytes())
        if key in seen:
            dups.append([seen[key], c])
        else:
            seen[key] = c
    return {"duplicate_pairs": dups}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="raw dataset CSV, ORIGINAL units")
    ap.add_argument("--dataset", default="cicids2017", choices=list(_REGISTRY))
    ap.add_argument("--sample", type=int, default=200_000, help="0 = use all rows")
    ap.add_argument("--out", default="results/derived_verified.json")
    args = ap.parse_args()

    df = load_rows(args.csv, args.sample)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns from {args.csv}\n")

    formulas = check_formulas(df, args.dataset)
    predicates = check_predicates(df, args.dataset)
    dups = check_duplicate_columns(df)

    order = {"VERIFIED": 0, "APPROX": 1, "FAILED": 2, "MISSING": 3, "ERROR": 4}
    print(f"{'FORMULA':<24} {'VERDICT':<10} {'<1e-3':>8} {'<1e-2':>8} "
          f"{'med.err':>12} {'act/pred':>10}")
    print("-" * 78)
    for name, r in sorted(formulas.items(), key=lambda kv: (order.get(kv[1]["verdict"], 9), kv[0])):
        if r["verdict"] in ("MISSING", "ERROR"):
            print(f"{name:<24} {r['verdict']:<10} {r.get('reason', '')}")
        else:
            print(f"{name:<24} {r['verdict']:<10} "
                  f"{r['frac_within_1e_3']:>8.3f} {r['frac_within_1e_2']:>8.3f} "
                  f"{r['median_rel_error']:>12.2e} "
                  f"{r['median_actual_over_predicted']:>10.4f}")

    print(f"\n{'PREDICATE':<24} {'VERDICT':<10} {'holds':>8}")
    print("-" * 46)
    for name, r in predicates.items():
        print(f"{name:<24} {r['verdict']:<10} {r.get('holds_fraction', float('nan')):>8.4f}")

    if dups["duplicate_pairs"]:
        print("\nEXACT DUPLICATE COLUMNS (perturb one, freeze the other = instant detection):")
        for a, b in dups["duplicate_pairs"]:
            print(f"  {a}  ==  {b}")

    n_ok = sum(1 for r in formulas.values() if r["verdict"] in ("VERIFIED", "APPROX"))
    n_bad = sum(1 for r in formulas.values() if r["verdict"] == "FAILED")
    print(f"\n{n_ok} formulas usable, {n_bad} failed. "
          f"Failed formulas will be dropped and their columns demoted to immutable.")
    if n_bad:
        print("Check 'act/pred' on the failures: a stable ratio near 1e6, 8, or "
              "0.5 is a unit or convention error, not a wrong dependency.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {
            "dataset": args.dataset,
            "csv": args.csv,
            "n_rows_checked": int(len(df)),
            "thresholds": {
                "verified_frac": VERIFIED_FRAC, "verified_rtol": VERIFIED_RTOL,
                "approx_frac": APPROX_FRAC, "approx_rtol": APPROX_RTOL,
            },
            "formulas": formulas,
            "predicates": predicates,
            "duplicates": dups,
        },
        indent=2,
    ))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()