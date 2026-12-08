"""Validate the DERIVED-feature formulas against real, unperturbed rows.

Run this BEFORE any attack. It answers the question an examiner will ask —
"how do you know those features are derived?" — with a measured number instead
of an assertion.

Why this exists
---------------
src/dependencies.py DECLARES that e.g. `Fwd Packet Length Mean` equals
`Total Length of Fwd Packet / Total Fwd Packet`. That is a claim about what
the flow exporter (CICFlowMeter) computed. If the claim is wrong, the
consistency-preserving attack "recomputes" a column to a value the real
extractor would never have produced, and the whole naive-vs-consistent
contrast rests on a false premise. This script checks each formula against
the values the extractor actually stored, in ORIGINAL units (formulas do not
survive per-feature MinMax scaling).

Reading the output
------------------
  VERIFIED  >=99% of rows within 1e-3 relative error. Treat as an identity:
            recompute it in the consistent attack, never perturb it directly.
  APPROX    >=90% of rows within 1e-2. Usable, but report the residual in the
            thesis rather than calling it exact.
  FAILED    The formula does not describe this column. Do NOT recompute it —
            demote the column to immutable (drop it from the derived registry)
            and say so, rather than silently trusting it.
  MISSING   Target or input column absent from the CSV (e.g. dropped upstream).

The `act/pred` column is the diagnostic: a FAILED formula whose median
actual/predicted ratio sits stably near 1e6, 8, 2 or 0.5 is a unit or
convention error (microseconds vs seconds, bits vs bytes, one-sided vs
two-sided count), not a wrong dependency — fix the formula and re-run.

Usage
-----
    python scripts/validate_constraints.py
    python scripts/validate_constraints.py --data data/raw/cicids2017 --sample 200000
    python scripts/validate_constraints.py --dataset unsw_nb15 --data data/raw/unsw_nb15
"""
import _bootstrap  # noqa: F401

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from src.dependencies import _REGISTRY, _resolve
from src.utils import get_logger

log = get_logger("validate_constraints")

# Grading thresholds. Tight band decides VERIFIED, loose band decides APPROX.
VERIFIED_FRAC, VERIFIED_RTOL = 0.99, 1e-3
APPROX_FRAC, APPROX_RTOL = 0.90, 1e-2

# Identifier / label columns that are not features; harmless to keep, but
# dropping them keeps the duplicate-column report readable.
_JUNK = ["id", "Id", "ID", "Unnamed: 0", "Flow ID", "Src IP", "Source IP",
         "Dst IP", "Destination IP", "Timestamp", "Attempted Category"]


def load_raw(path: str, sample: int, seed: int = 42) -> pd.DataFrame:
    """Load rows in ORIGINAL units — no scaling, no dedup, no NaN drop.

    Deliberately does NOT reuse src.preprocess: we want the values exactly as
    the flow exporter wrote them, since that is what the formulas claim to
    reproduce. Accepts a directory of CSVs or a single CSV.
    """
    files = sorted(glob.glob(os.path.join(path, "*.csv"))) if os.path.isdir(path) else [path]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {path!r}")
    log.info("Reading %d file(s) from %s", len(files), path)

    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in _JUNK if c in df.columns])
    df = df.replace([np.inf, -np.inf], np.nan)

    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
    return df


def relative_error(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Relative error with an absolute floor of 1, so rows where the predicted
    value is ~0 (very common: single-packet flows have IAT 0) do not blow the
    ratio up to infinity and dominate the verdict."""
    return np.abs(actual - predicted) / np.maximum(np.abs(predicted), 1.0)


def check_formulas(df: pd.DataFrame, dataset: str) -> dict:
    """Grade every DerivedFeature in the registry against the real columns."""
    specs = _REGISTRY[dataset.lower()]
    name_to_idx = {c: i for i, c in enumerate(df.columns)}

    results = {}
    for spec in specs:
        target = _resolve(spec.name, name_to_idx)
        bases = [_resolve(b, name_to_idx) for b in spec.bases]
        entry = {"declared_name": spec.name, "declared_bases": list(spec.bases)}

        if target is None or any(b is None for b in bases):
            absent = ([spec.name] if target is None else []) + \
                     [b for b, r in zip(spec.bases, bases) if r is None]
            entry.update(verdict="MISSING", reason=f"column(s) absent: {absent}")
            results[spec.name] = entry
            continue
        entry["resolved_name"] = target
        entry["resolved_bases"] = bases

        actual = df[target].to_numpy(dtype=np.float64)
        try:
            predicted = np.asarray(
                spec.raw_formula(*[df[b].to_numpy(dtype=np.float64) for b in bases]),
                dtype=np.float64,
            )
        except Exception as exc:  # noqa: BLE001
            entry.update(verdict="ERROR", reason=str(exc))
            results[spec.name] = entry
            continue

        finite = np.isfinite(actual) & np.isfinite(predicted)
        n = int(finite.sum())
        if n == 0:
            entry.update(verdict="ERROR", reason="no finite rows to compare")
            results[spec.name] = entry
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

        # A stable actual/predicted ratio is the tell for a unit/convention
        # error rather than a genuinely wrong dependency.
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
            median_rel_error=float(f"{np.median(err):.8g}"),
            p95_rel_error=float(f"{np.percentile(err, 95):.8g}"),
            median_actual_over_predicted=round(med_ratio, 6),
        )
        results[spec.name] = entry
    return results


def report(formulas: dict) -> tuple:
    order = {"VERIFIED": 0, "APPROX": 1, "FAILED": 2, "MISSING": 3, "ERROR": 4}
    print(f"\n{'FORMULA (derived column)':<28} {'VERDICT':<9} {'<1e-3':>7} {'<1e-2':>7} "
          f"{'med.err':>11} {'act/pred':>10}")
    print("-" * 76)
    for name, r in sorted(formulas.items(), key=lambda kv: (order.get(kv[1]["verdict"], 9), kv[0])):
        if r["verdict"] in ("MISSING", "ERROR"):
            print(f"{name:<28} {r['verdict']:<9} {r.get('reason', '')}")
        else:
            print(f"{name:<28} {r['verdict']:<9} "
                  f"{r['frac_within_1e_3']:>7.3f} {r['frac_within_1e_2']:>7.3f} "
                  f"{r['median_rel_error']:>11.2e} {r['median_actual_over_predicted']:>10.4f}")

    n_ok = sum(1 for r in formulas.values() if r["verdict"] in ("VERIFIED", "APPROX"))
    n_bad = sum(1 for r in formulas.values() if r["verdict"] == "FAILED")
    print(f"\n{n_ok} formula(s) usable, {n_bad} failed, {len(formulas)} declared.")
    if n_bad:
        print("FAILED formulas must not be recomputed by the consistent attack.")
        print("Check 'act/pred': a stable ratio (1e6, 8, 2, 0.5) is a unit or")
        print("convention error in the formula, not a wrong dependency.")
    return n_ok, n_bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cicids2017", choices=list(_REGISTRY))
    ap.add_argument("--data", default=None,
                    help="CSV file or directory of CSVs in ORIGINAL units "
                         "(default: the dataset's path from config.yaml)")
    ap.add_argument("--sample", type=int, default=200_000, help="rows to check; 0 = all")
    ap.add_argument("--out", default=None,
                    help="JSON verdict file (default results/<dataset>/derived_verified.json)")
    args = ap.parse_args()

    data = args.data
    if data is None:
        from src.config import load_config
        cfg = load_config()
        data = cfg["datasets"][args.dataset]["path"]
        if not data:
            ap.error(f"dataset '{args.dataset}' has no path in config.yaml; pass --data")

    df = load_raw(data, args.sample)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns (original units) from {data}")

    formulas = check_formulas(df, args.dataset)
    n_ok, n_bad = report(formulas)

    out = args.out or os.path.join("results", args.dataset, "derived_verified.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "dataset": args.dataset,
            "source": data,
            "n_rows_checked": int(len(df)),
            "thresholds": {
                "verified_frac": VERIFIED_FRAC, "verified_rtol": VERIFIED_RTOL,
                "approx_frac": APPROX_FRAC, "approx_rtol": APPROX_RTOL,
            },
            "formulas": formulas,
        }, fh, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
