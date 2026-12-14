"""Build the evaluation artifacts the experiments/ drivers read.

These were produced by code that never made it into the repository. This
script is that code, rebuilt and CHECKED against the saved files:

  bounds            processed/bounds.joblib + bounds.json
                    Per-feature valid range (src.constraints.Bounds) learned from
                    the TRAINING split in raw units.
  novelty           processed/novelty_test.npy
                    Euclidean distance (scaled space) from each attack test row
                    to its nearest training row; NaN for benign rows. Small =
                    the test flow has a near-duplicate in training ("memorised").
  families          processed/attack_type_test.npy
                    Attack family per test row (tiny families grouped as 'rare'),
                    aligned with x_test. Rebuilt from the raw CSVs + the saved
                    split_assignment.parquet, matched to x_test by row content.
  clean_per_family  clean_per_family.json
                    Clean detection rate per attack family per classical model.

Default mode only COMPARES a rebuilt artifact with the saved one and reports
the agreement; nothing is written. Every reported number depends on the saved
files, so replacing one is a deliberate act:

  python scripts/build_eval_artifacts.py                      # check all
  python scripts/build_eval_artifacts.py --only bounds novelty
  python scripts/build_eval_artifacts.py --write              # write MISSING files only
  python scripts/build_eval_artifacts.py --write --force      # also overwrite existing

Known differences from the saved files (measured, see README):
  * bounds.joblib  -- identical except 'Fwd Header Length', which the saved file
    did not integer-widen (it was added to INTEGER_FEATURES later). That feature
    is Tier C and never clipped by any projection, so no result depends on it.
    The saved bounds.json is from an OLDER 0.1-99.9 percentile run and does not
    describe bounds.joblib; --write --force bounds fixes that.
  * novelty        -- the saved values came from an APPROXIMATE nearest-neighbour
    search (always >= the exact distance). This script computes the exact one.
"""
import _bootstrap  # noqa: F401

import argparse
import glob
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, processed_dir, results_dir, split_assignment_path
from src.constraints import Bounds
from src.schema import Schema

ALL = ("bounds", "novelty", "families", "clean_per_family")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _row_hash(x):
    """64-bit hash of each row's exact float32 bit pattern (-0.0 folded to 0.0)."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32) + np.float32(0.0))
    return pd.util.hash_pandas_object(pd.DataFrame(x.view(np.uint32)), index=False).to_numpy()


def _save(path, obj, kind, args):
    exists = os.path.exists(path)
    if not args.write:
        return
    if exists and not args.force:
        print(f"    kept existing {path} (pass --force to overwrite)")
        return
    if kind == "npy":
        np.save(path, obj, allow_pickle=obj.dtype == object)
    elif kind == "joblib":
        joblib.dump(obj, path)
    else:
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2)
    print(f"    WROTE {path}")


# --------------------------------------------------------------------------- #
# bounds
# --------------------------------------------------------------------------- #
def build_bounds(ctx, args):
    print("\n[bounds] Bounds(inverse_transform(x_train))")
    raw = ctx["scaler"].inverse_transform(ctx["x_train"].astype(np.float64))
    b = Bounds(raw, ctx["schema"])
    del raw
    p = os.path.join(ctx["proc"], "bounds.joblib")
    if os.path.exists(p):
        old = joblib.load(p)
        for side in ("lo", "hi"):
            a, o = getattr(b, side), getattr(old, side)
            diff = np.where(~np.isclose(a, o, rtol=1e-12, atol=0))[0]
            tag = "identical" if len(diff) == 0 else \
                f"differ on {[ctx['names'][i] for i in diff]} (max abs {np.abs(a - o)[diff].max():.4g})"
            print(f"    {side}: {tag}")
    pj = os.path.join(ctx["proc"], "bounds.json")
    if os.path.exists(pj):
        oj = json.load(open(pj))
        stale = [n for n, (lo, hi) in b.to_dict().items()
                 if n in oj and not np.allclose([lo, hi], oj[n], rtol=1e-9)]
        print(f"    bounds.json: {len(stale)}/{len(oj)} features disagree with the rebuilt bounds"
              + (" (stale file)" if stale else ""))
    _save(p, b, "joblib", args)
    _save(pj, b.to_dict(), "json", args)


# --------------------------------------------------------------------------- #
# novelty
# --------------------------------------------------------------------------- #
def build_novelty(ctx, args):
    from sklearn.metrics import pairwise_distances_argmin_min

    y = ctx["y_test"]
    att = np.where(y == 1)[0]
    print(f"\n[novelty] exact Euclidean nearest-training-row distance for {len(att):,} "
          f"attack test rows (~8 min on a laptop CPU)")
    t0 = time.time()
    nov = np.full(len(y), np.nan)
    step = 5000
    for i in range(0, len(att), step):
        _, d = pairwise_distances_argmin_min(ctx["x_test"][att[i:i + step]], ctx["x_train"])
        nov[att[i:i + step]] = d
        print(f"    {min(i + step, len(att)):,}/{len(att):,}  ({time.time() - t0:.0f}s)", end="\r")
    print()

    p = os.path.join(ctx["proc"], "novelty_test.npy")
    if os.path.exists(p):
        old = np.load(p)
        m = np.isfinite(old) & np.isfinite(nov)
        same_nan = bool((np.isnan(old) == np.isnan(nov)).all())
        print(f"    NaN pattern (benign rows) matches saved: {same_nan}")
        print(f"    saved >= exact on {np.mean(old[m] >= nov[m] * (1 - 1e-6)):.4f} of rows; "
              f"equal (rtol 1e-4) on {np.mean(np.isclose(old[m], nov[m], rtol=1e-4)):.4f}")
        thr_old, thr_new = np.nanmedian(old[y == 1]), np.nanmedian(nov[y == 1])
        agree = np.mean((old[m] < thr_old) == (nov[m] < thr_new))
        print(f"    median-threshold: saved {thr_old:.3g}, exact {thr_new:.3g}; "
              f"memorised/novel label agrees on {agree:.4f} of attack rows")
    _save(p, nov, "npy", args)


# --------------------------------------------------------------------------- #
# families
# --------------------------------------------------------------------------- #
def build_families(ctx, args):
    cfg, ds = ctx["cfg"], ctx["dataset"]
    sp = split_assignment_path(cfg, ds)
    data = cfg["datasets"][ds]["path"]
    if not os.path.exists(sp):
        print(f"\n[families] skipped: {sp} not found")
        return
    files = sorted(glob.glob(os.path.join(data, "*.csv")))
    if not files:
        print(f"\n[families] skipped: no CSVs under {data}")
        return
    print(f"\n[families] raw CSVs + {os.path.basename(sp)}, matched to x_test by content")

    asg = pd.read_parquet(sp)
    test = asg.loc[asg["split"] == "test"]
    fam_by_key = test["report_family"]                      # index = row_key
    names, sc = ctx["names"], ctx["scaler"]
    want = set(names)

    hashes, fams = [], []
    offset = 0
    for f in files:
        base = os.path.basename(f)
        n_file = 0
        for chunk in pd.read_csv(f, usecols=lambda c: c.strip() in want,
                                 chunksize=200_000, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            g = np.arange(offset + n_file, offset + n_file + len(chunk))
            n_file += len(chunk)
            keep = np.isin(g, fam_by_key.index.to_numpy())
            if not keep.any():
                continue
            feat = chunk.loc[keep, names].apply(pd.to_numeric, errors="coerce")
            v = feat.to_numpy(dtype=np.float64)
            v[~np.isfinite(v)] = np.nan
            ok = np.isfinite(v).all(axis=1)           # preprocess drops NaN/Inf rows
            x = np.clip(sc.transform(v[ok].astype(np.float32)), 0.0, 1.0).astype(np.float32)
            hashes.append(_row_hash(x))
            fams.append(fam_by_key.loc[g[keep][ok]].to_numpy())
        print(f"    {base:14s} {n_file:>8,} rows read")
        offset += n_file
    if offset != asg.index.max() + 1:
        raise SystemExit(f"row count mismatch: CSVs have {offset:,} rows but the "
                         f"assignment indexes {asg.index.max() + 1:,}")

    lut = pd.DataFrame({"h": np.concatenate(hashes), "fam": np.concatenate(fams)})
    n_fam = lut.groupby("h")["fam"].nunique()
    ambiguous = set(n_fam.index[n_fam > 1])
    first = lut.drop_duplicates("h").set_index("h")["fam"]

    h_test = _row_hash(ctx["x_test"])
    fam = first.reindex(h_test).to_numpy()
    found = pd.notna(fam)
    amb = np.isin(h_test, list(ambiguous))
    fam = np.where(found, fam, "UNMATCHED").astype(object)
    print(f"    matched {found.mean():.6f} of {len(h_test):,} x_test rows; "
          f"{amb.sum():,} rows' content occurs with >1 family (resolved by file order)")
    consistent = np.mean((fam == "BENIGN") == (ctx["y_test"] == 0))
    print(f"    BENIGN family <=> y_test==0 on {consistent:.6f} of rows")

    p = os.path.join(ctx["proc"], "attack_type_test.npy")
    if os.path.exists(p):
        old = np.load(p, allow_pickle=True)
        eq = fam == old
        print(f"    equals saved attack_type_test.npy on {eq.mean():.6f} of rows "
              f"({(~eq).sum():,} differ; {(~eq & amb).sum():,} of those are ambiguous rows)")
    if not found.all():
        print("    NOT writing: some x_test rows could not be matched to a raw row")
        return
    _save(p, fam, "npy", args)


# --------------------------------------------------------------------------- #
# clean_per_family
# --------------------------------------------------------------------------- #
def build_clean_per_family(ctx, args):
    print("\n[clean_per_family] detection rate per family (SVM takes several minutes)")
    fp = os.path.join(ctx["proc"], "attack_type_test.npy")
    if not os.path.exists(fp):
        print("    skipped: attack_type_test.npy missing")
        return
    fam = np.load(fp, allow_pickle=True)
    y, x = ctx["y_test"], ctx["x_test"]
    mdir = os.path.join(results_dir(ctx["cfg"], ctx["dataset"]), "models")
    out = {}
    for name in ("RandomForest", "XGBoost", "SVM", "MLP"):
        mp = os.path.join(mdir, "MLP.pt" if name == "MLP" else f"{name}.joblib")
        if not os.path.exists(mp):
            continue
        t0 = time.time()
        if name == "MLP":   # the CICIDS2017 file predates this and has no MLP entry
            from src.models_neural import mlp_predict
            from src.pipeline import load_mlp
            pred = mlp_predict(load_mlp(ctx["cfg"], ctx["dataset"]), x)
        else:
            pred = joblib.load(mp).predict(x)
        out[name] = {}
        for f in pd.unique(fam[y == 1]):
            m = (fam == f) & (y == 1)
            out[name][str(f)] = {"n": int(m.sum()), "detection_rate": float((pred[m] == 1).mean())}
        print(f"    {name:12s} done ({time.time() - t0:.0f}s)")

    p = os.path.join(results_dir(ctx["cfg"], ctx["dataset"]), "clean_per_family.json")
    if os.path.exists(p):
        old = json.load(open(p))
        worst = 0.0
        for name, fams in old.items():
            for f, r in fams.items():
                new = out.get(name, {}).get(f)
                if new is None or new["n"] != r["n"]:
                    print(f"    {name}/{f}: n differs or missing ({r['n']} vs {new})")
                    worst = np.inf
                else:
                    worst = max(worst, abs(new["detection_rate"] - r["detection_rate"]))
        print(f"    max |detection_rate - saved| = {worst:.3g}")
    _save(p, out, "json", args)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--only", nargs="+", choices=ALL, default=list(ALL))
    ap.add_argument("--write", action="store_true", help="write artifacts that do not exist yet")
    ap.add_argument("--force", action="store_true", help="with --write: also overwrite existing ones")
    args = ap.parse_args()

    cfg = load_config()
    proc = processed_dir(cfg, args.dataset)
    names = json.load(open(os.path.join(proc, "feature_names.json")))
    ctx = dict(
        cfg=cfg, dataset=args.dataset, proc=proc, names=names, schema=Schema(names),
        scaler=joblib.load(os.path.join(proc, "scaler.joblib")),
        x_train=np.load(os.path.join(proc, "x_train.npy")),
        x_test=np.load(os.path.join(proc, "x_test.npy")),
        y_test=np.load(os.path.join(proc, "y_test.npy")),
    )
    mode = "check only" if not args.write else ("write (overwrite)" if args.force else "write missing")
    print(f"dataset={args.dataset}  mode={mode}")
    steps = dict(bounds=build_bounds, novelty=build_novelty,
                 families=build_families, clean_per_family=build_clean_per_family)
    for k in ALL:
        if k in args.only:
            steps[k](ctx, args)


if __name__ == "__main__":
    main()
