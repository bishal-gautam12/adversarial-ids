"""Stage 0 for UNSW-NB15: time-based train/test assignment on the original files.

THE SPLIT
---------
UNSW-NB15 was captured on two days (22 Jan 2015 and 18 Feb 2015; see
results/unsw_nb15/audit.json). Within each capture period the earliest
(1 - test_size) of the flows, by start time (Stime), go to train and the rest to
test. Splitting each period separately keeps every attack category on both
sides; a single chronological cut would put most of the February day, and
most attacks, in test. The cut is placed at a whole second, so flows that
start in the same second stay on one side.

DUPLICATES
----------
20.6% of the rows repeat an earlier feature vector (Generic attacks: 91%).
A test row whose features also occur in train measures memorisation, not
detection, so such test rows are assigned "drop" and preprocessing removes
them. Duplicates within one side are removed by preprocess() as for
CICIDS2017. Features are compared exactly as preprocess() sees them: the
loader's output with identifiers and times removed, blanks filled with 0,
32-bit floats.

Writes results/unsw_nb15/split_assignment.parquet (KEY_FILE, KEY_ROW,
KEY_SPLIT in {train, test, drop}) and split_report.json; refuses to
overwrite them.

    python scripts/00_make_unsw_split.py              # test_size from config (0.3)
"""
import _bootstrap  # noqa: F401

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.config import load_config
from src.data_loaders import UNSW_COLUMNS, UNSW_ID_COLUMNS, read_unsw_raw_file, unsw_raw_files
from src.utils import KEY_FILE, KEY_ROW, KEY_SPLIT

FEATURES = [c for c in UNSW_COLUMNS if c not in UNSW_ID_COLUMNS + ["attack_cat", "Label"]]
GAP_S = 3600


def main():
    cfg = load_config()
    ds = cfg["datasets"]["unsw_nb15"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-size", type=float, default=ds.get("test_size", cfg["split"]["test_size"]))
    ap.add_argument("--out", default="results/unsw_nb15/split_assignment.parquet")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    rep_path = os.path.join(os.path.dirname(args.out), "split_report.json")
    for p in (args.out, rep_path):
        if os.path.exists(p) and not args.force:
            raise SystemExit(f"Refusing to overwrite {p}; pass --force to replace it.")

    files = unsw_raw_files(ds["path"])
    if len(files) != 4:
        raise SystemExit(f"expected the 4 original UNSW-NB15 files in {ds['path']}, found {files}")
    parts = []
    for f in files:
        df = read_unsw_raw_file(f, blank_policy="zero", float_dtype=ds.get("float_dtype", "float32"),
                                keep_ids=True)
        parts.append(pd.DataFrame({
            KEY_FILE: os.path.basename(f), KEY_ROW: np.arange(1, len(df) + 1),
            "stime": df["Stime"].to_numpy(), "label": df["Label"].to_numpy(np.int8),
            "cat": df["attack_cat"].to_numpy(),
            "h": pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy(),
        }))
        print(f"  {os.path.basename(f)}: {len(df):,} rows")
        del df
    a = pd.concat(parts, ignore_index=True)
    del parts

    # capture periods
    ts = np.sort(a["stime"].to_numpy())
    starts = np.concatenate([[ts[0]], ts[1:][np.diff(ts) > GAP_S]])
    a["period"] = np.searchsorted(starts, a["stime"].to_numpy(), side="right")

    # within each period: the last test_size of the rows, by start time, are test
    split = np.full(len(a), "train", dtype=object)
    periods = {}
    for p, g in a.groupby("period"):
        st = np.sort(g["stime"].to_numpy())
        cut = st[int(np.floor((1 - args.test_size) * len(st)))]
        te = g.index[g["stime"].to_numpy() >= cut]
        split[te] = "test"
        periods[int(p)] = {"first_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(st[0]))),
                           "last_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(st[-1]))),
                           "cut_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(cut))),
                           "rows": int(len(g)), "test_rows": int(len(te))}
    a[KEY_SPLIT] = split

    # test rows whose features also occur in train -> drop
    train_h = set(a.loc[a[KEY_SPLIT] == "train", "h"].to_numpy().tolist())
    te = (a[KEY_SPLIT] == "test").to_numpy()
    seen = np.zeros(len(a), bool)
    seen[te] = np.fromiter((h in train_h for h in a.loc[te, "h"].to_numpy()), bool, count=int(te.sum()))
    a.loc[seen, KEY_SPLIT] = "drop"

    # after preprocess's own de-duplication (first copy kept within each side)
    nd = (a[KEY_SPLIT] != "drop").to_numpy()
    kept = np.zeros(len(a), bool)
    kept[nd] = ~a.loc[nd, "h"].duplicated().to_numpy()   # no vector is on both sides any more
    rep = {"test_size": args.test_size, "periods": periods, "rows": int(len(a)),
           "assigned": {k: int(v) for k, v in a[KEY_SPLIT].value_counts().items()},
           "test_rows_dropped_as_seen_in_train": int(seen.sum()),
           "test_attack_rows_dropped_as_seen_in_train": int((seen & (a["label"] == 1)).sum()),
           "after_dedup": {}}
    for side in ("train", "test"):
        m = kept & (a[KEY_SPLIT] == side)
        rep["after_dedup"][side] = {"rows": int(m.sum()), "attacks": int(a.loc[m, "label"].sum()),
                                    "per_category": {k: int(v) for k, v in a.loc[m, "cat"].value_counts().items()}}
    ct = pd.crosstab(a["cat"], a[KEY_SPLIT])
    rep["assigned_per_category"] = {k: {c: int(ct.loc[k, c]) for c in ct.columns} for k in ct.index}

    print("\n================ UNSW-NB15 SPLIT ================")
    for p, v in periods.items():
        print(f"  period {p}: {v['first_utc']} .. {v['last_utc']} UTC, cut at {v['cut_utc']}: "
              f"{v['test_rows']:,} of {v['rows']:,} rows -> test")
    print(f"  assigned: {rep['assigned']}  ({rep['test_attack_rows_dropped_as_seen_in_train']:,} of the "
          f"dropped test rows are attacks)")
    print("  after de-duplication [train, test] per category:")
    for k in sorted(ct.index):
        tr, tt = (rep["after_dedup"][s]["per_category"].get(k, 0) for s in ("train", "test"))
        print(f"    {k:15s} {tr:>9,} {tt:>9,}")
    for s in ("train", "test"):
        r = rep["after_dedup"][s]
        print(f"  {s}: {r['rows']:,} rows, {r['attacks']:,} attacks ({100 * r['attacks'] / r['rows']:.1f}%)")
    missing = [k for k in ct.index if min(rep["after_dedup"][s]["per_category"].get(k, 0) for s in ("train", "test")) == 0]
    if missing:
        print(f"  WARNING: categories absent from one side: {missing}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    a[[KEY_FILE, KEY_ROW, KEY_SPLIT]].to_parquet(args.out, index=False)
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(f"\nWrote {args.out} and {rep_path}")


if __name__ == "__main__":
    main()
