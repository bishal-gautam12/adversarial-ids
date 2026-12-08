"""Stage 0: compute a SESSION-AWARE train/test assignment on the raw CSVs.

Why this runs before preprocessing
----------------------------------
Session grouping needs Src IP / Dst IP. Those are identifier columns, dropped by
the loader before anything reaches a model (they leak, and one of them -- 'id' --
already did once). So the grouping has to happen here, on the raw frame, and the
verdict is carried forward as a joinable table rather than recomputed later.

The join key is the COMPOSITE (source file, row id), not a positional index.
CICIDS2017's 'id' restarts at 1 in every CSV, so 'id' alone is not unique across
the concatenated frame. A keyed join means a row-order or row-count mismatch
between this script and preprocessing RAISES; a positional merge would instead
succeed and hand back a silently scrambled split, which looks exactly like a
working pipeline.

What "session" means here
-------------------------
An UNORDERED (Src IP, Dst IP) pair: the host-to-host conversation. Unordered
matters -- A->B and B->A are the same conversation, and treating them as two
sessions would let a request land in train and its own reply land in test, which
is precisely the leak this is meant to close.

Whole sessions are assigned to one side, stratified-random: sessions are graded
attack-bearing or benign-only, shuffled within each stratum, then accumulated
into test until that stratum's ROW count reaches test_size. Stratifying on the
session grade keeps attack-bearing conversations proportionally represented on
both sides; accumulating on rows (not session count) is what makes the achieved
test fraction land near the target despite wildly uneven session sizes.

Because sessions are indivisible, the achieved fraction will not hit test_size
exactly. The script reports what it actually achieved -- check it.

Usage:
    python scripts/00_make_session_split.py
    python scripts/00_make_session_split.py --test-size 0.2 --seed 42
    python scripts/00_make_session_split.py --data data/raw/cicids2017 --ordered-pair
"""
import _bootstrap  # noqa: F401

import argparse
import glob
import os

import numpy as np
import pandas as pd

from src.utils import KEY_FILE, KEY_ROW, KEY_SPLIT, get_logger

log = get_logger("session_split")

SRC_CANDIDATES = ["Src IP", "Source IP", "srcip"]
DST_CANDIDATES = ["Dst IP", "Destination IP", "dstip"]
SPORT_CANDIDATES = ["Src Port", "Source Port", "sport"]
DPORT_CANDIDATES = ["Dst Port", "Destination Port", "dsport"]
PROTO_CANDIDATES = ["Protocol", "proto"]
LABEL_CANDIDATES = ["Label", "label"]


def _pick(cols, candidates, what):
    for c in candidates:
        if c in cols:
            return c
    raise ValueError(f"Could not find the {what} column. Looked for {candidates}; "
                     f"the CSV has {sorted(cols)[:12]}...")


def load_keys(path: str) -> pd.DataFrame:
    """Read ONLY the columns needed to group sessions, plus the identity key.

    Reads the raw CSVs directly rather than going through load_dataset(), because
    the loader drops exactly the identifier columns this needs.
    """
    files = sorted(glob.glob(os.path.join(path, "*.csv"))) if os.path.isdir(path) else [path]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {path!r}")
    log.info("Reading %d file(s) from %s", len(files), path)

    wanted = set(SRC_CANDIDATES + DST_CANDIDATES + SPORT_CANDIDATES
                 + DPORT_CANDIDATES + PROTO_CANDIDATES + LABEL_CANDIDATES + ["id"])
    frames = []
    for f in files:
        fr = pd.read_csv(f, usecols=lambda c: c.strip() in wanted, low_memory=False)
        fr.columns = [c.strip() for c in fr.columns]
        fr[KEY_FILE] = os.path.basename(f)
        # Must match the loader's key exactly: 'id' when present, else 1..N.
        fr[KEY_ROW] = fr["id"].to_numpy() if "id" in fr.columns else np.arange(1, len(fr) + 1)
        frames.append(fr)
        log.info("  %-14s %8d rows", os.path.basename(f), len(fr))
    return pd.concat(frames, ignore_index=True)


def build_sessions(df: pd.DataFrame, key: str = "flowid") -> pd.DataFrame:
    """Add `session`, `cat` (attack category) and binary `is_attack` columns.

    Both key choices canonicalise their endpoints as an UNORDERED pair, so a
    request and its own reply are ONE session. Without that, A->B could land in
    train while B->A lands in test -- the exact leak this is meant to close.

      flowid    the 5-tuple connection (endpoints + protocol). ~1.08M sessions
                on CICIDS2017. Stops near-duplicate burst records of the SAME
                connection spanning the split, while staying fine-grained enough
                that every attack type can appear on both sides.
      hostpair  the (Src IP, Dst IP) conversation. ~62k sessions. Far coarser --
                and on CICIDS2017 each attack campaign is essentially one host
                pair, so this partitions by ATTACK TYPE, not by conversation.
                See the warning in main().
    """
    src = _pick(df.columns, SRC_CANDIDATES, "source IP")
    dst = _pick(df.columns, DST_CANDIDATES, "destination IP")
    lab = _pick(df.columns, LABEL_CANDIDATES, "label")

    a = df[src].astype(str)
    b = df[dst].astype(str)
    if key == "flowid":
        # Endpoint = ip:port. Sorting the two endpoints makes the 5-tuple
        # direction-independent. Built from component columns rather than
        # parsing the 'Flow ID' string, so it does not depend on that format.
        sp = _pick(df.columns, ["Src Port", "Source Port", "sport"], "source port")
        dp = _pick(df.columns, ["Dst Port", "Destination Port", "dsport"], "destination port")
        proto = _pick(df.columns, ["Protocol", "proto"], "protocol")
        a = a + ":" + df[sp].astype(str)
        b = b + ":" + df[dp].astype(str)
        tail = "|" + df[proto].astype(str)
    else:
        tail = ""

    av, bv = a.to_numpy(), b.to_numpy()
    lo = np.where(av <= bv, av, bv)
    hi = np.where(av <= bv, bv, av)
    df["session"] = pd.Series(lo).str.cat(pd.Series(hi), sep="|") + tail

    df["cat"] = df[lab].astype(str).str.strip()
    df["is_attack"] = (df["cat"].str.upper() != "BENIGN").astype(int)
    return df


def assign(df: pd.DataFrame, test_size: float, seed: int) -> pd.DataFrame:
    """Assign whole sessions to train/test, stratified-random on session grade."""
    per_session = df.groupby("session", sort=False).agg(
        n_rows=("is_attack", "size"), n_attack=("is_attack", "sum"),
    )
    # Grade each session by the attack category it carries (its dominant
    # non-benign label), so stratification is per ATTACK TYPE, not merely
    # attack-vs-benign. Without this a small attack class lands entirely on one
    # side even while the overall attack rate looks balanced -- which is exactly
    # what the coarse host-pair key does on CICIDS2017.
    atk = df.loc[df["is_attack"] == 1]
    vc = atk.groupby(["session", "cat"], sort=False).size().reset_index(name="n")
    dom = (vc.sort_values("n").drop_duplicates("session", keep="last")
             .set_index("session")["cat"])
    per_session["grade"] = dom.reindex(per_session.index).fillna("BENIGN")
    log.info("%d sessions over %d rows, %d distinct grade(s)",
             len(per_session), len(df), per_session["grade"].nunique())

    rng = np.random.default_rng(seed)
    test_sessions, unsplittable = set(), []
    for grade, block in per_session.groupby("grade", sort=False):
        sizes_all = block["n_rows"].to_numpy()
        if len(block) == 1:
            # A single session cannot appear on both sides. Keep it in TRAIN so
            # the class is at least learnable, and surface it rather than let it
            # quietly become a train-only or test-only class.
            unsplittable.append((grade, int(sizes_all.sum())))
            continue
        order = rng.permutation(len(block))
        sessions = block.index.to_numpy()[order]
        sizes = sizes_all[order]
        target = test_size * sizes.sum()
        # Accumulate whole sessions until this stratum's row target is met.
        taken = np.cumsum(sizes) <= target
        if not taken.any():          # first session already exceeds the target
            taken[0] = True
        test_sessions.update(sessions[taken].tolist())
        log.info("  %-40s %6d/%-6d sessions -> test (%7d/%-7d rows, %.3f)",
                 grade, int(taken.sum()), len(block),
                 int(sizes[taken].sum()), int(sizes.sum()),
                 sizes[taken].sum() / max(sizes.sum(), 1))
    for grade, n in unsplittable:
        log.warning("'%s' has a single session (%d rows): train-only, cannot be "
                    "evaluated. No grouping can split it.", grade, n)

    df[KEY_SPLIT] = np.where(df["session"].isin(test_sessions), "test", "train")
    return df


def report(df: pd.DataFrame) -> None:
    n = len(df)
    te = df[KEY_SPLIT] == "test"
    tr = ~te
    print("\n================ SESSION SPLIT ================")
    print(f"  rows              train={int(tr.sum()):>9,}  test={int(te.sum()):>9,}"
          f"   (test fraction {te.mean():.4f})")
    for name, mask in (("train", tr), ("test", te)):
        sub = df.loc[mask, "is_attack"]
        print(f"  {name:<5} attack rate  {sub.mean():.4f}   "
              f"({int(sub.sum()):,} attack / {int(len(sub)):,})")
    overlap = set(df.loc[tr, "session"]) & set(df.loc[te, "session"])
    print(f"  sessions spanning both sides: {len(overlap)}   (must be 0)")
    if overlap:
        raise AssertionError("session split is broken: sessions appear on both sides")

    # Per-category coverage is THE diagnostic for a session split. A class with
    # zero test rows cannot be evaluated; zero train rows cannot be learned.
    ct = pd.crosstab(df["cat"], df[KEY_SPLIT])
    for col in ("train", "test"):
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["train", "test"]].sort_values("train", ascending=False)
    ct["test_frac"] = (ct["test"] / (ct["train"] + ct["test"])).round(4)
    print("\n  per-category coverage:")
    print("\n".join("    " + ln for ln in ct.to_string().splitlines()))

    no_test = ct.index[(ct["test"] == 0) & (ct["train"] > 0)].tolist()
    no_train = ct.index[(ct["train"] == 0) & (ct["test"] > 0)].tolist()
    if no_test:
        print(f"\n  WARNING  {len(no_test)} category(ies) have ZERO test rows "
              f"(cannot be evaluated): {no_test}")
    if no_train:
        print(f"  WARNING  {len(no_train)} category(ies) have ZERO train rows "
              f"(cannot be learned): {no_train}")
    if not (no_test or no_train):
        print("\n  every category appears on both sides.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--data", default=None,
                    help="raw CSV dir (default: the dataset's path from config.yaml)")
    ap.add_argument("--test-size", type=float, default=None,
                    help="default: split.test_size from config.yaml")
    ap.add_argument("--seed", type=int, default=None, help="default: seed from config.yaml")
    ap.add_argument("--session-key", choices=("flowid", "hostpair"), default="flowid",
                    help="flowid = 5-tuple connection (default, recommended); "
                         "hostpair = (Src IP, Dst IP) conversation (far coarser)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing assignment file")
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config()
    data = args.data or cfg["datasets"][args.dataset]["path"]
    test_size = args.test_size if args.test_size is not None else cfg["split"]["test_size"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    out = args.out or os.path.join("results", args.dataset,
                                   "split_assignment.parquet")
    # The saved results/cicids2017/split_assignment.parquet was NOT made by this
    # script (it uses a (Src IP, Dst IP, Dst Port, Protocol) key with a 30s window
    # and groups rare families -- see split_report.json). Every reported number
    # depends on it. Overwriting it silently would invalidate all of them.
    if os.path.exists(out) and not args.force:
        raise SystemExit(
            f"Refusing to overwrite {out}: every saved result was computed on that "
            f"split. Pass --out <new path> to write elsewhere, or --force to replace it."
        )

    if args.session_key == "hostpair":
        log.warning("session-key=hostpair: on CICIDS2017 each attack campaign is "
                    "essentially ONE host pair, so this partitions by attack type "
                    "-- expect whole attack classes to be absent from one side. "
                    "Check the per-category table below before using this.")

    df = load_keys(data)
    df = build_sessions(df, key=args.session_key)
    df = assign(df, test_size=test_size, seed=seed)
    report(df)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    df[[KEY_FILE, KEY_ROW, KEY_SPLIT]].to_parquet(out, index=False)
    print(f"\nWrote {out}  ({len(df):,} rows)")
    print("preprocess() will join this on the composite key and split on it.")


if __name__ == "__main__":
    main()
