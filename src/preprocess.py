"""Preprocessing (proposal section 3.2.2).

Decisions made here, with reasons you should be ready to defend:

* MinMax scaling to [0, 1] (not StandardScaler). For adversarial work this
  matters: an L-inf budget of eps means "eps of each feature's full range",
  which is interpretable and comparable across features. StandardScaler would
  make eps mean different things per feature.

* Class imbalance is handled by CLASS WEIGHTING by default, not SMOTE.
  SMOTE on network-flow data can synthesise records that violate the same
  feature dependencies we are trying to respect in the attack model, and if
  applied before the split it leaks. SMOTE is available via config but off by
  default, and is only ever fit on the training split.

* Time-aware split when a timestamp exists. A random split lets near-duplicate
  flows from the same burst land in both train and test, inflating accuracy.
  Chronological split (train = earlier, test = later) is closer to deployment.

* SESSION-AWARE split when a `split_assignment` is supplied (see
  scripts/00_make_session_split.py). Even a chronological split can leak: two
  records of the same host-to-host conversation are near-duplicates, and a cut
  through the middle of that conversation puts one on each side. A session split
  assigns whole (Src IP, Dst IP) conversations to one side, so no conversation
  spans the boundary. It overrides the time-aware/random split when present.

  The assignment is computed on the RAW frame -- session grouping needs Src IP /
  Dst IP, which are dropped as identifiers before featurising -- and is joined
  back on the (KEY_FILE, KEY_ROW) composite key rather than a positional index,
  so a row-order mismatch raises instead of silently scrambling the split.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

from .utils import (KEY_FAMILY, KEY_FILE, KEY_GROW, KEY_PREFIX, KEY_ROW,
                    KEY_SPLIT, get_logger)

log = get_logger("preprocess")

_TIMESTAMP_CANDIDATES = ["Timestamp", "timestamp", "Stime", "stime"]
_CATEGORICAL_CANDIDATES = ["proto", "service", "state", "Protocol"]


@dataclass
class Preprocessed:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    scaler: MinMaxScaler
    # Attack family per row, aligned with x_train / x_test (None when the data
    # has no family information, e.g. synthetic). fam_test is what gets saved
    # as attack_type_test.npy for per-family reporting.
    fam_train: Optional[np.ndarray] = None
    fam_test: Optional[np.ndarray] = None


def _normalise_assignment(assignment: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Bring either split-assignment layout to reserved-key columns.

    Two layouts exist:

    * native -- written by scripts/00_make_session_split.py: columns
      (KEY_FILE, KEY_ROW, KEY_SPLIT), joined on (source file, per-file id).
    * saved  -- results/cicids2017/split_assignment.parquet, the split every
      reported number was computed on. Indexed by `row_key` (= KEY_GROW, the
      0-based position across all CSVs in sorted-name order) with columns
      `split`, `src_file` and `report_family` (tiny families grouped as
      'rare'). Joined on (source file, global row) -- including the file in
      the key means a different file set or ordering raises instead of
      silently shifting every row.

    Returns the normalised frame and the join-key columns.
    """
    a = assignment
    if all(c in a.columns for c in (KEY_FILE, KEY_ROW, KEY_SPLIT)):
        keep = [KEY_FILE, KEY_ROW, KEY_SPLIT] + ([KEY_FAMILY] if KEY_FAMILY in a.columns else [])
        return a[keep], [KEY_FILE, KEY_ROW]

    if "row_key" in a.columns or a.index.name == "row_key":
        a = a.reset_index() if a.index.name == "row_key" else a
        missing = [c for c in ("split", "src_file") if c not in a.columns]
        if missing:
            raise ValueError(f"split_assignment (row_key layout) is missing {missing}.")
        out = pd.DataFrame({
            KEY_FILE: a["src_file"].to_numpy(),
            KEY_GROW: a["row_key"].to_numpy(),
            KEY_SPLIT: a["split"].to_numpy(),
        })
        fam_col = next((c for c in ("report_family", "family") if c in a.columns), None)
        if fam_col is not None:
            out[KEY_FAMILY] = a[fam_col].to_numpy()
        return out, [KEY_FILE, KEY_GROW]

    raise ValueError(
        "Unrecognised split_assignment layout. Expected either columns "
        f"{[KEY_FILE, KEY_ROW, KEY_SPLIT]} or a `row_key` index with "
        f"`split`/`src_file`; got columns {list(a.columns)}."
    )


def _merge_split_assignment(df: pd.DataFrame, assignment: pd.DataFrame) -> pd.DataFrame:
    """Attach the precomputed session split on the composite identity key.

    Deliberately a keyed join, not a positional one. Row order and row count
    here must match nothing in particular -- if a key is missing, duplicated, or
    unmatched, this raises. A positional merge would instead succeed and hand
    back a silently mis-assigned split, which is the failure mode that matters:
    it looks exactly like a working pipeline.
    """
    assignment, keys = _normalise_assignment(assignment)
    missing_keys = [c for c in keys if c not in df.columns]
    if missing_keys:
        raise ValueError(
            f"Cannot join the session split: the frame is missing {missing_keys}. "
            f"The loader must attach the identity key (see load_cicids2017)."
        )

    n_before = len(df)
    merged = df.merge(
        assignment, on=keys, how="left", validate="one_to_one",
    )
    unmatched = int(merged[KEY_SPLIT].isna().sum())
    if unmatched:
        raise ValueError(
            f"{unmatched}/{n_before} rows got no split assignment. The assignment "
            f"was built from a different set of CSVs, or a different 'Attempted' "
            f"policy, than the one just loaded."
        )
    bad = set(pd.unique(merged[KEY_SPLIT])) - {"train", "test", "drop"}
    if bad:
        raise ValueError(f"split column contains unexpected value(s): {sorted(bad)}")
    # "drop": rows the split excludes from both sides (UNSW-NB15: test rows
    # whose features also occur in train). The CICIDS2017 assignment has none.
    dropped = (merged[KEY_SPLIT] == "drop").to_numpy()
    if dropped.any():
        merged = merged.loc[~dropped].reset_index(drop=True)
        log.info("Dropped %d rows assigned 'drop' by the split.", int(dropped.sum()))
    log.info("Joined session split on %s for %d rows.", tuple(keys), n_before)
    return merged


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    use_smote: bool = False,
    seed: int = 42,
    split_assignment: Optional[pd.DataFrame] = None,
) -> Preprocessed:
    df = df.copy()

    # 0. Join the session split FIRST, while every original row is still present.
    #    Nothing above may drop or reorder rows, or the join loses its meaning.
    if split_assignment is not None:
        df = _merge_split_assignment(df, split_assignment)

    # 1. Pull out and order by timestamp if present (for the split), then drop it.
    #    The split column rides along as a DataFrame column so this sort cannot
    #    desync it from its row.
    ts_col = next((c for c in _TIMESTAMP_CANDIDATES if c in df.columns), None)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        # NOTE: default (non-stable) sort. Rows sharing a timestamp may come out
        # in a different order on a different numpy/pandas build, which changes
        # which copy the duplicate removal below keeps. Left as-is so the saved
        # arrays stay reproducible with the code that made them; switching to
        # kind="stable" is a deliberate, results-changing decision.
        df = df.sort_values(ts_col).reset_index(drop=True)

    # 2. Separate target, split, family and reference columns from features.
    #    Every reserved (KEY_PREFIX) column is dropped here -- that is what stops
    #    an identity key from ever reaching a model as a feature.
    y = df["Label"].astype(int).values
    split_vec = df[KEY_SPLIT].to_numpy() if KEY_SPLIT in df.columns else None
    if KEY_FAMILY in df.columns:
        fam = df[KEY_FAMILY].astype(str).to_numpy()
    elif "attack_cat" in df.columns:
        fam = df["attack_cat"].astype(str).to_numpy()
    else:
        fam = None
    drop_cols = ["Label", "attack_cat"]
    if ts_col is not None:
        drop_cols.append(ts_col)
    drop_cols += [c for c in df.columns if c.startswith(KEY_PREFIX)]
    feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # 3. Encode categorical columns ordinally (one column each -> easy to mark
    #    immutable in the constraint model). One-hot is an alternative but
    #    complicates feature masking.
    cat_cols = [c for c in _CATEGORICAL_CANDIDATES if c in feat_df.columns]
    cat_cols = [c for c in cat_cols if feat_df[c].dtype == object or str(feat_df[c].dtype).startswith("category")]
    # also catch any remaining object columns
    cat_cols = list(dict.fromkeys(cat_cols + [c for c in feat_df.columns if feat_df[c].dtype == object]))
    if cat_cols:
        log.info("Encoding categorical columns: %s", cat_cols)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        feat_df[cat_cols] = enc.fit_transform(feat_df[cat_cols].astype(str))

    feat_df = feat_df.apply(pd.to_numeric, errors="coerce")

    # 4. Clean: drop rows with NaN/Inf (after inf->nan upstream), drop exact dupes.
    before = len(feat_df)
    mask_finite = np.isfinite(feat_df.values).all(axis=1)
    feat_df, y = feat_df[mask_finite], y[mask_finite]
    if split_vec is not None:
        split_vec = split_vec[mask_finite]
    if fam is not None:
        fam = fam[mask_finite]
    feat_df = feat_df.reset_index(drop=True)
    dedup_mask = ~feat_df.duplicated().values
    feat_df, y = feat_df[dedup_mask].reset_index(drop=True), y[dedup_mask]
    if split_vec is not None:
        split_vec = split_vec[dedup_mask]
    if fam is not None:
        fam = fam[dedup_mask]
    log.info("Cleaning: %d -> %d rows after NaN/Inf + duplicate removal", before, len(feat_df))

    feature_names = list(feat_df.columns)
    leaked_keys = [c for c in feature_names if c.startswith(KEY_PREFIX)]
    if leaked_keys:  # unreachable via step 2; a tripwire, not a branch
        raise AssertionError(f"Reserved key column(s) reached the feature set: {leaked_keys}")
    x = feat_df.values.astype(np.float32)

    # 5. Split. Session-aware if an assignment was supplied (strongest: no
    #    host-to-host conversation spans the boundary), else time-aware if we
    #    had a timestamp, else stratified random.
    if split_vec is not None:
        tr, te = split_vec == "train", split_vec == "test"
        if not tr.any() or not te.any():
            raise ValueError(
                f"Session split left an empty side after cleaning "
                f"(train={int(tr.sum())}, test={int(te.sum())})."
            )
        x_train, x_test = x[tr], x[te]
        y_train, y_test = y[tr], y[te]
        fam_train, fam_test = (fam[tr], fam[te]) if fam is not None else (None, None)
        log.info("Session-aware split: train=%d test=%d (test fraction %.3f)",
                 len(x_train), len(x_test), len(x_test) / (len(x_train) + len(x_test)))
    elif ts_col is not None:
        split = int(len(x) * (1 - test_size))
        x_train, x_test = x[:split], x[split:]
        y_train, y_test = y[:split], y[split:]
        fam_train, fam_test = (fam[:split], fam[split:]) if fam is not None else (None, None)
        log.info("Time-aware split: train=%d test=%d", len(x_train), len(x_test))
    else:
        # Split row INDICES so the family vector follows the same permutation.
        idx_train, idx_test = train_test_split(
            np.arange(len(x)), test_size=test_size, random_state=seed, stratify=y
        )
        x_train, x_test = x[idx_train], x[idx_test]
        y_train, y_test = y[idx_train], y[idx_test]
        fam_train, fam_test = ((fam[idx_train], fam[idx_test]) if fam is not None
                               else (None, None))
        log.info("Stratified random split: train=%d test=%d", len(x_train), len(x_test))

    # 6. Scale. Fit on train ONLY, then transform both. Clip test into [0,1]
    #    so unseen extremes do not fall outside the constraint bounds.
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_test = np.clip(scaler.transform(x_test), 0.0, 1.0).astype(np.float32)

    # 7. Optional SMOTE — train only, after scaling. Off by default.
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE

            log.warning("SMOTE enabled. Note: synthetic flows may not satisfy "
                        "feature dependencies; results should be sanity-checked.")
            x_train, y_train = SMOTE(random_state=seed).fit_resample(x_train, y_train)
            x_train = np.clip(x_train, 0.0, 1.0).astype(np.float32)
            fam_train = None   # synthetic rows have no family; test is untouched
        except ImportError:
            log.error("imbalanced-learn not installed; skipping SMOTE.")

    return Preprocessed(x_train, x_test, y_train, y_test, feature_names, scaler,
                        fam_train=fam_train, fam_test=fam_test)
