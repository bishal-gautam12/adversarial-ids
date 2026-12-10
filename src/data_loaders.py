"""Raw dataset loaders.

Each loader returns a pandas DataFrame with a binary 'Label' column
(0 = benign/normal, 1 = malicious/attack) plus, where available, an
'attack_cat' column for reference (not used as a feature).

You must download the real datasets yourself (see data/README.md) and point
config.yaml at them. The 'synthetic' loader needs no download and lets you
run the whole pipeline immediately to verify your install.
"""
import glob
import os
from typing import Optional

import numpy as np
import pandas as pd

from .utils import KEY_FILE, KEY_GROW, KEY_ROW, get_logger

log = get_logger("data_loaders")

# Columns that are identifiers or leak the label and must never be features.
_CICIDS_DROP = [
    "Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
    "Source Port", "Src Port", "Fwd Header Length.1",
    "id", "Id", "ID", "Unnamed: 0",
    "Attempted Category",   # label-derived metadata (-1/1), not a flow feature
]
_CICIDS_TIMESTAMP = ["Timestamp"]


def load_synthetic(n_samples: int = 20000, n_features: int = 30, seed: int = 42) -> pd.DataFrame:
    """Class-imbalanced synthetic tabular data shaped like network flows.

    Not a substitute for real data — only for plumbing/install verification
    and the demo dashboard.
    """
    from sklearn.datasets import make_classification

    x, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=18,
        n_redundant=6,
        n_classes=2,
        weights=[0.85, 0.15],   # mimic IDS imbalance: mostly benign
        class_sep=1.2,
        random_state=seed,
    )
    cols = [f"f{i}" for i in range(n_features)]
    df = pd.DataFrame(x, columns=cols)
    df["Label"] = y.astype(int)
    return df


ATTEMPTED_POLICIES = ("drop", "keep")


def load_cicids2017(path: str, attempted: str = "drop") -> pd.DataFrame:
    """Load CICIDS2017 from a directory of CSVs (or a single CSV).

    Handles the well-known quirks: leading/trailing spaces in column names,
    Infinity values in the rate columns, and the duplicate header column.
    Use the corrected/improved release (Engelen et al. 2021) if you have it.

    attempted: what to do with the Engelen release's "<attack> - Attempted"
    rows -- attack traffic that failed to carry out the attack, so its label is
    ambiguous. "drop" (default) removes them; this is the policy the saved
    session split (split_report.json: attempted_policy=drop) was built with.
    "keep" leaves them in, labelled malicious.
    """
    if attempted not in ATTEMPTED_POLICIES:
        raise ValueError(f"attempted={attempted!r}; expected one of {ATTEMPTED_POLICIES}")
    files = _csv_files(path)
    log.info("CICIDS2017: reading %d file(s)", len(files))

    # Attach the identity keys PER FILE, before concat and before any row is
    # dropped. 'id' restarts at 1 in every CSV, so (source file, id) -- not id
    # alone -- is what makes a row addressable. KEY_GROW is the 0-based position
    # across all files in sorted-name order, which is how the saved
    # split_assignment.parquet indexes rows. Column names are stripped per frame
    # so 'id' is found regardless of stray whitespace in a given file.
    frames = []
    offset = 0
    for f in files:
        fr = pd.read_csv(f, low_memory=False)
        fr.columns = [c.strip() for c in fr.columns]
        fr[KEY_FILE] = os.path.basename(f)
        fr[KEY_ROW] = (fr["id"].to_numpy() if "id" in fr.columns
                       else np.arange(1, len(fr) + 1))
        fr[KEY_GROW] = np.arange(offset, offset + len(fr))
        offset += len(fr)
        frames.append(fr)
    df = pd.concat(frames, ignore_index=True)

    df.columns = [c.strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)

    label_col = _find_col(df, ["Label"])
    if label_col is None:
        raise ValueError("CICIDS2017: no 'Label' column found after stripping names.")

    df["attack_cat"] = df[label_col].astype(str).str.strip()
    if attempted == "drop":
        is_attempted = df["attack_cat"].str.contains("Attempted", case=False)
        if is_attempted.any():
            log.info("Dropping %d 'Attempted' rows (attempted=drop).", int(is_attempted.sum()))
            df = df.loc[~is_attempted].reset_index(drop=True)
    df["Label"] = (df["attack_cat"].str.upper() != "BENIGN").astype(int)
    if label_col != "Label":
        df = df.drop(columns=[label_col])

    df = _drop_if_present(df, _CICIDS_DROP)
    return df


# --------------------------------------------------------------------------- #
# UNSW-NB15                                                                    #
# --------------------------------------------------------------------------- #
# The four original files UNSW-NB15_1.csv ... UNSW-NB15_4.csv (2,540,047 rows as read)
# have NO header row. Their 49 columns, in order, are those of the dataset's
# feature list (NUSW-NB15_features.csv); the names keep its spelling.
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "service", "Sload", "Dload", "Spkts", "Dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "Sjit", "Djit", "Stime", "Ltime", "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat",
    "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "Label",
]
# Hosts, ports and timestamps identify the testbed, not the behaviour: never features.
UNSW_ID_COLUMNS = ["srcip", "sport", "dstip", "dsport", "Stime", "Ltime"]
UNSW_CATEGORICAL = ["proto", "state", "service"]
# Blank in UNSW-NB15_2..4 for most flows (present in _1); see blank_policy.
UNSW_BLANKABLE = ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"]
UNSW_BLANK_POLICIES = ("zero", "nan")
_UNSW_STR = ["srcip", "sport", "dstip", "dsport", "proto", "state", "service", "attack_cat"] + UNSW_BLANKABLE
_UNSW_CAT_FIX = {"Backdoors": "Backdoor", "": "Normal"}


def unsw_raw_files(path: str):
    """The original headerless files in `path`, in numeric order (others ignored)."""
    files = glob.glob(os.path.join(path, "UNSW-NB15_[0-9].csv"))
    return sorted(files, key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0]))


def _port(s: pd.Series) -> pd.Series:
    """Ports are decimal, hex ('0x000b') or '-': parse to float, '-' and junk -> NaN."""
    def one(v):
        try:
            return float(int(v, 0)) if v.lower().startswith("0x") else float(v)
        except (ValueError, AttributeError):
            return np.nan
    out = pd.to_numeric(s, errors="coerce")
    odd = out.isna() & s.notna()
    if odd.any():
        out[odd] = s[odd].map(one)
    return out


def read_unsw_raw_file(f: str, blank_policy: str = "zero", float_dtype: str = "float64",
                       keep_ids: bool = True) -> pd.DataFrame:
    """Read one original UNSW-NB15 file and fix its known quirks.

    - names from UNSW_COLUMNS; UTF-8 byte-order mark in file 1 removed
    - attack_cat stripped ('  Fuzzers ' -> 'Fuzzers'), 'Backdoors' -> 'Backdoor',
      blank -> 'Normal'
    - UNSW_BLANKABLE: blank cells -> 0 (blank_policy='zero': the flow had no
      HTTP method / FTP login / FTP command to count) or NaN ('nan', for audits)
    - ports parsed (hex and '-' handled); Stime/Ltime as int64
    """
    if blank_policy not in UNSW_BLANK_POLICIES:
        raise ValueError(f"blank_policy={blank_policy!r}; expected one of {UNSW_BLANK_POLICIES}")
    dtypes = {c: (str if c in _UNSW_STR else "int64" if c in ("Stime", "Ltime", "Label") else float_dtype)
              for c in UNSW_COLUMNS}
    df = pd.read_csv(f, header=None, names=UNSW_COLUMNS, dtype=dtypes, encoding="utf-8-sig",
                     keep_default_na=False, na_values=[], low_memory=False)
    cat = df["attack_cat"].str.strip()
    df["attack_cat"] = cat.replace(_UNSW_CAT_FIX)
    for c in UNSW_BLANKABLE:
        v = pd.to_numeric(df[c].str.strip().replace("", np.nan), errors="raise")
        df[c] = (v.fillna(0) if blank_policy == "zero" else v).astype(float_dtype)
    for c in ("proto", "state", "service"):
        df[c] = df[c].str.strip()
    if keep_ids:
        df["sport"], df["dsport"] = _port(df["sport"]), _port(df["dsport"])
    else:
        df = df.drop(columns=UNSW_ID_COLUMNS)
    return df


def load_unsw_nb15(path: str, blank_policy: str = "zero", float_dtype: str = "float64",
                   keep_ids: bool = False) -> pd.DataFrame:
    """Load UNSW-NB15.

    If `path` holds the four original files (UNSW-NB15_1.csv ... _4.csv), they
    are read with read_unsw_raw_file (any other CSV there, e.g. a derived
    'cleaned.csv', is ignored) and the identity keys KEY_FILE, KEY_ROW (1-based
    line in the file) and KEY_GROW (position across the files) are attached.
    Otherwise the CSVs are read as named-column files (the training/testing
    set release), as before.
    """
    raw = unsw_raw_files(path) if os.path.isdir(path) else []
    if raw:
        log.info("UNSW-NB15: reading %d original file(s)", len(raw))
        frames, offset = [], 0
        for f in raw:
            fr = read_unsw_raw_file(f, blank_policy=blank_policy, float_dtype=float_dtype, keep_ids=keep_ids)
            fr[KEY_FILE] = os.path.basename(f)
            fr[KEY_ROW] = np.arange(1, len(fr) + 1)
            fr[KEY_GROW] = np.arange(offset, offset + len(fr))
            offset += len(fr)
            frames.append(fr)
        df = pd.concat(frames, ignore_index=True)
        bad = (df["Label"] == 1) != (df["attack_cat"] != "Normal")
        if bad.any():
            raise ValueError(f"UNSW-NB15: {int(bad.sum())} rows where Label and attack_cat disagree")
        return df

    files = _csv_files(path)
    log.info("UNSW-NB15: reading %d file(s)", len(files))
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    label_col = _find_col(df, ["label", "Label"])
    if label_col is None:
        raise ValueError("UNSW-NB15: no 'label' column found.")
    df["Label"] = df[label_col].astype(int)
    if label_col != "Label":
        df = df.drop(columns=[label_col])

    if "attack_cat" not in df.columns:
        df["attack_cat"] = np.where(df["Label"] == 1, "attack", "normal")

    df = _drop_if_present(df, ["id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"])
    return df


def load_dataset(name: str, path: Optional[str], seed: int = 42,
                 attempted: str = "drop", float_dtype: str = "float64") -> pd.DataFrame:
    name = name.lower()
    if name == "synthetic":
        return load_synthetic(seed=seed)
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset '{name}' path does not exist: {path!r}. "
            f"Download it (see data/README.md) and set paths in config.yaml, "
            f"or use dataset: synthetic to test the pipeline."
        )
    if name == "cicids2017":
        return load_cicids2017(path, attempted=attempted)
    if name == "unsw_nb15":
        return load_unsw_nb15(path, float_dtype=float_dtype)
    raise ValueError(f"Unknown dataset '{name}'.")


# ----------------------------- helpers ------------------------------------- #
def _csv_files(path: str):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files in directory {path}")
        return files
    return [path]


def _find_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _drop_if_present(df: pd.DataFrame, cols):
    present = [c for c in cols if c in df.columns]
    present += [c for c in df.columns if c not in present and c.startswith("Unnamed:")]
    if present:
        log.info("Dropping identifier/leaky columns: %s", present)
    return df.drop(columns=present)
