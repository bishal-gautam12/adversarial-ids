"""Shared utilities: seeding, logging, IO."""
import json
import logging
import os
import random

import numpy as np

# --------------------------------------------------------------------------- #
# Reserved pipeline columns.
#
# These carry a row's identity and split assignment through preprocessing. They
# are NOT features and must never reach a model: preprocess() drops every column
# whose name starts with KEY_PREFIX before featurising, and asserts none survived.
# The prefix is what makes that guarantee structural rather than a list to
# maintain -- this pipeline has already been bitten once by an identifier column
# ('id') silently becoming a feature.
#
# (KEY_FILE, KEY_ROW) is the join key for the session-split assignment. It is a
# COMPOSITE key because CICIDS2017's per-file 'id' restarts at 1 in every CSV,
# so 'id' alone is not unique across the concatenated frame. Joining on this
# instead of a positional index means a row-order desync raises instead of
# silently scrambling the split.
# --------------------------------------------------------------------------- #
KEY_PREFIX = "__"
KEY_FILE = "__src_file"   # basename of the CSV a row came from
KEY_ROW = "__row_id"      # row identifier, unique WITHIN that file
KEY_SPLIT = "__split"     # 'train' / 'test', from the session-split assignment
KEY_GROW = "__global_row" # 0-based position across ALL raw CSVs, sorted by name,
                          # counted BEFORE any row is dropped. This is the
                          # `row_key` index of results/<ds>/split_assignment.parquet.
KEY_FAMILY = "__family"   # attack family used for per-family reporting (e.g.
                          # tiny families grouped as 'rare'); carried to
                          # attack_type_test.npy, never a feature.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def set_seed(seed: int) -> None:
    """Seed every RNG we touch. This is what makes NFR-1 (reproducibility) real.

    Note: full bit-for-bit determinism on GPU is not guaranteed even with this;
    on CPU it is effectively deterministic for our models.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # torch optional at import time
        pass


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(obj, handle, indent=2, default=_json_default)


def load_json(path: str):
    with open(path, "r") as handle:
        return json.load(handle)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
