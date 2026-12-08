#!/usr/bin/env python3
"""
infer.py -- run the four trained IDS models over an arbitrary flow CSV.

Design rule for this project: FAIL LOUDLY. Never impute a missing feature,
never silently reorder columns, never guess a unit. A plausible-but-wrong
number is the failure mode that has already cost this project four bugs.

Handles two input dialects:
  * "java"  -- CICFlowMeter (Engelen-corrected Java build). Time in MICROSECONDS.
               This is what the models were trained on. Trust = high.
  * "pip"   -- the `cicflowmeter` PyPI package. Time in SECONDS, ~11 features
               are hard-coded to zero. Trust = low. Script will refuse unless
               --allow-degraded is passed, and every prediction is stamped.

Usage
-----
  # audit only, no models needed -- run this FIRST on any new capture
  python scripts/infer.py --csv out.csv --audit-only

  # full inference
  python scripts/infer.py --csv out.csv --models-dir run/cicids2017/models \
                  --out preds.csv --json infer_report.json

  # degraded input (pip cicflowmeter): must be explicit
  python scripts/infer.py --csv out.csv --models-dir models --allow-degraded

Exit codes: 0 ok | 2 schema gate failed | 3 provenance gate failed | 4 model load failed
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------------
# 1. CANONICAL SCHEMA
# ----------------------------------------------------------------------------
# The 78 CICIDS2017 features in TRAINING ORDER. If your schema.py exposes
# FEATURE_ORDER, --schema will override this list -- prefer that, since
# schema.py is the single source of truth in this project.

FEATURE_ORDER = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# Features whose value is a TIME in microseconds in CICIDS2017.
# The pip extractor emits these in seconds -> multiply by 1e6.
TIME_MICROSECOND_FEATURES = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# pip `cicflowmeter` -> CICIDS2017 name. Values are the pip column names.
PIP_ALIASES = {
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",
    "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio",
    "Average Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",
    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",
}

# Known-unreliable in pip output. These are NOT bugs you can fix by rescaling;
# the extractor does not compute them the way CICFlowMeter does.
PIP_UNTRUSTED = {
    "min_seg_size_forward": "hard-coded 0; CICFlowMeter emits the TCP header size (typically 20-32)",
    "Active Mean": "activity timeout never fires; always 0",
    "Active Std": "activity timeout never fires; always 0",
    "Active Max": "activity timeout never fires; always 0",
    "Active Min": "activity timeout never fires; always 0",
    "Idle Mean": "idle timeout never fires; always 0",
    "Idle Std": "idle timeout never fires; always 0",
    "Idle Max": "idle timeout never fires; always 0",
    "Idle Min": "idle timeout never fires; always 0",
    "Down/Up Ratio": "emitted as a true float ratio; CICFlowMeter emits an integer-truncated ratio",
    "Bwd PSH Flags": "counted per-direction; near-always 0 in CICIDS2017, so the model never learned this range",
    "Fwd Header Length": "computed as 20 x packet_count; ignores TCP options",
    "Bwd Header Length": "computed as 20 x packet_count; ignores TCP options",
    "Fwd Avg Bytes/Bulk": "different bulk-detection threshold than CICFlowMeter",
    "Fwd Avg Packets/Bulk": "different bulk-detection threshold than CICFlowMeter",
    "Fwd Avg Bulk Rate": "different bulk-detection threshold than CICFlowMeter",
    "Bwd Avg Bytes/Bulk": "different bulk-detection threshold than CICFlowMeter",
    "Bwd Avg Packets/Bulk": "different bulk-detection threshold than CICFlowMeter",
    "Bwd Avg Bulk Rate": "different bulk-detection threshold than CICFlowMeter",
}

PIP_FINGERPRINT = {"tot_fwd_pkts", "flow_byts_s", "init_fwd_win_byts", "fwd_seg_size_min"}


# ----------------------------------------------------------------------------
# 2. DIALECT DETECTION + MAPPING
# ----------------------------------------------------------------------------

def _canon(name: str) -> str:
    """Lowercase, collapse punctuation/whitespace. For loose Java-name matching."""
    out = []
    prev_sp = False
    for ch in str(name).strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_sp = False
        elif not prev_sp:
            out.append(" ")
            prev_sp = True
    return "".join(out).strip()


def detect_dialect(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if PIP_FINGERPRINT & cols:
        return "pip"
    canon = {_canon(c) for c in cols}
    if _canon("Total Fwd Packets") in canon or _canon("Flow Duration") in canon:
        return "java"
    return "unknown"


def map_to_canonical(df: pd.DataFrame, dialect: str, features: list[str]):
    """Return (mapped_df, missing, notes). Missing is a hard error upstream."""
    notes = []
    out = pd.DataFrame(index=df.index)
    missing = []

    if dialect == "pip":
        for feat in features:
            src = PIP_ALIASES.get(feat)
            if src is not None and src in df.columns:
                out[feat] = pd.to_numeric(df[src], errors="coerce")
            else:
                missing.append(feat)
        # seconds -> microseconds
        for feat in TIME_MICROSECOND_FEATURES:
            if feat in out.columns:
                out[feat] = out[feat] * 1_000_000.0
        notes.append(f"applied x1e6 second->microsecond conversion to "
                     f"{sum(f in out.columns for f in TIME_MICROSECOND_FEATURES)} time features")
    else:
        lookup = {_canon(c): c for c in df.columns}
        for feat in features:
            src = lookup.get(_canon(feat))
            if src is not None:
                out[feat] = pd.to_numeric(df[src], errors="coerce")
            else:
                missing.append(feat)

    return out[[c for c in features if c in out.columns]], missing, notes


# ----------------------------------------------------------------------------
# 3. GATES
# ----------------------------------------------------------------------------

def identity_audit(X: pd.DataFrame) -> list[dict]:
    """The verified identities from constraints.py. On genuine CICFlowMeter
    output these pass at ~1e-15. Anything below 100% means the extractor is
    producing values that are not internally consistent."""
    dur_s = X["Flow Duration"].replace(0, np.nan) / 1_000_000.0
    tot_p = X["Total Fwd Packets"] + X["Total Backward Packets"]
    tot_b = X["Total Length of Fwd Packets"] + X["Total Length of Bwd Packets"]

    checks = [
        ("Flow Packets/s == total_pkts / duration", X["Flow Packets/s"], tot_p / dur_s),
        ("Flow Bytes/s == total_bytes / duration", X["Flow Bytes/s"], tot_b / dur_s),
        ("Fwd Packets/s == fwd_pkts / duration", X["Fwd Packets/s"], X["Total Fwd Packets"] / dur_s),
        ("Bwd Packets/s == bwd_pkts / duration", X["Bwd Packets/s"], X["Total Backward Packets"] / dur_s),
        ("Average Packet Size == bytes / pkts", X["Average Packet Size"], tot_b / tot_p),
        ("Avg Fwd Segment Size == Fwd Pkt Len Mean", X["Avg Fwd Segment Size"], X["Fwd Packet Length Mean"]),
        ("Avg Bwd Segment Size == Bwd Pkt Len Mean", X["Avg Bwd Segment Size"], X["Bwd Packet Length Mean"]),
        ("Packet Length Variance == Std^2", X["Packet Length Variance"], X["Packet Length Std"] ** 2),
        ("Subflow Fwd Packets == Total Fwd Packets", X["Subflow Fwd Packets"], X["Total Fwd Packets"]),
        ("Subflow Fwd Bytes == Total Len Fwd Packets", X["Subflow Fwd Bytes"], X["Total Length of Fwd Packets"]),
        ("Fwd Pkt Len Mean == fwd_bytes / fwd_pkts", X["Fwd Packet Length Mean"],
         X["Total Length of Fwd Packets"] / X["Total Fwd Packets"].replace(0, np.nan)),
    ]

    results = []
    for name, lhs, rhs in checks:
        lhs = np.asarray(lhs, dtype=float)
        rhs = np.asarray(rhs, dtype=float)
        rel = np.abs(lhs - rhs) / np.maximum(np.abs(rhs), 1e-9)
        finite = np.isfinite(rel)
        n_eval = int(finite.sum())
        passed = int((rel[finite] <= 1e-6).sum())
        results.append({
            "identity": name,
            "rows_evaluated": n_eval,
            "rows_passed": passed,
            "pass_rate": (passed / n_eval) if n_eval else None,
            "max_rel_err": float(np.max(rel[finite])) if n_eval else None,
        })
    return results


def provenance_audit(X: pd.DataFrame, dialect: str) -> dict:
    dead = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    untrusted = sorted(set(PIP_UNTRUSTED) & set(X.columns)) if dialect == "pip" else []
    degraded = sorted(set(dead) | set(untrusted))
    return {
        "dialect": dialect,
        "n_features": len(X.columns),
        "constant_columns": dead,
        "untrusted_columns": untrusted,
        "untrusted_reasons": {c: PIP_UNTRUSTED[c] for c in untrusted},
        "n_degraded": len(degraded),
        "degraded_fraction": len(degraded) / max(len(X.columns), 1),
        "identities": identity_audit(X),
    }


def clean_numeric(X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """inf -> nan, then report. Rows with any nan are dropped, not filled."""
    X = X.replace([np.inf, -np.inf], np.nan)
    bad = X.isna().any(axis=1)
    return X.loc[~bad], {"rows_dropped_nonfinite": int(bad.sum()),
                         "row_indices_dropped": X.index[bad].tolist()[:50]}


# ----------------------------------------------------------------------------
# 4. MODEL LOADING
# ----------------------------------------------------------------------------

def _find(models_dir: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(models_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def _rebuild_mlp(state_dict):
    """Reconstruct a plain Linear/ReLU MLP from a state_dict. Aborts on any
    layer type it cannot account for -- better than guessing an architecture."""
    import torch
    import torch.nn as nn

    keys = list(state_dict.keys())
    weights = [k for k in keys if k.endswith("weight")]
    unexpected = [k for k in keys if not (k.endswith("weight") or k.endswith("bias"))]
    if unexpected:
        raise RuntimeError(
            "MLP state_dict contains non-Linear parameters (BatchNorm/embedding?): "
            f"{unexpected[:6]}. Import your own model class instead of using this rebuilder."
        )

    layers = []
    for i, wk in enumerate(weights):
        w = state_dict[wk]
        if w.ndim != 2:
            raise RuntimeError(f"Parameter {wk} has ndim={w.ndim}; expected a Linear weight.")
        out_f, in_f = w.shape
        layers.append(nn.Linear(in_f, out_f))
        if i < len(weights) - 1:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers)
    model.load_state_dict({k: v for k, v in zip(model.state_dict().keys(), state_dict.values())})
    model.eval()
    return model


def load_models(models_dir: Path) -> dict:
    import joblib
    models = {}
    errs = {}

    spec = {
        "random_forest": ["*random*forest*.joblib", "*rf*.joblib", "*rf*.pkl"],
        "xgboost": ["*xgb*.joblib", "*xgboost*.joblib", "*xgb*.json", "*xgb*.pkl"],
        "svm": ["*svm*.joblib", "*svc*.joblib", "*svm*.pkl"],
    }
    for name, pats in spec.items():
        path = _find(models_dir, pats)
        if path is None:
            errs[name] = f"no file matching {pats} in {models_dir}"
            continue
        try:
            if path.suffix == ".json":
                import xgboost as xgb
                clf = xgb.XGBClassifier()
                clf.load_model(str(path))
                models[name] = ("sklearn", clf, path)
            else:
                models[name] = ("sklearn", joblib.load(path), path)
        except Exception as e:
            errs[name] = f"{type(e).__name__}: {e}"

    mlp_path = _find(models_dir, ["*mlp*.pt", "*mlp*.pth", "*nn*.pt"])
    if mlp_path is None:
        errs["mlp"] = "no *mlp*.pt / *mlp*.pth found"
    else:
        try:
            import torch
            obj = torch.load(mlp_path, map_location="cpu", weights_only=False)
            if hasattr(obj, "eval"):
                obj.eval()
                net = obj
            elif isinstance(obj, dict):
                sd = obj.get("state_dict", obj.get("model_state_dict", obj))
                net = _rebuild_mlp(sd)
            else:
                raise RuntimeError(f"unrecognised object in {mlp_path}: {type(obj)}")
            scaler_path = _find(models_dir, ["*mlp*scaler*.joblib", "*scaler*.joblib"])
            scaler = joblib.load(scaler_path) if scaler_path else None
            if scaler is None:
                errs["mlp_scaler"] = ("no scaler file found -- the MLP standardises internally in "
                                      "this project, so raw input will produce garbage. "
                                      "Save the fitted StandardScaler next to the .pt file.")
            models["mlp"] = ("torch", (net, scaler), mlp_path)
        except Exception as e:
            errs["mlp"] = f"{type(e).__name__}: {e}"

    return {"models": models, "errors": errs}


def predict(kind, obj, X: np.ndarray):
    """Return (labels, positive-class scores or None)."""
    if kind == "sklearn":
        y = obj.predict(X)
        p = None
        if hasattr(obj, "predict_proba"):
            try:
                pr = obj.predict_proba(X)
                p = pr[:, 1] if pr.shape[1] == 2 else pr.max(axis=1)
            except Exception:
                pass
        elif hasattr(obj, "decision_function"):
            try:
                p = obj.decision_function(X)
            except Exception:
                pass
        return y, p

    import torch
    net, scaler = obj
    Xs = scaler.transform(X) if scaler is not None else X
    with torch.no_grad():
        logits = net(torch.tensor(np.asarray(Xs), dtype=torch.float32))
    if logits.ndim == 1 or logits.shape[1] == 1:
        p = torch.sigmoid(logits.reshape(-1)).numpy()
        return (p >= 0.5).astype(int), p
    prob = torch.softmax(logits, dim=1).numpy()
    return prob.argmax(axis=1), (prob[:, 1] if prob.shape[1] == 2 else prob.max(axis=1))


# ----------------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--models-dir")
    ap.add_argument("--schema", help="path to your schema.py; imports FEATURE_ORDER from it")
    ap.add_argument("--label-col", help="ground-truth column, if the CSV has one")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--json", default="infer_report.json")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--allow-degraded", action="store_true",
                    help="proceed even when the extractor is known-unreliable")
    args = ap.parse_args()

    features = FEATURE_ORDER
    if args.schema:
        import importlib.util
        spec = importlib.util.spec_from_file_location("user_schema", args.schema)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        features = list(getattr(mod, "FEATURE_ORDER", getattr(mod, "FEATURES", features)))
        print(f"[schema] loaded {len(features)} features from {args.schema}")

    raw = pd.read_csv(args.csv)
    dialect = detect_dialect(raw)
    print(f"[input ] {args.csv}: {raw.shape[0]} rows, {raw.shape[1]} columns")
    print(f"[input ] extractor dialect detected: {dialect}")

    if dialect == "unknown":
        print("\nABORT: cannot identify the flow-extractor dialect. Neither the CICFlowMeter "
              "(Java) nor the pip `cicflowmeter` column names were found.", file=sys.stderr)
        return 2

    X, missing, notes = map_to_canonical(raw, dialect, features)
    for n in notes:
        print(f"[map   ] {n}")

    if missing:
        print(f"\nABORT: {len(missing)} required features are absent from the input.",
              file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("\nNot filling these with zeros. Regenerate the CSV with the correct extractor.",
              file=sys.stderr)
        return 2

    X, clean_info = clean_numeric(X)
    if clean_info["rows_dropped_nonfinite"]:
        print(f"[clean ] dropped {clean_info['rows_dropped_nonfinite']} rows with inf/NaN "
              f"(usually zero-duration flows)")

    audit = provenance_audit(X, dialect)
    print(f"\n[audit ] {audit['n_degraded']}/{audit['n_features']} features degraded "
          f"({audit['degraded_fraction']:.0%})")
    if audit["constant_columns"]:
        print(f"[audit ] constant columns ({len(audit['constant_columns'])}): "
              f"{', '.join(audit['constant_columns'])}")
    for c, why in audit["untrusted_reasons"].items():
        print(f"[audit ]   ! {c}: {why}")

    print("\n[audit ] identity checks (should be 100% at ~1e-15 on real CICFlowMeter output)")
    for r in audit["identities"]:
        rate = r["pass_rate"]
        mark = "OK  " if rate == 1.0 else "FAIL"
        print(f"          {mark} {r['identity']:44s} {rate:.2%} "
              f"(n={r['rows_evaluated']}, max_rel_err={r['max_rel_err']:.2e})")

    report = {"input": str(args.csv), "n_rows_in": int(raw.shape[0]),
              "n_rows_scored": int(X.shape[0]), "audit": audit, "clean": clean_info}

    if args.audit_only:
        Path(args.json).write_text(json.dumps(report, indent=2, default=str))
        print(f"\n[done  ] audit written to {args.json}")
        return 0

    if audit["degraded_fraction"] > 0.10 and not args.allow_degraded:
        print(f"\nABORT: {audit['degraded_fraction']:.0%} of the feature vector is degraded. "
              "Predictions from this input are not evidence of anything.\n"
              "Re-extract the pcap with the Engelen-corrected Java CICFlowMeter, or pass "
              "--allow-degraded if you only want a plumbing test.", file=sys.stderr)
        return 3

    if not args.models_dir:
        print("\nABORT: --models-dir is required unless --audit-only.", file=sys.stderr)
        return 4

    loaded = load_models(Path(args.models_dir))
    for name, err in loaded["errors"].items():
        print(f"[model ] ! {name}: {err}")
    if not loaded["models"]:
        print("\nABORT: no models loaded.", file=sys.stderr)
        return 4

    Xv = X.to_numpy(dtype=np.float64)
    preds = pd.DataFrame(index=X.index)
    for name, (kind, obj, path) in loaded["models"].items():
        try:
            y, p = predict(kind, obj, Xv)
            preds[f"{name}_pred"] = y
            if p is not None:
                preds[f"{name}_score"] = p
            print(f"[model ] {name:14s} loaded from {path.name}, scored {len(y)} rows")
        except Exception as e:
            print(f"[model ] ! {name} failed at predict: {type(e).__name__}: {e}")

    pred_cols = [c for c in preds.columns if c.endswith("_pred")]
    if len(pred_cols) > 1:
        preds["n_models_flagging"] = (preds[pred_cols] != 0).sum(axis=1)
        preds["unanimous"] = preds[pred_cols].nunique(axis=1) == 1

    if audit["degraded_fraction"] > 0.10:
        preds["TRUST"] = "DEGRADED_INPUT_DO_NOT_CITE"

    summary = {}
    for c in pred_cols:
        vc = preds[c].value_counts().to_dict()
        summary[c] = {str(k): int(v) for k, v in vc.items()}
        print(f"[result] {c:22s} {summary[c]}")

    if args.label_col and args.label_col in raw.columns:
        from sklearn.metrics import classification_report
        y_true = raw.loc[X.index, args.label_col]
        report["per_family"] = {}
        for c in pred_cols:
            rep = classification_report(y_true, preds[c], output_dict=True, zero_division=0)
            report["per_family"][c] = rep
            print(f"\n[metric] {c} per-class recall:")
            for k, v in rep.items():
                if isinstance(v, dict) and "recall" in v:
                    print(f"          {str(k):24s} recall={v['recall']:.4f}  n={int(v['support'])}")
    else:
        print("\n[metric] no label column -> no accuracy, no ASR, no robustness score. "
              "Prediction counts only.")

    out = pd.concat([raw.loc[X.index, [c for c in ("src_ip", "dst_ip", "src_port", "dst_port",
                                                   "protocol", "timestamp")
                                       if c in raw.columns]], preds], axis=1)
    out.to_csv(args.out, index=False)
    report["prediction_summary"] = summary
    Path(args.json).write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[done  ] predictions -> {args.out}")
    print(f"[done  ] report      -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())