"""Professional evaluation dashboard for the adversarial NIDS project.

Run from the repository root:
    streamlit run dashboard/app.py

The dashboard is read-only. Every result is loaded from summary.json; values
are never generated or silently replaced with demo data.
"""
from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CROSS_PATH = RESULTS_DIR / "cross_dataset" / "comparison.json"
DATASET_LABELS = {"cicids2017": "CICIDS2017", "unsw_nb15": "UNSW-NB15"}
# Two-series palette, dark-surface steps; validated with the dataviz palette
# checker against the page background #080d18 (CVD ΔE 27.5, contrast ≥ 3:1).
DATASET_COLORS = {"CICIDS2017": "#338ced", "UNSW-NB15": "#e76624"}
MODEL_NAMES = {
    "rf": "Random Forest",
    "randomforest": "Random Forest",
    "xgb": "XGBoost",
    "xgboost": "XGBoost",
    "svm": "Support Vector Machine",
    "mlp": "Multilayer Perceptron",
}
MODEL_COLORS = {
    "Random Forest": "#2DD4BF",
    "XGBoost": "#60A5FA",
    "Support Vector Machine": "#FBBF24",
    "Multilayer Perceptron": "#A78BFA",
}
PORT_NAMES = {
    20: "FTP Data", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP",
    53: "DNS", 80: "HTTP", 110: "POP3", 143: "IMAP", 443: "HTTPS",
    445: "SMB", 993: "IMAPS", 995: "POP3S", 1433: "MSSQL",
    3306: "MySQL", 3389: "RDP", 5432: "PostgreSQL", 5900: "VNC",
    8080: "HTTP Alt", 8443: "HTTPS Alt",
}


st.set_page_config(
    page_title="Aegis | Adversarial NIDS Evaluation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #080d18; }
    .block-container { max-width: 1440px; padding-top: 1.4rem; padding-bottom: 3rem; }
    section[data-testid="stSidebar"] { background: #0c1424; border-right: 1px solid #1e293b; }
    h1, h2, h3 { letter-spacing: -0.025em; text-wrap: balance; }
    h1 { font-size: clamp(1.7rem, 3vw, 2.4rem) !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #101a2d, #0d1627);
        border: 1px solid #22304a;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        min-height: 126px;
    }
    [data-testid="stMetricLabel"] { color: #9aa9c2; }
    [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
    [data-testid="stDataFrame"] { border: 1px solid #22304a; border-radius: 10px; }
    .eyebrow { color: #5eead4; font-size: .76rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
    .lede { color: #9aa9c2; max-width: 780px; font-size: .98rem; line-height: 1.65; }
    .status-chip {
        display: inline-block; border: 1px solid #285548; background: #0c2b25;
        color: #86efac; border-radius: 999px; padding: .25rem .65rem;
        font-size: .74rem; font-weight: 650;
    }
    .note {
        border-left: 3px solid #38bdf8; background: #0d1a2b; color: #b9c6d9;
        border-radius: 0 8px 8px 0; padding: .85rem 1rem; margin: .5rem 0 1rem;
    }
    .definition { color: #93a4bd; font-size: .84rem; line-height: 1.55; }
    div[data-baseweb="tab-list"] { gap: .35rem; }
    button[data-baseweb="tab"] { border-radius: 8px; padding-inline: 1rem; }
    button:focus-visible, a:focus-visible { outline: 2px solid #67e8f9 !important; outline-offset: 2px; }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; animation: none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def finite(value: Any) -> float | None:
    """Return a finite float or None."""
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def percent(value: Any, digits: int = 1) -> str:
    number = finite(value)
    return "N/A" if number is None else f"{number:.{digits}%}"


def in_percent(value: Any) -> float | None:
    """0.9981 -> 99.81, for tables that need more decimals than the percent preset."""
    number = finite(value)
    return None if number is None else 100 * number


def model_label(value: Any) -> str:
    raw = str(value)
    return MODEL_NAMES.get(raw.lower(), raw)


def prettify_attack(value: Any) -> str:
    text = " ".join(str(value).replace("_", " ").replace("(", " (").split()).title()
    return text.replace("Pgd", "PGD").replace("Fgsm", "FGSM").replace("Jsma", "JSMA").replace("(K=", "(k=")


def points(value: float) -> str:
    """Signed percentage-point change, one decimal, without a '-0.0'."""
    return f"{round(value, 1) + 0.0:+.1f}"


@st.cache_data(show_spinner=False)
def read_summary(path_string: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns  # included only to invalidate the cache when the file changes
    with Path(path_string).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("The summary root must be a JSON object.")
    return data


def discover_summaries() -> list[Path]:
    return sorted(RESULTS_DIR.glob("*/summary.json")) if RESULTS_DIR.exists() else []


def clean_frame(summary: dict[str, Any]) -> pd.DataFrame:
    records = summary.get("clean_metrics") or summary.get("clean") or {}
    rows: list[dict[str, Any]] = []
    for model, values in records.items():
        if not isinstance(values, dict):
            continue
        matrix = values.get("confusion_matrix")
        tn = fp = fn = tp = None
        if isinstance(matrix, list) and len(matrix) == 2 and all(isinstance(row, list) and len(row) == 2 for row in matrix):
            tn, fp, fn, tp = matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
        rows.append({
            "Model": model_label(model),
            "Accuracy": finite(values.get("accuracy")),
            "Precision": finite(values.get("precision")),
            "Recall / TPR": finite(values.get("recall")),
            "F1-Score": finite(values.get("f1")),
            "ROC-AUC": finite(values.get("roc_auc")),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
    return pd.DataFrame(rows)


def attack_frame(summary: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    flat = summary.get("attack_results")
    has_flat_records = isinstance(flat, list) and any(isinstance(item, dict) for item in flat)
    if isinstance(flat, list):
        for item in flat:
            if not isinstance(item, dict):
                continue
            rows.append({
                "Model": model_label(item.get("model", "Unknown")),
                "Attack": prettify_attack(item.get("attack", "Unknown")),
                "Threat Model": item.get("threat_model", "Not recorded"),
                "Epsilon": finite(item.get("perturbation_budget")),
                "Samples": item.get("n_attacked"),
                "Valid Samples": item.get("n_valid"),
                "Validity Rate": (finite(item.get("n_valid")) / finite(item.get("n_attacked"))) if finite(item.get("n_valid")) is not None and finite(item.get("n_attacked")) else None,
                "Raw ASR": finite(item.get("raw_attack_success")),
                "Valid ASR": finite(item.get("valid_attack_success", item.get("asr"))),
                "CI Low": finite((item.get("asr_ci95") or [None, None])[0]),
                "CI High": finite((item.get("asr_ci95") or [None, None])[1]),
                "Evaded": item.get("n_evaded"),
                "Detected Before": item.get("n_detected"),
                "Constraint": "Consistent" if "consistent" in str(item.get("attack", "")).lower() else ("Naive" if "naive" in str(item.get("attack", "")).lower() else "Constrained"),
            })
    for section, constraint in (("attacks_before", "Naive"), ("attacks_before_consistent", "Consistent")):
        nested = summary.get(section)
        if not isinstance(nested, dict) or has_flat_records:
            continue
        for model, attacks in nested.items():
            if not isinstance(attacks, dict):
                continue
            for attack, item in attacks.items():
                if not isinstance(item, dict):
                    continue
                rows.append({
                    "Model": model_label(model), "Attack": prettify_attack(attack),
                    "Threat Model": item.get("threat_model", "Not recorded"),
                    "Epsilon": finite(item.get("epsilon")), "Samples": item.get("n_attacked"),
                    "Valid Samples": item.get("n_valid"), "Validity Rate": finite(item.get("validity_rate")),
                    "Raw ASR": finite(item.get("raw_asr", item.get("asr"))),
                    "Valid ASR": finite(item.get("asr")), "Constraint": constraint,
                })
    return pd.DataFrame(rows)


def defense_frame(summary: dict[str, Any]) -> pd.DataFrame:
    table = summary.get("robustness_table")
    rows: list[dict[str, Any]] = []
    if isinstance(table, list):
        for item in table:
            if not isinstance(item, dict):
                continue
            clean = finite(item.get("clean_metric_accuracy"))
            undefended = finite(item.get("undefended_attacked_accuracy"))
            defended = finite(item.get("defended_attacked_accuracy"))
            rows.append({
                "Model": model_label(item.get("model", "Unknown")),
                "Evaluation Attack": prettify_attack(item.get("attack", "Unknown")),
                "Clean Accuracy": clean,
                "Undefended Accuracy": undefended,
                "Defended Accuracy": defended,
                "Robustness Before": undefended / clean if clean and undefended is not None else None,
                "Robustness After": defended / clean if clean and defended is not None else None,
                "Undefended ASR": finite(item.get("undefended_asr")),
                "Undefended ASR CI Low": finite((item.get("undefended_asr_ci95") or [None, None])[0]),
                "Undefended ASR CI High": finite((item.get("undefended_asr_ci95") or [None, None])[1]),
                "Defended ASR": finite(item.get("defended_asr")),
                "Defended ASR CI Low": finite((item.get("defended_asr_ci95") or [None, None])[0]),
                "Defended ASR CI High": finite((item.get("defended_asr_ci95") or [None, None])[1]),
                "DRR": finite(item.get("defense_recovery_rate", item.get("drr"))),
                "Clean Cost": finite(item.get("clean_accuracy_cost_of_defense")),
            })
    after = summary.get("after", {})
    clean = summary.get("clean", {})
    adv = after.get("adv_training_MLP", {}) if isinstance(after, dict) else {}
    if not rows and isinstance(adv, dict):
        clean_acc = finite(clean.get("MLP", {}).get("accuracy")) if isinstance(clean.get("MLP"), dict) else None
        for attack, item in adv.items():
            if isinstance(item, dict):
                rows.append({
                    "Model": "Multilayer Perceptron", "Evaluation Attack": prettify_attack(attack),
                    "Clean Accuracy": clean_acc, "Undefended Accuracy": finite(item.get("acc_before")),
                    "Defended Accuracy": finite(item.get("acc_after")), "Robustness Before": finite(item.get("robustness_before")),
                    "Robustness After": finite(item.get("robustness")), "DRR": finite(item.get("drr")), "Clean Cost": None,
                })
    return pd.DataFrame(rows)


# CICIDS2017 records three attacker models; on UNSW-NB15 add-only and
# increase-only coincide, and random search also lets the attacker pick its TTL.
SIM_ORDER = ["both directions", "add-only", "increase-only", "add-only (= increase-only)",
             "both directions + TTL choice", "add-only + TTL choice"]
SIM_COLORS = {"both directions": "#64748B", "add-only": "#F97316", "increase-only": "#2DD4BF",
              "add-only (= increase-only)": "#F97316", "both directions + TTL choice": "#A78BFA",
              "add-only + TTL choice": "#FBBF24"}
SIM_MODELS = {"RandomForest": "Random Forest", "XGBoost": "XGBoost", "MLP": "MLP", "SVM": "SVM"}
SIM_ATTACKS = ["PGD", "FGSM", "JSMA", "Random search"]


def sim_scenario(attack: Any, model: Any) -> str:
    """'PGD · MLP', 'Random search · Random Forest': attack and the model it targets."""
    name = str(attack)
    name = name.upper() if name.lower() in ("pgd", "fgsm", "jsma") else name
    return f"{name} · {SIM_MODELS.get(str(model), str(model))}"


def scenario_sort_key(label: str) -> tuple[int, int]:
    attack, _, model = label.partition(" · ")
    models = list(SIM_MODELS.values())
    return (SIM_ATTACKS.index(attack) if attack in SIM_ATTACKS else len(SIM_ATTACKS),
            models.index(model) if model in models else len(models))


def simulation_frames(summary: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows and per-family rows of the recorded attacker-model simulation."""
    sim = summary.get("attacker_simulation") or {}
    rows, fam_rows = [], []
    for item in sim.get("rows", []) if isinstance(sim, dict) else []:
        ci = item.get("asr_ci95") or [None, None]
        base = {
            "Attack": sim_scenario(item.get("attack", ""), item.get("model", "MLP")),
            "Attacker Model": item.get("attacker_model", "Not recorded"),
            "Budget k": finite(item.get("budget_k")),
        }
        rows.append({
            **base,
            "Valid ASR": finite(item.get("asr")),
            "CI Low": finite(ci[0]), "CI High": finite(ci[1]),
            "Evaded": item.get("n_evaded"), "Detected Before": item.get("n_detected"),
            "Attack Flows": item.get("n_attacked"),
            "Novel-Flow ASR": finite(item.get("asr_novel")),
            "Memorised-Flow ASR": finite(item.get("asr_memorised")),
            "Validity Rate": finite(item.get("valid_fraction")),
            "Direction Rule Held": finite(item.get("direction_ok_fraction")),
            "Source": item.get("source", ""),
        })
        for fam, values in (item.get("per_family") or {}).items():
            fam_rows.append({**base, "Family": fam, "Valid ASR": finite(values.get("asr")),
                             "Evaded": values.get("evaded"), "Detected Before": values.get("detected")})
    return pd.DataFrame(rows), pd.DataFrame(fam_rows)


ATTACK_LABELS = {"pgd": "PGD", "jsma": "JSMA", "random": "Random search",
                 "transfer_pgd": "Transfer PGD (unseen)"}
SEED_SECTIONS = ("svm_seed_variation", "tree_mlp_seed_variation")
VERDICTS = {"consistent": "Consistent (≥3 pts every seed)",
            "same_sign": "Same direction, <3 pts in some seed",
            "unstable": "Not consistent"}


def seed_frames(summary: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rows, hardening/retraining effects and control shares of the multi-seed defences."""
    rows, effects, shares = [], [], []
    for section in SEED_SECTIONS:
        sv = summary.get(section) or {}
        if not isinstance(sv, dict):
            continue
        for item in sv.get("rows", []):
            ci = item.get("asr_ci95") or [None, None]
            rows.append({
                "Model": item.get("model", "SVM"), "Seed": item.get("seed"),
                "Variant": str(item.get("variant", "")).title(),
                "Attack": ATTACK_LABELS.get(item.get("attack"), str(item.get("attack"))),
                "Budget k": finite(item.get("budget_k")), "ASR": finite(item.get("asr")),
                "CI Low": finite(ci[0]), "CI High": finite(ci[1]),
                "Evaded": item.get("n_evaded"), "Detected Before": item.get("n_detected"),
            })
        for item in sv.get("effects", []):
            row = {"Model": item.get("model", "SVM"), "Comparison": item.get("comparison"),
                   "Attack": ATTACK_LABELS.get(item.get("attack"), str(item.get("attack"))),
                   "Budget k": finite(item.get("budget_k"))}
            points = [finite(p) for p in (item.get("points_by_seed") or {}).values()]
            for seed, p in (item.get("points_by_seed") or {}).items():
                row[f"Seed {seed}"] = finite(p)
            row["Mean"] = finite(item.get("mean_points"))
            same = bool(points) and None not in points and (all(p > 0 for p in points) or all(p < 0 for p in points))
            row["Across seeds"] = VERDICTS["consistent" if item.get("consistent") else "same_sign" if same else "unstable"]
            effects.append(row)
        for item in sv.get("control_share", []):
            row = {"Model": item.get("model"),
                   "Attack": ATTACK_LABELS.get(item.get("attack"), str(item.get("attack"))),
                   "Budget k": finite(item.get("budget_k"))}
            for seed, share in (item.get("share_by_seed") or {}).items():
                row[f"Seed {seed}"] = finite(share)
            shares.append(row)
    return pd.DataFrame(rows), pd.DataFrame(effects), pd.DataFrame(shares)


CROSS_BLOCKS = {
    "random_search": "Random search (1,000 flows)",
    "query_vs_oracle": "Query attacks vs oracle (k = 1.5)",
    "transfer": "PGD transferred from the MLP",
    "whitebox_mlp": "White-box on the MLP",
}
VARIANT_COLORS = {"Original": "#94A3B8", "Control": "#A78BFA", "Hardened": "#2DD4BF"}


def k_text(k: Any) -> str:
    return "no budget" if finite(k) is None else f"k = {float(k):g}"


def cross_label(block: str, item: dict[str, Any]) -> str:
    model = SIM_MODELS.get(str(item.get("model")), str(item.get("model", "")))
    if block == "whitebox_mlp":
        return f"{item.get('attack')} · {k_text(item.get('k'))}"
    if block == "transfer":
        return f"{model} · {item.get('variant')} · {k_text(item.get('k'))}"
    if block == "query_vs_oracle":
        return f"{model} · {item.get('attack')}"
    return f"{model} · {k_text(item.get('k'))}"


def asr_record(rec: Any) -> dict[str, Any]:
    rec = rec if isinstance(rec, dict) else {}
    ci = rec.get("ci95") or [None, None]
    return {"ASR": finite(rec.get("asr")), "CI Low": finite(ci[0]), "CI High": finite(ci[1]),
            "Evaded": rec.get("evaded"), "Detected Before": rec.get("denominator")}


def cross_frames(comparison: dict[str, Any], block: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long (one row per setting x dataset) and wide (one row per setting) views of a block."""
    long_rows, wide_rows = [], []
    for item in comparison.get(block, []) if isinstance(comparison.get(block), list) else []:
        label = cross_label(block, item)
        wide = {"Setting": label}
        for ds, name in DATASET_LABELS.items():
            rec = asr_record(item.get(ds))
            long_rows.append({"Setting": label, "Dataset": name, **rec,
                              "Source": (item.get(ds) or {}).get("source", "")})
            wide[name] = rec["ASR"]
        ci = item.get("diff_ci95_points") or [None, None]
        wide.update({
            "Difference (pts)": finite(item.get("diff_points")),
            "Difference 95% CI": (f"{ci[0]:+.1f} to {ci[1]:+.1f}" if None not in ci else "—"),
            "Verdict": item.get("verdict", ""), "Comparable": item.get("comparable", ""),
            "Note": item.get("note", ""),
        })
        wide_rows.append(wide)
    return pd.DataFrame(long_rows), pd.DataFrame(wide_rows)


def ranking_text(groups: Any) -> str:
    """[['RandomForest'], ['SVM', 'MLP']] -> 'Random Forest > SVM = MLP'."""
    return " > ".join(" = ".join(SIM_MODELS.get(m, m) for m in group) for group in groups or [])


def cross_dot_chart(long_df: pd.DataFrame, order: list[str]) -> go.Figure:
    """One row per setting, a dot per dataset with its Wilson 95% interval."""
    fig = go.Figure()
    for name, color in DATASET_COLORS.items():
        part = long_df[long_df["Dataset"] == name]
        fig.add_trace(go.Scatter(
            x=part["ASR"], y=part["Setting"], mode="markers", name=name, offsetgroup=name, orientation="h",
            marker=dict(color=color, size=10, line=dict(color="#080d18", width=2)),
            error_x=dict(type="data", symmetric=False, array=part["CI High"] - part["ASR"],
                         arrayminus=part["ASR"] - part["CI Low"], color=color, thickness=1.5, width=0),
            customdata=part[["Evaded", "Detected Before", "CI Low", "CI High"]].to_numpy(dtype=object),
            hovertemplate=("%{y}<br><b>" + name + "</b>: %{x:.1%} · %{customdata[0]} of %{customdata[1]} "
                           "detected flows evaded<br>95% CI %{customdata[2]:.1%}–%{customdata[3]:.1%}<extra></extra>")))
    fig.update_layout(scattermode="group", scattergap=0.55,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(order)), title="")
    fig.update_xaxes(tickformat=".0%", range=[-0.03, 1.03], title="Valid attack success rate (95% CI)")
    return chart_layout(fig, max(300, 46 * len(order) + 90))


def chart_layout(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"), margin=dict(l=10, r=10, t=35, b=20),
        legend_title_text="", hoverlabel=dict(bgcolor="#101a2d"),
    )
    # automargin: long category labels and axis titles get room instead of being clipped
    fig.update_xaxes(gridcolor="#1e293b", zerolinecolor="#334155", automargin=True)
    fig.update_yaxes(gridcolor="#1e293b", zerolinecolor="#334155", automargin=True)
    return fig


def styled_table(frame: pd.DataFrame, percent_columns: list[str], height: int | None = None) -> None:
    # Values are fractions (0.446 = 44.6%). The "percent" preset multiplies by
    # 100; a printf format such as "%.2f%%" does not and showed 44.6% as 0.45%.
    formats = {column: st.column_config.NumberColumn(column, format="percent") for column in percent_columns if column in frame.columns}
    table_options: dict[str, Any] = {
        "hide_index": True,
        "use_container_width": True,
        "column_config": formats,
    }
    if height is not None:
        table_options["height"] = height
    st.dataframe(frame, **table_options)


def port_label(value: Any) -> str:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return str(value)
    service = PORT_NAMES.get(port)
    return f"{port} · {service}" if service else str(port)


@st.cache_data(show_spinner=False)
def generate_demo_traffic(n_rows: int, seed: int) -> pd.DataFrame:
    """Generate presentation-only SOC events; never used as research evidence."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    countries = [
        ("China", 24), ("United States", 18), ("Russia", 14), ("India", 10),
        ("Brazil", 7), ("Germany", 6), ("Netherlands", 5), ("France", 5),
        ("United Kingdom", 4), ("South Korea", 3), ("Iran", 2), ("Vietnam", 2),
    ]
    attack_types = ["Benign", "DDoS", "DoS", "Port Scan", "Brute Force", "Botnet", "Web Attack", "Infiltration"]
    common_ports = [80, 443, 22, 53, 3389, 8080, 21, 25, 445, 1433, 3306, 8443]
    protocols = ["TCP", "UDP", "HTTP", "HTTPS", "ICMP", "DNS", "SSH"]
    source_pool = [f"{rng.integers(1, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 255)}" for _ in range(80)]
    now = datetime.now()
    rows = []
    for _ in range(n_rows):
        label = random.choices(attack_types, weights=[56, 10, 9, 8, 7, 4, 4, 2])[0]
        malicious = label != "Benign"
        severity = random.choices(
            ["Critical", "High", "Medium", "Low", "Info"],
            weights=[18, 34, 31, 12, 5] if malicious else [0, 1, 8, 36, 55],
        )[0]
        action = random.choices(["Blocked", "Alerted", "Allowed"], weights=[61, 29, 10])[0] if malicious else "Allowed"
        country = random.choices([item[0] for item in countries], weights=[item[1] for item in countries])[0]
        rows.append({
            "timestamp": now - timedelta(seconds=int(rng.integers(0, 36 * 3600))),
            "src_ip": random.choice(source_pool),
            "dst_ip": f"10.{rng.integers(0, 16)}.{rng.integers(0, 255)}.{rng.integers(1, 255)}",
            "src_port": int(rng.integers(1024, 65536)),
            "dst_port": random.choice(common_ports) if random.random() < .82 else int(rng.integers(1024, 65536)),
            "protocol": random.choice(protocols), "packet_length": int(np.clip(rng.lognormal(6.2, .8), 40, 1500)),
            "label": label, "severity": severity, "action": action, "country": country,
        })
    return pd.DataFrame(rows).sort_values("timestamp", ascending=False).reset_index(drop=True)


def normalize_traffic_csv(source: pd.DataFrame) -> pd.DataFrame:
    """Map common flow-log column names to the dashboard's operational schema."""
    aliases = {
        "timestamp": ["timestamp", "time", "datetime", "date", "ts"],
        "src_ip": ["src_ip", "source_ip", "srcip", "source ip", "src"],
        "dst_ip": ["dst_ip", "destination_ip", "dstip", "destination ip", "dst"],
        "src_port": ["src_port", "source_port", "sport"],
        "dst_port": ["dst_port", "destination_port", "dport", "destination port", "port"],
        "protocol": ["protocol", "proto"], "packet_length": ["packet_length", "pkt_len", "length", "bytes"],
        "label": ["label", "attack", "class", "category", "attack_cat"],
        "severity": ["severity", "priority", "risk"], "action": ["action", "verdict"],
        "country": ["country", "src_country", "source_country"],
    }
    lookup = {str(column).lower().strip(): column for column in source.columns}
    def find(name: str) -> Any:
        return next((lookup[item] for item in aliases[name] if item in lookup), None)
    defaults = {
        "src_ip": "Unknown", "dst_ip": "Unknown", "src_port": 0, "dst_port": 0,
        "protocol": "Unknown", "packet_length": 0, "label": "Unknown",
        "severity": "Medium", "action": "Observed", "country": "Unknown",
    }
    output = pd.DataFrame(index=source.index)
    timestamp_column = find("timestamp")
    output["timestamp"] = pd.to_datetime(source[timestamp_column], errors="coerce") if timestamp_column else pd.Timestamp.now()
    for name, default in defaults.items():
        column = find(name)
        output[name] = source[column] if column else default
    for name in ["src_port", "dst_port", "packet_length"]:
        output[name] = pd.to_numeric(output[name], errors="coerce").fillna(0).astype(int)
    output["protocol"] = output["protocol"].astype(str).str.upper()
    output["label"] = output["label"].astype(str)
    output["severity"] = output["severity"].astype(str).str.title()
    output["action"] = output["action"].astype(str).str.title()
    output["country"] = output["country"].astype(str)
    return output.dropna(subset=["timestamp"]).sort_values("timestamp", ascending=False).reset_index(drop=True)


summaries = discover_summaries()
with st.sidebar:
    st.markdown("## 🛡️ Aegis NIDS")
    st.caption("Adversarial robustness evaluation console")
    st.divider()
    if summaries:
        selected = st.selectbox(
            "Experiment Dataset",
            summaries,
            format_func=lambda path: DATASET_LABELS.get(path.parent.name, path.parent.name.replace("_", " ").upper()),
            help="Each option maps to results/<dataset>/summary.json.",
        )
    else:
        selected = None
        st.error("No experiment summary found.")
    st.divider()
    st.markdown("**Evaluation Definitions**")
    st.markdown(
        '<p class="definition"><b>ASR</b> — detected malicious flows that evade after attack.<br><br>'
        '<b>Robustness</b> — attacked accuracy divided by clean accuracy.<br><br>'
        '<b>DRR</b> — secondary defence measure: recovered share of attack-induced loss. It also counts changes in detection before the attack, so it can exceed 100% or go negative; compare ASR before and after first.</p>',
        unsafe_allow_html=True,
    )
    st.caption("All values are read from the selected experiment artifact.")

st.markdown('<div class="eyebrow">Major Project · Evaluation Dashboard</div>', unsafe_allow_html=True)
st.title("Adversarial Robustness of ML-Based NIDS")
st.markdown(
    '<p class="lede">Evidence-focused reporting for baseline detection, realistic constrained evasion, '
    'and defense recovery across machine-learning intrusion detectors.</p>',
    unsafe_allow_html=True,
)

if selected is None:
    st.info("Run the experiment pipeline first. Expected output: `results/<dataset>/summary.json`.")
    st.stop()

try:
    summary = read_summary(str(selected), selected.stat().st_mtime_ns)
except (OSError, json.JSONDecodeError, ValueError) as exc:
    st.error(f"Could not load the selected summary: {exc}")
    st.stop()

clean_df = clean_frame(summary)
attack_df = attack_frame(summary)
defense_df = defense_frame(summary)
sim_df, sim_family_df = simulation_frames(summary)
seed_df, seed_effects_df, seed_share_df = seed_frames(summary)
dataset_name = str(summary.get("dataset") or selected.parent.name).upper()
status = str(summary.get("status", "recorded")).title()

st.markdown(f'<span class="status-chip">● {status}</span>&nbsp;&nbsp; **{dataset_name}** · Seed `{summary.get("seed", "not recorded")}`', unsafe_allow_html=True)

best_clean = clean_df.loc[clean_df["F1-Score"].idxmax()] if not clean_df.empty and clean_df["F1-Score"].notna().any() else None
worst_attack = attack_df.loc[attack_df["Valid ASR"].idxmax()] if not attack_df.empty and attack_df["Valid ASR"].notna().any() else None
# Headline defence figure: the largest drop in attack success rate. DRR is not
# used here: it is not a clean fraction (it exceeds 100% when the hardened model
# also detects more flows before the attack, and goes negative when it detects
# fewer), so its maximum is not a meaningful "best recovery".
if not defense_df.empty and {"Undefended ASR", "Defended ASR"} <= set(defense_df.columns):
    _asr_drop = defense_df["Undefended ASR"] - defense_df["Defended ASR"]
    best_defense = defense_df.loc[_asr_drop.idxmax()] if _asr_drop.notna().any() else None
else:
    best_defense = None
validity = attack_df["Validity Rate"].mean() if not attack_df.empty and "Validity Rate" in attack_df else None

st.markdown("### Evaluation Snapshot")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Best Baseline F1", percent(best_clean["F1-Score"] if best_clean is not None else None), best_clean["Model"] if best_clean is not None else "No clean metrics")
k2.metric("Highest Valid ASR", percent(worst_attack["Valid ASR"] if worst_attack is not None else None), f'{worst_attack["Model"]} · {worst_attack["Attack"]}' if worst_attack is not None else "No attack metrics", delta_color="inverse")
k3.metric("Largest ASR Drop",
          f'{100 * (best_defense["Undefended ASR"] - best_defense["Defended ASR"]):.1f} pts' if best_defense is not None else "—",
          f'{best_defense["Model"]} · {best_defense["Evaluation Attack"]}: {percent(best_defense["Undefended ASR"])} → {percent(best_defense["Defended ASR"])}' if best_defense is not None else "No defense metrics")
k4.metric("Mean Attack Validity", percent(validity), "Constraint-compliant samples")

overview_tab, baseline_tab, attack_tab, simulation_tab, defense_tab, cross_tab, matrix_tab, operations_tab = st.tabs([
    "Executive Overview", "Baseline Models", "Attack Evaluation", "Attack Simulation", "Defense Evaluation", "Cross-Dataset",
    "Evaluation Matrix", "NIDS Operations"
])

with overview_tab:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Model Quality Profile")
        if clean_df.empty:
            st.info("Clean classification metrics are not available.")
        else:
            radar_metrics = ["Accuracy", "Precision", "Recall / TPR", "F1-Score", "ROC-AUC"]
            fig = go.Figure()
            for _, row in clean_df.iterrows():
                values = [row[item] or 0 for item in radar_metrics]
                fig.add_trace(go.Scatterpolar(r=values + [values[0]], theta=radar_metrics + [radar_metrics[0]], fill="toself", name=row["Model"], opacity=.72))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#334155"), bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(chart_layout(fig, 420), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.subheader("Top 5 Attack Scenarios by Valid ASR")
        if attack_df.empty:
            st.info("Attack metrics are not available.")
        else:
            top5 = attack_df.nlargest(5, "Valid ASR").sort_values("Valid ASR")
            top5 = top5.assign(Scenario=top5["Model"] + " · " + top5["Attack"])
            fig = px.bar(top5, x="Valid ASR", y="Scenario", orientation="h", color="Constraint", text="Valid ASR", color_discrete_map={"Consistent": "#F97316", "Naive": "#60A5FA", "Constrained": "#A78BFA"})
            fig.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
            fig.update_xaxes(tickformat=".0%", range=[0, min(1.05, max(.1, float(top5["Valid ASR"].max()) * 1.18))], title="Valid Attack Success Rate")
            st.plotly_chart(chart_layout(fig, 420), use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="note"><b>Defense interpretation:</b> prioritize scenarios with high valid ASR and high sample validity. Raw ASR alone can overstate practical risk when generated flows violate network constraints.</div>', unsafe_allow_html=True)

with baseline_tab:
    st.subheader("Clean-Test Performance")
    st.caption("Evaluate imbalanced NIDS data with F1, recall, and ROC-AUC—not accuracy alone.")
    if clean_df.empty:
        st.info("No clean model records were found.")
    else:
        long_clean = clean_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall / TPR", "F1-Score", "ROC-AUC"], var_name="Metric", value_name="Score")
        fig = px.bar(long_clean, x="Model", y="Score", color="Metric", barmode="group", text_auto=".1%")
        fig.update_yaxes(tickformat=".0%", range=[0, 1.08])
        st.plotly_chart(chart_layout(fig), use_container_width=True, config={"displayModeBar": False})
        styled_table(clean_df, ["Accuracy", "Precision", "Recall / TPR", "F1-Score", "ROC-AUC"])
        st.subheader("Confusion Matrices")
        matrix_columns = st.columns(min(4, len(clean_df)))
        for column, (_, row) in zip(matrix_columns, clean_df.iterrows()):
            with column:
                if all(pd.notna(row[item]) for item in ["TN", "FP", "FN", "TP"]):
                    z = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
                    fig = px.imshow(z, text_auto=True, x=["Predicted Benign", "Predicted Attack"], y=["Actual Benign", "Actual Attack"], color_continuous_scale=[[0, "#0f1b2d"], [1, "#22d3ee"]], title=row["Model"])
                    fig.update_coloraxes(showscale=False)
                    st.plotly_chart(chart_layout(fig, 285), use_container_width=True, config={"displayModeBar": False})

with attack_tab:
    st.subheader("Constrained Evasion Analysis")
    st.caption("Valid ASR counts successful evasions after enforcing the project’s realistic feature constraints.")
    if attack_df.empty:
        st.info("No attack records were found.")
    else:
        filters, content = st.columns([1, 3])
        with filters:
            chosen_models = st.multiselect("Models", sorted(attack_df["Model"].unique()), default=sorted(attack_df["Model"].unique()))
            chosen_constraints = st.multiselect("Constraint Types", sorted(attack_df["Constraint"].unique()), default=sorted(attack_df["Constraint"].unique()))
        filtered = attack_df[attack_df["Model"].isin(chosen_models) & attack_df["Constraint"].isin(chosen_constraints)]
        with content:
            if filtered.empty:
                st.warning("No attack scenarios match the selected filters.")
            else:
                plot = filtered.melt(id_vars=["Model", "Attack", "Constraint", "CI Low", "CI High"], value_vars=["Raw ASR", "Valid ASR"], var_name="Measure", value_name="ASR")
                plot["Scenario"] = plot["Model"] + " · " + plot["Attack"]
                is_valid = plot["Measure"] == "Valid ASR"
                plot["CI +"] = (plot["CI High"] - plot["ASR"]).where(is_valid)
                plot["CI -"] = (plot["ASR"] - plot["CI Low"]).where(is_valid)
                fig = px.bar(plot, x="ASR", y="Scenario", color="Measure", barmode="group", orientation="h", text_auto=".1%",
                             error_x="CI +", error_x_minus="CI -",
                             color_discrete_map={"Raw ASR": "#64748B", "Valid ASR": "#F97316"})
                fig.update_xaxes(tickformat=".0%", range=[0, 1], title="Attack Success Rate")
                fig.update_layout(height=max(390, 54 * len(filtered)))
                st.plotly_chart(chart_layout(fig, max(390, 54 * len(filtered))), use_container_width=True, config={"displayModeBar": False})
        display_attack = filtered.copy()
        styled_table(display_attack, ["Validity Rate", "Raw ASR", "Valid ASR", "CI Low", "CI High"], height=420)
        st.caption("CI Low / CI High: Wilson 95% interval for Valid ASR, from the recorded evaded / detected-before counts. Error bars on the chart show the same interval.")

with simulation_tab:
    st.subheader("Attacker-Model Simulation")
    sim_meta = summary.get("attacker_simulation") or {}
    st.caption(sim_meta.get("description", "How much does evasion depend on which way the attacker may change each feature?"))
    if sim_df.empty:
        st.info("No simulation records were found. Run the attacker-model check (`experiments/check_increase_only.py` for CICIDS2017, "
                "`experiments/check_attacker_models.py` for UNSW-NB15), then `scripts/export_dashboard_summary.py --dataset <name>`.")
    else:
        controls, explain = st.columns([1, 2])
        with controls:
            sim_attack = st.radio("Attack · target model", sorted(sim_df["Attack"].unique(), key=scenario_sort_key), horizontal=True)
            view = sim_df[sim_df["Attack"] == sim_attack]
            models_present = [m for m in SIM_ORDER if m in set(view["Attacker Model"])]
            k_values = sorted(view["Budget k"].dropna().unique())
            sim_k = st.select_slider("Attacker budget k", options=k_values, value=k_values[0],
                                     format_func=lambda v: f"k = {v:g}",
                                     help="Each attacker-controlled feature stays within [x/k, x·k] of its original value.")
        with explain:
            descriptions = sim_meta.get("attacker_models", {})
            st.markdown("".join(f"<p class='definition'><b>{m}</b> — {descriptions.get(m, '')}</p>" for m in models_present), unsafe_allow_html=True)

        at_k = view[view["Budget k"] == sim_k].set_index("Attacker Model")
        standard = at_k["Valid ASR"].get("both directions") if "both directions" in at_k.index else None
        cards = st.columns(len(models_present))
        for card, model in zip(cards, models_present):
            if model not in at_k.index:
                continue
            row = at_k.loc[model]
            delta = None if standard is None or model == "both directions" else f"{points((row['Valid ASR'] - standard) * 100)} pts vs standard"
            card.metric(f"{model[0].upper() + model[1:]} · k={sim_k:g}", percent(row["Valid ASR"]), delta,
                        delta_color="inverse",
                        help=f"{row['Evaded']} of {row['Detected Before']} detected attack flows evaded "
                             f"(95% CI {percent(row['CI Low'])}–{percent(row['CI High'])}).")

        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for model in models_present:
                part = view[view["Attacker Model"] == model].sort_values("Budget k")
                fig.add_trace(go.Scatter(
                    x=part["Budget k"], y=part["Valid ASR"], mode="lines+markers", name=model,
                    line=dict(color=SIM_COLORS.get(model), width=3),
                    error_y=dict(type="data", symmetric=False, array=part["CI High"] - part["Valid ASR"],
                                 arrayminus=part["Valid ASR"] - part["CI Low"], thickness=1),
                    hovertemplate="k=%{x:g}<br>ASR %{y:.1%}<extra>" + model + "</extra>"))
            fig.add_vline(x=sim_k, line_dash="dot", line_color="#94A3B8")
            fig.update_xaxes(type="log", tickvals=k_values, ticktext=[f"{v:g}" for v in k_values], title="Attacker budget k (log scale)")
            fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Valid attack success rate")
            fig.update_layout(title=f"{sim_attack}: evasion vs budget")
            st.plotly_chart(chart_layout(fig, 400), use_container_width=True, config={"displayModeBar": False})
        with right:
            fam = sim_family_df[(sim_family_df["Attack"] == sim_attack) & (sim_family_df["Budget k"] == sim_k)]
            if fam.empty:
                st.info("No per-family records for this selection.")
            else:
                order = fam[fam["Attacker Model"] == "both directions"].sort_values("Valid ASR")["Family"].tolist()
                fig = px.bar(fam, x="Valid ASR", y="Family", color="Attacker Model", barmode="group", orientation="h",
                             category_orders={"Attacker Model": models_present, "Family": order},
                             color_discrete_map=SIM_COLORS, hover_data=["Evaded", "Detected Before"])
                fig.update_xaxes(tickformat=".0%", range=[0, 1], title="Valid attack success rate")
                fig.update_layout(title=f"Per attack family at k = {sim_k:g}")
                st.plotly_chart(chart_layout(fig, 400), use_container_width=True, config={"displayModeBar": False})

        if standard is not None and {"add-only", "increase-only"} <= set(at_k.index):
            add_gap = (at_k.loc["add-only", "Valid ASR"] - standard) * 100
            inc_gap = (at_k.loc["increase-only", "Valid ASR"] - standard) * 100
            add_text = ("so evasion does not depend on removing packets, bytes or time"
                        if abs(add_gap) < 5 else "so removing traffic does matter at this setting")
            st.markdown(
                f'<div class="note"><b>Reading this selection:</b> limiting the attacker to adding traffic changes {sim_attack} '
                f'success by {points(add_gap)} points at k = {sim_k:g}, {add_text}. '
                f'Also forbidding minima from falling (increase-only) changes it by {points(inc_gap)} points: the part lost comes '
                f'from lowering per-packet minima, which an attacker can do by injecting small packets or short gaps.</div>',
                unsafe_allow_html=True)
        add_only_same = "add-only (= increase-only)"     # UNSW-NB15: the two attackers coincide
        if standard is not None and add_only_same in at_k.index:
            add_gap = (at_k.loc[add_only_same, "Valid ASR"] - standard) * 100
            add_text = ("so evasion here does not depend on lowering a total or a delay"
                        if abs(add_gap) < 5 else "so lowering a total or a delay does matter at this setting")
            ttl_text = ""
            if "both directions + TTL choice" in at_k.index:
                ttl_value = at_k.loc["both directions + TTL choice", "Valid ASR"]
                ttl_text = (f' Letting the attacker also choose its source TTL, a value the sender sets, changes it by '
                            f'{points((ttl_value - standard) * 100)} points, to {percent(ttl_value)}.')
            st.markdown(
                f'<div class="note"><b>Reading this selection:</b> limiting the attacker to adding traffic changes {sim_attack} '
                f'success by {points(add_gap)} points at k = {sim_k:g}, {add_text}. All four Tier A features are totals or delays, '
                f'so this is also the increase-only attacker.{ttl_text}</div>',
                unsafe_allow_html=True)

        table = view.sort_values(["Budget k", "Attacker Model"]).drop(columns=["Source"])
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(c, format="percent") for c in
            ["Valid ASR", "CI Low", "CI High", "Novel-Flow ASR", "Memorised-Flow ASR", "Validity Rate", "Direction Rule Held"]})
        settings = sim_meta.get("settings", {})
        reproduces = [settings[key] for key in ("reproduces_attack_summary", "reproduces_ttl_ablation") if key in settings]
        n_random = settings.get("n_samples_random_search")
        random_text = (f" · random search: {n_random.get('trees')} flows per model, {settings.get('n_draws')} draws"
                       if isinstance(n_random, dict) else "")
        st.caption(f"Recorded results, not estimates · white-box: {settings.get('n_samples', '?')} attack flows, eps={settings.get('eps')}, "
                   f"{settings.get('steps')} steps, seed {settings.get('seed')}{random_text} · standard-budget rows reproduce the main attack results: "
                   f"{'yes' if reproduces and all(reproduces) else 'no'} · source: {sim_meta.get('source', 'not recorded')}")
        st.download_button("Download Simulation Results", sim_df.to_csv(index=False).encode("utf-8"),
                           file_name=f"{dataset_name.lower()}_attacker_simulation.csv", mime="text/csv")

with defense_tab:
    st.subheader("Defense Recovery & Robustness")
    negative_drr = (defense_df[(defense_df["DRR"] < 0) & (defense_df["Defended ASR"] < defense_df["Undefended ASR"])]
                    if not defense_df.empty and {"DRR", "Defended ASR", "Undefended ASR"} <= set(defense_df.columns) else pd.DataFrame())
    negative_text = (" (here: " + "; ".join(negative_drr["Model"] + ", " + negative_drr["Evaluation Attack"]) + ")"
                     if not negative_drr.empty else "")
    st.caption("Main measure: ASR before vs after the defence, with 95% intervals (table below). Robustness normalizes attacked accuracy by clean accuracy. "
               "DRR is secondary: it also counts changes in detection before the attack, so it exceeds 100% when the hardened model detects more flows "
               f"and can be negative even when ASR falls{negative_text}. It is left empty when the undefended model was evaded on fewer than 10 flows.")
    if summary.get("provenance", {}).get("random_search_step"):
        st.caption("Random-search step: " + summary["provenance"]["random_search_step"])
    if defense_df.empty:
        st.info("No defense records were found.")
    else:
        # One bar group per (model, evaluation attack): grouping by model alone
        # overlays several attacks' bars on the same x position.
        defense_plot_df = defense_df.assign(Scenario=defense_df["Model"] + " · " + defense_df["Evaluation Attack"])
        plot = defense_plot_df.melt(id_vars="Scenario", value_vars=["Clean Accuracy", "Undefended Accuracy", "Defended Accuracy"], var_name="Condition", value_name="Accuracy")
        fig = px.bar(plot, x="Scenario", y="Accuracy", color="Condition", barmode="group", text_auto=".1%", color_discrete_map={"Clean Accuracy": "#60A5FA", "Undefended Accuracy": "#FB7185", "Defended Accuracy": "#2DD4BF"})
        fig.update_yaxes(tickformat=".0%", range=[0, 1.08])
        st.plotly_chart(chart_layout(fig), use_container_width=True, config={"displayModeBar": False})
        styled_table(defense_df, ["Clean Accuracy", "Undefended Accuracy", "Defended Accuracy", "Robustness Before", "Robustness After",
                                  "Undefended ASR", "Undefended ASR CI Low", "Undefended ASR CI High",
                                  "Defended ASR", "Defended ASR CI Low", "Defended ASR CI High", "DRR", "Clean Cost"])
        st.caption("ASR intervals are Wilson 95% intervals from the recorded counts. When the undefended and defended intervals overlap, the difference may be noise.")

    if not seed_df.empty:
        st.subheader("Defence Across Training Seeds")
        seed_models = [m for m in ("RandomForest", "XGBoost", "MLP", "SVM") if m in set(seed_df["Model"])]
        seed_model = st.radio("Model", seed_models, horizontal=True, key="seed_model")
        seed_meta = summary.get("svm_seed_variation" if seed_model == "SVM" else "tree_mlp_seed_variation") or {}
        model_df = seed_df[seed_df["Model"] == seed_model]
        model_effects = seed_effects_df[seed_effects_df["Model"] == seed_model] if not seed_effects_df.empty else seed_effects_df
        seeds = sorted(int(s) for s in model_df["Seed"].dropna().unique())
        st.caption(seed_meta.get("description", ""))
        show_controls = st.toggle("Also show the retrained controls (refitted the same way, without adversarial rows)",
                                  value=False, key="seed_controls")
        plot = model_df.copy()
        plot["Scenario"] = plot["Attack"] + " k=" + plot["Budget k"].map(lambda v: f"{v:g}")
        plot["Series"] = plot["Variant"] + " · seed " + plot["Seed"].astype(str)
        plot.loc[plot["Variant"] == "Original", "Series"] = "Original"
        plot = plot[(plot["Variant"] != "Original") | (plot["Seed"] == seeds[0])]
        if not show_controls:
            plot = plot[plot["Variant"] != "Control"]
        hardened_colors = ["#2DD4BF", "#F97316", "#A78BFA", "#FBBF24", "#F472B6"]
        control_colors = ["#94A3B8", "#64748B", "#475569", "#334155", "#1E293B"]
        color_map = {"Original": "#60A5FA"}
        for i, s in enumerate(seeds):
            color_map[f"Hardened · seed {s}"] = hardened_colors[i % len(hardened_colors)]
            color_map[f"Control · seed {s}"] = control_colors[i % len(control_colors)]
        order = [f"{a} k={k:g}" for a in ATTACK_LABELS.values() for k in sorted(model_df["Budget k"].dropna().unique())]
        order = [o for o in order if o in set(plot["Scenario"])]
        series_order = ["Original"] + [f"Control · seed {s}" for s in seeds] + [f"Hardened · seed {s}" for s in seeds]
        fig = px.bar(plot, x="Scenario", y="ASR", color="Series", barmode="group",
                     error_y=plot["CI High"] - plot["ASR"], error_y_minus=plot["ASR"] - plot["CI Low"],
                     category_orders={"Scenario": order, "Series": series_order}, color_discrete_map=color_map,
                     hover_data=["Evaded", "Detected Before"])
        fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Valid attack success rate")
        fig.update_xaxes(title="")
        st.plotly_chart(chart_layout(fig, 430), use_container_width=True, config={"displayModeBar": False})

        label = lambda frame: ", ".join(f"{a} k={k:g}" for a, k in zip(frame["Attack"], frame["Budget k"])) or "none"
        effect_cols = lambda frame: frame.dropna(axis=1, how="all").drop(columns=["Model", "Comparison"])
        hard = model_effects[model_effects["Comparison"] == "hardened - original"] if not model_effects.empty else model_effects
        if not hard.empty:
            hard = effect_cols(hard)
            parts = [f'changed {seed_model}\'s evasion in the same direction, by at least 3 points, every time for: '
                     f'{label(hard[hard["Across seeds"] == VERDICTS["consistent"]])}']
            small = hard[hard["Across seeds"] == VERDICTS["same_sign"]]
            if not small.empty:
                parts.append(f'in the same direction but by under 3 points in some seed for: {label(small)}')
            parts.append(f'<b>not</b> in a stable direction for: {label(hard[hard["Across seeds"] == VERDICTS["unstable"]])}')
            # direction alone hides how far the hardened model moves between seeds
            spread = (model_df[model_df["Variant"] == "Hardened"].groupby(["Attack", "Budget k"])["ASR"]
                      .agg(["min", "max"]).assign(gap=lambda f: f["max"] - f["min"]).sort_values("gap", ascending=False))
            widest = ""
            if not spread.empty:
                (w_atk, w_k), w = next(iter(spread.iterrows()))
                widest = (f' The hardened model\'s ASR varied most across seeds for {w_atk} k={w_k:g}: '
                          f'{w["min"]:.1%} to {w["max"]:.1%}.')
            st.markdown(
                f'<div class="note"><b>Across {len(seeds)} training seeds,</b> adversarial training '
                + "; ".join(parts) + '.' + widest + ' The main robustness table above uses seed 42 only; '
                f'read single-seed results with this spread in mind.</div>', unsafe_allow_html=True)
            point_cols = [c for c in hard.columns if c.startswith("Seed ")] + ["Mean"]
            st.markdown("**Hardening effect, hardened − original, in percentage points** (negative = fewer evasions)")
            st.dataframe(hard, hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(c, format="%+.1f") for c in point_cols})
        ctrl = model_effects[model_effects["Comparison"] == "control - original"] if not model_effects.empty else model_effects
        if show_controls and not ctrl.empty:
            ctrl = effect_cols(ctrl)
            point_cols = [c for c in ctrl.columns if c.startswith("Seed ")] + ["Mean"]
            st.markdown("**Retraining effect, control − original, in percentage points** (what refitting without adversarial rows does)")
            st.dataframe(ctrl, hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(c, format="%+.1f") for c in point_cols})
            share = seed_share_df[seed_share_df["Model"] == seed_model] if not seed_share_df.empty else seed_share_df
            if not share.empty:
                share = share.dropna(axis=1, how="all").drop(columns=["Model"])
                st.markdown("**Share of the hardened model's gain that the control already gives**, "
                            "(original − control) ÷ (original − hardened); empty where the gain is under 3 points")
                st.dataframe(share, hide_index=True, use_container_width=True, column_config={
                    c: st.column_config.NumberColumn(c, format="percent") for c in share.columns if c.startswith("Seed ")})
        producer = ("svm_seed_summary.json (experiments/compare_svm_seeds.py)" if seed_model == "SVM"
                    else "tree_mlp_seed_summary.json (experiments/compare_tree_mlp_seeds.py)")
        identical = seed_meta.get("original_identical_across_runs")
        if isinstance(identical, dict):
            identical = identical.get(seed_model)
        st.caption(f"Recorded results, not estimates · source: {producer} · "
                   f"original model identical across runs: {'yes' if identical else 'no'}")

with cross_tab:
    st.subheader("CICIDS2017 vs UNSW-NB15")
    comparison: dict[str, Any] | None = None
    if CROSS_PATH.exists():
        try:
            comparison = read_summary(str(CROSS_PATH), CROSS_PATH.stat().st_mtime_ns)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            st.error(f"Could not load {CROSS_PATH.relative_to(ROOT)}: {exc}")
    if comparison is None:
        st.info("No cross-dataset comparison was found. Run `python experiments/compare_datasets.py`: it reads both "
                "datasets' recorded result files and writes `results/cross_dataset/comparison.json`.")
    else:
        st.caption("Same models, attacks, budgets and evaluation code on both datasets. This tab does not depend on the dataset "
                   "chosen in the sidebar. Differences are UNSW-NB15 minus CICIDS2017, in percentage points, with Newcombe 95% "
                   "intervals; like the Wilson intervals on each rate, they cover evaluation-sample noise only, not training-seed "
                   "noise or the many other ways the two datasets differ.")

        headlines = comparison.get("headlines") or []
        if headlines:
            st.markdown("**Findings checked against the recorded numbers**")
            st.markdown("\n".join(f"- {'✔ holds' if h.get('holds') else '✘ does not hold'}: {h.get('claim', '')}"
                                  for h in headlines))

        setup = pd.DataFrame([{
            "Dataset": DATASET_LABELS.get(s.get("dataset"), s.get("dataset")),
            "Training Rows": s.get("train_rows"), "Test Rows": s.get("test_rows"),
            "Test Attack Flows": s.get("test_attacks"), "Attack Share": finite(s.get("test_attack_share")),
            "Attack Families": s.get("attack_families"), "Features": s.get("n_features"),
            "Tier A (attacker-controlled)": s.get("n_tier_a"), "Tier B (derived)": s.get("n_tier_b"),
        } for s in comparison.get("setup", []) if isinstance(s, dict)])
        if not setup.empty:
            st.markdown("#### Datasets")
            styled_table(setup, ["Attack Share"])

        st.markdown("#### Attack Success Side by Side")
        block = st.radio("Comparison", list(CROSS_BLOCKS), format_func=CROSS_BLOCKS.get, horizontal=True, key="cross_block")
        long_df, wide_df = cross_frames(comparison, block)
        if long_df.empty:
            st.info("This block is not in the comparison file.")
        else:
            order = list(dict.fromkeys(long_df["Setting"]))
            st.plotly_chart(cross_dot_chart(long_df, order), use_container_width=True, config={"displayModeBar": False})
            table = wide_df.drop(columns=[c for c in ("Note",) if c in wide_df and not wide_df[c].astype(bool).any()])
            st.dataframe(table, hide_index=True, use_container_width=True, column_config={
                **{name: st.column_config.NumberColumn(f"{name} ASR", format="percent") for name in DATASET_COLORS},
                "Difference (pts)": st.column_config.NumberColumn("Difference (pts)", format="%+.1f")})
            if block == "random_search":
                step = comparison.get("random_search_step") or {}
                step_rows = [{"Model": SIM_MODELS.get(r.get("model"), r.get("model")), "Budget k": finite(r.get("k")),
                              "One-sided step ASR": finite((r.get("one_sided_step") or {}).get("asr")),
                              "Two-sided step ASR": finite((r.get("two_sided_step") or {}).get("asr")),
                              "Difference (pts)": finite(r.get("diff_points"))} for r in step.get("rows", [])]
                if step_rows:
                    st.markdown("**The random-search step matters on UNSW-NB15.** The rows above use the one-sided step "
                                "x·(1 + n) on both datasets. The UNSW-NB15 defence was evaluated with the two-sided step, "
                                "which reaches the upper budget limit; on the same flows it finds more evasions:")
                    st.dataframe(pd.DataFrame(step_rows), hide_index=True, use_container_width=True, column_config={
                        "One-sided step ASR": st.column_config.NumberColumn(format="percent"),
                        "Two-sided step ASR": st.column_config.NumberColumn(format="percent"),
                        "Difference (pts)": st.column_config.NumberColumn(format="%+.1f")})
            st.download_button("Download This Comparison", long_df.to_csv(index=False).encode("utf-8"),
                               file_name=f"cross_dataset_{block}.csv", mime="text/csv")

        ranking = comparison.get("ranking") or []
        if ranking:
            st.markdown("#### Which Model Is Easiest to Evade?")
            st.dataframe(pd.DataFrame([{
                "Setting": r.get("setting"),
                "CICIDS2017 (most → least evaded)": ranking_text((r.get("cicids2017") or {}).get("most_to_least_evaded")),
                "UNSW-NB15 (most → least evaded)": ranking_text((r.get("unsw_nb15") or {}).get("most_to_least_evaded")),
                "Same Order": "yes" if r.get("same_order") else "no",
            } for r in ranking]), hide_index=True, use_container_width=True)
            st.caption("Ordered by point estimate; models with equal ASR share a place (=). "
                       "Check the intervals above before reading close values as a difference.")

        shortcut = comparison.get("shortcut_ablation") or {}
        evasion_rows = [r for r in shortcut.get("rows", []) if "original" in (r.get("cicids2017") or {})]
        if evasion_rows:
            st.markdown("#### Removing the Shortcut Features")
            dropped = shortcut.get("dropped") or {}
            st.caption(" · ".join(f"{DATASET_LABELS[ds]}: {d.get('n')} features removed ({', '.join(d.get('features', []))})"
                                  for ds, d in dropped.items() if ds in DATASET_LABELS))
            attack_names = {"pgd": "PGD", "jsma": "JSMA", "random": "random search"}
            labels = [f"{SIM_MODELS.get(r.get('model'), r.get('model'))} · "
                      f"{attack_names.get(r.get('attack'), r.get('attack'))} · {k_text(r.get('k'))}" for r in evasion_rows]
            fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03,
                                subplot_titles=list(DATASET_COLORS))
            for col, (ds, name) in enumerate(DATASET_LABELS.items(), start=1):
                color = DATASET_COLORS[name]
                orig = [finite((r.get(ds) or {}).get("original", {}).get("asr")) for r in evasion_rows]
                abl = [finite((r.get(ds) or {}).get("ablated", {}).get("asr")) for r in evasion_rows]
                xs, ys = [], []
                for label, o, a in zip(labels, orig, abl):
                    xs += [o, a, None]
                    ys += [label, label, None]
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2),
                                         showlegend=False, hoverinfo="skip"), 1, col)
                fig.add_trace(go.Scatter(x=orig, y=labels, mode="markers", name="Original model", legendgroup="original",
                                         showlegend=col == 1, marker=dict(symbol="circle-open", size=10, color=color, line=dict(width=2)),
                                         hovertemplate="%{y}<br>" + name + ", original: %{x:.1%}<extra></extra>"), 1, col)
                fig.add_trace(go.Scatter(x=abl, y=labels, mode="markers", name="Shortcut features removed", legendgroup="ablated",
                                         showlegend=col == 1, marker=dict(symbol="circle", size=10, color=color),
                                         hovertemplate="%{y}<br>" + name + ", shortcut features removed: %{x:.1%}<extra></extra>"), 1, col)
            fig.update_xaxes(tickformat=".0%", range=[-0.03, 1.03])
            fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)))
            fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0))
            st.plotly_chart(chart_layout(fig, 40 * len(labels) + 130), use_container_width=True, config={"displayModeBar": False})
            st.caption("Hollow dot: original model · filled dot: retrained without the shortcut features. Same retraining settings on "
                       "both datasets, but different features were removed, so compare the direction of the change, not its size.")

        tree = comparison.get("tree_defence") or {}
        if tree.get("rows"):
            st.markdown("#### Adversarial Training of the Trees")
            plot_rows = []
            for r in tree["rows"]:
                for ds, name in DATASET_LABELS.items():
                    for variant in ("original", "control", "hardened"):
                        rec = asr_record((r.get(ds) or {}).get(variant))
                        plot_rows.append({"Dataset": name, "Setting": f"{SIM_MODELS.get(r.get('model'), r.get('model')).replace(' ', '<br>')}<br>{k_text(r.get('k'))}",
                                          "Variant": variant.title(), **rec})
            tree_df = pd.DataFrame(plot_rows)
            fig = px.bar(tree_df, x="Setting", y="ASR", color="Variant", barmode="group", facet_col="Dataset",
                         error_y=tree_df["CI High"] - tree_df["ASR"], error_y_minus=tree_df["ASR"] - tree_df["CI Low"],
                         color_discrete_map=VARIANT_COLORS, category_orders={"Dataset": list(DATASET_COLORS), "Variant": list(VARIANT_COLORS)},
                         hover_data=["Evaded", "Detected Before"])
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            fig.update_yaxes(tickformat=".0%", range=[0, 1], title="")
            fig.update_yaxes(title="Random-search ASR", col=1)
            fig.update_xaxes(title="", tickangle=0)
            st.plotly_chart(chart_layout(fig, 420), use_container_width=True, config={"displayModeBar": False})
            notes = list(dict.fromkeys(r.get("note") for r in tree["rows"] if r.get("note")))
            st.caption("Control: the same model refitted on the same clean rows without the adversarial ones. " + " ".join(notes))
            clean_rows = []
            for r in tree.get("clean", []):
                for ds, name in DATASET_LABELS.items():
                    rec = r.get(ds) or {}
                    clean_rows.append({
                        "Model": SIM_MODELS.get(r.get("model"), r.get("model")), "Dataset": name,
                        # in percent: the differences are hundredths of a point
                        **{f"Accuracy · {v}": in_percent((rec.get(v) or {}).get("accuracy")) for v in ("original", "control", "hardened")},
                        **{f"False alarms · {v}": (rec.get(v) or {}).get("false_alarms") for v in ("original", "control", "hardened")},
                    })
            if clean_rows:
                st.markdown("**Clean cost of the defence** (full test set)")
                clean_df_cross = pd.DataFrame(clean_rows)
                st.dataframe(clean_df_cross, hide_index=True, use_container_width=True, column_config={
                    c: st.column_config.NumberColumn(c, format="%.3f%%") for c in clean_df_cross.columns if c.startswith("Accuracy")})

        only = comparison.get("one_dataset_only") or {}
        if only:
            st.markdown("#### Run on One Dataset Only")
            columns = st.columns(len(only))
            for column, (ds, items) in zip(columns, only.items()):
                with column:
                    st.markdown(f"**{DATASET_LABELS.get(ds, ds)}**")
                    st.markdown("\n".join(f"- {item}" for item in items))

        with st.expander("How the comparison is computed"):
            st.code(comparison.get("derived", "not recorded"), language=None)
            st.caption(f"Source: {CROSS_PATH.relative_to(ROOT)} · producer: {comparison.get('producer', 'not recorded')}")

with matrix_tab:
    st.subheader("Decision Matrix")
    st.caption("A defense-ready view combining detection quality, adversarial exposure, and recovery.")
    if clean_df.empty:
        st.info("Clean metrics are required to build the decision matrix.")
    else:
        matrix = clean_df[["Model", "Accuracy", "Precision", "Recall / TPR", "F1-Score", "ROC-AUC"]].copy()
        if not attack_df.empty:
            attack_rollup = attack_df.groupby("Model", as_index=False).agg(**{"Mean Valid ASR": ("Valid ASR", "mean"), "Worst Valid ASR": ("Valid ASR", "max"), "Mean Validity": ("Validity Rate", "mean")})
            matrix = matrix.merge(attack_rollup, on="Model", how="left")
        if not defense_df.empty:
            defense_rollup = defense_df.groupby("Model", as_index=False).agg(**{"Mean Defended ASR": ("Defended ASR", "mean"), "Defended Robustness": ("Robustness After", "mean"), "Clean Cost": ("Clean Cost", "mean")})
            matrix = matrix.merge(defense_rollup, on="Model", how="left")
        exposure = matrix["Worst Valid ASR"].fillna(0) if "Worst Valid ASR" in matrix else pd.Series(0.0, index=matrix.index)
        matrix["Risk-Adjusted Score"] = matrix["F1-Score"] * (1 - exposure)
        matrix = matrix.sort_values(["Risk-Adjusted Score", "F1-Score"], ascending=False).reset_index(drop=True)
        matrix.insert(0, "Rank", range(1, len(matrix) + 1))
        st.markdown('<div class="note"><b>Ranking rule:</b> F1 × (1 − worst valid ASR). This transparent dashboard score supports comparison; it is not a replacement for the project’s official ASR, robustness, or DRR metrics.</div>', unsafe_allow_html=True)
        styled_table(matrix, [column for column in matrix.columns if column not in ["Rank", "Model"]])
        st.download_button("Download Evaluation Matrix", matrix.to_csv(index=False).encode("utf-8"), file_name=f"{dataset_name.lower()}_evaluation_matrix.csv", mime="text/csv", type="primary")

with operations_tab:
    st.subheader("Network Intrusion Monitoring")
    st.caption("Operational traffic visualization is separate from the research evaluation metrics above.")
    source_column, settings_column = st.columns([2, 1])
    with source_column:
        traffic_source = st.radio(
            "Traffic Source", ["Demo Traffic", "Upload Network Log"], horizontal=True,
            help="Demo traffic is synthetic and intended only to demonstrate the monitoring interface.",
        )
    traffic_df: pd.DataFrame | None = None
    if traffic_source == "Demo Traffic":
        with settings_column:
            demo_size = st.select_slider("Demo Events", options=[1000, 2500, 5000, 7500], value=2500)
            demo_seed = st.number_input("Demo Seed", min_value=0, max_value=9999, value=42)
        traffic_df = generate_demo_traffic(int(demo_size), int(demo_seed))
        st.warning("Demo mode: all events in this tab are synthetic and must not be presented as experiment results.", icon="⚠️")
    else:
        uploaded_log = st.file_uploader("Upload a CSV network or flow log", type=["csv"], help="Common timestamp, IP, port, protocol, label, severity, action, and country column names are detected automatically.")
        if uploaded_log is not None:
            try:
                traffic_df = normalize_traffic_csv(pd.read_csv(uploaded_log, low_memory=False))
            except Exception as exc:
                st.error(f"Could not read this network log: {exc}")
        else:
            st.info("Upload a CSV file to open the operational monitoring view.")

    if traffic_df is not None and not traffic_df.empty:
        benign_names = {"benign", "normal", "0", "allowed"}
        traffic_df = traffic_df.copy()
        traffic_df["is_malicious"] = ~traffic_df["label"].str.lower().isin(benign_names)
        traffic_df["is_blocked"] = traffic_df["action"].str.lower().str.contains("block", na=False)
        start_time, end_time = traffic_df["timestamp"].min(), traffic_df["timestamp"].max()
        duration_hours = max((end_time - start_time).total_seconds() / 3600, 1 / 3600)
        total_events = len(traffic_df)
        malicious_events = int(traffic_df["is_malicious"].sum())
        blocked_events = int(traffic_df["is_blocked"].sum())
        critical_events = int((traffic_df["severity"].str.lower() == "critical").sum())
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Events", f"{total_events:,}", f"{duration_hours:.1f} h window")
        m2.metric("Malicious", f"{malicious_events:,}", percent(malicious_events / total_events), delta_color="inverse")
        m3.metric("Blocked", f"{blocked_events:,}", percent(blocked_events / max(malicious_events, 1)))
        m4.metric("Critical", f"{critical_events:,}", "Priority incidents", delta_color="inverse")
        m5.metric("Source IPs", f"{traffic_df['src_ip'].nunique():,}", "Unique observed")
        m6.metric("Event Rate", f"{total_events / (duration_hours * 3600):.2f}", "Events / second")

        timeline_column, map_column = st.columns([1.35, 1])
        with timeline_column:
            st.markdown("#### Event Activity")
            interval = "15min" if duration_hours <= 48 else "1h"
            timeline = traffic_df.set_index("timestamp").resample(interval).agg(Total=("label", "size"), Malicious=("is_malicious", "sum"), Blocked=("is_blocked", "sum")).reset_index()
            timeline_long = timeline.melt(id_vars="timestamp", var_name="Event Type", value_name="Events")
            fig = px.area(timeline_long, x="timestamp", y="Events", color="Event Type", color_discrete_map={"Total": "#60A5FA", "Malicious": "#FB7185", "Blocked": "#2DD4BF"})
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(chart_layout(fig, 380), use_container_width=True, config={"displayModeBar": False})
        with map_column:
            st.markdown("#### Malicious Traffic Origins")
            country_counts = traffic_df[traffic_df["is_malicious"] & traffic_df["country"].ne("Unknown")].groupby("country").size().reset_index(name="Events")
            if country_counts.empty:
                st.info("Country data is unavailable in this traffic source.")
            else:
                fig = px.choropleth(country_counts, locations="country", locationmode="country names", color="Events", color_continuous_scale=[[0, "#172033"], [.5, "#F59E0B"], [1, "#EF4444"]])
                fig.update_geos(bgcolor="rgba(0,0,0,0)", landcolor="#172033", countrycolor="#334155", showframe=False)
                fig.update_layout(coloraxis_colorbar=dict(title="Events", thickness=12))
                st.plotly_chart(chart_layout(fig, 380), use_container_width=True, config={"displayModeBar": False})

        ip_column, port_column, protocol_column = st.columns(3)
        with ip_column:
            st.markdown("#### Top Malicious Source IPs")
            top_ips = traffic_df[traffic_df["is_malicious"]].groupby("src_ip").size().nlargest(10).sort_values().reset_index(name="Events")
            if top_ips.empty:
                st.info("No malicious source IPs detected.")
            else:
                fig = px.bar(top_ips, x="Events", y="src_ip", orientation="h", text="Events", color="Events", color_continuous_scale="Reds")
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(chart_layout(fig, 390), use_container_width=True, config={"displayModeBar": False})
        with port_column:
            st.markdown("#### Top Destination Ports")
            top_ports = traffic_df[traffic_df["dst_port"] > 0].groupby("dst_port").size().nlargest(10).sort_values().reset_index(name="Events")
            top_ports["Port / Service"] = top_ports["dst_port"].map(port_label)
            if top_ports.empty:
                st.info("Destination-port data is unavailable.")
            else:
                fig = px.bar(top_ports, x="Events", y="Port / Service", orientation="h", text="Events", color="Events", color_continuous_scale="Blues")
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(chart_layout(fig, 390), use_container_width=True, config={"displayModeBar": False})
        with protocol_column:
            st.markdown("#### Protocol Distribution")
            protocols = traffic_df["protocol"].value_counts().head(10).reset_index()
            protocols.columns = ["Protocol", "Events"]
            fig = px.pie(protocols, names="Protocol", values="Events", hole=.58, color_discrete_sequence=px.colors.qualitative.Safe)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(chart_layout(fig, 390), use_container_width=True, config={"displayModeBar": False})

        attack_column, severity_column, action_column = st.columns(3)
        with attack_column:
            st.markdown("#### Attack Categories")
            attacks = traffic_df[traffic_df["is_malicious"]]["label"].value_counts().head(8).sort_values().reset_index()
            attacks.columns = ["Attack", "Events"]
            if attacks.empty:
                st.info("No attack labels detected.")
            else:
                fig = px.bar(attacks, x="Events", y="Attack", orientation="h", text="Events", color="Events", color_continuous_scale="OrRd")
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(chart_layout(fig, 340), use_container_width=True, config={"displayModeBar": False})
        with severity_column:
            st.markdown("#### Severity Profile")
            severity_order = ["Critical", "High", "Medium", "Low", "Info"]
            severity = traffic_df["severity"].value_counts().reindex(severity_order).fillna(0).reset_index()
            severity.columns = ["Severity", "Events"]
            fig = px.pie(severity, names="Severity", values="Events", hole=.58, color="Severity", color_discrete_map={"Critical": "#EF4444", "High": "#F97316", "Medium": "#FBBF24", "Low": "#2DD4BF", "Info": "#64748B"})
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True, config={"displayModeBar": False})
        with action_column:
            st.markdown("#### Response Actions")
            actions = traffic_df["action"].value_counts().reset_index()
            actions.columns = ["Action", "Events"]
            fig = px.pie(actions, names="Action", values="Events", hole=.58, color_discrete_sequence=["#2DD4BF", "#FBBF24", "#FB7185", "#60A5FA"])
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### Recent High-Priority Events")
        priority = traffic_df[traffic_df["severity"].str.lower().isin(["critical", "high"])].head(50)
        event_columns = ["timestamp", "severity", "label", "action", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "packet_length", "country"]
        st.dataframe(priority[event_columns], hide_index=True, use_container_width=True, height=430)
        st.caption(f"Showing {len(priority)} of {total_events:,} events · newest first")

with st.expander("Experiment Provenance & Limitations"):
    st.markdown(
        f"- Source artifact: `{selected.relative_to(ROOT)}`\n"
        f"- Dataset identifier: `{summary.get('dataset', selected.parent.name)}`\n"
        f"- Reproducibility seed: `{summary.get('seed', 'not recorded')}`\n"
        "- Valid ASR should be interpreted together with validity rate and attack sample size.\n"
        "- Dashboard rankings are descriptive summaries of recorded runs, not statistical significance tests.\n"
        "- Synthetic or manually prepared summaries must not be presented as real CICIDS2017 or UNSW-NB15 experiment results."
    )
    provenance = summary.get("provenance") or {}
    notes = [(key, provenance[key]) for key in ("rule", "budget", "drr_rule", "random_search_step") if provenance.get(key)]
    if notes:
        st.markdown("**Recorded with this summary** "
                    f"(by `{provenance.get('generated_by', 'not recorded')}`, {provenance.get('generated_utc', 'time not recorded')}):")
        st.markdown("\n".join(f"- {text}" for _, text in notes))

st.divider()
st.caption("Aegis · Adversarial NIDS Evaluation Console · Offline experiment replay")
