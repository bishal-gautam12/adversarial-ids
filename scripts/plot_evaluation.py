"""
Evaluation plots for the trained clean models: confusion matrices, ROC curves,
precision-recall curves, and a metrics bar chart.

Reads the artifacts that kaggle_train.py / the local pipeline already write:
  <run>/processed/{x_test,y_test}.npy
  <run>/models/{RandomForest,XGBoost,SVM}.joblib
  <run>/models/{MLP.pt, MLP_arch.json}

Works in two environments (auto-detected, or pass --run-dir):
  * Kaggle:  /kaggle/working/run/<dataset>
  * Local :  results/<dataset>            (models)  +  results/_processed/<dataset>

Usage:
  python scripts/plot_evaluation.py                      # auto-detect, dataset from config
  python scripts/plot_evaluation.py --dataset cicids2017
  python scripts/plot_evaluation.py --run-dir /kaggle/working/run/cicids2017
  python scripts/plot_evaluation.py --out-dir figures/

Outputs PNGs into <out-dir> (default: <run-dir>/figures).
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless (Kaggle / servers); saves files, no display needed
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLASS_NAMES = ["benign (0)", "attack (1)"]
CLASSICAL = ("RandomForest", "XGBoost", "SVM")


# --------------------------------------------------------------------------- #
# Locate artifacts
# --------------------------------------------------------------------------- #
def resolve_paths(args):
    """Return (proc_dir, model_dir, out_dir), trying Kaggle then local layouts."""
    if args.run_dir:
        run = args.run_dir
        proc, models = os.path.join(run, "processed"), os.path.join(run, "models")
    else:
        ds = args.dataset
        candidates = [
            # Kaggle working dir written by kaggle_train.py
            (f"/kaggle/working/run/{ds}/processed", f"/kaggle/working/run/{ds}/models"),
            # local repo layout after copying artifacts back
            (f"results/_processed/{ds}", f"results/{ds}/models"),
        ]
        proc = models = None
        for p, m in candidates:
            if os.path.exists(os.path.join(p, "x_test.npy")) and os.path.isdir(m):
                proc, models = p, m
                break
        if proc is None:
            sys.exit(
                "Could not find artifacts. Looked in:\n  "
                + "\n  ".join(f"{p} + {m}" for p, m in candidates)
                + "\nPass --run-dir explicitly."
            )
        run = os.path.dirname(proc if "run" in proc else models)

    out = args.out_dir or os.path.join(os.path.dirname(models), "figures")
    os.makedirs(out, exist_ok=True)
    return proc, models, out


def load_test(proc_dir):
    x = np.load(os.path.join(proc_dir, "x_test.npy"))
    y = np.load(os.path.join(proc_dir, "y_test.npy"))
    return x, y


# --------------------------------------------------------------------------- #
# Predictions: (y_pred, y_score) per model.  y_score = P(class 1) for curves.
# --------------------------------------------------------------------------- #
def predictions(model_dir, x_test):
    import joblib

    preds = {}
    for name in CLASSICAL:
        path = os.path.join(model_dir, f"{name}.joblib")
        if not os.path.exists(path):
            print(f"[skip] {name}: {path} missing")
            continue
        m = joblib.load(path)
        pred = m.predict(x_test)
        score = m.predict_proba(x_test)[:, 1] if hasattr(m, "predict_proba") else None
        preds[name] = (pred, score)

    arch_p = os.path.join(model_dir, "MLP_arch.json")
    mlp_p = os.path.join(model_dir, "MLP.pt")
    if os.path.exists(arch_p) and os.path.exists(mlp_p):
        import torch
        from src.models_neural import MLP

        arch = json.load(open(arch_p))
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
        net.load_state_dict(torch.load(mlp_p, map_location=dev))
        net.eval()
        with torch.no_grad():
            logits = net(torch.tensor(x_test, dtype=torch.float32, device=dev))
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy()
        preds["MLP"] = (pred, prob)
    else:
        print("[skip] MLP: MLP.pt / MLP_arch.json missing")

    return preds


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrices(preds, y_test, out_dir):
    n = len(preds)
    if n == 0:
        return
    cols = min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    axes = axes.ravel()
    for ax, (name, (pred, _)) in zip(axes, preds.items()):
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        acc = (pred == y_test).mean()
        ax.set_title(f"{name}  (acc={acc:.3f})")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices — clean test set", fontsize=14)
    fig.tight_layout()
    p = os.path.join(out_dir, "confusion_matrices.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def plot_roc(preds, y_test, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    plotted = False
    for name, (_, score) in preds.items():
        if score is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, score)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — clean test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "roc_curves.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def plot_pr(preds, y_test, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    baseline = float((y_test == 1).mean())  # PR chance level = positive prevalence
    plotted = False
    for name, (_, score) in preds.items():
        if score is None:
            continue
        prec, rec, _ = precision_recall_curve(y_test, score)
        ax.plot(rec, prec, lw=2, label=f"{name} (AP={auc(rec, prec):.3f})")
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axhline(baseline, ls="--", color="k", alpha=0.6, label=f"chance ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves — clean test set")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "pr_curves.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def plot_metric_bars(preds, y_test, out_dir):
    from src import metrics as M

    names = list(preds.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    table = {}
    for name, (pred, score) in preds.items():
        table[name] = M.clean_metrics(y_test, pred, score)

    x = np.arange(len(metric_keys))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, name in enumerate(names):
        vals = [table[name][k] for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels([k.capitalize() for k in metric_keys])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Clean-test metrics by model")
    ax.legend(ncol=len(names), fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "metrics_bar.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="cicids2017 | unsw_nb15 | synthetic")
    ap.add_argument("--run-dir", default=None, help="explicit run dir holding processed/ + models/")
    ap.add_argument("--out-dir", default=None, help="where to write PNGs (default <run>/figures)")
    args = ap.parse_args()

    if args.dataset is None and args.run_dir is None:
        try:
            from src.config import load_config
            args.dataset = load_config()["dataset"]
        except Exception:
            args.dataset = "cicids2017"

    proc_dir, model_dir, out_dir = resolve_paths(args)
    print(f"[paths] processed={proc_dir}\n        models={model_dir}\n        out={out_dir}")

    x_test, y_test = load_test(proc_dir)
    preds = predictions(model_dir, x_test)
    if not preds:
        sys.exit("No models found to evaluate.")

    plot_confusion_matrices(preds, y_test, out_dir)
    plot_roc(preds, y_test, out_dir)
    plot_pr(preds, y_test, out_dir)
    plot_metric_bars(preds, y_test, out_dir)
    print("\nDone. Figures in", out_dir)


if __name__ == "__main__":
    main()
