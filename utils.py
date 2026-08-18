import os
import random
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, f1_score,
    precision_score, recall_score,
    roc_curve, auc, roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from config import CLASS_NAMES, LOG_DIR


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_logger(name="kinship"):
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(LOG_DIR, "training.log"))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

#mohasebeh
def compute_metrics(all_labels, all_preds, all_probs=None, logger=None):
    labels_list = list(CLASS_NAMES.keys())
    names_list  = list(CLASS_NAMES.values())

    acc                = accuracy_score(all_labels, all_preds)
    precision_macro    = precision_score(all_labels, all_preds, average="macro",    zero_division=0)
    precision_weighted = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    precision_per      = precision_score(all_labels, all_preds, average=None,       zero_division=0, labels=labels_list)
    recall_macro       = recall_score(all_labels, all_preds, average="macro",    zero_division=0)
    recall_weighted    = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    recall_per         = recall_score(all_labels, all_preds, average=None,       zero_division=0, labels=labels_list)
    f1_macro           = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    f1_weighted        = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1_per             = f1_score(all_labels, all_preds, average=None,       zero_division=0, labels=labels_list)
    cm                 = confusion_matrix(all_labels, all_preds, labels=labels_list)
    report             = classification_report(
        all_labels, all_preds,
        labels=labels_list, target_names=names_list, zero_division=0,
    )

    roc_auc = None
    if all_probs is not None:
        try:
            roc_auc = roc_auc_score(
                all_labels, np.array(all_probs),
                multi_class="ovr", average="macro",
            )
        except Exception:
            pass

    sep  = "=" * 65
    msg  = f"\n{sep}\n"
    msg += f"  {'METRIC':<25} {'MACRO':>10} {'WEIGHTED':>10}\n"
    msg += f"  {'-'*47}\n"
    msg += f"  {'Accuracy':<25} {acc:>10.4f}\n"
    msg += f"  {'Precision':<25} {precision_macro:>10.4f} {precision_weighted:>10.4f}\n"
    msg += f"  {'Recall':<25} {recall_macro:>10.4f} {recall_weighted:>10.4f}\n"
    msg += f"  {'F1-Score':<25} {f1_macro:>10.4f} {f1_weighted:>10.4f}\n"
    if roc_auc:
        msg += f"  {'ROC AUC':<25} {roc_auc:>10.4f}\n"
    msg += f"\n{sep}\n"
    msg += f"  Per-Class:\n"
    msg += f"  {'Class':<22} {'Precision':>10} {'Recall':>8} {'F1':>8}\n"
    msg += f"  {'-'*50}\n"
    for i, name in enumerate(names_list):
        msg += f"  {name:<22} {precision_per[i]:>10.4f} {recall_per[i]:>8.4f} {f1_per[i]:>8.4f}\n"
    msg += f"\n{report}\n{sep}"

    if logger:
        logger.info(msg)
    else:
        print(msg)

    return {
        "accuracy":            acc,
        "precision_macro":     precision_macro,
        "precision_weighted":  precision_weighted,
        "precision_per_class": precision_per.tolist(),
        "recall_macro":        recall_macro,
        "recall_weighted":     recall_weighted,
        "recall_per_class":    recall_per.tolist(),
        "f1_macro":            f1_macro,
        "f1_weighted":         f1_weighted,
        "f1_per_class":        f1_per.tolist(),
        "roc_auc":             roc_auc,
        "confusion_matrix":    cm,
        "report":              report,
    }

#nemodar
def plot_confusion_matrix(cm, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax  = plt.subplots(figsize=(9, 7))
    cm_norm  = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    sns.heatmap(
        cm_norm, annot=cm, fmt="d", cmap="Blues",
        xticklabels=list(CLASS_NAMES.values()),
        yticklabels=list(CLASS_NAMES.values()),
        ax=ax, linewidths=0.5, annot_kws={"size": 12},
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True",      fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(all_labels, all_probs, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    probs_arr  = np.array(all_probs)
    labels_bin = label_binarize(all_labels, classes=list(CLASS_NAMES.keys()))
    colors     = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    fig, ax    = plt.subplots(figsize=(9, 7))
    for i, (name, color) in enumerate(zip(CLASS_NAMES.values(), colors)):
        if labels_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs_arr[:, i])
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"k--",lw=1.5,label="Random")
    ax.set_xlim([0,1]); ax.set_ylim([0,1.05])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curves", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_per_class_metrics(metrics, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    names  = list(CLASS_NAMES.values())
    x      = np.arange(len(names))
    width  = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x-width, metrics["precision_per_class"], width, label="Precision", color="#3498db", alpha=0.85)
    b2 = ax.bar(x,       metrics["recall_per_class"],    width, label="Recall",    color="#2ecc71", alpha=0.85)
    b3 = ax.bar(x+width, metrics["f1_per_class"],        width, label="F1-Score",  color="#e74c3c", alpha=0.85)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_title("Per-Class: Precision / Recall / F1", fontsize=14, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses)+1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, train_losses, label="Train", color="#e74c3c", lw=2)
    axes[0].plot(epochs, val_losses,   label="Val",   color="#3498db", lw=2)
    axes[0].set_title("Loss Curve", fontsize=14, fontweight="bold")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, train_accs, label="Train", color="#e74c3c", lw=2)
    axes[1].plot(epochs, val_accs,   label="Val",   color="#3498db", lw=2)
    axes[1].set_title("Accuracy Curve", fontsize=14, fontweight="bold")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def plot_metrics_summary(metrics, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.4)

    ax1 = fig.add_subplot(gs[0])
    names = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1\n(Macro)"]
    vals  = [metrics["accuracy"], metrics["precision_macro"],
             metrics["recall_macro"], metrics["f1_macro"]]
    bars  = ax1.bar(names, vals,
                    color=["#9b59b6","#3498db","#2ecc71","#e74c3c"],
                    alpha=0.85, edgecolor="black")
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 1.2)
    ax1.set_title("Overall Metrics", fontsize=13, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(gs[1])
    f1n  = [n.replace(" - ","\n") for n in CLASS_NAMES.values()]
    bars2 = ax2.bar(f1n, metrics["f1_per_class"],
                    color="#e74c3c", alpha=0.75, edgecolor="black")
    for bar, val in zip(bars2, metrics["f1_per_class"]):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 1.2)
    ax2.set_title("F1 per Class", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.setp(ax2.get_xticklabels(), fontsize=8)

    ax3 = fig.add_subplot(gs[2])
    sd  = {
        "Weighted\nF1":        metrics["f1_weighted"],
        "Weighted\nPrecision": metrics["precision_weighted"],
        "Weighted\nRecall":    metrics["recall_weighted"],
    }
    if metrics.get("roc_auc"):
        sd["ROC AUC"] = metrics["roc_auc"]
    bars3 = ax3.bar(list(sd.keys()), list(sd.values()),
                    color=["#f39c12","#1abc9c","#e67e22","#8e44ad"],
                    alpha=0.85, edgecolor="black")
    for bar, val in zip(bars3, sd.values()):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")
    ax3.set_ylim(0, 1.2)
    ax3.set_title("Weighted Metrics", fontsize=13, fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.suptitle("Model Evaluation Summary", fontsize=16, fontweight="bold", y=1.02)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)