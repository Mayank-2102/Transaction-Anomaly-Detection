"""matplotlib helpers: training curves, recon-error distributions, ROC, PR."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_curve,
)


def plot_training_curves(history: Dict[str, list], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("epoch"); plt.ylabel("MSE loss")
    plt.title("Autoencoder training"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_recon_error_distribution(
    err_normal: np.ndarray, err_fraud: np.ndarray, path: str | Path
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    lo = float(min(err_normal.min(), err_fraud.min()))
    hi = float(np.percentile(np.concatenate([err_normal, err_fraud]), 99.5))
    bins = np.linspace(lo, hi, 80)
    plt.hist(err_normal, bins=bins, density=True, alpha=0.6, label="normal")
    plt.hist(err_fraud, bins=bins, density=True, alpha=0.6, label="fraud")
    plt.xlabel("reconstruction error"); plt.ylabel("density")
    plt.title("Reconstruction error by class (test)"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_roc(
    series: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str | Path
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    for name, (y, scores) in series.items():
        fpr, tpr, _ = roc_curve(y, scores)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def plot_pr(
    series: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str | Path
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    for name, (y, scores) in series.items():
        prec, rec, _ = precision_recall_curve(y, scores)
        plt.plot(rec, prec, label=f"{name} (AP={auc(rec, prec):.3f})")
    plt.xlabel("recall"); plt.ylabel("precision")
    plt.title("Precision-Recall"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()
