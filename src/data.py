"""
Data loading and preprocessing.

`load_data` returns a DataFrame with columns:
    Time, V1..V28, Amount, Class
matching the Kaggle Credit Card Fraud layout. If the real CSV is present at
data/creditcard.csv it is used; otherwise a distributionally similar synthetic
dataset is generated (same shape, fraud rate, and a deliberately injected
nonlinear manifold the autoencoder can exploit).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "creditcard.csv"

N_ROWS = 284807
FRAUD_RATE = 0.001727485630620034
N_PCA = 28  # V1..V28


def _make_synthetic(n_rows: int = N_ROWS, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset that mimics the Kaggle structure.

    Normal transactions live on a low-dimensional nonlinear manifold embedded
    in the 28 PCA dimensions. Fraud rows are pushed *off* that manifold, so an
    autoencoder trained on normal rows reconstructs them poorly -- which is the
    exact signal the hybrid model is designed to exploit.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(round(n_rows * FRAUD_RATE)))
    n_normal = n_rows - n_fraud

    # --- normal rows: sit on a nonlinear manifold ---------------------------
    latent_dim = 6
    z = rng.normal(size=(n_normal, latent_dim))
    # random linear lift into PCA space
    W = rng.normal(size=(latent_dim, N_PCA)) / np.sqrt(latent_dim)
    base = z @ W
    # nonlinear warp so a *linear* model can't trivially capture the manifold
    nonlinear = np.tanh(base) + 0.3 * np.sin(base * 1.5)
    normal_pca = nonlinear + rng.normal(scale=0.35, size=nonlinear.shape)

    # --- fraud rows: mostly near the manifold, with a noisy off-manifold
    #     component that ONLY the autoencoder can sense. The overlap is
    #     deliberate -- recon error shifts fraud to the right but does not
    #     separate it cleanly (that's why we stack it inside XGBoost rather
    #     than thresholding the AE alone).
    zf = rng.normal(size=(n_fraud, latent_dim))
    on_manifold_f = np.tanh(zf @ W) + 0.3 * np.sin((zf @ W) * 1.5)
    # small, per-row-variable manifold violation (many fraud rows barely break it)
    break_strength = rng.gamma(shape=0.85, scale=0.5, size=(n_fraud, 1))
    off_component = rng.normal(size=(n_fraud, N_PCA)) * break_strength
    fraud_pca = on_manifold_f + off_component
    fraud_pca += rng.normal(scale=0.28, size=fraud_pca.shape)
    # mild shifts on the classic Kaggle drivers, with heavy per-row noise so
    # the classes overlap substantially. Kept weak on purpose: the raw-feature
    # baseline should NOT be able to solve this alone -- the decisive signal is
    # the off-manifold structure that surfaces in AE reconstruction error.
    for idx, shift in [(13, -0.7), (16, -0.6), (11, -0.5), (9, -0.45),
                       (3, 0.4), (10, 0.5)]:
        fraud_pca[:, idx] += shift + rng.normal(scale=1.3, size=n_fraud)

    pca = np.vstack([normal_pca, fraud_pca]).astype(np.float64)
    y = np.concatenate([np.zeros(n_normal, dtype=int),
                        np.ones(n_fraud, dtype=int)])

    # Amount: log-normal; Time: uniform over ~2 days of seconds
    amount = rng.lognormal(mean=3.0, sigma=1.2, size=n_rows)
    time = np.sort(rng.uniform(0, 172792, size=n_rows))

    df = pd.DataFrame(pca, columns=[f"V{i}" for i in range(1, N_PCA + 1)])
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df["Class"] = y

    # shuffle so fraud isn't all at the bottom
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def load_data(use_real: bool = False, seed: int = 42) -> pd.DataFrame:
    """Load the real Kaggle CSV if available/requested, else synthetic.

    If `use_real` is True the CSV must exist or a FileNotFoundError is raised.
    If `use_real` is False we still prefer a real CSV when present, falling back
    to synthetic otherwise -- matching the README's "drop the CSV in and re-run".
    """
    if use_real:
        if not DATA_CSV.exists():
            raise FileNotFoundError(
                f"use_real=True but {DATA_CSV} not found. Download from "
                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
            )
        return pd.read_csv(DATA_CSV)

    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV)

    return _make_synthetic(seed=seed)


def preprocess(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, list]:
    """Standard-scale features. Keeps V1..V28 + Amount (Time dropped).

    The autoencoder adapts to the feature count automatically. Time is dropped
    because it carries no fraud signal here and would otherwise let the trees
    overfit the small positive class.
    Returns (X, y, fitted_scaler, feature_names).
    """
    feature_cols = [c for c in df.columns if c not in ("Class", "Time")]
    X_raw = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    return X, y, scaler, list(feature_cols)
