"""
PyTorch autoencoder for unsupervised anomaly scoring.

Architecture: 30 -> 64 -> 32 -> 8 -> 32 -> 64 -> 30 (MLP, ReLU).
Trained on normal-class rows only with MSE loss. Per-sample reconstruction
MSE is the anomaly score used as an extra feature inside the hybrid XGBoost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 512
    lr: float = 1e-3
    bottleneck: int = 8
    val_frac: float = 0.1
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class Autoencoder(nn.Module):
    def __init__(self, n_features: int, bottleneck: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, bottleneck), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_autoencoder(
    X_normal: np.ndarray,
    cfg: TrainConfig | None = None,
    verbose: bool = False,
) -> Tuple[Autoencoder, Dict[str, List[float]]]:
    """Train the AE on normal rows. Returns (model, history)."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    X = np.asarray(X_normal, dtype=np.float32)
    n_val = max(1, int(len(X) * cfg.val_frac))
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(X))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    Xtr = torch.tensor(X[train_idx])
    Xval = torch.tensor(X[val_idx]).to(cfg.device)

    loader = DataLoader(
        TensorDataset(Xtr), batch_size=cfg.batch_size, shuffle=True
    )

    model = Autoencoder(X.shape[1], cfg.bottleneck).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        for (batch,) in loader:
            batch = batch.to(cfg.device)
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            running += loss.item() * len(batch)
        train_loss = running / len(Xtr)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xval), Xval).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if verbose:
            print(f"   epoch {epoch + 1:2d}/{cfg.epochs}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}")

    return model, history


@torch.no_grad()
def reconstruction_error(model: Autoencoder, X: np.ndarray) -> np.ndarray:
    """Per-sample mean squared reconstruction error."""
    device = next(model.parameters()).device
    model.eval()
    Xt = torch.tensor(np.asarray(X, dtype=np.float32)).to(device)
    recon = model(Xt)
    err = torch.mean((recon - Xt) ** 2, dim=1)
    return err.cpu().numpy()
