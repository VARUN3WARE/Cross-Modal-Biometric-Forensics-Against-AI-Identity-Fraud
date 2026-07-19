"""Training utilities for the fusion MLP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.fusion.dataset import PairFeatureDataset
from src.models.fusion_mlp import FusionMLP
from src.utils import ensure_dir


def resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    loader = DataLoader(PairFeatureDataset(x, np.zeros(len(x))), batch_size=batch_size, shuffle=False)
    probs: list[np.ndarray] = []
    for xb, _ in loader:
        logits = model(xb.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def eval_loss_acc(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(PairFeatureDataset(x, y), batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_correct = 0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        total_loss += float(loss.item()) * len(xb)
        total_correct += int((preds == yb).sum().item())
        n += len(xb)
    return total_loss / max(n, 1), total_correct / max(n, 1)


def train_fusion_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_dims: list[int] | tuple[int, ...] = (256, 64),
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 42,
    device: str | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a FusionMLP and optionally save the best validation checkpoint."""
    set_torch_seed(seed)
    device_t = resolve_device(device)
    input_dim = int(x_train.shape[1])

    model = FusionMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout).to(device_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(
        PairFeatureDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    history: list[dict[str, float]] = []
    best_score = -np.inf
    best_state: dict[str, Any] | None = None

    def val_auc() -> float:
        if len(x_val) == 0 or len(np.unique(y_val)) < 2:
            return float("nan")
        probs = predict_proba(model, x_val, device_t, batch_size=batch_size)
        return float(roc_auc_score(y_val, probs))

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for xb, yb in train_loader:
            xb = xb.to(device_t)
            yb = yb.to(device_t)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
            n += len(xb)

        train_loss = running / max(n, 1)
        val_loss, val_acc = eval_loss_acc(model, x_val, y_val, device_t, batch_size=batch_size)
        v_auc = val_auc()
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_auc": v_auc,
            }
        )

        # Select on validation AUC (stable on tiny sets); fall back to -val_loss.
        score = v_auc if not np.isnan(v_auc) else -val_loss
        if score > best_score:
            best_score = score
            best_state = {
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "val_auc": v_auc,
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }

    if best_state is not None:
        model.load_state_dict(best_state["model_state"])
    best_val_acc = best_state["val_acc"] if best_state else float("nan")

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ensure_dir(ckpt.parent)
        torch.save(
            {
                "model_state": model.state_dict(),
                "input_dim": input_dim,
                "hidden_dims": list(hidden_dims),
                "dropout": dropout,
                "best_epoch": best_state["epoch"] if best_state else epochs,
                "best_val_acc": best_val_acc,
            },
            ckpt,
        )

    return {
        "model": model,
        "device": device_t,
        "input_dim": input_dim,
        "history": history,
        "best_val_acc": best_val_acc,
        "best_epoch": best_state["epoch"] if best_state else epochs,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
    }
