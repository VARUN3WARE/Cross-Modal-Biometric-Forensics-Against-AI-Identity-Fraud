"""Evaluation metrics and ROC plotting for fusion ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_auc_score, roc_curve

from src.utils import ensure_dir


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n": int(len(y_true)),
        "threshold": threshold,
    }

    # AUC needs both classes present
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["roc_auc_trapz"] = float(auc(fpr, tpr))
        metrics["fpr"] = fpr.tolist()
        metrics["tpr"] = tpr.tolist()
    else:
        metrics["auc"] = float("nan")
        metrics["fpr"] = []
        metrics["tpr"] = []

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def per_pair_type_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pair_types: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Recall of incorrect / fake pairs by strategy (label == 0)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    pair_types = np.asarray(pair_types)
    out: dict[str, float] = {}
    for ptype in sorted(set(pair_types.tolist())):
        mask = (pair_types == ptype) & (y_true == 0)
        if not np.any(mask):
            continue
        # For fakes, correct detection is predicting 0
        out[str(ptype)] = float((y_pred[mask] == 0).mean())
    return out


def plot_roc_overlay(
    curves: dict[str, dict[str, Any]],
    out_path: str | Path,
    title: str = "ROC — modality ablations",
) -> Path:
    """Overlay ROC curves for multiple ablations."""
    path = Path(out_path)
    ensure_dir(path.parent)

    plt.figure(figsize=(7, 6))
    for name, m in curves.items():
        fpr = m.get("fpr") or []
        tpr = m.get("tpr") or []
        if not fpr or not tpr:
            continue
        label = f"{name} (AUC={m.get('auc', float('nan')):.3f})"
        plt.plot(fpr, tpr, lw=2, label=label)

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def write_metrics_table(rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Write a simple markdown metrics table."""
    path = Path(out_path)
    ensure_dir(path.parent)
    lines = [
        "| Ablation | Accuracy | AUC | N |",
        "|----------|----------|-----|---|",
    ]
    for r in rows:
        auc_v = r.get("auc", float("nan"))
        auc_s = f"{auc_v:.4f}" if auc_v == auc_v else "n/a"
        lines.append(
            f"| {r['ablation']} | {r['accuracy']:.4f} | {auc_s} | {r['n']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)

    def _default(o: Any) -> Any:
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    p.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    return p
