"""Train and evaluate modality ablations for identity consistency detection."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.fusion.dataset import (
    ABLATION_ORDER,
    AblationName,
    load_feature_bundle,
    prepare_ablation_arrays,
)
from src.fusion.evaluate import (
    compute_metrics,
    per_pair_type_recall,
    plot_roc_overlay,
    save_json,
    write_metrics_table,
)
from src.fusion.train import predict_proba, train_fusion_mlp
from src.utils import ensure_dir, load_config, project_root, set_seed


ABLATION_LABELS: dict[AblationName, str] = {
    "face": "Face only",
    "face_voice": "Face + Voice",
    "full": "Face + Voice + Metadata",
}


def run_ablations(
    *,
    features_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str | None = None,
    epochs: int | None = None,
    ablations: tuple[AblationName, ...] | list[AblationName] | None = None,
) -> dict[str, Any]:
    """
    Train Face / Face+Voice / Full fusion models and write metrics + ROC plot.
    """
    cfg = load_config(config_path)
    feat_cfg = cfg["features"]
    fusion_cfg = cfg["fusion"]

    seed = int(fusion_cfg.get("seed", 42))
    set_seed(seed)

    npz = (
        Path(features_path)
        if features_path
        else project_root() / feat_cfg["cache_dir"] / "features.npz"
    )
    bundle = load_feature_bundle(npz)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) if output_dir else project_root() / "experiments" / "runs" / run_id
    fig_dir = project_root() / "experiments" / "figures" / run_id
    ensure_dir(out)
    ensure_dir(fig_dir)

    selected = tuple(ablations) if ablations else ABLATION_ORDER
    hidden_dims = list(fusion_cfg.get("hidden_dims", [256, 64]))
    dropout = float(fusion_cfg.get("dropout", 0.2))
    lr = float(fusion_cfg.get("lr", 1e-3))
    weight_decay = float(fusion_cfg.get("weight_decay", 1e-4))
    n_epochs = int(epochs if epochs is not None else fusion_cfg.get("epochs", 30))
    batch_size = int(fusion_cfg.get("batch_size", 32))
    train_ratio = float(fusion_cfg.get("train_ratio", 0.7))
    val_ratio = float(fusion_cfg.get("val_ratio", 0.15))

    print(f"[fusion] features={npz}")
    print(f"[fusion] output={out}")
    print(f"[fusion] ablations={list(selected)} epochs={n_epochs}")

    summary_rows: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, Any]] = {}
    detailed: dict[str, Any] = {}

    t0 = time.time()
    for name in selected:
        split = prepare_ablation_arrays(
            bundle,
            name,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        ckpt = out / f"{name}.pt"
        print(
            f"[fusion] training {ABLATION_LABELS[name]} "
            f"(dim={split['input_dim']}, n_train={len(split['y_train'])})"
        )
        result = train_fusion_mlp(
            split["x_train"],
            split["y_train"],
            split["x_val"],
            split["y_val"],
            hidden_dims=hidden_dims,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epochs=n_epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            checkpoint_path=ckpt,
        )
        probs = predict_proba(result["model"], split["x_test"], result["device"], batch_size=batch_size)
        metrics = compute_metrics(split["y_test"], probs)
        fake_recall = per_pair_type_recall(split["y_test"], probs, split["pair_types_test"])

        row = {
            "ablation": ABLATION_LABELS[name],
            "ablation_key": name,
            "accuracy": metrics["accuracy"],
            "auc": metrics["auc"],
            "n": metrics["n"],
            "best_val_acc": result["best_val_acc"],
            "best_epoch": result["best_epoch"],
            "input_dim": split["input_dim"],
            "checkpoint": str(ckpt),
            "fake_recall_by_type": fake_recall,
        }
        summary_rows.append(row)
        roc_curves[ABLATION_LABELS[name]] = metrics
        detailed[name] = {
            **row,
            "history": result["history"],
            "confusion_matrix": metrics["confusion_matrix"],
            "fpr": metrics.get("fpr", []),
            "tpr": metrics.get("tpr", []),
        }
        auc_s = f"{metrics['auc']:.4f}" if metrics["auc"] == metrics["auc"] else "n/a"
        print(
            f"[fusion] {ABLATION_LABELS[name]} → "
            f"acc={metrics['accuracy']:.4f} auc={auc_s}"
        )

    roc_path = plot_roc_overlay(roc_curves, fig_dir / "roc_ablations.png")
    table_path = write_metrics_table(summary_rows, out / "metrics_table.md")
    summary = {
        "run_id": run_id,
        "features_path": str(npz),
        "output_dir": str(out),
        "figures_dir": str(fig_dir),
        "seed": seed,
        "epochs": n_epochs,
        "elapsed_sec": round(time.time() - t0, 3),
        "results": summary_rows,
        "roc_plot": str(roc_path),
        "metrics_table": str(table_path),
    }
    save_json(summary, out / "summary.json")
    save_json(detailed, out / "detailed.json")

    # Convenience copy of latest metrics at experiments root pointer
    latest = project_root() / "experiments" / "runs" / "latest_summary.json"
    save_json(summary, latest)

    print(f"[fusion] done in {summary['elapsed_sec']}s")
    print(f"[fusion] metrics: {table_path}")
    print(f"[fusion] ROC: {roc_path}")
    return summary
