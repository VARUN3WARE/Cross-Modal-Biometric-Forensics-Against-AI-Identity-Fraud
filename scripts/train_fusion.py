#!/usr/bin/env python3
"""CLI: train fusion MLP ablations and write ROC / metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fusion.runner import run_ablations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Face / Face+Voice / Full fusion models and report ROC-AUC."
    )
    parser.add_argument("--features", type=str, default=None, help="Path to features.npz")
    parser.add_argument("--output-dir", type=str, default=None, help="Run output directory")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--device", type=str, default=None, help="cpu | cuda")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument(
        "--ablations",
        type=str,
        nargs="+",
        default=None,
        choices=["face", "face_voice", "full"],
        help="Subset of ablations to run",
    )
    args = parser.parse_args()

    summary = run_ablations(
        features_path=args.features,
        output_dir=args.output_dir,
        config_path=args.config,
        device=args.device,
        epochs=args.epochs,
        ablations=args.ablations,
    )
    print(json.dumps({k: summary[k] for k in ("run_id", "elapsed_sec", "roc_plot", "metrics_table")}, indent=2))


if __name__ == "__main__":
    main()
