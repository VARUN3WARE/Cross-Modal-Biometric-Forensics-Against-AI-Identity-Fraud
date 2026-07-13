#!/usr/bin/env python3
"""CLI: generate the local toy multimodal dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/...` from repo root without installing the package
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.toy_dataset_generator import generate_toy_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the toy face+voice+metadata dataset (no large downloads)."
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--n-identities", type=int, default=None, help="Number of identities (default 100)")
    parser.add_argument("--n-fake-per-real", type=int, default=None, help="Fake pairs per real identity")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    args = parser.parse_args()

    generate_toy_dataset(
        output_dir=args.output_dir,
        n_identities=args.n_identities,
        n_fake_per_real=args.n_fake_per_real,
        seed=args.seed,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
