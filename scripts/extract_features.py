#!/usr/bin/env python3
"""CLI: extract face / voice / metadata features from the toy dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_extraction import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract multimodal features for the toy pair manifest."
    )
    parser.add_argument("--toy-dir", type=str, default=None, help="Path to data/toy")
    parser.add_argument("--limit", type=int, default=None, help="Optional pair cap for smoke tests")
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    args = parser.parse_args()

    meta = extract_features(toy_dir=args.toy_dir, limit=args.limit, config_path=args.config)
    print(json_dumps(meta))


def json_dumps(obj: dict) -> str:
    import json

    return json.dumps(obj, indent=2)


if __name__ == "__main__":
    main()
