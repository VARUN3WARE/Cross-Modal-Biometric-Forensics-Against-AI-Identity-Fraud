"""Feature cache loading and ablation input construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

AblationName = Literal["face", "face_voice", "full"]

ABLATION_ORDER: tuple[AblationName, ...] = ("face", "face_voice", "full")


def load_feature_bundle(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load ``features.npz`` produced by feature extraction."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing feature cache at {path}. Run: python scripts/extract_features.py"
        )
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def inconsistency_features(
    face_attrs: np.ndarray,
    voice_attrs: np.ndarray,
) -> np.ndarray:
    """
    Explicit cross-modal mismatch cues.

    face_attrs / voice_attrs columns: [gender, age_norm]
    """
    gender_mismatch = np.abs(face_attrs[:, 0] - voice_attrs[:, 0])[:, None]
    age_delta = np.abs(face_attrs[:, 1] - voice_attrs[:, 1])[:, None]
    return np.concatenate([gender_mismatch, age_delta], axis=1).astype(np.float32)


def build_inputs(
    bundle: dict[str, np.ndarray],
    ablation: AblationName,
) -> np.ndarray:
    """Concatenate modality vectors for a given ablation setting."""
    face = bundle["face_emb"].astype(np.float32)
    face_attrs = bundle["face_attrs"].astype(np.float32)
    parts: list[np.ndarray] = [face, face_attrs]

    if ablation in ("face_voice", "full"):
        voice = bundle["voice_emb"].astype(np.float32)
        voice_attrs = bundle["voice_attrs"].astype(np.float32)
        mismatch = inconsistency_features(face_attrs, voice_attrs)
        parts.extend([voice, voice_attrs, mismatch])

    if ablation == "full":
        parts.append(bundle["meta_emb"].astype(np.float32))

    return np.concatenate(parts, axis=1).astype(np.float32)


def stratified_split_indices(
    labels: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train / val / test index split."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).astype(int)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for cls in sorted(np.unique(labels)):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        # Ensure all splits non-empty when possible
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        if n_test <= 0 and n_train > 1:
            n_train -= 1
            n_test = 1

        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train : n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val :].tolist())

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


class PairFeatureDataset(Dataset):
    """Torch dataset over precomputed pair feature vectors."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def prepare_ablation_arrays(
    bundle: dict[str, np.ndarray],
    ablation: AblationName,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Build inputs and stratified splits for one ablation."""
    x = build_inputs(bundle, ablation)
    y = bundle["labels"].astype(np.int64)
    train_idx, val_idx, test_idx = stratified_split_indices(y, train_ratio, val_ratio, seed)
    return {
        "ablation": ablation,
        "input_dim": int(x.shape[1]),
        "x_train": x[train_idx],
        "y_train": y[train_idx],
        "x_val": x[val_idx],
        "y_val": y[val_idx],
        "x_test": x[test_idx],
        "y_test": y[test_idx],
        "pair_types_test": bundle["pair_types"][test_idx],
        "pair_ids_test": bundle["pair_ids"][test_idx],
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }
