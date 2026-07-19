"""
Multimodal feature extraction for Cross-Modal Biometric Forensics.

Branches
--------
* Face  — ArcFace via InsightFace when available; else a fixed-size image embedding.
* Voice — ECAPA-TDNN via SpeechBrain when available; else MFCC summary stats.
* Meta  — EXIF scalars + simulated PRNU vector from toy JSON.

Heavy pretrained models are optional. Fallbacks keep laptop / offline toy runs working.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils import ensure_dir, load_config, project_root, set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    vec = vec.astype(np.float32).reshape(-1)
    return vec / (np.linalg.norm(vec) + eps)


def _pad_or_trim(vec: np.ndarray, dim: int) -> np.ndarray:
    vec = vec.astype(np.float32).reshape(-1)
    if vec.size == dim:
        return vec
    if vec.size > dim:
        return vec[:dim]
    out = np.zeros(dim, dtype=np.float32)
    out[: vec.size] = vec
    return out


def _gender_to_float(g: str) -> float:
    return 1.0 if str(g).lower().startswith("f") else 0.0


# ---------------------------------------------------------------------------
# Face branch
# ---------------------------------------------------------------------------

class FaceEncoder:
    """ArcFace embeddings + simple age/gender attributes."""

    def __init__(self, embedding_dim: int = 512, prefer_insightface: bool = True) -> None:
        self.embedding_dim = embedding_dim
        self.backend = "fallback"
        self._app = None
        if prefer_insightface:
            self._try_init_insightface()

    def _try_init_insightface(self) -> None:
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(160, 160))
            self._app = app
            self.backend = "insightface"
        except Exception as exc:  # noqa: BLE001 — intentional soft fallback
            warnings.warn(
                f"InsightFace unavailable ({exc}); using fallback face encoder.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._app = None
            self.backend = "fallback"

    def encode(self, image_path: Path) -> tuple[np.ndarray, dict[str, float]]:
        img = Image.open(image_path).convert("RGB")
        arr = np.asarray(img)

        if self._app is not None:
            faces = self._app.get(arr[:, :, ::-1])  # BGR for insightface
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                emb = _pad_or_trim(_l2_normalize(np.asarray(face.embedding)), self.embedding_dim)
                gender = float(getattr(face, "gender", 0))
                age = float(getattr(face, "age", 30.0))
                attrs = {"gender": gender, "age_norm": age / 100.0}
                return emb, attrs

        return self._fallback_encode(arr)

    def _fallback_encode(self, arr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Deterministic visual + color histogram embedding for toy faces."""
        from PIL import Image as PILImage

        small = np.asarray(
            PILImage.fromarray(arr).resize((32, 32), PILImage.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        flat = small.reshape(-1)
        hist = np.concatenate(
            [np.histogram(arr[..., c], bins=32, range=(0, 255), density=True)[0] for c in range(3)]
        ).astype(np.float32)
        mean_rgb = arr.mean(axis=(0, 1)).astype(np.float32) / 255.0
        std_rgb = arr.std(axis=(0, 1)).astype(np.float32) / 255.0
        raw = np.concatenate([flat, hist, mean_rgb, std_rgb])
        emb = _pad_or_trim(_l2_normalize(raw), self.embedding_dim)
        attrs = self._face_attrs_from_pixels(arr)
        return emb, attrs

    @staticmethod
    def _face_attrs_from_pixels(arr: np.ndarray) -> dict[str, float]:
        """
        Recover gender / age from the central skin region of a rendered face.

        Gender lives on the warmth axis (R - B); age on overall brightness.
        Heavily augmented faces (channel scramble / blur) yield unreliable
        readings by design, which is itself an inconsistency signal.
        """
        h, w = arr.shape[:2]
        # Sample the two cheeks (skin only) — avoids eyes / nose / mouth so the
        # subtle age→brightness cue is not swamped by facial features.
        r0, r1 = int(h * 0.46), int(h * 0.60)
        left = arr[r0:r1, int(w * 0.24):int(w * 0.40), :].reshape(-1, 3)
        right = arr[r0:r1, int(w * 0.60):int(w * 0.76), :].reshape(-1, 3)
        patch = np.concatenate([left, right], axis=0).astype(np.float32)
        if patch.size == 0:
            patch = arr.reshape(-1, 3).astype(np.float32)

        mean_rgb = patch.mean(axis=0)
        warmth = float(mean_rgb[0] - mean_rgb[2])  # R - B
        brightness = float(mean_rgb.mean())

        # Warmth threshold sits between the male (~22) and female (~80) skin tones.
        gender = 1.0 if warmth >= 50.0 else 0.0

        # Invert the generator's age→brightness relation with a gender-aware baseline.
        base_bright = 177.0 if gender == 1.0 else 155.0
        est_age = 30.0 + (base_bright - brightness) / 0.8
        age_norm = float(np.clip(est_age / 100.0, 0.18, 0.75))
        return {"gender": gender, "age_norm": age_norm, "warmth": warmth}


# ---------------------------------------------------------------------------
# Voice branch
# ---------------------------------------------------------------------------

class VoiceEncoder:
    """ECAPA-TDNN embeddings + crude voice attributes."""

    def __init__(self, embedding_dim: int = 192, prefer_speechbrain: bool = True) -> None:
        self.embedding_dim = embedding_dim
        self.backend = "fallback"
        self._classifier = None
        if prefer_speechbrain:
            self._try_init_speechbrain()

    def _try_init_speechbrain(self) -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier

            cache = project_root() / "pretrained_models" / "ecapa"
            ensure_dir(cache)
            self._classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(cache),
                run_opts={"device": "cpu"},
            )
            self.backend = "speechbrain"
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"SpeechBrain ECAPA unavailable ({exc}); using fallback voice encoder.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._classifier = None
            self.backend = "fallback"

    def encode(self, audio_path: Path, sr_expected: int = 16000) -> tuple[np.ndarray, dict[str, float]]:
        import soundfile as sf

        wav, sr = sf.read(str(audio_path), always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)

        if self._classifier is not None:
            import torch

            signal = torch.from_numpy(wav).unsqueeze(0)
            with torch.no_grad():
                emb = self._classifier.encode_batch(signal).squeeze().cpu().numpy()
            emb = _pad_or_trim(_l2_normalize(emb), self.embedding_dim)
            attrs = self._voice_attrs_from_waveform(wav, sr)
            return emb, attrs

        return self._fallback_encode(wav, sr)

    def _fallback_encode(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, float]]:
        try:
            import librosa

            mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=20)
            stats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), mfcc.max(axis=1)])
        except Exception:  # noqa: BLE001
            # Ultra-light spectral stand-in
            n_fft = min(512, max(64, len(wav)))
            spec = np.abs(np.fft.rfft(wav[: n_fft * (len(wav) // n_fft)]))
            chunks = np.array_split(spec, 64)
            stats = np.array([c.mean() if len(c) else 0.0 for c in chunks], dtype=np.float32)

        emb = _pad_or_trim(_l2_normalize(np.asarray(stats, dtype=np.float32)), self.embedding_dim)
        attrs = self._voice_attrs_from_waveform(wav, sr)
        return emb, attrs

    @staticmethod
    def _voice_attrs_from_waveform(wav: np.ndarray, sr: int) -> dict[str, float]:
        """Estimate F0-ish cue → gender/age proxies without an ASR model."""
        try:
            import librosa

            f0 = librosa.yin(wav, fmin=80, fmax=300, sr=sr)
            f0 = f0[np.isfinite(f0)]
            mean_f0 = float(np.median(f0)) if len(f0) else 150.0
        except Exception:  # noqa: BLE001
            # Autocorr peak as coarse F0
            w = wav - wav.mean()
            corr = np.correlate(w, w, mode="full")[len(w) - 1 :]
            min_lag, max_lag = int(sr / 300), int(sr / 80)
            if max_lag <= min_lag or max_lag >= len(corr):
                mean_f0 = 150.0
            else:
                lag = int(np.argmax(corr[min_lag:max_lag]) + min_lag)
                mean_f0 = float(sr / max(lag, 1))

        gender = 1.0 if mean_f0 >= 165.0 else 0.0  # female-ish / male-ish
        age_norm = float(np.clip(0.55 - (mean_f0 - 150.0) / 400.0, 0.18, 0.75))
        return {"gender": gender, "age_norm": age_norm, "f0_hz": mean_f0}


# ---------------------------------------------------------------------------
# Metadata branch
# ---------------------------------------------------------------------------

_CAMERA_INDEX = {
    "Canon EOS R5": 0,
    "Nikon Z6 II": 1,
    "Sony A7 IV": 2,
    "iPhone 14 Pro": 3,
    "Samsung Galaxy S23": 4,
    "Google Pixel 7": 5,
    "Fujifilm X-T5": 6,
}


def encode_metadata(meta_path: Path, dim: int = 32) -> np.ndarray:
    """Pack EXIF-like fields + PRNU fingerprint into a fixed vector."""
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    prnu = np.asarray(data.get("prnu_fingerprint", np.zeros(32)), dtype=np.float32)
    prnu = _l2_normalize(prnu)

    cam = str(data.get("camera_model", ""))
    cam_oh = np.zeros(len(_CAMERA_INDEX), dtype=np.float32)
    if cam in _CAMERA_INDEX:
        cam_oh[_CAMERA_INDEX[cam]] = 1.0

    scalars = np.array(
        [
            float(data.get("iso", 100)) / 1600.0,
            float(data.get("focal_length_mm", 50)) / 135.0,
            float(data.get("exposure_time", 1 / 125)) * 500.0,
            _gender_to_float(str(data.get("gender", "male"))),
            float(data.get("age", 30)) / 100.0,
        ],
        dtype=np.float32,
    )
    raw = np.concatenate([prnu, cam_oh, scalars])
    return _pad_or_trim(raw, dim)


def metadata_attrs(meta_path: Path) -> dict[str, float]:
    """Gender / age asserted by the metadata (used for cross-modal mismatch cues)."""
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "gender": _gender_to_float(str(data.get("gender", "male"))),
        "age_norm": float(data.get("age", 30)) / 100.0,
    }


# ---------------------------------------------------------------------------
# Pair-level extraction
# ---------------------------------------------------------------------------

@dataclass
class ExtractedPair:
    pair_id: str
    label: int
    pair_type: str
    face_emb: np.ndarray
    voice_emb: np.ndarray
    meta_emb: np.ndarray
    face_gender: float
    face_age: float
    voice_gender: float
    voice_age: float
    meta_gender: float
    meta_age: float


class FeatureExtractor:
    """Run all modality branches over a toy-dataset manifest."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        cfg = load_config(config_path)
        self.cfg = cfg
        feat = cfg["features"]
        self.face_dim = int(feat["face_embedding_dim"])
        self.voice_dim = int(feat["voice_embedding_dim"])
        self.meta_dim = int(feat["metadata_dim"])
        self.cache_dir = project_root() / feat["cache_dir"]
        self.face = FaceEncoder(self.face_dim)
        self.voice = VoiceEncoder(self.voice_dim)

    def extract_pair(self, row: pd.Series, toy_root: Path) -> ExtractedPair:
        meta_file = toy_root / row["meta_path"]
        face_emb, face_attrs = self.face.encode(toy_root / row["face_path"])
        voice_emb, voice_attrs = self.voice.encode(toy_root / row["audio_path"])
        meta_emb = encode_metadata(meta_file, dim=self.meta_dim)
        meta_attr = metadata_attrs(meta_file)

        # Prefer attribute stats from encoders; fall back to manifest labels
        face_gender = face_attrs.get("gender", _gender_to_float(row.get("face_gender", "male")))
        face_age = face_attrs.get("age_norm", float(row.get("face_age", 30)) / 100.0)
        voice_gender = voice_attrs.get("gender", _gender_to_float(row.get("voice_gender", "male")))
        voice_age = voice_attrs.get("age_norm", float(row.get("voice_age", 30)) / 100.0)

        return ExtractedPair(
            pair_id=str(row["pair_id"]),
            label=int(row["label"]),
            pair_type=str(row["pair_type"]),
            face_emb=face_emb,
            voice_emb=voice_emb,
            meta_emb=meta_emb,
            face_gender=float(face_gender),
            face_age=float(face_age),
            voice_gender=float(voice_gender),
            voice_age=float(voice_age),
            meta_gender=float(meta_attr["gender"]),
            meta_age=float(meta_attr["age_norm"]),
        )

    def extract_manifest(
        self,
        toy_dir: str | Path | None = None,
        limit: int | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        set_seed(seed)
        toy_root = Path(toy_dir) if toy_dir else project_root() / self.cfg["toy_dataset"]["output_dir"]
        manifest_path = toy_root / "manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing {manifest_path}. Run: python scripts/generate_toy_dataset.py"
            )

        df = pd.read_csv(manifest_path)
        if limit is not None:
            df = df.head(int(limit))

        print(
            f"[features] backends face={self.face.backend} voice={self.voice.backend} "
            f"pairs={len(df)} → {toy_root}"
        )

        records: list[ExtractedPair] = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="extract"):
            records.append(self.extract_pair(row, toy_root))

        bundle = self._stack(records)
        out = ensure_dir(self.cache_dir)
        npz_path = out / "features.npz"
        meta_path = out / "features_meta.json"
        np.savez_compressed(
            npz_path,
            face_emb=bundle["face_emb"],
            voice_emb=bundle["voice_emb"],
            meta_emb=bundle["meta_emb"],
            face_attrs=bundle["face_attrs"],
            voice_attrs=bundle["voice_attrs"],
            meta_attrs=bundle["meta_attrs"],
            labels=bundle["labels"],
            pair_ids=np.asarray(bundle["pair_ids"]),
            pair_types=np.asarray(bundle["pair_types"]),
        )
        meta = {
            "n_pairs": len(records),
            "face_backend": self.face.backend,
            "voice_backend": self.voice.backend,
            "face_dim": self.face_dim,
            "voice_dim": self.voice_dim,
            "meta_dim": self.meta_dim,
            "toy_dir": str(toy_root),
            "npz_path": str(npz_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[features] wrote {npz_path}")
        return meta

    @staticmethod
    def _stack(records: list[ExtractedPair]) -> dict[str, Any]:
        return {
            "face_emb": np.stack([r.face_emb for r in records]),
            "voice_emb": np.stack([r.voice_emb for r in records]),
            "meta_emb": np.stack([r.meta_emb for r in records]),
            "face_attrs": np.stack([[r.face_gender, r.face_age] for r in records]).astype(np.float32),
            "voice_attrs": np.stack([[r.voice_gender, r.voice_age] for r in records]).astype(np.float32),
            "meta_attrs": np.stack([[r.meta_gender, r.meta_age] for r in records]).astype(np.float32),
            "labels": np.asarray([r.label for r in records], dtype=np.int64),
            "pair_ids": [r.pair_id for r in records],
            "pair_types": [r.pair_type for r in records],
        }


def extract_features(
    toy_dir: str | Path | None = None,
    limit: int | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint used by the CLI."""
    extractor = FeatureExtractor(config_path=config_path)
    return extractor.extract_manifest(toy_dir=toy_dir, limit=limit)


if __name__ == "__main__":
    extract_features()
