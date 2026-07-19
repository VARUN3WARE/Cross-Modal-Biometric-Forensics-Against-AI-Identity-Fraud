"""
Toy dataset generator for Cross-Modal Biometric Forensics.

Builds a tiny, fully local multimodal dataset so the pipeline can be verified
on a laptop without downloading CelebA / VoxCeleb.

Design
------
* Each "identity" gets a synthetic face image, a voice clip, and EXIF/PRNU
  metadata that are *internally consistent* (matched age/gender cues).
* Real pairs  → face + voice + meta from the same identity  (label = 1)
* Fake pairs  → cross-modal swaps that break gender/age consistency (label = 0)

No network required. Faces and audio are synthesized procedurally.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from src.utils import ensure_dir, load_config, project_root, set_seed

Gender = Literal["female", "male"]


@dataclass(frozen=True)
class IdentityProfile:
    """Ground-truth attributes for one synthetic identity."""

    identity_id: str
    gender: Gender
    age: int
    # Deterministic "appearance / voice" seeds so re-runs stay stable
    face_seed: int
    voice_seed: int
    camera_model: str
    prnu_id: int


@dataclass
class PairRecord:
    """One training sample (real or inconsistent)."""

    pair_id: str
    label: int  # 1 = real / consistent, 0 = fake / inconsistent
    pair_type: str  # real | gender_swap | age_swap | face_augment
    face_path: str
    audio_path: str
    meta_path: str
    face_gender: str
    face_age: int
    voice_gender: str
    voice_age: int
    identity_id: str
    notes: str = ""


# ---------------------------------------------------------------------------
# Attribute sampling
# ---------------------------------------------------------------------------

_CAMERA_MODELS = [
    "Canon EOS R5",
    "Nikon Z6 II",
    "Sony A7 IV",
    "iPhone 14 Pro",
    "Samsung Galaxy S23",
    "Google Pixel 7",
    "Fujifilm X-T5",
]


def _sample_gender(rng: random.Random) -> Gender:
    return rng.choice(["female", "male"])


def _sample_age(rng: random.Random, gender: Gender) -> int:
    # Mild gender-conditioned age prior (toy distribution only)
    if gender == "female":
        return int(rng.gauss(32, 10))
    return int(rng.gauss(36, 12))


def build_identities(n: int, seed: int) -> list[IdentityProfile]:
    """Create ``n`` synthetic identity profiles with matched attributes."""
    rng = random.Random(seed)
    identities: list[IdentityProfile] = []
    for i in range(n):
        gender = _sample_gender(rng)
        age = int(np.clip(_sample_age(rng, gender), 18, 75))
        identities.append(
            IdentityProfile(
                identity_id=f"id_{i:04d}",
                gender=gender,
                age=age,
                face_seed=rng.randint(0, 2**31 - 1),
                voice_seed=rng.randint(0, 2**31 - 1),
                camera_model=rng.choice(_CAMERA_MODELS),
                prnu_id=rng.randint(0, 255),
            )
        )
    return identities


# ---------------------------------------------------------------------------
# Face synthesis (procedural — no external downloads)
# ---------------------------------------------------------------------------

def _skin_tone(gender: Gender, age: int, rng: np.random.Generator) -> tuple[int, int, int]:
    """Rough RGB skin tone biased by gender/age for visual diversity."""
    # Gender is encoded on a warmth axis (R - B): female warm/pink, male cool/olive.
    # Age is encoded as an overall brightness drop. Both are strong enough that a
    # pixel-level predictor can recover them from a clean face's central region.
    base = {
        "female": np.array([222, 168, 142], dtype=float),  # R-B ≈ 80
        "male": np.array([168, 150, 146], dtype=float),     # R-B ≈ 22
    }[gender]
    # Older → uniformly darker (preserves the warmth axis used for gender)
    age_shift = (age - 30) * 0.8
    noise = rng.normal(0, 6, size=3)
    rgb = np.clip(base - age_shift + noise, 40, 245).astype(int)
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def synthesize_face(
    profile: IdentityProfile,
    size: int = 112,
    augment: bool = False,
) -> Image.Image:
    """
    Draw a simple face-like image whose appearance correlates with gender/age.

    This is intentionally *not* photorealistic — it only needs stable visual
    structure so ArcFace / OpenCV pipelines can be exercised end-to-end.
    """
    rng = np.random.default_rng(profile.face_seed + (9973 if augment else 0))
    canvas = Image.new("RGB", (size, size), color=(30, 30, 36))
    draw = ImageDraw.Draw(canvas)

    # Soft background noise (fake sensor texture)
    noise = rng.integers(0, 40, size=(size, size, 3), dtype=np.uint8)
    bg = Image.fromarray(noise, mode="RGB")
    canvas = Image.blend(canvas, bg, alpha=0.35)
    draw = ImageDraw.Draw(canvas)

    skin = _skin_tone(profile.gender, profile.age, rng)
    cx, cy = size // 2, size // 2 + 4

    # Face oval — males slightly wider jaw, females slightly taller oval
    if profile.gender == "male":
        rx, ry = int(size * 0.32), int(size * 0.38)
    else:
        rx, ry = int(size * 0.28), int(size * 0.40)

    # Age → softer / rounder cheeks via slight ellipse inflation
    age_inflate = int((profile.age - 25) * 0.08)
    rx += age_inflate
    ry += max(0, age_inflate // 2)

    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=skin)

    # Eyes
    eye_y = cy - ry // 3
    eye_dx = rx // 2
    eye_r = max(3, size // 28)
    iris = (40, 60, 90) if profile.gender == "male" else (70, 90, 120)
    for ex in (cx - eye_dx, cx + eye_dx):
        draw.ellipse((ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r), fill=(250, 250, 250))
        draw.ellipse(
            (ex - eye_r // 2, eye_y - eye_r // 2, ex + eye_r // 2, eye_y + eye_r // 2),
            fill=iris,
        )

    # Nose
    nose_w = max(2, size // 40)
    draw.polygon(
        [(cx, eye_y + eye_r * 2), (cx - nose_w, cy + ry // 8), (cx + nose_w, cy + ry // 8)],
        fill=tuple(max(0, c - 25) for c in skin),
    )

    # Mouth — slight smile difference by gender (toy cue only)
    mouth_y = cy + ry // 3
    mouth_w = rx // 2
    mouth_h = max(2, size // 50)
    if profile.gender == "female":
        draw.arc(
            (cx - mouth_w, mouth_y - mouth_h, cx + mouth_w, mouth_y + mouth_h * 2),
            start=20,
            end=160,
            fill=(160, 60, 80),
            width=2,
        )
    else:
        draw.line(
            (cx - mouth_w, mouth_y, cx + mouth_w, mouth_y),
            fill=(120, 50, 60),
            width=2,
        )

    # Hair band
    hair = (30, 25, 20) if profile.age > 50 else (20, 15, 10)
    if profile.gender == "male":
        draw.pieslice((cx - rx, cy - ry - 4, cx + rx, cy - ry // 3), 180, 360, fill=hair)
    else:
        draw.ellipse((cx - rx - 4, cy - ry - 10, cx + rx + 4, cy - ry // 4), fill=hair)

    if augment:
        # Heavy mismatch augmentation for "fake face" pairs
        canvas = ImageEnhance.Color(canvas).enhance(float(rng.uniform(0.2, 2.5)))
        canvas = ImageEnhance.Contrast(canvas).enhance(float(rng.uniform(0.4, 2.0)))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 2.5))))
        # Channel scramble / hue shock
        arr = np.asarray(canvas).copy()
        arr = arr[..., rng.permutation(3)]
        canvas = Image.fromarray(arr)

    return canvas


# ---------------------------------------------------------------------------
# Voice synthesis (formant-ish tones correlated with gender/age)
# ---------------------------------------------------------------------------

def _f0_hz(gender: Gender, age: int) -> float:
    """Fundamental frequency prior (toy): female higher, age slightly lowers F0."""
    base = 210.0 if gender == "female" else 120.0
    return max(80.0, base - (age - 30) * 0.6)


def synthesize_voice(
    profile: IdentityProfile,
    sr: int = 16000,
    duration_sec: float = 2.0,
) -> np.ndarray:
    """
    Generate a short speech-like waveform (voiced formants + noise).

    Enough structure for SpeechBrain / ECAPA pipelines to produce embeddings;
    gender/age are encoded via F0 and spectral tilt.
    """
    rng = np.random.default_rng(profile.voice_seed)
    n = int(sr * duration_sec)
    t = np.arange(n) / sr

    f0 = _f0_hz(profile.gender, profile.age)
    # Simple harmonic stack
    signal = np.zeros(n, dtype=np.float64)
    for h in range(1, 6):
        amp = 1.0 / h
        # Age → more spectral tilt (weaker highs)
        amp *= np.exp(-0.015 * max(0, profile.age - 25) * (h - 1))
        phase = rng.uniform(0, 2 * np.pi)
        signal += amp * np.sin(2 * np.pi * f0 * h * t + phase)

    # Formant-ish resonances
    for formant, bw in ((500, 80), (1500, 100), (2500, 120)):
        if profile.gender == "female":
            formant *= 1.15
        env = np.exp(-((np.linspace(0, sr / 2, n // 2 + 1) - formant) ** 2) / (2 * bw**2))
        # Cheap time-domain stand-in: amplitude modulate with slow LFO near formant ratio
        signal += 0.15 * np.sin(2 * np.pi * (formant / 10) * t) * np.sin(2 * np.pi * f0 * t)

    # Unvoiced bursts (consonant-like)
    noise = rng.normal(0, 0.08, size=n)
    gate = (np.sin(2 * np.pi * 3.5 * t) > 0.6).astype(float)
    signal = 0.85 * signal + 0.15 * noise * gate

    # Soft fade in/out
    fade = int(0.05 * sr)
    signal[:fade] *= np.linspace(0, 1, fade)
    signal[-fade:] *= np.linspace(1, 0, fade)

    peak = np.max(np.abs(signal)) + 1e-8
    signal = (0.9 * signal / peak).astype(np.float32)
    return signal


# ---------------------------------------------------------------------------
# Metadata / simulated PRNU
# ---------------------------------------------------------------------------

def build_metadata(profile: IdentityProfile, face_rel: str, audio_rel: str) -> dict[str, Any]:
    """EXIF-like metadata + a tiny simulated PRNU fingerprint vector."""
    rng = np.random.default_rng(profile.prnu_id + profile.face_seed % 10_000)
    prnu = rng.normal(0, 1, size=32).astype(np.float32)
    prnu /= np.linalg.norm(prnu) + 1e-8

    return {
        "identity_id": profile.identity_id,
        "camera_model": profile.camera_model,
        "iso": int(rng.choice([100, 200, 400, 800, 1600])),
        "focal_length_mm": float(rng.choice([24, 35, 50, 85, 135])),
        "exposure_time": float(rng.choice([1 / 60, 1 / 125, 1 / 250, 1 / 500])),
        "software": "ToyCam/0.1",
        "face_file": face_rel,
        "audio_file": audio_rel,
        "gender": profile.gender,
        "age": profile.age,
        "prnu_fingerprint": prnu.tolist(),
    }


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def _opposite_gender(g: Gender) -> Gender:
    return "male" if g == "female" else "female"


def _pick_age_mismatch(age: int, pool: list[IdentityProfile], rng: random.Random) -> IdentityProfile:
    """Pick an identity whose age differs by at least 20 years if possible."""
    candidates = [p for p in pool if abs(p.age - age) >= 20]
    if not candidates:
        candidates = [p for p in pool if abs(p.age - age) >= 10]
    return rng.choice(candidates if candidates else pool)


def _write_tampered_metadata(
    original_meta: Path,
    donor: IdentityProfile,
    out_path: Path,
) -> None:
    """
    Clone an identity's metadata but swap the forensic fields to a donor's.

    Face and voice stay consistent with each other; only the metadata
    (camera, PRNU, embedded gender/age) points at a different person — an
    inconsistency visible solely to the metadata branch.
    """
    data = json.loads(original_meta.read_text(encoding="utf-8"))
    donor_meta = build_metadata(donor, data["face_file"], data["audio_file"])
    data.update(
        {
            "camera_model": donor_meta["camera_model"],
            "iso": donor_meta["iso"],
            "focal_length_mm": donor_meta["focal_length_mm"],
            "exposure_time": donor_meta["exposure_time"],
            "gender": donor.gender,
            "age": donor.age,
            "prnu_fingerprint": donor_meta["prnu_fingerprint"],
            "tampered_from": donor.identity_id,
        }
    )
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_identity_assets(
    identities: list[IdentityProfile],
    out_dir: Path,
    image_size: int,
    audio_sr: int,
    audio_duration_sec: float,
) -> dict[str, dict[str, Path]]:
    """Render face / audio / metadata for every identity. Returns path map."""
    faces_dir = ensure_dir(out_dir / "faces")
    audio_dir = ensure_dir(out_dir / "audio")
    meta_dir = ensure_dir(out_dir / "metadata")
    paths: dict[str, dict[str, Path]] = {}

    for profile in identities:
        face_path = faces_dir / f"{profile.identity_id}.png"
        audio_path = audio_dir / f"{profile.identity_id}.wav"
        meta_path = meta_dir / f"{profile.identity_id}.json"

        synthesize_face(profile, size=image_size, augment=False).save(face_path)
        wav = synthesize_voice(profile, sr=audio_sr, duration_sec=audio_duration_sec)
        sf.write(audio_path, wav, audio_sr)

        meta = build_metadata(
            profile,
            face_rel=str(face_path.relative_to(out_dir)),
            audio_rel=str(audio_path.relative_to(out_dir)),
        )
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        paths[profile.identity_id] = {
            "face": face_path,
            "audio": audio_path,
            "meta": meta_path,
        }
    return paths


def _rel(path: Path, root: Path) -> str:
    """Return path relative to dataset root as a portable string."""
    return str(Path(path).resolve().relative_to(root.resolve()))


def build_pairs(
    identities: list[IdentityProfile],
    paths: dict[str, dict[str, Path]],
    out_dir: Path,
    n_fake_per_real: int,
    image_size: int,
    seed: int,
) -> list[PairRecord]:
    """
    Construct balanced real / fake pair records.

    Fake strategies (cycled):
      1. gender_swap     — voice from opposite gender
      2. age_swap        — voice from far-different age
      3. face_augment    — heavily augmented / mismatched face
      4. metadata_tamper — consistent face+voice, but metadata from another person
    """
    rng = random.Random(seed + 7)
    pairs: list[PairRecord] = []
    aug_dir = ensure_dir(out_dir / "faces_augmented")
    tampered_meta_dir = ensure_dir(out_dir / "metadata_tampered")

    # --- Real pairs ---
    for profile in identities:
        p = paths[profile.identity_id]
        pairs.append(
            PairRecord(
                pair_id=f"real_{profile.identity_id}",
                label=1,
                pair_type="real",
                face_path=_rel(p["face"], out_dir),
                audio_path=_rel(p["audio"], out_dir),
                meta_path=_rel(p["meta"], out_dir),
                face_gender=profile.gender,
                face_age=profile.age,
                voice_gender=profile.gender,
                voice_age=profile.age,
                identity_id=profile.identity_id,
                notes="matched face/voice/meta",
            )
        )

    # --- Fake / inconsistent pairs ---
    strategies = ["gender_swap", "age_swap", "face_augment", "metadata_tamper"]
    fake_idx = 0
    for profile in identities:
        for k in range(n_fake_per_real):
            strategy = strategies[(fake_idx + k) % len(strategies)]
            face_p = paths[profile.identity_id]["face"]
            audio_p = paths[profile.identity_id]["audio"]
            meta_p = paths[profile.identity_id]["meta"]
            face_gender, face_age = profile.gender, profile.age
            voice_gender, voice_age = profile.gender, profile.age
            notes = ""

            if strategy == "gender_swap":
                donors = [x for x in identities if x.gender == _opposite_gender(profile.gender)]
                donor = rng.choice(donors if donors else identities)
                audio_p = paths[donor.identity_id]["audio"]
                voice_gender, voice_age = donor.gender, donor.age
                notes = f"voice from {donor.identity_id} (opposite gender)"

            elif strategy == "age_swap":
                donor = _pick_age_mismatch(profile.age, identities, rng)
                audio_p = paths[donor.identity_id]["audio"]
                voice_gender, voice_age = donor.gender, donor.age
                notes = f"voice from {donor.identity_id} (age mismatch)"

            elif strategy == "face_augment":
                aug_img = synthesize_face(profile, size=image_size, augment=True)
                aug_path = aug_dir / f"{profile.identity_id}_aug_{k}.png"
                aug_img.save(aug_path)
                face_p = aug_path
                notes = "heavily augmented / mismatched face"

            else:  # metadata_tamper
                donors = [x for x in identities if x.identity_id != profile.identity_id]
                donor = rng.choice(donors if donors else identities)
                tampered_path = tampered_meta_dir / f"{profile.identity_id}_meta_{k}.json"
                _write_tampered_metadata(paths[profile.identity_id]["meta"], donor, tampered_path)
                meta_p = tampered_path
                notes = f"metadata swapped from {donor.identity_id}"

            pairs.append(
                PairRecord(
                    pair_id=f"fake_{fake_idx:04d}_{strategy}",
                    label=0,
                    pair_type=strategy,
                    face_path=_rel(face_p, out_dir),
                    audio_path=_rel(audio_p, out_dir),
                    meta_path=_rel(meta_p, out_dir),
                    face_gender=face_gender,
                    face_age=face_age,
                    voice_gender=voice_gender,
                    voice_age=voice_age,
                    identity_id=profile.identity_id,
                    notes=notes,
                )
            )
            fake_idx += 1

    return pairs

# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_toy_dataset(
    output_dir: str | Path | None = None,
    n_identities: int | None = None,
    n_fake_per_real: int | None = None,
    image_size: int | None = None,
    audio_sr: int | None = None,
    audio_duration_sec: float | None = None,
    seed: int | None = None,
    config_path: str | Path | None = None,
) -> Path:
    """
    Generate the full toy dataset and write ``manifest.csv`` + ``summary.json``.

    Returns the output directory path.
    """
    cfg = load_config(config_path)["toy_dataset"]
    out = Path(output_dir) if output_dir else project_root() / cfg["output_dir"]
    n = n_identities if n_identities is not None else int(cfg["n_identities"])
    n_fake = n_fake_per_real if n_fake_per_real is not None else int(cfg["n_fake_per_real"])
    img_size = image_size if image_size is not None else int(cfg["image_size"])
    sr = audio_sr if audio_sr is not None else int(cfg["audio_sr"])
    dur = audio_duration_sec if audio_duration_sec is not None else float(cfg["audio_duration_sec"])
    seed_val = seed if seed is not None else int(cfg["seed"])

    set_seed(seed_val)
    ensure_dir(out)

    print(f"[toy] generating {n} identities → {out}")
    identities = build_identities(n, seed_val)

    # Persist identity table
    id_df = pd.DataFrame([asdict(x) for x in identities])
    id_df.to_csv(out / "identities.csv", index=False)

    paths = write_identity_assets(identities, out, img_size, sr, dur)
    pairs = build_pairs(identities, paths, out, n_fake, img_size, seed_val)

    pair_df = pd.DataFrame([asdict(p) for p in pairs])
    pair_df.to_csv(out / "manifest.csv", index=False)

    summary = {
        "n_identities": n,
        "n_pairs": len(pairs),
        "n_real": int((pair_df["label"] == 1).sum()),
        "n_fake": int((pair_df["label"] == 0).sum()),
        "fake_breakdown": pair_df[pair_df["label"] == 0]["pair_type"].value_counts().to_dict(),
        "image_size": img_size,
        "audio_sr": sr,
        "audio_duration_sec": dur,
        "seed": seed_val,
        "output_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[toy] done — {summary['n_real']} real + {summary['n_fake']} fake pairs "
        f"(manifest: {out / 'manifest.csv'})"
    )
    return out


if __name__ == "__main__":
    generate_toy_dataset()
