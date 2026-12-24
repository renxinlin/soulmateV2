"""Project-local model layout and path resolution.

All real-model backends default to weights stored under ``<repo>/models``.
The root can be overridden with the ``RVI_MODELS_DIR`` environment variable
(for example a read-only volume in a deployment image).  Nothing in this
module downloads weights: a missing model fails fast with a clear message
pointing at ``scripts/download_models.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple


MODEL_SUBDIRS: Dict[str, str] = {
    "vad": "vad/fsmn-vad",
    "asr": "asr/sensevoice-small",
    "diarization": "diarization/nemotron-3-diarization",
    "voiceprint": "voiceprint/campplus",
    "tse": "tse/wesep-bsrnn-ecapa-onnx",
    "bss": "bss/mossformer2-ss-16k",
    "samples": "samples",
}

# Files that must exist for a model directory to count as complete.
REQUIRED_FILES: Dict[str, Tuple[str, ...]] = {
    "vad": ("config.yaml", "configuration.json", "model.pt"),
    "asr": ("configuration.json", "config.yaml", "model.pt"),
    "diarization": ("config.json", "processor_config.json", "model.safetensors"),
    "voiceprint": ("speech_campplus_sv_zh_en_16k-common_advanced.onnx",),
    "tse": ("model.onnx",),
    "bss": ("last_best_checkpoint.pt",),
    "samples": (),
}


def project_root() -> Path:
    """Repository root containing ``src/``, ``models/`` and ``scripts/``."""
    return Path(__file__).resolve().parents[2]


def models_root() -> Path:
    override = os.environ.get("RVI_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "models"


def model_dir(kind: str, root: Optional[os.PathLike[str]] = None) -> Path:
    if kind not in MODEL_SUBDIRS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {sorted(MODEL_SUBDIRS)}")
    base = Path(root).expanduser().resolve() if root is not None else models_root()
    return base / MODEL_SUBDIRS[kind]


def model_file(kind: str, *parts: str, root: Optional[os.PathLike[str]] = None) -> Path:
    return model_dir(kind, root).joinpath(*parts)


def model_available(kind: str, root: Optional[os.PathLike[str]] = None) -> bool:
    directory = model_dir(kind, root)
    return all((directory / name).is_file() for name in REQUIRED_FILES[kind])


def missing_model_files(kind: str, root: Optional[os.PathLike[str]] = None) -> Tuple[str, ...]:
    directory = model_dir(kind, root)
    return tuple(name for name in REQUIRED_FILES[kind] if not (directory / name).is_file())


def require_model_dir(kind: str, root: Optional[os.PathLike[str]] = None) -> Path:
    directory = model_dir(kind, root)
    missing = missing_model_files(kind, root)
    if missing:
        raise FileNotFoundError(
            f"local model for {kind!r} is incomplete at {directory}: missing "
            f"{', '.join(missing)}. Run `python3 scripts/download_models.py` to "
            "populate <project>/models (or set RVI_MODELS_DIR)."
        )
    return directory


def require_model_file(
    kind: str, filename: str, root: Optional[os.PathLike[str]] = None
) -> Path:
    path = model_file(kind, filename, root=root)
    if not path.is_file():
        raise FileNotFoundError(
            f"local model file for {kind!r} is missing: {path}. Run "
            "`python3 scripts/download_models.py` to populate <project>/models "
            "(or set RVI_MODELS_DIR)."
        )
    return path


def local_model_path(kind: str, root: Optional[os.PathLike[str]] = None) -> str:
    """Absolute path string for a complete local model directory."""
    return str(require_model_dir(kind, root))


__all__ = [
    "MODEL_SUBDIRS",
    "REQUIRED_FILES",
    "local_model_path",
    "missing_model_files",
    "model_available",
    "model_dir",
    "model_file",
    "models_root",
    "project_root",
    "require_model_dir",
    "require_model_file",
]
