#!/usr/bin/env python3
"""Environment probe used by the feasibility gate.

The probe never imports heavy ML packages; it only checks whether their
distributions are discoverable and whether a CUDA device is exposed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _gpu_info() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            timeout=5,
            text=True,
        ).strip()
        return {"available": True, "devices": out.splitlines()}
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": str(exc)}


def main() -> int:
    mem_gb = None
    try:
        mem_gb = round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 2
        )
    except Exception:
        pass
    packages = [
        "numpy",
        "scipy",
        "onnxruntime",
        "torch",
        "torchaudio",
        "funasr",
        "transformers",
        "nemo",
        "wesep",
        "wespeaker",
        "pytest",
    ]
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_gb": mem_gb,
        "gpu": _gpu_info(),
        "packages": {name: _module_available(name) for name in packages},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
