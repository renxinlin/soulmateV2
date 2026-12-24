#!/usr/bin/env python3
"""Download and verify the project-local model set under ``models/``.

Sources
-------
* ModelScope ``https://www.modelscope.cn/api/v1/models/<repo>/repo``
* hf-mirror ``https://hf-mirror.com/<repo>/resolve/main/<path>``
* GitHub Release assets (``--release``), e.g. tag ``models-v1`` of
  ``renxinlin/soulmateV2``

The script is idempotent: existing files with the expected size (and known
SHA-256 for weights) are skipped.  ``--verify`` checks everything without
network access.  ``--release`` downloads the per-module tarballs published as
GitHub Release assets and extracts them under ``models/``.  A
``models/MANIFEST.json`` records source, size and SHA-256 for every file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_ROOT = Path(os.environ.get("RVI_MODELS_DIR") or PROJECT_ROOT / "models")

MS_URL = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={path}"
HF_URL = "https://hf-mirror.com/{repo}/resolve/main/{path}"
RELEASE_API_URL = "https://api.github.com/repos/{repo}/releases/tags/{tag}"
DEFAULT_RELEASE_REPO = "renxinlin/soulmateV2"
DEFAULT_RELEASE_TAG = "models-v1"
RELEASE_MODEL_KINDS = ("vad", "asr", "diarization", "voiceprint", "tse", "bss", "samples")


@dataclass(frozen=True)
class ModelFile:
    relpath: str
    source: str
    repo: str
    remote_path: str
    size: Optional[int] = None
    sha256: Optional[str] = None

    @property
    def url(self) -> str:
        template = MS_URL if self.source == "modelscope" else HF_URL
        return template.format(repo=self.repo, path=self.remote_path)

    @property
    def kind(self) -> str:
        return self.relpath.split("/", 1)[0]


def _ms(relpath: str, repo: str, remote_path: str, **kw) -> ModelFile:
    return ModelFile(relpath, "modelscope", repo, remote_path, **kw)


def _hf(relpath: str, repo: str, remote_path: str, **kw) -> ModelFile:
    return ModelFile(relpath, "hf-mirror", repo, remote_path, **kw)


MODEL_FILES: List[ModelFile] = [
    # --- VAD: iic/speech_fsmn_vad_zh-cn-16k-common-pytorch ----------------
    _ms("vad/fsmn-vad/config.yaml", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "config.yaml"),
    _ms("vad/fsmn-vad/configuration.json", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "configuration.json"),
    _ms("vad/fsmn-vad/am.mvn", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "am.mvn"),
    _ms(
        "vad/fsmn-vad/model.pt",
        "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "model.pt",
        size=1721366,
        sha256="b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5",
    ),
    _ms("vad/fsmn-vad/README.md", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "README.md"),
    # --- ASR: iic/SenseVoiceSmall ----------------------------------------
    _ms("asr/sensevoice-small/configuration.json", "iic/SenseVoiceSmall", "configuration.json"),
    _ms("asr/sensevoice-small/config.yaml", "iic/SenseVoiceSmall", "config.yaml"),
    _ms("asr/sensevoice-small/am.mvn", "iic/SenseVoiceSmall", "am.mvn"),
    _ms("asr/sensevoice-small/chn_jpn_yue_eng_ko_spectok.bpe.model", "iic/SenseVoiceSmall", "chn_jpn_yue_eng_ko_spectok.bpe.model"),
    _ms("asr/sensevoice-small/tokens.json", "iic/SenseVoiceSmall", "tokens.json"),
    _ms(
        "asr/sensevoice-small/model.pt",
        "iic/SenseVoiceSmall",
        "model.pt",
        size=936291369,
        sha256="833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea",
    ),
    _ms("asr/sensevoice-small/README.md", "iic/SenseVoiceSmall", "README.md"),
    # --- Diarization: nvidia/Nemotron-3-Diarization ----------------------
    _hf("diarization/nemotron-3-diarization/config.json", "nvidia/Nemotron-3-Diarization", "config.json"),
    _hf("diarization/nemotron-3-diarization/processor_config.json", "nvidia/Nemotron-3-Diarization", "processor_config.json"),
    _hf(
        "diarization/nemotron-3-diarization/model.safetensors",
        "nvidia/Nemotron-3-Diarization",
        "model.safetensors",
        size=396954592,
        sha256="c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    ),
    _hf("diarization/nemotron-3-diarization/README.md", "nvidia/Nemotron-3-Diarization", "README.md"),
    # --- Voiceprint: CAM++ ONNX ------------------------------------------
    _hf(
        "voiceprint/campplus/speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx",
        "onnx/speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        size=28281164,
        sha256="945bcefe95672434d6ecf4c45bd0464d7e82be77d55985d0ec2f3253638110e1",
    ),
    _hf("voiceprint/campplus/README.md", "echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx", "README.md"),
    _hf("voiceprint/campplus/LICENSE", "echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx", "LICENSE"),
    _hf("voiceprint/campplus/SHA256SUMS", "echo-hello/speech_campplus_sv_zh_en_16k-common_advanced-onnx", "SHA256SUMS"),
    # --- TSE: WeSep BSRNN+ECAPA ONNX (third-party conversion) -------------
    _hf(
        "tse/wesep-bsrnn-ecapa-onnx/model.onnx",
        "yaleh/wesep-bsrnn-ecapa-onnx",
        "model.onnx",
        size=115077333,
        sha256="257d6c0c990fd833d2fa6b19a8e020c9f2ced38deb9bc087401b8a83a7600712",
    ),
    _hf("tse/wesep-bsrnn-ecapa-onnx/metadata.json", "yaleh/wesep-bsrnn-ecapa-onnx", "metadata.json"),
    _hf("tse/wesep-bsrnn-ecapa-onnx/README.md", "yaleh/wesep-bsrnn-ecapa-onnx", "README.md"),
    _hf("tse/wesep-bsrnn-ecapa-onnx/LICENSE", "yaleh/wesep-bsrnn-ecapa-onnx", "LICENSE"),
    _hf("tse/wesep-bsrnn-ecapa-onnx/THIRD_PARTY_NOTICES", "yaleh/wesep-bsrnn-ecapa-onnx", "THIRD_PARTY_NOTICES"),
    # --- BSS: iic/ClearerVoice-Studio MossFormer2_SS_16K ------------------
    _ms(
        "bss/mossformer2-ss-16k/last_best_checkpoint.pt",
        "iic/ClearerVoice-Studio",
        "MossFormer2_SS_16K/last_best_checkpoint.pt",
        size=670353271,
        sha256="00a3a48bda492db1e829b85dd443f8f43a43039a3e90f1a24962ea9caf14a11a",
    ),
    _ms("bss/mossformer2-ss-16k/last_best_checkpoint", "iic/ClearerVoice-Studio", "MossFormer2_SS_16K/last_best_checkpoint"),
    _ms("bss/mossformer2-ss-16k/README.md", "iic/ClearerVoice-Studio", "README.md"),
    # --- Sample audio (ModelScope CAM++ examples) -------------------------
    _ms("samples/speaker1_a_cn_16k.wav", "iic/speech_campplus_sv_zh-cn_16k-common", "examples/speaker1_a_cn_16k.wav"),
    _ms("samples/speaker1_b_cn_16k.wav", "iic/speech_campplus_sv_zh-cn_16k-common", "examples/speaker1_b_cn_16k.wav"),
    _ms("samples/speaker2_a_cn_16k.wav", "iic/speech_campplus_sv_zh-cn_16k-common", "examples/speaker2_a_cn_16k.wav"),
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _matches(item: ModelFile, only: Optional[str]) -> bool:
    if not only:
        return True
    return only in item.kind or only in item.relpath


def _valid_existing(path: Path, spec: ModelFile, verify_hash: bool) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if spec.size is not None and path.stat().st_size != spec.size:
        return False
    if verify_hash and spec.sha256:
        return sha256_file(path) == spec.sha256
    return True


def fetch(item: ModelFile, root: Path, verify_hash: bool = False) -> Dict[str, object]:
    dest = root / item.relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _valid_existing(dest, item, verify_hash=verify_hash):
        print(f"[skip] {item.relpath} ({dest.stat().st_size} bytes)", flush=True)
        return {"path": item.relpath, "size": dest.stat().st_size, "downloaded": False}

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                item.url, headers={"User-Agent": "rvi-model-fetcher/1.0"}
            )
            start = time.time()
            digest = hashlib.sha256()
            total = 0
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
            if item.size is not None and total != item.size:
                raise IOError(f"size mismatch: got {total}, expected {item.size}")
            if item.sha256 is not None and digest.hexdigest() != item.sha256:
                raise IOError(
                    f"sha256 mismatch: got {digest.hexdigest()}, expected {item.sha256}"
                )
            os.replace(tmp, dest)
            elapsed = max(time.time() - start, 1e-6)
            print(
                f"[ok] {item.relpath} {total} bytes {elapsed:.1f}s "
                f"{total / elapsed / 1e6:.1f}MB/s",
                flush=True,
            )
            return {"path": item.relpath, "size": total, "downloaded": True}
        except Exception as exc:  # network/verification failure
            last_error = exc
            print(f"[retry {attempt + 1}/3] {item.relpath}: {exc}", flush=True)
            time.sleep(2)
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"failed to download {item.relpath}: {last_error}")


def parse_sha256sums(text: str) -> Dict[str, str]:
    """Parse ``sha256sum`` output into ``{filename: digest}``."""
    sums: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            sums[parts[-1].lstrip("*")] = parts[0].lower()
    return sums


def _http_read(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 120) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "rvi-model-fetcher/1.0", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _download_release_asset(
    url: str,
    dest: Path,
    *,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    timeout: int = 120,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "rvi-model-fetcher/1.0"}
            )
            digest = hashlib.sha256()
            total = 0
            with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
            if expected_size is not None and total != expected_size:
                raise IOError(f"size mismatch: got {total}, expected {expected_size}")
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                raise IOError(
                    f"sha256 mismatch: got {digest.hexdigest()}, expected {expected_sha256}"
                )
            os.replace(tmp, dest)
            return total
        except Exception as exc:  # network/verification failure
            last_error = exc
            print(f"[release-retry {attempt + 1}/3] {dest.name}: {exc}", flush=True)
            time.sleep(2)
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"failed to download release asset {dest.name}: {last_error}")


def _safe_extract(tar_path: Path, root: Path) -> None:
    root = root.resolve()
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"refusing symlink in release asset: {member.name}")
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"refusing unsafe path in release asset: {member.name}")
        archive.extractall(root, filter="data")


def download_release(
    root: Path,
    repo: str = DEFAULT_RELEASE_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    only: Optional[str] = None,
    manifest: bool = True,
) -> None:
    """Download per-module tarballs from a GitHub Release and extract them."""
    release = json.loads(
        _http_read(
            RELEASE_API_URL.format(repo=repo, tag=tag),
            headers={"Accept": "application/vnd.github+json"},
        )
    )
    assets = {asset["name"]: asset for asset in release.get("assets", [])}
    kinds = [kind for kind in RELEASE_MODEL_KINDS if only is None or only in kind]
    if not kinds:
        raise RuntimeError(f"no release module matches --only={only!r}")

    sums: Dict[str, str] = {}
    if "SHA256SUMS" in assets:
        sums_text = _http_read(assets["SHA256SUMS"]["browser_download_url"], timeout=60).decode()
        sums = parse_sha256sums(sums_text)

    for kind in kinds:
        name = f"{kind}.tar.gz"
        asset = assets.get(name)
        if asset is None:
            raise RuntimeError(f"release {repo}@{tag} has no asset named {name}")
        dest = root / f".{name}"
        size = _download_release_asset(
            asset["browser_download_url"],
            dest,
            expected_size=asset.get("size"),
            expected_sha256=sums.get(name),
        )
        try:
            _safe_extract(dest, root)
        finally:
            dest.unlink(missing_ok=True)
        print(f"[release] {name} {size} bytes extracted", flush=True)

    if manifest and "MANIFEST.json" in assets:
        asset = assets["MANIFEST.json"]
        _download_release_asset(
            asset["browser_download_url"],
            root / "MANIFEST.json",
            expected_size=asset.get("size"),
            expected_sha256=sums.get("MANIFEST.json"),
        )
        print("[release] MANIFEST.json downloaded", flush=True)


def write_manifest(root: Path, items: Iterable[ModelFile]) -> Path:
    files: Dict[str, Dict[str, object]] = {}
    for item in items:
        path = root / item.relpath
        if not path.is_file():
            continue
        files[item.relpath] = {
            "source": item.source,
            "repo": item.repo,
            "remote_path": item.remote_path,
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    manifest = {
        "version": 1,
        "description": "Project-local offline model weights for robot_voice_input",
        "models_root": "models",
        "generated_by": "scripts/download_models.py",
        "files": files,
    }
    target = root / "MANIFEST.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return target


def verify_all(root: Path, only: Optional[str] = None) -> List[str]:
    problems: List[str] = []
    selected = [item for item in MODEL_FILES if _matches(item, only)]
    if not selected:
        problems.append(f"no model files matched --only={only!r}")
    for item in selected:
        path = root / item.relpath
        if not path.is_file():
            problems.append(f"missing: {item.relpath}")
            continue
        size = path.stat().st_size
        if item.size is not None and size != item.size:
            problems.append(f"size mismatch: {item.relpath} {size} != {item.size}")
        if item.sha256 is not None:
            actual = sha256_file(path)
            if actual != item.sha256:
                problems.append(f"sha256 mismatch: {item.relpath} {actual} != {item.sha256}")
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--only", default=None, help="limit to a model kind/path substring")
    parser.add_argument("--verify", action="store_true", help="verify without downloading")
    parser.add_argument(
        "--release",
        action="store_true",
        help="download per-module tarballs from a GitHub Release instead of upstream",
    )
    parser.add_argument("--release-repo", default=DEFAULT_RELEASE_REPO)
    parser.add_argument("--release-tag", default=DEFAULT_RELEASE_TAG)
    parser.add_argument("--no-manifest", action="store_true", help="skip MANIFEST.json update")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args(argv)
    root = args.models_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = [item for item in MODEL_FILES if _matches(item, args.only)]

    if args.verify and args.release:
        parser.error("--verify and --release cannot be combined")

    if args.verify:
        problems = verify_all(root, args.only)
        if problems:
            for problem in problems:
                print(f"[verify-failed] {problem}", flush=True)
            return 1
        print(f"[verify-ok] {len(selected)} files under {root}", flush=True)
        return 0

    if args.release:
        try:
            download_release(
                root,
                repo=args.release_repo,
                tag=args.release_tag,
                only=args.only,
                manifest=not args.no_manifest,
            )
        except Exception as exc:
            print(f"[release-failed] {exc}", flush=True)
            return 1
        problems = verify_all(root, args.only)
        if problems:
            for problem in problems:
                print(f"[verify-failed] {problem}", flush=True)
            return 1
        print(f"[done] models ready at {root}", flush=True)
        return 0

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(lambda item: fetch(item, root), selected))
    except Exception as exc:
        print(f"[failed] {exc}", flush=True)
        return 1
    problems = verify_all(root, args.only)
    if problems:
        for problem in problems:
            print(f"[verify-failed] {problem}", flush=True)
        return 1
    if not args.no_manifest:
        manifest = write_manifest(root, MODEL_FILES)
        print(f"[manifest] {manifest}", flush=True)
    print(f"[done] models ready at {root}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
