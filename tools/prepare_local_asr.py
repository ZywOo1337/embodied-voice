"""Prepare an isolated CPU Chinese ASR baseline from official public assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import venv
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "vosk-model-small-cn-0.22"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
PACKAGE = "vosk==0.3.45"


def safe_extract(archive: Path, staging: Path) -> None:
    staging = staging.resolve()
    with ZipFile(archive) as package:
        infos = package.infolist()
        if len(infos) > 5000 or sum(i.file_size for i in infos) > 300 * 1024**2:
            raise ValueError("Model archive exceeds extraction limits")
        for info in infos:
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ":" in name or ".." in Path(name).parts:
                raise ValueError("Unsafe archive path")
            (staging / name).resolve().relative_to(staging)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Model archive symlink is not supported")
        package.extractall(staging)


def prepare(*, skip_install: bool = False) -> dict:
    environment = ROOT / ".venv-asr"
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(environment)
    if not skip_install:
        subprocess.run([str(python), "-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple", PACKAGE], check=True)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    archive = models / f"{MODEL_NAME}.zip"
    if not archive.exists():
        with tempfile.NamedTemporaryFile(prefix="download_", suffix=".part", dir=models, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "EmbodiedVoiceResearch/0.2"})
                total = 0
                with urllib.request.urlopen(request, timeout=60) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        total += len(chunk)
                        if total > 80 * 1024**2:
                            raise ValueError("Download exceeds declared small-model size limit")
                        stream.write(chunk)
                stream.flush()
            except Exception:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(archive)
    target = models / MODEL_NAME
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="extract_", dir=models) as folder:
            staging = Path(folder).resolve()
            staging.relative_to(models.resolve())
            safe_extract(archive, staging)
            source = (staging / MODEL_NAME).resolve()
            source.relative_to(staging)
            target.resolve().relative_to(models.resolve())
            if not (source / "am/final.mdl").is_file():
                raise ValueError("Expected Vosk acoustic model is absent")
            shutil.move(str(source), str(target))
    if not (target / "am/final.mdl").is_file():
        raise ValueError("Existing model directory is incomplete; inspect it manually")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    report = {"provider": "vosk_local", "package_requirement": PACKAGE,
              "python": str(python.resolve()), "model": str(target.resolve()),
              "official_source": MODEL_URL, "license_source": "https://alphacephei.com/vosk/models",
              "declared_license": "Apache-2.0", "download_bytes": archive.stat().st_size,
              "sha256_locally_calculated_not_publisher_signature": digest,
              "real_human_recording_validation": False}
    (models / "local_asr_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(skip_install=args.skip_install), ensure_ascii=False, indent=2))
