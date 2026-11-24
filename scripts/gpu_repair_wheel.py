"""Repair NVIDIA's SBSA wheel tag without changing its version or runtime payload."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile

from wheel.cli.tags import tags


def payload_records(path: Path) -> dict[str, tuple[str, str]]:
    with ZipFile(path) as archive:
        record = next(name for name in archive.namelist() if name.endswith(".dist-info/RECORD"))
        wheel = record.removesuffix("RECORD") + "WHEEL"
        with archive.open(record) as stream:
            return {name: (digest, size) for name, digest, size in csv.reader(io.TextIOWrapper(stream))
                    if name not in (record, wheel)}


def library_hashes(distribution: metadata.Distribution) -> dict[str, str]:
    result = {}
    for path in distribution.files or ():
        if ".so" in path.name:
            with distribution.locate_file(path).open("rb") as stream:
                result[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def repair() -> None:
    if platform.machine() != "aarch64":
        return
    name = "nvidia-cusparselt-cu13"
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return
    if "Tag: py3-none-manylinux2014_sbsa" not in (distribution.read_text("WHEEL") or ""):
        return
    before = library_hashes(distribution)
    if not before:
        raise RuntimeError("No native cuSPARSELt libraries found")
    with tempfile.TemporaryDirectory(prefix="gpu-wheel-") as directory:
        root = Path(directory)
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                        "--index-url", "https://download.pytorch.org/whl/cu130", "--dest", directory,
                        f"{name}=={distribution.version}"], check=True)
        original, = root.glob("*.whl")
        original = original.rename(original.with_name(original.name.replace("_aarch64.whl", "_sbsa.whl")))
        repaired = root / tags(str(original), platform_tags="manylinux2014_aarch64")
        if payload_records(original) != payload_records(repaired):
            raise RuntimeError("Wheel repair changed the runtime payload")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(repaired)],
                       check=True)
    if before != library_hashes(metadata.distribution(name)):
        raise RuntimeError("Wheel repair changed native library bytes")
    print(json.dumps({"repaired_wheel": name, "version": distribution.version, "native_sha256": before}), flush=True)


if __name__ == "__main__":
    repair()
