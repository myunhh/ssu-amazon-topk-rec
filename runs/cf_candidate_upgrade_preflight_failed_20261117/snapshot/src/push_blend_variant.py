from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import push_model_blend as M
from src import push_release as R
from src.context_cache import digest


def run(variant: str, group: str, cat_dir: Path, iterations: int, fraction: float,
        deployment: bool, export: bool) -> None:
    if not variant.isidentifier() or (export and not deployment):
        raise ValueError("identifier variant required; export requires deployment")
    original = M.ROOT
    root = original / variant
    mode = "deployment" if deployment else "validation"
    directory = root / (group + "_cat") / mode
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"variant": variant, "group": group, "cat_directory": str(cat_dir),
                "iterations": iterations, "fraction": fraction, "mode": mode,
                "sources": {str(path): digest(path) for path in
                            (Path(__file__), Path(M.__file__), Path(R.__file__))},
                "scope": "separate output namespace; unchanged model mixture and release algorithms"}
    lock = directory / "variant_identity.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError("changed mixture variant")
    completion_path = directory / "variant_completion.json"
    if completion_path.exists():
        saved = json.loads(completion_path.read_text())
        if any(digest(Path(path)) != checksum for path, checksum in saved["files"].items()):
            raise ValueError("changed completed mixture variant")
        manifest = json.loads((directory / "manifest.json").read_text())
        for path, checksum in {**manifest["inputs"], **manifest["sources"]}.items():
            if digest(Path(path)) != checksum:
                raise ValueError("changed completed mixture dependency")
    lock.write_text(json.dumps(identity, indent=2))
    try:
        M.ROOT = root
        if export:
            R.release(group, cat_dir, iterations, fraction)
        else:
            M.run(group, cat_dir, [iterations], [fraction], deployment, False)
    finally:
        M.ROOT = original
    if any(digest(Path(path)) != checksum for path, checksum in identity["sources"].items()):
        raise ValueError("variant source changed during execution")
    artifacts = [lock, directory / "manifest.json", directory / "completion.json"]
    if export:
        artifacts.extend([directory / "release_identity.json", directory / "release_completion.json"])
    completion_path.write_text(json.dumps({
        "files": {str(path): digest(path) for path in artifacts}, "exported": export}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--cat-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    run(args.variant, args.group, args.cat_dir, args.iterations, args.fraction, args.deployment, args.export)
