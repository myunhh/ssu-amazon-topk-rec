from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import push_catboost as C
from src import push_virtual as V
from src.context_cache import digest


def run(roots: list[Path], label: str, iterations: int, seed: int, deployment: bool) -> None:
    if not label.isidentifier() or not roots or iterations < 1:
        raise ValueError("nonempty feature roots, identifier label and positive iterations required")
    original_root, original_frame = C.ROOT, C.Frame
    root = C.ROOT.parent / "catboost_virtual" / label
    root.mkdir(parents=True, exist_ok=True)
    method = {"roots": [str(path) for path in roots], "base_group": C.BASE,
              "sources": {str(path): digest(path) for path in
                          (Path(__file__), Path(C.__file__), Path(V.__file__))},
              "scope": "CatBoost uses the same virtual features and original matched sampling schedule"}
    method_path = root / "method.json"
    if method_path.exists() and json.loads(method_path.read_text()) != method:
        raise ValueError("changed virtual CatBoost method")
    method_path.write_text(json.dumps(method, indent=2))

    def frame(world: str):
        result = V.Frame(world, C.BASE, roots)
        result.paths.extend([method_path, Path(__file__), Path(C.__file__), Path(V.__file__)])
        return result

    try:
        C.ROOT, C.Frame = root, frame
        C.run(iterations, seed, deployment)
    finally:
        C.ROOT, C.Frame = original_root, original_frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.roots, args.label, args.iterations, args.seed, args.deployment)
