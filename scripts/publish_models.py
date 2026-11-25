"""Inspect current Public winners with `best`, or replay and package the six saved submissions."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import calib_blend as B
import cf_cases as C
import dse_rerank as D
import list_mlp as L
import numpy as np
import stack_blend as S
from mlp_checkpoint import predict_checkpoint

from src.gpu import stack, worlds

OUT = D.OUT / "publication"
CHECKPOINTS = D.EXPORT / "checkpoints_20261124"
CASE = C.ROOT / "cases/final"
TAG = "submission-models-20261124"
RELEASE = f"https://github.com/myunhh/ssu-amazon-topk-rec/releases/tag/{TAG}"
FAMILIES = {"pointwise": ("", D.fit_mlp), "listwise": ("list_", L.fit_list_mlp)}
PUBLIC_RESULTS = D.EXPORT / "public_scores_20261125.json"


def submissions() -> list[dict]:
    exports = json.loads((B.OUT / "export.json").read_text())["exports"]
    observed = json.loads(PUBLIC_RESULTS.read_text())
    scores = {row["file"]: row for row in [observed["reference"], *observed["scores"]]}
    best_score = max(row["public_score"] for row in scores.values())
    rows = [{"file": "runs/dse_rerank/pc_tgt12_main.csv", "csv_sha256": B.PARENTS["tgt12"],
             "recipe": "tgt12"}] + [
        {"file": row["file"], "csv_sha256": row["csv_sha256"],
         "recipe": f'{row["method"]}_t{row["tgt12_percent"]}', "cv": row["cv"]} for row in exports]
    for row in rows:
        result = scores[row["file"]]
        if result["csv_sha256"] != row["csv_sha256"]:
            raise ValueError(f"Public score refers to different CSV bytes: {row['file']}")
        row.update(kaggle_public_score=result["public_score"], is_best_public=result["public_score"] == best_score)
    return rows


def checkpoint_rows():
    for family, (prefix, _) in FAMILIES.items():
        for name in S.MLPS:
            yield family, name, prefix + name, CHECKPOINTS / f"{prefix}{name}.pt"


def train(family: str) -> None:
    prefix, fitter = FAMILIES[family]
    paths = [CHECKPOINTS / f"{prefix}{name}.pt" for name in S.MLPS]
    if any(path.exists() for path in paths):
        raise FileExistsError("refusing to retrain over existing checkpoints; use replay")
    test, frames, records = D.frame("test", True), {}, {}
    for name, path in zip(S.MLPS, paths, strict=True):
        config = json.loads((D.OUT / "configs" / f"{name}.json").read_text())
        chosen = config.get("worlds", D.TRAIN_WORLDS)
        for world in chosen:
            if world not in frames:
                frames[world] = D.frame(world, True)
        raw, report = fitter(config, [frames[world] for world in chosen], test, checkpoint_path=path)
        stack.check_probabilities(raw, family)
        stack.save_npy(D.SCORES / f"{prefix}{name}.npy", raw)
        records[prefix + name] = {"checkpoint_sha256": worlds.digest(path),
                                 "prediction_sha256": hashlib.sha256(raw).hexdigest(), "training": report}
        C.record(OUT / f"training_{family}.json", records)
        print(json.dumps({"saved": path.name, **records[prefix + name]}), flush=True)


def replay(compare_training: bool) -> None:
    from src.data import load_test_users

    test = D.frame("test", True)
    records = {}
    training = {family: json.loads((OUT / f"training_{family}.json").read_text()) for family in FAMILIES}
    for family, _, name, path in checkpoint_rows():
        receipt = training[family][name]
        if worlds.digest(path) != receipt["checkpoint_sha256"]:
            raise ValueError(f"checkpoint bytes changed: {path}")
        raw = predict_checkpoint(path, test)
        stack.check_probabilities(raw, name)
        checksum = hashlib.sha256(raw).hexdigest()
        if checksum != receipt["prediction_sha256"]:
            raise ValueError(f"checkpoint prediction differs from training: {name}")
        if compare_training:
            before = np.load(D.SCORES / f"{name}.npy", mmap_mode="r")
            if not np.array_equal(raw, before):
                raise ValueError(f"checkpoint prediction array differs: {name}")
            del before
        stack.save_npy(D.SCORES / f"{name}.npy", raw)
        records[name] = {"checkpoint_sha256": receipt["checkpoint_sha256"], "prediction_sha256": checksum,
                         "matches_training": True, "array_equal_checked": compare_training}
        print(json.dumps({"reloaded": name, **records[name]}), flush=True)
    del test, raw
    scorer, normalized, parents, _ = B.load_case("final")
    cohort = load_test_users().astype(int)
    parent_hashes = {}
    for name, top in parents.items():
        checksum = hashlib.sha256(B.csv_bytes(top, cohort)).hexdigest()
        if checksum != B.PARENTS[name]:
            raise ValueError(f"parent CSV differs: {name}: {checksum}")
        parent_hashes[name] = checksum
    outputs = []
    for row in submissions():
        recipe = row["recipe"]
        if recipe == "tgt12":
            top = parents[recipe]
        else:
            method, percent = B.VARIANTS[recipe]
            if method == "rank":
                top = B.rank_blend(parents["tgt12"], parents["row10"], percent)
            else:
                weight = percent / 100
                top = scorer.top(weight * normalized["tgt12"] + (1 - weight) * normalized["row10"], 0)
        checksum = hashlib.sha256(B.csv_bytes(top, cohort)).hexdigest()
        source = C.REPO / row["file"]
        if checksum != row["csv_sha256"] or worlds.digest(source) != checksum:
            raise ValueError(f"CSV reproduction failed: {row['file']}")
        validated = subprocess.run([C.PYTHON, "-m", "src.validate_submission", str(source)],
                                   check=True, text=True, capture_output=True)
        outputs.append({**row, "reproduced_sha256": checksum, "validator": validated.stdout.strip(),
                        "validator_stderr": validated.stderr, "users": len(cohort), "items_per_user": 20})
        print(json.dumps({"verified_submission": outputs[-1]}), flush=True)
    C.record(OUT / "replay.json", {"models": records, "parents": parent_hashes, "submissions": outputs,
                                    "comparison": "exact float32 predictions and byte-identical CSVs"})


def build(command: str) -> None:
    from src.gpu.candidate_upgrade import space_gate

    if command == "build" and any(path.exists() for _, _, _, path in checkpoint_rows()):
        raise FileExistsError("checkpoints already exist; use replay")
    started = time.monotonic()
    journal = C.Journal(OUT)
    with (C.ROOT / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        space_gate(C.REPO, 1)
        space_gate(Path("/dev/shm"), 40)
        C.check_sources(CASE)
        for row in submissions():
            if worlds.digest(C.REPO / row["file"]) != row["csv_sha256"]:
                raise ValueError(f"original submission changed: {row['file']}")
        same = C.rebuild_frames(journal, CASE, D.WORLDS)
        if not all(same.values()):
            raise ValueError(f"frame receipts changed: {same}")
        C.in_case(journal, CASE, C.REPO / "scripts/t6_features.py", "feature-near", "--modes", "observed")
        C.in_case(journal, CASE, C.REPO / "scripts/dse_rerank.py", "in-baseline", "--case", "final")
        if command == "build":
            for family in FAMILIES:
                C.in_case(journal, CASE, Path(__file__), "in-train", "--family", family)
        args = ["--compare-training"] if command == "build" else []
        C.in_case(journal, CASE, Path(__file__), "in-replay", *args)
        C.check_sources(CASE)
        result = json.loads((OUT / "replay.json").read_text())
        result.update({"frame_receipts_equal": same, "frozen_sources_unchanged": True,
                       "seconds": round(time.monotonic() - started, 2)})
        C.record(OUT / "verification.json", result)
        C.release_scratch(CASE)
        journal.status("complete", command=command, seconds=result["seconds"])


def member(source: Path, path: str | None = None) -> dict:
    return {"source": str(source), "path": path or str(source.relative_to(C.REPO)),
            "bytes": source.stat().st_size, "sha256": worlds.digest(source)}


def archive(target: Path, members: list[dict]) -> dict:
    expected = {row["path"]: row for row in members}
    if len(expected) != len(members):
        raise ValueError("duplicate archive paths")
    with tarfile.open(target, "x:gz", compresslevel=1, dereference=True) as bundle:
        for row in members:
            bundle.add(row["source"], arcname=row["path"], recursive=False)
    if target.stat().st_size >= 2 * 1024**3:
        raise ValueError(f"GitHub asset exceeds 2 GiB: {target}")
    found = set()
    with tarfile.open(target, "r:gz") as bundle:
        for entry in bundle:
            row = expected[entry.name]
            if not entry.isfile() or entry.size != row["bytes"]:
                raise ValueError(f"unexpected archive member: {entry.name}")
            with bundle.extractfile(entry) as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != row["sha256"] or entry.name in found:
                raise ValueError(f"archive checksum or duplicate member: {entry.name}")
            found.add(entry.name)
    if found != expected.keys():
        raise ValueError("archive members missing")
    return {"file": target.name, "bytes": target.stat().st_size, "sha256": worlds.digest(target),
            "members": [{key: value for key, value in row.items() if key != "source"} for row in members]}


def package(directory: Path, code_commit: str) -> None:
    if len(code_commit) != 40 or any(char not in "0123456789abcdef" for char in code_commit):
        raise ValueError("a full code commit SHA is required")
    verification = json.loads((OUT / "verification.json").read_text())
    if len(verification["models"]) != 20 or len(verification["submissions"]) != 6:
        raise ValueError("all 20 MLPs and six submissions must be verified")
    for _, _, name, path in checkpoint_rows():
        receipt = verification["models"][name]
        if not receipt["matches_training"] or worlds.digest(path) != receipt["checkpoint_sha256"]:
            raise ValueError(f"checkpoint differs from the verified model: {name}")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"refusing to replace publication assets in {directory}")
    candidate_files = sorted(path for path in (CASE / "models").rglob("*") if path.is_file())
    if any(path.name not in {"model.pt", "complete.json", "factors.npz", "top100.npy"} for path in candidate_files):
        raise ValueError("unexpected candidate model file")
    groups = {"candidate-models.tar.gz": [member(path) for path in candidate_files]}
    protocol = C.protocol()
    static = []
    for relative, checksum in protocol["static_sha256"].items():
        row = member(C.ROOT / "execution" / relative)
        if row["sha256"] != checksum:
            raise ValueError(f"static feature changed: {relative}")
        static.append(row)
    groups["static-features.tar.gz"] = static
    model_root = CASE / "results/t6_near6"
    rerankers = [member(model_root / name) for name in
                 ("seed0.ubj", "seed1.ubj", "seed2.ubj", "seed0.json", "seed1.json", "seed2.json",
                  "spec.json", "cat/model.cbm", "cat/fit.json", "bag3_main.csv")]
    rerankers.extend(member(path) for _, _, _, path in checkpoint_rows())
    provenance = [C.ROOT / "protocol.json", *(CASE / name for name in
                  ("data.json", "worlds.lock.json", "ordering.lock.json")),
                  *sorted((CASE / "frame_receipts").glob("*.json")),
                  OUT / "training_pointwise.json", OUT / "training_listwise.json", OUT / "verification.json",
                  B.OUT / "export.json", B.OUT / "cv.json"]
    groups["rerankers-provenance.tar.gz"] = rerankers + [member(path) for path in provenance]
    assets = []
    for name, members in groups.items():
        asset = archive(directory / name, members)
        assets.append(asset)
        print(json.dumps({"archive_verified": name, "bytes": asset["bytes"], "sha256": asset["sha256"]}), flush=True)
    for row in submissions():
        source = C.REPO / row["file"]
        target = directory / source.name
        shutil.copyfile(source, target)
        checksum = worlds.digest(target)
        if checksum != row["csv_sha256"]:
            raise ValueError(f"CSV copy differs: {source}")
        assets.append({"file": target.name, "bytes": target.stat().st_size, "sha256": checksum})
    manifest = {
        "release": RELEASE, "tag": TAG, "code_commit": code_commit, "publication_channel": "github_release",
        "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name)
                        for name in ("torch", "numpy", "pandas", "scipy", "xgboost", "catboost")}},
        "shared_rerankers": {"xgboost": 3, "catboost": 1, "pointwise_mlp": 10, "listwise_mlp": 10,
                             "group_weights": [.20, .20, .30, .30]},
        "candidate_weight_files": sum(path.suffix in {".pt", ".npz"} for path in candidate_files),
        "submissions": submissions(), "public_results_record": str(PUBLIC_RESULTS.relative_to(C.REPO)),
        "assets": assets, "required_kaggle_data_sha256": protocol["data_sha256"],
        "evaluation": "two_local_splits; overlapping resplits, both used for selection, not independent confirmation",
        "replay": "scripts/publish_models.py replay (from frozen execution cwd; see docs/GPU_VERIFICATION.md)",
        "verification": {"mlp_predictions_equal": 20, "csv_hashes_equal": 6, "validators_ok": 6},
    }
    C.record(OUT / "manifest.json", manifest)
    C.record(directory / "manifest.json", manifest)
    checksums = [f'{row["sha256"]}  {row["file"]}' for row in assets]
    checksums.append(f'{worlds.digest(directory / "manifest.json")}  manifest.json')
    (directory / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    print(json.dumps({"packaged": str(directory), "assets": len(assets) + 2, "code_commit": code_commit}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("best", "build", "replay", "in-train", "in-replay", "package"))
    parser.add_argument("--family", choices=tuple(FAMILIES))
    parser.add_argument("--compare-training", action="store_true")
    parser.add_argument("--directory", type=Path, default=Path("/dev/shm") / TAG)
    parser.add_argument("--code-commit")
    args = parser.parse_args()
    if args.command == "best":
        print(json.dumps([row for row in submissions() if row["is_best_public"]], indent=2))
    elif args.command in {"build", "replay"}:
        build(args.command)
    elif args.command == "in-train":
        if args.family is None:
            parser.error("in-train requires --family")
        train(args.family)
    elif args.command == "in-replay":
        replay(args.compare_training)
    else:
        if args.code_commit is None:
            parser.error("package requires --code-commit")
        package(args.directory, args.code_commit)


if __name__ == "__main__":
    main()
