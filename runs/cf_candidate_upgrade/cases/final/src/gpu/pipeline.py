from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.context_cache import digest

ROOT = Path("runs/gpu_ladder/pipeline")
WORLDS = ("s0", "s1", "s2", "g1", "g2", "g3", "test")
STAGES = ("prepare", "base", "frames", "features", "experts", "legacy", "control", "improve", "submit")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def scratch_layout(requested: Path | None) -> Path:
    from src import attn2_rerank as A2
    from src import boost_split as BS
    from src import sim_deploy as S
    from src import world_rerank as W
    from src.gpu import stack

    receipt = ROOT / "scratch.json"
    if receipt.exists():
        scratch = Path(load(receipt)["path"])
        if requested is not None and requested.resolve() != scratch:
            raise ValueError(f"This run already uses {scratch}")
        if not scratch.is_dir():
            raise ValueError(f"Scratch storage disappeared: {scratch}; preserve the completed outputs before rebuilding caches")
    else:
        if requested is None:
            scratch = Path(tempfile.mkdtemp(prefix="amazon-topk-", dir="/dev/shm"))
        else:
            scratch = requested.resolve()
            scratch.mkdir(parents=True, exist_ok=False)
        save(receipt, {"path": str(scratch), "repository": str(Path.cwd()), "volatile": str(scratch).startswith("/dev/shm/")})
    directories = [*(S.jdir(index) for index in (1, 2, 3)), *(BS.split_dir(index) for index in (1, 2, 3)),
                   A2.fdir("s3"), *(W.EXTRAS[name][0] for name in ("rich", "temporal", "preference"))]
    for root in [stack.JOINT, *stack.default_roots(), *(Path("runs/gpu_ladder") / f"ordering_{mode}" for mode in ("observed", "shuffled"))]:
        directories.extend(root / world for world in ("g1", "g2", "g3"))
    for root in (stack.DEFAULTS["noid"].parent, stack.DEFAULTS["mi4"].parent):
        directories.extend(root / "seed0" / world for world in WORLDS if world != "test")
    for expert in ("gpu_noid_s5", "gpu_mi4_s5"):
        root = Path("runs/gpu_ladder") / expert
        directories.extend(root / world for world in WORLDS if world != "test")
        directories.extend(root / "features" / world for world in ("g1", "g2", "g3"))
    for path in directories:
        target = scratch / path
        if path.is_symlink():
            if path.resolve() != target:
                raise ValueError(f"Unexpected cache symlink: {path}")
        elif not path.exists():
            target.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target, target_is_directory=True)
    for world in ("s0", "test"):
        path = A2.SOURCES[world]
        target = scratch / path
        if path.is_symlink():
            if path.resolve() != target:
                raise ValueError(f"Unexpected pickle symlink: {path}")
        elif not path.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
    return scratch


def space(scratch: Path, disk_gib: int = 6, scratch_gib: int = 6) -> None:
    for path, minimum in ((Path.cwd(), disk_gib), (scratch, scratch_gib)):
        free = shutil.disk_usage(path).free / 2**30
        if free < minimum:
            raise RuntimeError(f"Insufficient workspace at {path}: {free:.1f} GiB free, need {minimum} GiB; no user files were deleted")


def command(name: str, argv: list[str], env: dict[str, str] | None = None) -> None:
    path = ROOT / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"running": name, "command": argv, "log": str(path)}), flush=True)
    with path.open("a") as log:
        result = subprocess.run(argv, check=False, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    if result.returncode:
        print("\n".join(path.read_text(errors="replace").splitlines()[-60:]), file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(result.returncode, argv)
    print(json.dumps({"completed": name}), flush=True)


def python(name: str, module: str, *args: str) -> None:
    command(name, [sys.executable, "-u", "-B", "-m", module, *map(str, args)])


def train(module: str, output: Path, args: list[str]) -> None:
    from src.data import data_dir

    argv = [sys.executable, "-u", "-B", "-m", module, "--out", str(output), *args]
    paths = [Path("src/train.py"), Path("src/data.py"), Path("src/models/attention_rec.py"),
             Path("src/models/multi_interest.py"), Path(*module.split(".")).with_suffix(".py"),
             Path("artifacts/item_text.npy"), Path("artifacts/item_cat_tokens.npy"), data_dir() / "train.csv"]
    if module == "src.attn2":
        paths.append(Path("artifacts/review_minilm.npz"))
    identity = {"argv": argv, "inputs": {str(path): digest(path) for path in paths},
                "torch": importlib.metadata.version("torch")}
    receipt = output / "pipeline_recipe.json"
    saved = load(receipt) if receipt.exists() else None
    if saved is not None and saved["identity"] != identity:
        raise ValueError(f"Training recipe changed: {output}")
    if saved is not None and "files" in saved:
        if any(digest(output / name) != checksum for name, checksum in saved["files"].items()):
            raise ValueError(f"Completed training output changed: {output}")
        print(json.dumps({"training_cached": str(output)}), flush=True)
        return
    if saved is None and output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite untracked training outputs: {output}")
    save(receipt, {"identity": identity})
    command(output.name, argv, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError(f"Training inputs changed during the run: {output}")
    save(receipt, {"identity": identity, "files": {name: digest(output / name) for name in ("summary.json", "model.pt")}})


def base(seeds_parallel: int) -> None:
    from src import boost_cv as B
    from src import boost_split as BS
    from src import rerank as R
    from src.data import load_train
    from src.gpu.prepare import ready, record

    for paths, full in ((R.VAL_ATTN, False), (R.FULL_ATTN, True)):
        jobs = []
        with ThreadPoolExecutor(max_workers=seeds_parallel) as pool:
            for seed, path in enumerate(paths):
                args = ["--seed", str(seed), "--meta", "text", "--cats", "--val-frac", "0.2"]
                args += ["--full", "--epochs", "7"] if full else ["--epochs", "60", "--patience", "5"]
                jobs.append(pool.submit(train, "src.train", Path(path).parent, args))
            for job in jobs:
                job.result()
    BS.split_dir(0).mkdir(parents=True, exist_ok=True)
    for name, observed in (("val20", B.split0()[0]), ("full", load_train())):
        path = Path("artifacts") / f"item_review_{name}.npy"
        spec = {"recipe": "boost_split.review_agg", "world": name,
                "review_sha256": digest(Path("artifacts/review_minilm.npz")), "source_sha256": digest(Path(BS.__file__))}
        if not ready(path, spec):
            BS.review_agg(0, observed).replace(path)
            record(path, spec)


def frame(world: str, scratch: Path) -> None:
    import numpy as np

    from src import attn2_rerank as A2
    from src import boost_cv as B
    from src import boost_split as BS
    from src import rerank as R
    from src import sim_deploy as S
    from src.boost_submit import test_frame
    from src.data import Histories, data_dir
    from src.train import pick_device

    target = S.fpath(world)
    receipt = target / "pipeline_frame.json"
    paths = [Path(module.__file__) for module in (A2, B, BS, R, S)]
    paths += [data_dir() / name for name in ("train.csv", "item_meta.jsonl")]
    paths += [Path("artifacts") / name for name in ("item_text.npy", "item_bge.npy", "item_cat_tokens.npy", "review_minilm.npz")]
    identity = {"world": world, "candidates": 200, "extra_per_expert": 30, "inputs": {str(path): digest(path) for path in paths}}
    if receipt.exists():
        saved = load(receipt)
        if saved["identity"] != identity or any(digest(target / name) != checksum for name, checksum in saved["files"].items()):
            raise ValueError(f"Candidate cache changed: {world}")
        if any(digest(Path(path)) != checksum for path, checksum in saved["models"].items()):
            raise ValueError(f"Candidate-producing model changed: {world}")
        return
    started = target / "pipeline_frame_started.json"
    if started.exists() and load(started) != identity:
        raise ValueError(f"Interrupted candidate recipe changed: {world}")
    if (target / "X.npy").exists() and not started.exists():
        raise ValueError(f"Untracked candidate cache: {world}")
    save(started, identity)
    space(scratch, 9, 12)
    if world.startswith("g"):
        python(f"frame_{world}", "src.sim_deploy", "build", "--j", world[1:])
    else:
        if not (target / "X.npy").exists():
            if world == "s0":
                observed = B.split0()[0]
                history = Histories.from_df(observed)
                values, _ = R.build_val_frame(200, 30, pick_device())
                R.add_time_feats(values, observed)
                R.add_episode_feats(values, history)
                R.add_cg_feats(values, history, "item_review_val20.npy", "ev")
                values[["user", "item", "label", *B.BASE_FEATURES]].to_pickle(B.FRAME)
                del values
            elif world == "test":
                test_frame()
            else:
                python(f"attention_{world}", "src.boost_split", "attn", "--k", world[1:])
                python(f"candidates_{world}", "src.boost_split", "frame", "--k", world[1:])
            A2.cache_frame(world)
        raw = A2.SOURCES[world].resolve()
        if raw.is_file() and raw.is_relative_to(scratch):
            raw.unlink()
    files = ["X.npy", "user.npy", "item.npy", *([] if world == "test" else ["label.npy"])]
    arrays = {name: np.load(target / name, mmap_mode="r") for name in files}
    if arrays["X.npy"].shape != (len(arrays["user.npy"]), len(B.BASE_FEATURES)) or len({len(array) for array in arrays.values()}) != 1:
        raise ValueError(f"Unaligned candidate cache: {world}")
    models = (S.attn_paths(int(world[1:])) if world.startswith("g") else
              R.FULL_ATTN if world == "test" else R.VAL_ATTN if world == "s0" else BS.attn_paths(int(world[1:])))
    save(receipt, {"identity": identity, "files": {name: digest(target / name) for name in files},
                   "models": {path: digest(Path(path)) for path in models}})


def features(world: str) -> None:
    from src.fashion_cross import build as cross
    from src.fashion_gram import build as gram
    from src.launch_features import build as launch
    from src.push_runner import prepare

    prepare("rich_temporal_preference", (world,))
    gram(world)
    cross(world)
    launch(world)


def experts(kind: str) -> None:
    import torch

    from src.fashion_noid import run

    torch.set_num_threads(4)
    interests, use_id, selected, maximum = (4, True, 8, 12) if kind == "mi4" else (1, False, 29, 30)
    run(["s0"], maximum, 0, torch.device("cuda"), interests, use_id)
    run([world for world in WORLDS if world != "s0"], selected, 0, torch.device("cuda"), interests, use_id)


def legacy(seeds_parallel: int) -> None:
    import numpy as np
    import xgboost as xgb

    from src import attn2_rerank as A2
    from src import sim_deploy as S

    for world in ("s0", "s1", "s2", "test"):
        checkpoints = []
        jobs = []
        with ThreadPoolExecutor(max_workers=seeds_parallel) as pool:
            for seed in range(3):
                prefix = f"v_rt{'_full' if world == 'test' else '_k' + world[1:] if world != 's0' else ''}_s{seed}"
                output = A2.OUT / prefix
                checkpoints.append(str(output / "model.pt"))
                args = ["--review", "--time", "--seed", str(seed)]
                if world != "s0":
                    epoch = load(A2.OUT / f"v_rt_s{seed}/summary.json")["best_epoch"]
                    args += ["--epochs", str(epoch)]
                    args += ["--full"] if world == "test" else ["--split-seed", world[1:], "--no-eval"]
                jobs.append(pool.submit(train, "src.attn2", output, args))
            for job in jobs:
                job.result()
        python(f"rt_features_{world}", "src.attn2_rerank", "feats", "--frame", world, "--name", "rt", "--ckpts", *checkpoints)
    for tag, splits, extra in (("aug123", ["1", "2", "3"], []), ("aug12_rt", ["1", "2"], ["z_rt", "rank_rt"])):
        python(f"legacy_{tag}", "src.attn2_rerank", "submit", "--k", *splits, "--extra", *extra,
               "--bag", "3", "--tag", tag, "--out", str(A2.OUT / f"test_{tag}.csv"))
        values = S.count_rescale(0.8)(np.asarray(A2.load_X("test", []), dtype=np.float32))
        if extra:
            columns = np.stack([np.load(A2.fdir("test") / f"{name}.npy") for name in extra], axis=1).astype(np.float32)
            values = np.concatenate([values, columns], axis=1)
        predictions = []
        for seed in range(3):
            model = xgb.Booster()
            model.load_model(str(A2.OUT / f"test_model_{tag}_seed{seed}.json"))
            predictions.append(model.inplace_predict(values))
        np.save(S.SIM / f"test_raw_count0.8_{tag}.npy", np.mean(predictions, axis=0))
        del values, predictions


def improve(threads: int, scratch: Path) -> None:
    from src.gpu import stack

    def validate(label: str, settings: dict[str, str]) -> dict:
        space(scratch)
        command(f"validate_{label}", ["bash", "scripts/gpu_stack.sh", "validate", label], {"THREADS": str(threads), **settings})
        return load(stack.run_dir(label, False) / f"compare_{settings.get('CONTROL', 'control')}.json")

    for mode in ("observed", "shuffled"):
        python(f"probe_{mode}", "src.gpu.ordering", "probe", "--mode", mode, "--worlds", "s0", "s1", "s2")
    observed = validate("ordering", {"ORDERING": "observed"})
    validate("ordering_shuffled", {"ORDERING": "shuffled"})
    python("ordering_negative_control", "src.gpu.stack", "compare", "--label", "ordering", "--control", "ordering_shuffled")
    negative = load(stack.run_dir("ordering", False) / "compare_ordering_shuffled.json")
    ordering_passed = observed["promote"] and negative["promote"]
    command("five_seed_experts", ["bash", "scripts/gpu_run.sh", "e1"], {"THREADS": "4", "SEEDS": "0 1 2 3 4"})
    ensemble = {"NOID": "gpu_noid_s5", "MI4": "gpu_mi4_s5"}
    e1 = validate("e1", ensemble)
    choices = [("control", {}, True), ("ordering", {"ORDERING": "observed"}, ordering_passed),
               ("e1", ensemble, e1["promote"])]
    if ordering_passed and e1["promote"]:
        settings = {**ensemble, "ORDERING": "observed", "CONTROL": "e1"}
        combined = validate("e1_ordering", settings)
        choices.append(("e1_ordering", settings, combined["promote"]))
    candidates = []
    for label, settings, eligible in choices:
        _, complete = stack.finished(label, False)
        evaluation = load(stack.run_dir(label, False) / f"{stack.mixture_name()}_evaluation.json")
        candidates.append({"label": label, "environment": settings, "eligible": eligible,
                           "hits": complete["hits"][stack.mixture_name()], "denominator": evaluation["denominator"],
                           "validation_completion_sha256": digest(stack.run_dir(label, False) / "completion.json")})
    selected = max((entry for entry in candidates if entry["eligible"]), key=lambda entry: entry["hits"])
    save(ROOT / "selection.json", {"selected": selected, "candidates": candidates, "public_score": "unmeasured"})
    print(json.dumps({"selected": selected, "candidates": candidates}), flush=True)


def submit(threads: int) -> None:
    from src.context_export import verify
    from src.gpu import stack

    selected = load(ROOT / "selection.json")["selected"]
    label = selected["label"]
    if digest(stack.run_dir(label, False) / "completion.json") != selected["validation_completion_sha256"]:
        raise ValueError("The selected validation result changed")
    mode = ["control", "deploy"] if label == "control" else ["deploy", label]
    command("selected_deployment", ["bash", "scripts/gpu_stack.sh", *mode], {"THREADS": str(threads), **selected["environment"]})
    stack.finished(label, True)
    source, target = Path("submissions") / f"{label}_rank411.csv", Path("submission.csv")
    if target.exists() and digest(target) != digest(source):
        raise ValueError("Refusing to overwrite a different submission.csv")
    if not target.exists():
        stack.save_bytes(target, source.read_bytes())
    report = verify(target)
    if report["sha256"] != digest(source):
        raise ValueError("Final CSV differs from the selected rank411 output")
    python("validate_submission", "src.validate_submission", str(target))
    save(ROOT / "submission.json", {**report, "source": str(source), "selection": selected})
    print(json.dumps({**report, "selected": label}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Competition data to trained, validated submission.csv in the active Conda environment")
    parser.add_argument("stage", nargs="?", choices=["all", *STAGES], default="all")
    parser.add_argument("--world", choices=[*WORLDS, "s3"])
    parser.add_argument("--kind", choices=["noid", "mi4"])
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 20))
    parser.add_argument("--parallel-seeds", type=int, default=5)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.parallel_seeds <= 5:
        parser.error("positive threads and 1..5 parallel seeds are required")
    if args.world and args.stage not in ("frames", "features") or args.kind and args.stage != "experts":
        parser.error("--world is for frames/features; --kind is for experts")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; activate the configured Conda environment")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "pipeline.lock").open("a")
    if not args.world and not args.kind:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scratch = scratch_layout(args.scratch)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for name in ("NOID", "MI4", "GRAM"):
        os.environ.pop(name, None)
    os.environ["ORDERING"] = "none"
    os.environ["CONTROL"] = "control"
    for stage in STAGES if args.stage == "all" else (args.stage,):
        space(scratch)
        print(json.dumps({"stage": stage, "scratch": str(scratch)}), flush=True)
        if stage == "prepare":
            python("prepare", "src.gpu.prepare", "all")
        elif stage == "base":
            base(args.parallel_seeds)
        elif stage in ("frames", "features"):
            if args.world:
                frame(args.world, scratch) if stage == "frames" else features(args.world)
            else:
                for world in (*WORLDS, "s3") if stage == "frames" else WORLDS:
                    space(scratch, 9, 12)
                    python(f"{stage}_{world}", "src.gpu.pipeline", stage, "--world", world, "--threads", str(args.threads))
        elif stage == "experts":
            if args.kind:
                experts(args.kind)
            else:
                for kind in ("mi4", "noid"):
                    python(f"expert_{kind}", "src.gpu.pipeline", "experts", "--kind", kind, "--threads", str(args.threads))
        elif stage == "legacy":
            legacy(args.parallel_seeds)
        elif stage == "control":
            command("control_validation", ["bash", "scripts/gpu_stack.sh", "control"], {"THREADS": str(args.threads)})
        elif stage == "improve":
            improve(args.threads, scratch)
        elif stage == "submit":
            submit(args.threads)
        save(ROOT / f"stage_{stage}{'_' + args.world if args.world else '_' + args.kind if args.kind else ''}.json", {"completed": True})


if __name__ == "__main__":
    main()
