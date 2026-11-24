"""DevSearch harness: reranker variants scored on one case's rebuilt frames, which stay on tmpfs between runs.

Reference is the stored T6 near6 main mix (XGBoost seeds 0/1/2 + CatBoost 50:50, item calibration 0.15) on the
`order` candidates with 116 features. Every run appends one row to dse_results/dse_log.csv.

Gates fixed before the search: a candidate must beat the T6 near6 bag3 Top20 by >= 62 hits on dev; one candidate is then
scored once on a new outer split (`holdout`), where the block-bootstrap lower bound of delta recall must exceed 0.
Only `export` writes a submission-format CSV, and only for the final case; nothing is uploaded.

  prepare   rebuild four worlds and the near6 features, then regenerate the stored T3 and T6 model scores.
  build     create a new outer split: base models, frames, near6 features and the T6 near6 reference models.
  fit       fit each named config (dse_results/configs/<name>.json) and score it alone and in the T6 mix.
  blend     score weighted mixes of saved scores; the argument is a JSON list of {"name", "terms", "gamma"}.
  export    on the final case: Top20 CSV of one mix (JSON list with a single spec) into runs/dse_rerank, validated.
  release   delete the case scratch.
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import time
from pathlib import Path

import cf_cases as C
import numpy as np
import pandas as pd
import xgboost as xgb
from t6_features import NEAR

OUT = C.REPO / "dse_results"
LOG = OUT / "dse_log.csv"
SCORES = Path("runs/dse_scores")
WORLDS, TRAIN_WORLDS, SEEDS, THREADS = ("s0", "s1", "s2", "test"), ("s0", "s1", "s2"), (0, 1, 2), 8
STORED = {"t6": ("results/t6_near6", True), "t3": ("results/order_observed", False)}
MARGIN_HITS, BOOTSTRAP_SEED, GAMMA = 62, 20261118, .15
HOLDOUT_SEEDS = {"holdout": 2026111901}
EXPORT = C.REPO / "runs/dse_rerank"
COLUMNS = ["time", "case", "kind", "name", "hits", "reference_hits", "delta_hits", "ci_low", "ci_high",
           "alone_hits", "alone_reference_hits", "seconds", "config"]


def frame(world: str, near: bool):
    from src.gpu import worlds
    from src.gpu.candidate_frames import Frame

    result = Frame(world, "order", "observed")
    if near:
        receipt = json.loads((result.directory / "t6_near_observed.json").read_text())
        if receipt["names"] != NEAR or worlds.digest(result.directory / "t6_near_observed.npy") != receipt["sha256"]:
            raise ValueError("near6 feature identity changed")
        result.arrays.append(np.load(result.directory / "t6_near_observed.npy", mmap_mode="r"))
        result.names.extend(NEAR)
    return result


class Sampled(xgb.DataIter):
    """Training rows of the frames: every positive, negatives kept at `rate` and weighted 1 / rate."""

    def __init__(self, frames: list, seed: int, rate: float, names: list[str]):
        super().__init__(release_data=True)
        self.frames, self.names, self.rows, self.weights, self.stats, self.batches = frames, names, [], [], [], []
        for index, part in enumerate(frames):
            label = np.asarray(part.label)
            sampling_seed = 41000 + 100 * seed + TRAIN_WORLDS.index(part.world)
            keep = (label > 0) | (np.random.default_rng(sampling_seed).random(len(label), dtype=np.float32) < rate)
            rows = np.flatnonzero(keep)
            self.rows.append(rows)
            self.weights.append(np.where(label[rows] > 0, 1.0, 1.0 / rate).astype(np.float32))
            self.stats.append({"world": part.world, "rows": len(rows), "positives": int(label[rows].sum())})
            self.batches.extend((index, start, min(start + 500000, len(rows))) for start in range(0, len(rows), 500000))
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data) -> bool:
        if self.position == len(self.batches):
            return False
        index, start, stop = self.batches[self.position]
        part, rows = self.frames[index], self.rows[index][start:stop]
        input_data(data=part.values(rows, None, False), label=part.label[rows], weight=self.weights[index][start:stop],
                   feature_names=self.names)
        self.position += 1
        return True


class Scorer:
    """Main Top20 of a raw score on the case's test frame, ranked as t6_features.fit does; hits when the case has truth."""

    def __init__(self, case: str, test):
        from src.data import N_ITEMS, N_USERS, load_train

        self.case, self.users = case, N_USERS
        self.user, self.item = np.asarray(test.user).astype(np.int64), np.asarray(test.item).astype(np.int64)
        if np.any(np.diff(self.user) < 0) or np.bincount(self.user, minlength=N_USERS).min() < 20:
            raise ValueError("frame rows must be grouped by user with at least 20 candidates each")
        self.start = np.searchsorted(self.user, np.arange(N_USERS))
        self.expected = .25 * np.bincount(load_train().item_id, minlength=N_ITEMS)
        self.truth = None
        path = C.ROOT / "evaluation" / f"{case}.csv"
        if path.exists():
            truth = pd.read_csv(path)
            self.truth = np.sort(truth.user_id.to_numpy(np.int64) * 10**6 + truth.item_id.to_numpy(np.int64))
            self.denominators = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)
            self.order = C.user_order(Path("."))

    def top(self, raw: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
        from src import rerank as R

        score = raw.astype(np.float64)
        if gamma:
            score = R.calibrate(score, self.item, self.expected, gamma)
        ranked = np.lexsort((self.item, -score, self.user))
        return self.item[ranked[np.arange(len(ranked)) - self.start[self.user[ranked]] < 20]].reshape(self.users, 20)

    def csv(self, raw: np.ndarray) -> bytes:
        from src.data import load_test_users

        cohort = load_test_users()
        rows = [" ".join(map(str, row)) for row in self.top(raw)[cohort]]
        return pd.DataFrame({"user_id": cohort, "item_id": rows}).to_csv(index=False).encode()

    def hits(self, raw: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
        keys = np.arange(self.users)[:, None] * 10**6 + self.top(raw, gamma)
        found = self.truth[np.minimum(np.searchsorted(self.truth, keys), len(self.truth) - 1)] == keys
        return found.sum(axis=1).astype(np.int32)

    def interval(self, delta: np.ndarray) -> list[float]:
        return C.block_interval(delta, self.denominators, self.order, BOOTSTRAP_SEED)

    def reference(self) -> np.ndarray:
        return np.load(OUT / "outputs" / f"{self.case}_t6_bag3_hits.npy")


def log(row: dict) -> None:
    new = not LOG.exists()
    with LOG.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **row})
    print(json.dumps(row), flush=True)


def stored_mix(seeds: list[np.ndarray], cat: np.ndarray) -> np.ndarray:
    return .5 * np.mean(seeds, axis=0) + .5 * cat


def baseline(case: str) -> None:
    """Scores of the stored T3 and T6 models on the rebuilt test frame; their bag3 Top20 must equal the stored CSVs."""
    import catboost

    from src.gpu import stack

    SCORES.mkdir(parents=True, exist_ok=True)
    (OUT / "outputs").mkdir(parents=True, exist_ok=True)
    result, scorer = {}, None
    for name, (directory, near) in STORED.items():
        if not (Path(directory) / "seed0.ubj").exists():
            continue
        test = frame("test", near)
        scorer = scorer or Scorer(case, test)
        seeds = []
        for seed in SEEDS:
            model = xgb.Booster()
            model.load_model(Path(directory) / f"seed{seed}.ubj")
            seeds.append(stack.predict(model, test, None, None, THREADS))
            stack.save_npy(SCORES / f"{name}_seed{seed}.npy", seeds[-1])
        model = catboost.CatBoostClassifier()
        model.load_model(str(Path(directory) / "cat/model.cbm"))
        cat = stack.predict(model, test, None, None, THREADS)
        stack.save_npy(SCORES / f"{name}_cat.npy", cat)
        mixture = stored_mix(seeds, cat)
        if scorer.csv(mixture) != (Path(directory) / "bag3_main.csv").read_bytes():
            raise ValueError(f"regenerated {name} bag3 Top20 differs from the stored CSV")
        result[name] = {"bag3_csv_identical": True}
        if scorer.truth is not None:
            hits = scorer.hits(mixture)
            np.save(OUT / "outputs" / f"{case}_{name}_bag3_hits.npy", hits)
            result[name] |= {"bag3_hits": int(hits.sum()),
                             "seed_hits": {seed: int(scorer.hits(stored_mix([raw], cat)).sum()) for seed, raw in zip(SEEDS, seeds)},
                             "xgboost_alone_hits": {seed: int(scorer.hits(raw).sum()) for seed, raw in zip(SEEDS, seeds)},
                             "catboost_alone_hits": int(scorer.hits(cat).sum())}
    C.record(OUT / f"baseline_{case}.json", {"case": case, "rows": len(scorer.user), "stored": result})
    print(json.dumps(result), flush=True)


def sampled_table(frames: list, seed: int, rate: float, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """The Sampled rows as one in-memory table: values, labels, weights, item ids and the sampling record."""
    plan = Sampled(frames, seed, rate, names)
    count = sum(len(rows) for rows in plan.rows)
    values = np.empty((count, len(names)), np.float32)
    labels, weights = np.empty(count, np.float32), np.empty(count, np.float32)
    offset = 0
    for part, rows, weight in zip(frames, plan.rows, plan.weights):
        for start in range(0, len(rows), 500000):
            stop = min(start + 500000, len(rows))
            values[offset + start:offset + stop] = part.values(rows[start:stop], None, False)
        labels[offset:offset + len(rows)], weights[offset:offset + len(rows)] = part.label[rows], weight
        offset += len(rows)
    items = np.concatenate([np.asarray(part.item)[rows] for part, rows in zip(frames, plan.rows)]).astype(np.int64)
    return values, labels, weights, items, plan.stats


def fit_xgboost(config: dict, frames: list, test) -> tuple[np.ndarray, dict]:
    from src.gpu import stack

    seed, rounds = config.get("seed", 0), config.get("rounds", stack.ROUNDS)
    params = {**stack.XGB, **config.get("xgb", {}), "seed": seed, "nthread": THREADS}
    iterator = Sampled(frames, seed, config.get("negative_rate", .2), test.names)
    matrix = xgb.QuantileDMatrix(iterator, max_bin=params["max_bin"], nthread=THREADS)
    model = xgb.train(params, matrix, rounds, callbacks=[stack.Progress(seed)])
    return stack.predict(model, test, None, None, THREADS), {"parameters": params, "rounds": rounds, "sampling": iterator.stats}


def fit_lightgbm(config: dict, frames: list, test) -> tuple[np.ndarray, dict]:
    import lightgbm

    seed, rounds = config.get("seed", 0), config.get("rounds", 1500)
    params = {"objective": "binary", "learning_rate": .03, "num_leaves": 31, "min_child_samples": 100, "feature_fraction": .8,
              "bagging_fraction": .8, "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 255, "num_threads": 2 * THREADS,
              "verbose": -1, **config.get("lgb", {}), "seed": seed}
    values, labels, weights, _, sampling = sampled_table(frames, seed, config.get("negative_rate", .2), test.names)
    model = lightgbm.train(params, lightgbm.Dataset(values, labels, weight=weights, feature_name=test.names), rounds)
    del values
    raw = np.empty(len(test), np.float32)
    for start in range(0, len(test), 250000):
        rows = slice(start, min(start + 250000, len(test)))
        raw[rows] = model.predict(test.values(rows, None, True))
    return raw, {"parameters": params, "rounds": rounds, "sampling": sampling}


def fit_mlp(config: dict, frames: list, test, *, checkpoint_path: Path | None = None) -> tuple[np.ndarray, dict]:
    """A feed-forward reranker on per-feature normal scores (255 training quantiles; missing values map to 0).

    `item_embedding` > 0 appends a learned vector per item id, decayed by `item_decay`.
    """
    import torch

    from src.data import N_ITEMS

    seed = config.get("seed", 0)
    params = {"hidden": [512, 256, 128], "epochs": 6, "learning_rate": 2e-3, "weight_decay": 1e-5, "dropout": .1,
              "batch": 4096, "item_embedding": 0, "item_decay": 1e-3, **config.get("mlp", {})}
    values, labels, weights, items, sampling = sampled_table(frames, seed, config.get("negative_rate", .2), test.names)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    sample = values[np.random.default_rng(seed).choice(len(values), 500000, replace=False)]
    edges = torch.tensor(np.nanquantile(sample, np.linspace(0, 1, 257)[1:-1], axis=0).T.copy(), dtype=torch.float32, device=device)

    def normal_scores(block: np.ndarray) -> torch.Tensor:
        raw = torch.from_numpy(np.ascontiguousarray(block.T)).to(device)
        share = (torch.searchsorted(edges, raw).float() + .5) / 256
        return torch.where(torch.isnan(raw), 0.0, 2 ** .5 * torch.erfinv(2 * share - 1)).T.contiguous()

    inputs = torch.cat([normal_scores(values[start:start + 500000]) for start in range(0, len(values), 500000)])
    del values
    target, weight, item = (torch.from_numpy(array).to(device) for array in (labels, weights, items))
    layers, width = [], inputs.shape[1] + params["item_embedding"]
    for hidden in params["hidden"]:
        layers += [torch.nn.Linear(width, hidden), torch.nn.SiLU(), torch.nn.Dropout(params["dropout"])]
        width = hidden
    body = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1)).to(device)
    groups = [{"params": body.parameters(), "weight_decay": params["weight_decay"]}]
    vectors = None
    if params["item_embedding"]:
        vectors = torch.nn.Embedding(N_ITEMS, params["item_embedding"]).to(device)
        torch.nn.init.normal_(vectors.weight, std=.01)
        groups.append({"params": vectors.parameters(), "weight_decay": params["item_decay"]})

    def network(features: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return body(features if vectors is None else torch.cat([features, vectors(ids)], dim=1)).squeeze(1)

    optimizer = torch.optim.AdamW(groups, lr=params["learning_rate"])
    steps = params["epochs"] * (len(inputs) // params["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, params["learning_rate"], total_steps=steps)
    losses = []
    for epoch in range(params["epochs"]):
        body.train()
        shuffled, total = torch.randperm(len(inputs), device=device), 0.0
        for step in range(len(inputs) // params["batch"]):
            rows = shuffled[step * params["batch"]:(step + 1) * params["batch"]]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(network(inputs[rows], item[rows]), target[rows], weight[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        losses.append(total / (len(inputs) // params["batch"]))
        print(json.dumps({"mlp_epoch": epoch + 1, "training_loss": losses[-1]}), flush=True)
    del inputs
    body.eval()
    raw = np.empty(len(test), np.float32)
    test_item = torch.from_numpy(np.asarray(test.item).astype(np.int64)).to(device)
    with torch.no_grad():
        for start in range(0, len(test), 250000):
            rows = slice(start, min(start + 250000, len(test)))
            raw[rows] = torch.sigmoid(network(normal_scores(test.values(rows, None, True)), test_item[rows])).cpu().numpy()
    if checkpoint_path is not None:
        from mlp_checkpoint import save_checkpoint

        save_checkpoint(checkpoint_path, body, edges, test.names, params, config, "pointwise", vectors)
    return raw, {"parameters": params, "training_loss": losses, "sampling": sampling}


FITTERS = {"xgb": fit_xgboost, "lgb": fit_lightgbm, "mlp": fit_mlp}


def fit(case: str, names: list[str]) -> None:
    """Fit each config and score it alone and in the main mix.

    An XGBoost config replaces the same-seed T6 XGBoost (XGBoost 50 : CatBoost 50), compared with that seed's T6 mix.
    Another family joins the T6 XGBoost bag3 and CatBoost as a third member (one third each), compared with T6 bag3.
    """
    from src.gpu import stack

    test = frame("test", True)
    frames = {world: frame(world, True) for world in TRAIN_WORLDS}
    scorer = Scorer(case, test)
    cat = np.load(SCORES / "t6_cat.npy")
    for name in names:
        target = OUT / "outputs" / f"{case}_{name}.json"
        if target.exists():
            print(json.dumps({"skipped": name}), flush=True)
            continue
        config = json.loads((OUT / "configs" / f"{name}.json").read_text())
        family, seed = config.get("model", "xgb"), config.get("seed", 0)
        started = time.time()
        raw, details = FITTERS[family](config, [frames[world] for world in config.get("worlds", TRAIN_WORLDS)], test)
        stack.check_probabilities(raw, family)
        stack.save_npy(SCORES / f"{name}.npy", raw)
        if scorer.truth is None:
            C.record(target, {"case": case, "kind": "fit", "name": name, "config": config, **details,
                              "seconds": round(time.time() - started)})
            print(json.dumps({"fitted": name, "case": case}), flush=True)
            continue
        partner = (np.load(SCORES / f"t6_seed{seed}.npy") if family == "xgb" else
                   np.mean([np.load(SCORES / f"t6_seed{member}.npy") for member in SEEDS], axis=0))
        mixture = stored_mix([raw], cat) if family == "xgb" else (partner + cat + raw) / 3
        mixed, reference = scorer.hits(mixture), scorer.hits(stored_mix([partner], cat))
        alone, alone_reference = int(scorer.hits(raw).sum()), int(scorer.hits(partner).sum())
        delta = mixed - reference
        interval = scorer.interval(delta)
        np.save(OUT / "outputs" / f"{case}_{name}_hits.npy", mixed)
        row = {"case": case, "kind": "fit", "name": name, "hits": int(mixed.sum()), "reference_hits": int(reference.sum()),
               "delta_hits": int(delta.sum()), "ci_low": interval[0], "ci_high": interval[1], "alone_hits": alone,
               "alone_reference_hits": alone_reference, "seconds": round(time.time() - started), "config": json.dumps(config)}
        C.record(target, {**row, "config": config, **details,
                          "reference": (f"t6_seed{seed}" if family == "xgb" else "t6 XGBoost bag3") + " + t6_cat"})
        log(row)


def blend(case: str, path: Path) -> None:
    test = frame("test", True)
    scorer = Scorer(case, test)
    reference = scorer.reference()
    cache: dict[str, np.ndarray] = {}
    for spec in json.loads(path.read_text()):
        target = OUT / "outputs" / f"{case}_{spec['name']}.json"
        if target.exists():
            print(json.dumps({"skipped": spec["name"]}), flush=True)
            continue
        started = time.time()
        raw = np.zeros(len(scorer.user), np.float64)
        for score, weight in spec["terms"].items():
            if score not in cache:
                cache[score] = np.load(SCORES / f"{score}.npy")
            raw += weight * cache[score]
        hits = scorer.hits(raw, spec.get("gamma", GAMMA))
        delta = hits - reference
        interval = scorer.interval(delta)
        np.save(OUT / "outputs" / f"{case}_{spec['name']}_hits.npy", hits)
        row = {"case": case, "kind": "blend", "name": spec["name"], "hits": int(hits.sum()), "reference_hits": int(reference.sum()),
               "delta_hits": int(delta.sum()), "ci_low": interval[0], "ci_high": interval[1],
               "seconds": round(time.time() - started), "config": json.dumps(spec)}
        C.record(target, {**row, "config": spec, "reference": "t6 bag3 main", "gate_margin_hits": MARGIN_HITS})
        log(row)


def export(case: str, path: Path) -> None:
    """Top20 CSV of the single mix in `path` on a case without truth; refused unless the submission validator accepts it."""
    from src.gpu import worlds
    from src.validate_submission import validate

    spec, = json.loads(path.read_text())
    scorer = Scorer(case, frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    raw = np.zeros(len(scorer.user), np.float64)
    for score, weight in spec["terms"].items():
        raw += weight * np.load(SCORES / f"{score}.npy")
    data = scorer.csv(raw)
    EXPORT.mkdir(parents=True, exist_ok=True)
    target = EXPORT / f"{spec['name']}_main.csv"
    if target.exists():
        raise ValueError(f"refusing to replace {target}")
    target.write_bytes(data)
    errors = validate(str(target))
    if errors:
        target.unlink()
        raise ValueError(f"export refused: {errors}")
    reference = pd.read_csv(Path("results/t6_near6/bag3_main.csv"), dtype={"item_id": str}).set_index("user_id").item_id
    mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
    overlap = float(np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(mine, reference.reindex(mine.index))]))
    C.record(EXPORT / f"{spec['name']}_export.json", {
        "case": case, "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target), "terms": spec["terms"],
        "gamma": GAMMA, "validator_errors": errors, "mean_overlap_with_t6_near6_top20": overlap,
        "uploaded": False, "public_score": None})
    print(json.dumps({"exported": str(target), "mean_overlap_with_t6_near6_top20": overlap}), flush=True)


def build(journal: C.Journal, name: str) -> None:
    """A new outer split inside the finished run's root: base models, frames, near6 features and the T6 near6 reference."""
    from src.gpu.candidate_upgrade import ALL_WORLDS, prepare_case, space_gate

    protocol = C.protocol()
    protocol["outer_seeds"] = {**protocol["outer_seeds"], name: HOLDOUT_SEEDS[name]}
    case = prepare_case(C.ROOT, name, protocol)
    C.check_sources(case)
    C.stage(journal, case, "worker-init")
    for world in ALL_WORLDS:
        space_gate(C.ROOT, .8)
        space_gate(case / "runs", 7)
        C.stage(journal, case, "worker-frame", "--world", world)
    features = Path(__file__).resolve().with_name("t6_features.py")
    C.in_case(journal, case, features, "feature-near", "--modes", "observed")
    C.in_case(journal, case, features, "fit", "--arm", "near6", "--seeds", *map(str, SEEDS))
    C.in_case(journal, case, Path(__file__).resolve(), "in-baseline", "--case", name)


def drive(command: str, case_name: str, arguments: list[str]) -> None:
    journal = C.Journal(OUT)
    case = C.ROOT / "cases" / case_name
    script = Path(__file__).resolve()
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if command == "build":
                build(journal, case_name)
            elif command == "prepare":
                C.check_sources(case)
                match = C.rebuild_frames(journal, case, (*WORLDS, *arguments))
                if not all(match.values()):
                    raise ValueError(f"rebuilt frames differ from the finished run: {case_name} {match}")
                C.in_case(journal, case, script.with_name("t6_features.py"), "feature-near", "--modes", "observed")
                C.in_case(journal, case, script, "in-baseline", "--case", case_name)
            elif command == "release":
                C.release_scratch(case)
            else:
                C.in_case(journal, case, script, f"in-{command}", "--case", case_name, *arguments)
            journal.status("done", command=command, case=case_name)
        except Exception as error:
            journal.status("failed", command=command, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "build", "fit", "blend", "export", "release",
                                            "in-baseline", "in-fit", "in-blend", "in-export"])
    parser.add_argument("arguments", nargs="*", help="prepare: extra worlds; fit: config names; blend, export: one JSON file")
    parser.add_argument("--case", choices=["dev", "confirm", "final", *HOLDOUT_SEEDS], default="dev")
    args = parser.parse_args()
    if args.command == "in-baseline":
        baseline(args.case)
    elif args.command == "in-fit":
        fit(args.case, args.arguments)
    elif args.command in ("in-blend", "in-export"):
        (blend if args.command == "in-blend" else export)(args.case, Path(args.arguments[0]).resolve())
    else:
        files = args.command in ("blend", "export")
        drive(args.command, args.case, [str(Path(a).resolve()) if files else a for a in args.arguments])


if __name__ == "__main__":
    main()
