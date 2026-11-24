from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.data import N_ITEMS, N_USERS
from src.gpu import stack, worlds

FRAME_S0 = Path("runs/attn2_v1/frames/s0/X.npy")
SHIPPED_MIXTURE = stack.BLEND / f"deployment/{stack.mixture_name()}.npy"
real = pytest.mark.skipif(not FRAME_S0.exists(), reason="shipped s0 frame absent")
training = pytest.mark.skipif(os.environ.get("RUN_TRAINING_TESTS") != "1", reason="fits models; set RUN_TRAINING_TESTS=1 on the server")
USERS, PER_USER = 3000, 4
WORLDS = ("g1", "g2", "g3", "s0", "s1", "s2", "test")
ROOT_NAMES = {"a": ["a0", "a1"], "b": ["b0"], "c": ["c0", "c1", "c2"]}


def write_root(root: Path, world: str, values: np.ndarray, names: list[str], joint: bool = False, identity: dict | None = None,
               sha256: str | None = None) -> None:
    """A feature root as the builders write it: recorded X.npy hash, world, candidate user/item hashes."""
    directory = root / world
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "X.npy", values)
    frame = Path("frames") / world
    bound = {"world": world, "inputs": {str(frame / f"{part}.npy"): worlds.digest(frame / f"{part}.npy") for part in ("user", "item")}}
    bound.update(identity or {})
    if joint:
        bound["names"] = names
    manifest = {"sha256": worlds.digest(directory / "X.npy") if sha256 is None else sha256, "identity": bound}
    if not joint:
        manifest["names"] = names
    (directory / "manifest.json").write_text(json.dumps(manifest))


def write_world(world: str, seed: int) -> None:
    """Synthetic world under ./frames, ./joint and ./<root>; labels depend on feature 5 so models can learn."""
    rng = np.random.default_rng(seed)
    rows = USERS * PER_USER
    user = np.repeat(np.arange(USERS, dtype=np.int32), PER_USER)
    item = ((user.astype(np.int64) * 7 + np.tile(np.arange(PER_USER), USERS)) % N_ITEMS).astype(np.int32)
    X = rng.uniform(0, 3, size=(rows, len(S.FEATS))).astype(np.float32)
    directory = Path("frames") / world
    directory.mkdir(parents=True, exist_ok=True)
    for name, array in (("X", X), ("user", user), ("item", item)):
        np.save(directory / f"{name}.npy", array)
    if world != "test":
        np.save(directory / "label.npy", (X[:, 5] + rng.normal(size=rows) > 3.8).astype(np.float32))
    write_root(Path("joint"), world, rng.normal(size=(rows, 2)).astype(np.float32), ["j0", "j1"], joint=True)
    for root, names in ROOT_NAMES.items():
        write_root(Path(root), world, rng.normal(size=(rows, len(names))).astype(np.float32), names)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for index, world in enumerate(WORLDS):
        write_world(world, index)
    labels = np.load("frames/s0/label.npy")
    user, item = np.load("frames/s0/user.npy"), np.load("frames/s0/item.npy")
    evaluation = {"expected": np.ones(N_ITEMS), "den": np.full(N_USERS, 20), "tr_keys": np.empty(0, np.int64),
                  "va_keys": np.unique(S.keys_of(user, item)[labels > 0])}
    monkeypatch.setattr(stack, "frame_dir", lambda world: Path("frames") / world)
    monkeypatch.setattr(stack, "JOINT", Path("joint"))
    monkeypatch.setattr(stack, "DEFAULTS", {"a": Path("a"), "b": Path("b")})
    monkeypatch.setattr(stack, "outer_eval", lambda: evaluation)
    monkeypatch.setattr(stack, "world_identity", lambda world: {"world": world, "rows": 1})
    monkeypatch.setattr(stack, "root_metadata", lambda deployment: np.zeros((N_ITEMS, 2), np.float32))
    monkeypatch.setattr(stack, "shipped_hits", dict)
    monkeypatch.setattr(stack, "ROOT", Path("stack"))
    monkeypatch.setattr(stack, "ROUNDS", 4)
    monkeypatch.setattr(stack, "ITERATIONS", 6)
    return tmp_path


# ------------------------------------------------------------------------------------- roots and names

def test_swap_and_add_resolution():
    roots = stack.resolve_roots(["cross=x/new", "noid=y"], ["z", "w/v"])
    defaults = stack.default_roots()
    assert roots == [defaults[0], Path("x/new"), defaults[2], defaults[3], Path("y"), Path("z"), Path("w/v")]
    assert stack.resolve_roots() == defaults


@pytest.mark.parametrize("swaps,adds", [(["bogus=x"], []), (["gram"], []), (["gram="], []), (["gram=x", "gram=y"], []),
                                        ([], ["/absolute/root"]), (["gram=x"], ["x"]), ([], ["same", "same"])])
def test_invalid_swap_or_add_is_rejected(swaps, adds):
    with pytest.raises(ValueError):
        stack.resolve_roots(swaps, adds)


def test_assemble_rejects_duplicates_and_keeps_order():
    assert stack.assemble([["p", "q"], ["r"]]) == [*S.FEATS, "p", "q", "r"]
    with pytest.raises(ValueError, match="duplicate feature names: \\['q'\\]"):
        stack.assemble([["p", "q"], ["q"]])
    with pytest.raises(ValueError, match="duplicate"):
        stack.assemble([[S.FEATS[0]]])


def test_frame_names_and_values(synthetic):
    frame = stack.Frame("s0", [Path("a"), Path("c")])
    assert frame.names == [*S.FEATS, "j0", "j1", "a0", "a1", "c0", "c1", "c2"]
    assert frame.label is not None and stack.Frame("test", [Path("a")]).label is None
    metadata = np.random.default_rng(0).uniform(1, 5, size=(N_ITEMS, 2)).astype(np.float32)
    rows = np.array([0, 5, 77, 1200])
    for count_fix in (False, True):
        base = W.apply_metadata(frame.X[rows], frame.item[rows], metadata)
        if count_fix:
            base = S.count_rescale(0.8)(base)
        expected = np.concatenate([base, *(np.asarray(array[rows]) for array in frame.arrays)], axis=1)
        assert np.array_equal(frame.values(rows, metadata, count_fix), expected)
    assert not np.array_equal(frame.values(rows, metadata, True), frame.values(rows, metadata, False))
    frame.validate()


def test_added_root_extends_the_default_columns(synthetic):
    base, added = stack.Frame("s0"), stack.Frame("s0", stack.resolve_roots([], ["c"]))
    metadata = np.random.default_rng(1).uniform(1, 5, size=(N_ITEMS, 2)).astype(np.float32)
    rows = np.arange(0, 2000, 7)
    assert added.names == [*base.names, "c0", "c1", "c2"]
    assert added.parts == [*base.parts, ["c0", "c1", "c2"]]
    for count_fix in (False, True):
        old, new = base.values(rows, metadata, count_fix), added.values(rows, metadata, count_fix)
        assert np.array_equal(new[:, :old.shape[1]], old)
        assert np.array_equal(new[:, old.shape[1]:], np.asarray(added.arrays[-1][rows]))


def test_swapped_root_replaces_its_columns_in_place(synthetic):
    frame = stack.Frame("s0", stack.resolve_roots(["a=c"]))
    assert frame.parts == [["j0", "j1"], ["c0", "c1", "c2"], ["b0"]]
    assert all(str(Path("a") / "s0") not in path for path in frame.digests)
    assert str(Path("c") / "s0" / "X.npy") in frame.digests


def test_root_validation_errors(synthetic):
    rows = USERS * PER_USER
    write_root(Path("short"), "s0", np.zeros((rows - 1, 1), np.float32), ["s0"])
    with pytest.raises(ValueError, match="shape"):
        stack.Frame("s0", [Path("short")])
    write_root(Path("wide"), "s0", np.zeros((rows, 2), np.float32), ["w0"])
    with pytest.raises(ValueError, match="shape"):
        stack.Frame("s0", [Path("wide")])
    write_root(Path("double"), "s0", np.zeros((rows, 1), np.float64), ["d0"])
    with pytest.raises(ValueError, match="float32"):
        stack.Frame("s0", [Path("double")])
    write_root(Path("clash"), "s0", np.zeros((rows, 1), np.float32), ["a0"])
    with pytest.raises(ValueError, match="duplicate feature names"):
        stack.Frame("s0", [Path("a"), Path("clash")])
    with pytest.raises(ValueError, match="duplicate feature names"):
        stack.Frame("s0", [Path("a"), Path("a")])
    (Path("a") / "s0" / "manifest.json").rename(Path("a") / "s0" / "moved.json")
    with pytest.raises(ValueError, match="manifest"):
        stack.Frame("s0", [Path("a")])
    with pytest.raises(ValueError, match="manifest"):
        stack.Frame("s0", [Path("nowhere")])


def test_root_must_match_its_recorded_digests(synthetic):
    rows = USERS * PER_USER
    values = np.ones((rows, 1), np.float32)
    write_root(Path("stale"), "s0", values, ["s0c"], sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256 recorded"):
        stack.Frame("s0", [Path("stale")])
    write_root(Path("edited"), "s0", values, ["e0"])
    np.save("edited/s0/X.npy", values * 2)
    with pytest.raises(ValueError, match="sha256 recorded"):
        stack.Frame("s0", [Path("edited")])
    write_root(Path("unrecorded"), "s0", values, ["u0"])
    manifest = json.loads(Path("unrecorded/s0/manifest.json").read_text())
    del manifest["sha256"]
    Path("unrecorded/s0/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="sha256 recorded"):
        stack.Frame("s0", [Path("unrecorded")])


def test_root_must_belong_to_the_candidates_and_world(synthetic):
    rows = USERS * PER_USER
    values = np.zeros((rows, 1), np.float32)
    key = str(Path("frames/s0/user.npy"))
    write_root(Path("other_users"), "s0", values, ["o0"], identity={"inputs": {key: "f" * 64}})
    with pytest.raises(ValueError, match="different candidate file"):
        stack.Frame("s0", [Path("other_users")])
    write_root(Path("other_world"), "s0", values, ["w0"], identity={"world": "s1"})
    with pytest.raises(ValueError, match="belongs to world s1"):
        stack.Frame("s0", [Path("other_world")])
    write_root(Path("other_identity"), "s0", values, ["i0"], identity={"world_identity": {"world": "s0", "rows": 2}})
    with pytest.raises(ValueError, match="different s0 world"):
        stack.Frame("s0", [Path("other_identity")])
    write_root(Path("matching"), "s0", values, ["m0"], identity={"world_identity": {"world": "s0", "rows": 1}})
    assert stack.Frame("s0", [Path("matching")]).names[-1] == "m0"


def test_legacy_root_without_candidate_binding_loads(synthetic):
    rows = USERS * PER_USER
    write_root(Path("legacy"), "s0", np.zeros((rows, 1), np.float32), ["l0"])
    manifest = json.loads(Path("legacy/s0/manifest.json").read_text())
    manifest["identity"] = {"inputs": {"/Users/someone/old/path/user.npy": "0" * 64}}
    Path("legacy/s0/manifest.json").write_text(json.dumps(manifest))
    assert stack.Frame("s0", [Path("legacy")]).names[-1] == "l0"


def test_nonfinite_root_values_are_rejected(synthetic):
    values = np.load("c/s0/X.npy")
    values[17, 1] = np.nan
    write_root(Path("c"), "s0", values, ROOT_NAMES["c"])
    with pytest.raises(ValueError, match="nonfinite"):
        stack.Frame("s0", [Path("c")]).validate()


def test_load_frames_requires_identical_columns_in_every_world(synthetic):
    frames, test = stack.load_frames(stack.resolve_roots([], ["c"]), False)
    assert [frame.world for frame in frames] == ["g1", "g2", "g3"] and test.world == "s0"
    rows = USERS * PER_USER
    write_root(Path("c"), "g2", np.zeros((rows, 3), np.float32), ["c0", "c1", "other"])
    with pytest.raises(ValueError, match="inconsistent world feature names"):
        stack.load_frames(stack.resolve_roots([], ["c"]), False)
    deployed, target = stack.load_frames(stack.resolve_roots([], ["c"]), True)
    assert [frame.world for frame in deployed] == ["s0", "s1", "s2"] and target.world == "test"


def test_changed_input_is_detected_after_loading(synthetic):
    frames, test = stack.load_frames(stack.default_roots(), False)
    stack.check_unchanged([*frames, test])
    np.save("frames/g1/label.npy", 1 - np.load("frames/g1/label.npy"))
    with pytest.raises(ValueError, match="inputs changed"):
        stack.check_unchanged([*frames, test])


class Sigmoid:
    """CatBoost-shaped model whose probability is a function of the first column, so chunking is observable."""

    def predict_proba(self, values, ntree_end, thread_count):
        p = 1 / (1 + np.exp(-values[:, 0].astype(np.float64)))
        return np.column_stack([1 - p, p])


def test_predict_is_chunked_and_bounded(synthetic, monkeypatch):
    frame, metadata = stack.Frame("s0"), np.zeros((N_ITEMS, 2), np.float32)
    direct = Sigmoid().predict_proba(frame.values(slice(None), metadata, True), 6, 1)[:, 1]
    monkeypatch.setattr(stack, "CHUNK", 1001)
    raw = stack.predict(Sigmoid(), frame, metadata, threads=1)
    assert raw.dtype == np.float64 and np.array_equal(raw, direct)
    assert np.array_equal(stack.predict(Sigmoid(), frame, metadata, 1500), direct[:1500])


def test_probability_check_rejects_invalid_predictions():
    stack.check_probabilities(np.array([0.0, 0.5, 1.0]), "x")
    for bad in ([0.2, np.nan], [1.2], [-0.1]):
        with pytest.raises(ValueError, match="invalid"):
            stack.check_probabilities(np.array(bad), "x")


# ------------------------------------------------------------------------------------- spec and resume

def test_spec_mismatch_raises(tmp_path):
    spec = {"label": "x", "roots": ["a"], "versions": {"xgboost": "1"}}
    stack.check_spec(tmp_path / "run", spec)
    stack.check_spec(tmp_path / "run", json.loads(json.dumps(spec)))
    with pytest.raises(ValueError, match="different run"):
        stack.check_spec(tmp_path / "run", {**spec, "roots": ["a", "b"]})
    with pytest.raises(ValueError, match="different run"):
        stack.check_spec(tmp_path / "run", {**spec, "versions": {"xgboost": "2"}})


def test_spec_binds_roots_worlds_and_input_digests(synthetic):
    catboost = SimpleNamespace(__version__="1.2")
    roots = stack.resolve_roots([], ["c"])
    frames, test = stack.load_frames(roots, False)
    metadata = stack.root_metadata(False)
    spec = stack.build_spec("t", False, roots, [*frames, test], metadata, catboost)
    assert spec["roots"] == ["a", "b", "c"] and spec["features"] == test.names and spec["parts"] == test.parts
    assert spec["worlds"] == {world: {"world": world, "rows": 1} for world in ("g1", "g2", "g3", "s0")}
    assert spec["inputs"][str(Path("c/g2/X.npy"))] == worlds.digest(Path("c/g2/X.npy"))
    assert spec["inputs"][str(Path("frames/g3/user.npy"))] == worlds.digest(Path("frames/g3/user.npy"))
    stack.check_spec(stack.run_dir("t", False), spec)
    assert stack.build_spec("t", False, roots, [*frames, test], metadata, catboost) == spec
    # a legitimately rebuilt feature file (new recorded hash) is a different run, not a resumable one
    write_root(Path("c"), "g2", np.zeros((USERS * PER_USER, 3), np.float32), ROOT_NAMES["c"])
    rebuilt, test = stack.load_frames(roots, False)
    with pytest.raises(ValueError, match="different run"):
        stack.check_spec(stack.run_dir("t", False), stack.build_spec("t", False, roots, [*rebuilt, test], metadata, catboost))
    base, base_test = stack.load_frames(stack.default_roots(), False)
    with pytest.raises(ValueError, match="different run"):
        stack.check_spec(stack.run_dir("t", False), stack.build_spec("t", False, stack.default_roots(), [*base, base_test],
                                                                     metadata, catboost))


def test_completed_xgboost_seed_is_verified_before_reuse(tmp_path):
    assert stack.completed_xgboost(tmp_path, 1) is None
    model, prediction = tmp_path / "seed1.ubj", tmp_path / "seed1_0.npy"
    model.write_bytes(b"model")
    np.save(prediction, np.linspace(0, 1, 8, dtype=np.float32))
    (tmp_path / "seed1.json").write_text(json.dumps({"sampling": [], "model_sha256": worlds.digest(model),
                                                     "prediction_sha256": worlds.digest(prediction)}))
    assert stack.completed_xgboost(tmp_path, 1) == prediction
    np.save(prediction, np.zeros(8, np.float32))
    with pytest.raises(ValueError, match="changed completed XGBoost seed 1"):
        stack.completed_xgboost(tmp_path, 1)
    np.save(prediction, np.linspace(0, 1, 8, dtype=np.float32))
    model.write_bytes(b"other model")
    with pytest.raises(ValueError, match="changed completed XGBoost seed 1"):
        stack.completed_xgboost(tmp_path, 1)
    model.unlink()
    with pytest.raises(ValueError, match="changed completed XGBoost seed 1"):
        stack.completed_xgboost(tmp_path, 1)


def test_catboost_receipt_is_verified_before_reuse(synthetic):
    directory = Path("cat")
    directory.mkdir()
    assert stack.saved_catboost(directory) is None
    model, prediction = directory / "model.cbm", directory / f"raw_it{stack.ITERATIONS}.npy"
    model.write_bytes(b"model")
    receipt = {"model_sha256": worlds.digest(model), "sampling": []}
    (directory / "fit.json").write_text(json.dumps(receipt))
    assert stack.saved_catboost(directory) == receipt
    np.save(prediction, np.full(4, 0.5))
    (directory / "fit.json").write_text(json.dumps({**receipt, "prediction_sha256": worlds.digest(prediction)}))
    assert "prediction_sha256" in stack.saved_catboost(directory)
    np.save(prediction, np.full(4, 0.6))
    with pytest.raises(ValueError, match="changed CatBoost prediction"):
        stack.saved_catboost(directory)
    np.save(prediction, np.full(4, 0.5))
    model.write_bytes(b"retrained")
    with pytest.raises(ValueError, match="changed fitted CatBoost model"):
        stack.saved_catboost(directory)


# ------------------------------------------------------------------------------------- finished runs, gates, promotion

def make_rows(extra: dict[str, tuple[int, int]]) -> dict[str, dict]:
    """Paired comparisons where `extra[key] = (even-user hits, odd-user hits)` are added on top of a common control."""
    rng = np.random.default_rng(0)
    den = np.full(N_USERS, 20)
    control = rng.integers(0, 3, N_USERS)
    even, odd = np.flatnonzero(np.arange(N_USERS) % 2 == 0), np.flatnonzero(np.arange(N_USERS) % 2 == 1)
    rows = {}
    for key in ("seed0", "seed1", "seed2", "bag", "mixture"):
        hits = control.copy()
        gain_even, gain_odd = extra.get(key, (0, 0))
        for users, gain in ((even, gain_even), (odd, gain_odd)):
            hits[users[:abs(gain)]] += int(np.sign(gain))
        rows[key] = B.compare(hits, control, den)
    return rows


def test_gate_thresholds():
    passing = {"bag": (20, 20), "seed1": (-10, 0), "mixture": (15, 15)}
    assert stack.gates(make_rows(passing)) == {"bag": True, "seeds": True, "parity": True, "mixture": True}
    assert stack.gates(make_rows({**passing, "bag": (20, 19)}))["bag"] is False
    assert stack.gates(make_rows({**passing, "seed2": (-6, -5)}))["seeds"] is False
    assert stack.gates(make_rows({**passing, "mixture": (15, 14)}))["mixture"] is False
    parity = stack.gates(make_rows({**passing, "bag": (60, -1)}))
    assert parity["bag"] and not parity["parity"]
    assert stack.gates(make_rows({**passing, "bag": (40, 0)}))["parity"] is True


def fabricate(label: str, deployment: bool, roots: tuple[str, ...] = ("a", "b"), gain: int = 0, mixture_shift: float = 0.0) -> Path:
    """A finished run on synthetic result files (no fitting): `gain` extra hits on both ends of the user range, twice over.
    Its spec is the real one for the synthetic worlds: input digests, world identities, root metadata."""
    directory = stack.run_dir(label, deployment)
    paths = [Path(root) for root in roots]
    frames, test = stack.load_frames(paths, deployment)
    stack.check_spec(directory, stack.build_spec(label, deployment, paths, [*frames, test], stack.root_metadata(deployment),
                                                 SimpleNamespace(__version__="1.2")))
    rng = np.random.default_rng(3)
    bag, cat = rng.random(8), rng.random(8)
    for name in stack.result_files(deployment):
        if not name.endswith("_hits.npy"):
            (directory / name).write_bytes(rng.bytes(16))
    np.save(directory / "raw_0.npy", bag)
    np.save(directory / f"raw_it{stack.ITERATIONS}.npy", cat)
    np.save(directory / f"{stack.mixture_name()}.npy", stack.mix(bag, cat) + mixture_shift)
    control, hits = np.random.default_rng(1).integers(0, 3, N_USERS), {}
    for name in () if deployment else (*stack.hit_names().values(), f"it{stack.ITERATIONS}"):
        vector = control.copy()
        vector[:gain] += 1
        vector[N_USERS - gain:] += 1
        np.save(directory / f"{name}_hits.npy", vector)
        hits[name] = int(vector.sum())
    stack.seal(directory, deployment, hits)
    return directory


def test_finished_run_is_integrity_checked(synthetic):
    with pytest.raises(ValueError, match="not finished"):
        stack.finished("t", False)
    directory = fabricate("t", False, gain=3)
    spec, completion = stack.finished("t", False)
    assert spec["label"] == "t" and set(completion["files"]) == set(stack.result_files(False))
    with pytest.raises(ValueError, match="not finished"):
        stack.finished("t", True)
    shutil.copytree(directory.parent, directory.parent.parent / "copy")
    with pytest.raises(ValueError, match="records another run"):
        stack.finished("copy", False)
    hits = directory / "bag_hits.npy"
    original = np.load(hits)
    np.save(hits, original + 1)
    with pytest.raises(ValueError, match="changed after completion: \\['bag_hits.npy'\\]"):
        stack.finished("t", False)
    np.save(hits, original)
    stack.finished("t", False)
    (directory / "model.cbm").unlink()
    with pytest.raises(ValueError, match="model.cbm"):
        stack.finished("t", False)


def test_run_with_changed_spec_is_not_finished(synthetic):
    directory = fabricate("t", False)
    spec = json.loads((directory / "spec.json").read_text())
    (directory / "spec.json").write_text(json.dumps({**spec, "roots": ["a", "b", "c"]}))
    with pytest.raises(ValueError, match="spec.json"):
        stack.finished("t", False)


def test_compare_writes_a_bound_report(synthetic):
    fabricate("control", False)
    fabricate("new", False, ("a", "b", "c"), gain=25)
    result = stack.compare("new", "control")
    assert result["promote"] is True and result["control_recipe"] is True
    assert result["passed"] == {"bag": True, "seeds": True, "parity": True, "mixture": True}
    assert result["comparison"]["bag"]["extra_hits"] == 50 and result["gates"] == stack.GATES
    assert result["bound"]["label"]["completion_sha256"] == worlds.digest(stack.run_dir("new", False) / "completion.json")
    assert result["bound"]["control"]["spec_sha256"] == worlds.digest(stack.run_dir("control", False) / "spec.json")
    assert json.loads((stack.run_dir("new", False) / "compare_control.json").read_text()) == result
    reverse = stack.comparison("control", "new")
    assert reverse["promote"] is False and not reverse["passed"]["bag"] and reverse["control_recipe"] is True


def test_compare_refuses_unfinished_changed_or_self_control(synthetic):
    fabricate("control", False)
    fabricate("new", False, ("a", "b", "c"), gain=25)
    with pytest.raises(ValueError, match="own control"):
        stack.compare("new", "new")
    with pytest.raises(ValueError, match="not finished"):
        stack.compare("new", "missing")
    hits = stack.run_dir("new", False) / "bag_hits.npy"
    np.save(hits, np.load(hits) + 1)
    with pytest.raises(ValueError, match="changed after completion"):
        stack.compare("new", "control")


def promoted(gain: int = 25, control_roots: tuple[str, ...] = ("a", "b")) -> None:
    fabricate("control", False, control_roots)
    fabricate("new", False, ("a", "b", "c"), gain=gain)
    stack.compare("new", "control")


def test_promotion_accepts_the_validated_roots(synthetic, capsys):
    promoted()
    report = stack.require_promotion("new", "control", [], ["c"])
    assert report["promotion"] == "ok" and report["roots"] == ["a", "b", "c"] and report["features"] == len(S.FEATS) + 2 + 6
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == report


def test_promotion_requires_a_comparison(synthetic):
    fabricate("control", False)
    fabricate("new", False, ("a", "b", "c"), gain=25)
    with pytest.raises(ValueError, match="run compare first"):
        stack.require_promotion("new", "control", [], ["c"])
    with pytest.raises(ValueError, match="not finished"):
        stack.require_promotion("absent", "control", [], ["c"])
    with pytest.raises(ValueError, match="not finished"):
        stack.require_promotion("new", "absent", [], ["c"])


def test_promotion_refuses_a_failed_comparison(synthetic):
    promoted(gain=5)
    with pytest.raises(ValueError, match="not promoted.*failed gates \\['bag', 'mixture'\\]"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_refuses_a_stale_comparison(synthetic):
    promoted()
    stack.require_promotion("new", "control", [], ["c"])
    fabricate("new", False, ("a", "b", "c"), gain=26)
    with pytest.raises(ValueError, match="stale comparison"):
        stack.require_promotion("new", "control", [], ["c"])
    stack.compare("new", "control")
    stack.require_promotion("new", "control", [], ["c"])
    fabricate("control", False, gain=1)
    with pytest.raises(ValueError, match="stale comparison"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_refuses_results_changed_after_completion(synthetic):
    promoted()
    hits = stack.run_dir("new", False) / "it6_cat50_hits.npy"
    np.save(hits, np.load(hits) + 1)
    with pytest.raises(ValueError, match="changed after completion"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_accepts_a_previously_promoted_nondefault_control(synthetic):
    promoted(control_roots=("a", "b", "c"))
    assert stack.require_promotion("new", "control", [], ["c"])["promotion"] == "ok"


def test_promotion_refuses_s0_features_rebuilt_after_validation(synthetic):
    promoted()
    rows = USERS * PER_USER
    write_root(Path("c"), "s0", np.ones((rows, 3), np.float32), ROOT_NAMES["c"])
    with pytest.raises(ValueError, match="s0 inputs changed since validation.*c/s0/X.npy"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_refuses_a_regenerated_s0_manifest(synthetic):
    promoted()
    path = Path("c/s0/manifest.json")
    manifest = json.loads(path.read_text())
    manifest["identity"]["builder"] = "regenerated with new code"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="s0 inputs changed since validation.*c/s0/manifest.json"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_refuses_a_changed_shared_s0_frame(synthetic):
    promoted()
    np.save("frames/s0/label.npy", 1 - np.load("frames/s0/label.npy"))
    with pytest.raises(ValueError, match="s0 inputs changed since validation.*frames/s0/label.npy"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_refuses_a_changed_s0_world(synthetic, monkeypatch):
    promoted()
    monkeypatch.setattr(stack, "world_identity", lambda world: {"world": world, "rows": 2})
    with pytest.raises(ValueError, match="s0 world identity changed"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_accepts_rebuilt_features_of_worlds_validation_never_scored(synthetic):
    promoted()
    write_root(Path("c"), "s1", np.ones((USERS * PER_USER, 3), np.float32), ROOT_NAMES["c"])
    assert stack.require_promotion("new", "control", [], ["c"])["promotion"] == "ok"


@pytest.mark.parametrize("change,message", [
    ("shared feature root", "different bytes in shared inputs.*a/g1/X.npy"),
    ("shared frame", "different bytes in shared inputs.*frames/g1/label.npy"),
    ("world identity", "different worlds or root metadata"),
    ("root metadata", "different worlds or root metadata")])
def test_comparison_refuses_runs_that_saw_different_shared_inputs(synthetic, monkeypatch, change, message):
    fabricate("control", False)
    if change == "shared feature root":
        write_root(Path("a"), "g1", np.zeros((USERS * PER_USER, 2), np.float32), ROOT_NAMES["a"])
    elif change == "shared frame":
        np.save("frames/g1/label.npy", 1 - np.load("frames/g1/label.npy"))
    elif change == "world identity":
        monkeypatch.setattr(stack, "world_identity", lambda world: {"world": world, "rows": 2})
    else:
        monkeypatch.setattr(stack, "root_metadata", lambda deployment: np.ones((N_ITEMS, 2), np.float32))
    fabricate("new", False, ("a", "b", "c"), gain=25)
    with pytest.raises(ValueError, match=message):
        stack.compare("new", "control")
    with pytest.raises(ValueError, match=message):
        stack.require_promotion("new", "control", [], ["c"])


@pytest.mark.parametrize("swaps,adds", [([], []), ([], ["z"]), (["a=c"], []), (["b=c"], [])])
def test_promotion_refuses_other_deployment_roots(synthetic, swaps, adds):
    promoted()
    with pytest.raises(ValueError, match="differ from the validated"):
        stack.require_promotion("new", "control", swaps, adds)


def test_promotion_refuses_deployment_features_that_differ_from_the_validated_ones(synthetic):
    promoted()
    rows = USERS * PER_USER
    write_root(Path("c"), "s1", np.zeros((rows, 3), np.float32), ["c0", "c1", "renamed"])
    with pytest.raises(ValueError, match="different feature columns"):
        stack.require_promotion("new", "control", [], ["c"])
    write_root(Path("c"), "s1", np.zeros((rows, 3), np.float32), ROOT_NAMES["c"])
    stack.require_promotion("new", "control", [], ["c"])
    shutil.rmtree("c/test")
    with pytest.raises(ValueError, match="needs X.npy and manifest.json"):
        stack.require_promotion("new", "control", [], ["c"])
    write_root(Path("c"), "test", np.zeros((rows - 1, 3), np.float32), ROOT_NAMES["c"])
    with pytest.raises(ValueError, match="shape"):
        stack.require_promotion("new", "control", [], ["c"])


def test_promotion_cli_reports_refusal(synthetic, monkeypatch, capsys):
    promoted(gain=5)
    monkeypatch.setattr(sys, "argv", ["stack", "require-promotion", "--label", "new", "--control", "control", "--add", "c"])
    with pytest.raises(SystemExit) as stopped:
        stack.main()
    assert stopped.value.code == 1
    refusal = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert refusal["promotion"] == "refused" and "not promoted" in refusal["reason"]


# ------------------------------------------------------------------------------------- export consumer

def test_export_needs_a_finished_deployment_run(synthetic, monkeypatch):
    monkeypatch.setattr(stack, "export_tables", lambda *args, **kwargs: pytest.fail("export must refuse before building tables"))
    with pytest.raises(ValueError, match="not finished"):
        stack.export("t")
    fabricate("t", True, mixture_shift=0.01)
    with pytest.raises(ValueError, match="differs from the bag and CatBoost"):
        stack.export("t")
    fabricate("u", True)
    np.save(stack.run_dir("u", True) / "raw_0.npy", np.zeros(8))
    with pytest.raises(ValueError, match="changed after completion"):
        stack.export("u")


def test_export_writes_both_csvs_for_a_finished_run(synthetic, monkeypatch):
    fabricate("t", True)
    tables = {unit: pd.DataFrame({"user_id": [1], "item_id": ["1 2"]}) for unit in stack.UNITS}
    monkeypatch.setattr(stack, "export_tables", lambda main: tables)
    monkeypatch.setattr(stack, "verify", lambda path, reference: {"path": str(path), "reference": str(reference)})
    reports = stack.export("t")
    assert [Path(report["path"]).name for report in reports] == ["t_rank111.csv", "t_rank411.csv"]
    assert Path("submissions/t_rank111.csv").read_bytes() == stack.csv_bytes(tables[1])


def test_export_validates_without_historical_reference(tmp_path, monkeypatch):
    from src import context_export
    from src import validate_submission as validator

    users = np.array([2, 0, 1])
    train = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [0, 1, 2], "rating": [5, 4, 3], "timestamp": [1, 2, 3]})
    for module in (context_export, validator):
        monkeypatch.setattr(module, "load_test_users", lambda: users)
        monkeypatch.setattr(module, "load_train", lambda: train)
    table = pd.DataFrame({"user_id": [0, 1, 2], "item_id": [" ".join(map(str, range(3, 23)))] * 3})
    path = tmp_path / "submission.csv"
    table.to_csv(path, index=False)
    report = context_export.verify(path)
    assert report["rows"] == 3
    assert report["seen_interactions"] == 0
    assert "mean_top20_overlap" not in report

    table.loc[0, "item_id"] = " ".join(map(str, range(20)))
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        context_export.verify(path)

    table.loc[0, "item_id"] = " ".join(map(str, range(3, 22)))
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        context_export.verify(path)

    table.loc[0, "item_id"] = table.loc[1, "item_id"]
    table.loc[2, "user_id"] = 3
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        context_export.verify(path)


def test_write_csv_refuses_to_overwrite_different_bytes(tmp_path):
    table = pd.DataFrame({"user_id": [1, 2], "item_id": ["3 4", "5 6"]})
    path = tmp_path / "out.csv"
    digest = stack.write_csv(table, path)
    assert digest == hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    assert stack.write_csv(table, path) == digest
    with pytest.raises(ValueError, match="refusing"):
        stack.write_csv(table.assign(item_id=["3 4", "5 7"]), path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


# ------------------------------------------------------------------------------------- real data, training-free

@real
def test_default_columns_equal_the_shipped_manifest():
    expected = json.loads((stack.MODELS / "deployment/manifest.json").read_text())["features"]
    assert len(expected) == 101
    assert stack.assemble(stack.parts_of("s0", stack.default_roots())) == expected


@pytest.mark.skipif(not (SHIPPED_MIXTURE.exists() and stack.SUBMISSIONS[4].exists()), reason="shipped mixture or submission absent")
def test_export_reproduces_submission_41(tmp_path):
    table = stack.export_tables(np.load(SHIPPED_MIXTURE), units=(4,))[4]
    path = tmp_path / "out.csv"
    assert stack.write_csv(table, path) == hashlib.sha256(stack.SUBMISSIONS[4].read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------- fits (RUN_TRAINING_TESTS=1, server only)

@training
def test_xgboost_stage_is_idempotent(synthetic, monkeypatch):
    frames = [stack.Frame(world, [Path("a")]) for world in ("g1", "g2", "g3")]
    test, metadata = stack.Frame("s0", [Path("a")]), np.zeros((N_ITEMS, 2), np.float32)
    directory = Path("run")
    prediction = stack.fit_xgboost(directory, 1, frames, test, metadata, 1)
    raw = np.load(prediction)
    assert raw.dtype == np.float32 and raw.shape == (len(test),) and 0 <= raw.min() and raw.max() <= 1
    booster = xgb.Booster()
    booster.load_model(str(directory / "seed1.ubj"))
    assert np.array_equal(stack.predict(booster, test, metadata), raw)
    receipt = json.loads((directory / "seed1.json").read_text())
    assert [row["world"] for row in receipt["sampling"]] == ["g1", "g2", "g3"]

    def boom(*args, **kwargs):
        raise AssertionError("a finished seed must not be refit")

    monkeypatch.setattr(stack.xgb, "train", boom)
    assert stack.fit_xgboost(directory, 1, frames, test, metadata, 1) == prediction
    np.save(prediction, raw * 0.5)
    with pytest.raises(ValueError, match="changed completed XGBoost seed"):
        stack.fit_xgboost(directory, 1, frames, test, metadata, 1)


@training
@pytest.mark.parametrize("deployment", [False, True])
def test_fit_end_to_end(synthetic, monkeypatch, deployment):
    pytest.importorskip("catboost")
    directory = stack.fit("t", deployment, [], ["c"], 2)
    assert all((directory / name).exists() for name in ("spec.json", "completion.json", *stack.result_files(deployment)))
    spec, completion = stack.finished("t", deployment)
    assert spec["mode"] == ("deployment" if deployment else "validation") and spec["roots"] == ["a", "b", "c"]
    assert spec["features"] == stack.Frame("s0", stack.resolve_roots([], ["c"])).names
    bag, cat, mixture = (np.load(directory / name) for name in ("raw_0.npy", "raw_it6.npy", "it6_cat50.npy"))
    assert np.array_equal(mixture, 0.5 * bag + 0.5 * cat)
    if deployment:
        assert completion["hits"] == {} and not list(directory.glob("*_hits.npy"))
    else:
        hits = np.load(directory / "it6_cat50_hits.npy")
        assert hits.shape == (N_USERS,) and completion["hits"]["it6_cat50"] == int(hits.sum())
        assert set(completion["hits"]) == {"seed0", "seed1", "seed2", "bag", "it6", "it6_cat50"}

    def boom(*args, **kwargs):
        raise AssertionError("a finished stage must not be refit")

    monkeypatch.setattr(stack.xgb, "train", boom)
    assert stack.fit("t", deployment, [], ["c"], 2) == directory
    with pytest.raises(ValueError, match="different run"):
        stack.fit("t", deployment, [], [], 2)


@training
def test_fit_rejects_inconsistent_names_and_bad_label(synthetic):
    pytest.importorskip("catboost")
    with pytest.raises(ValueError, match="identifier"):
        stack.fit("not a label", False, [], [], 1)
    write_root(Path("c"), "g2", np.zeros((USERS * PER_USER, 1), np.float32), ["other"])
    with pytest.raises(ValueError, match="inconsistent world feature names"):
        stack.fit("u", False, [], ["c"], 1)
