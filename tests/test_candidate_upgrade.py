from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from src import rerank as R
from src import train
from src.gpu import ordering
from src.gpu.candidate_frames import Frame, neighbor_candidates, save_array
from src.gpu.candidate_models import fit_epochs, save_base
from src.gpu.candidate_upgrade import filter_reviews, table_hits


def components():
    seen = sp.csr_matrix(([1., 1.], ([0, 1], [0, 1])), shape=(2, 6))
    history = SimpleNamespace(items=[np.array([0]), np.array([1])], ratings=[np.array([5.]), np.array([4.])])
    def scores(users):
        values = np.broadcast_to(np.arange(6, dtype=np.float32), (len(users), 6)).copy()
        result = {name: values.copy() for name in (*R.EXPERTS, "minilm", "blend", "attn_std")}
        for row, user in enumerate(users):
            result["blend"][row, history.items[user]] = -np.inf
        return result
    comp = SimpleNamespace(X=seen, hist=history, extra={}, zscores=scores,
                           bge_emb=np.ones((6, 2), np.float32), ease=SimpleNamespace(B=np.ones((6, 6))))
    stats = {name: np.arange(6, dtype=np.float32) for name in
             ("item_logpop", "item_mean_rating", "meta_avg_rating", "meta_log_nrating", "price", "logprice")}
    stats.update({name: np.arange(6) for name in ("store", "leaf", "cat3")})
    return comp, stats


def test_expanded_candidates_keep_base_remove_seen_and_compute_new_features():
    comp, stats = components()
    original = R.candidate_frame(comp, stats, np.arange(2), 1)
    expanded = R.candidate_frame(comp, stats, np.arange(2), 1,
        proposals={"noid": np.array([[0, 3, 3], [1, 2, -1]]), "order": np.array([[2, -1], [4, -1]])})
    assert set(zip(original.user, original.item)) <= set(zip(expanded.user, expanded.item))
    assert list(expanded.loc[expanded.user == 0, "item"]) == [2, 3, 5]
    assert list(expanded.loc[expanded.user == 1, "item"]) == [2, 4, 5]
    new = expanded[(expanded.user == 0) & (expanded.item == 3)].iloc[0]
    assert new.z_attn == 3 and new.bge_max == 2
    assert new.candidate_from_noid == 1 and new.candidate_from_order == 0 and new.candidate_new == 1
    assert not expanded.duplicated(["user", "item"]).any()
    empty = R.candidate_frame(comp, stats, np.arange(2), 1, proposals={"noid": np.empty((2, 0), dtype=int)})
    assert list(zip(empty.user, empty.item)) == list(zip(original.user, original.item))


@pytest.mark.parametrize("values", [np.array([[6], [2]]), np.array([[-2], [2]]), np.ones((1, 2), dtype=int), np.ones((2, 2))])
def test_invalid_proposals_rejected(values):
    comp, stats = components()
    with pytest.raises(ValueError):
        R.candidate_frame(comp, stats, np.arange(2), 1, proposals={"noid": values})


def test_ordering_candidates_ignore_hidden_review_positions(tmp_path):
    users = np.array([1, 0, 2], dtype=np.int32)
    items = np.array([1, 0, 2], dtype=np.int32)
    observed = pd.DataFrame({"user_id": users, "item_id": items})
    source = tmp_path / "raw.jsonl"
    source.write_text("\n".join(json.dumps({"user_id": u, "item_id": i, "text": "visible"})
                                for u, i in [(2, 5), (1, 1), (0, 4), (0, 0), (2, 2)]) + "\n")
    target = tmp_path / "filtered.jsonl"
    filter_reviews(source, target, observed)
    first = target.read_bytes()
    source.write_text("\n".join(json.dumps({"user_id": u, "item_id": i, "text": text}) for u, i, text in
                               [(1, 1, "visible"), (0, 0, "visible"), (2, 3, "changed hidden"), (2, 2, "visible")]) + "\n")
    filter_reviews(source, target, observed)
    assert target.read_bytes() == first
    matrix = sp.csr_matrix((np.ones(3), (users, items)), shape=(3, 6))
    a = ordering.make_index(np.array([2, 1, 0, 0, 2]), np.array([5, 1, 4, 0, 2]), users, items, "observed", 3, 3, 6)
    b = ordering.make_index(users, items, users, items, "observed", 3, 3, 6)
    top = neighbor_candidates(a, matrix, k=3, radius=2)
    np.testing.assert_array_equal(top, neighbor_candidates(b, matrix, k=3, radius=2))
    assert top[1].tolist() == [0, 2, -1]
    assert top[0].tolist() == [1, 2, -1]
    np.testing.assert_array_equal(ordering.feature_values(a, np.array([0, 1]), np.array([2, 0])),
                                  ordering.feature_values(b, np.array([0, 1]), np.array([2, 0])))


def step(model, opt, history, users, rng, cfg, device):
    x = torch.tensor(rng.normal(size=(len(users), 3)), dtype=torch.float32, device=device)
    target = x.sum(1, keepdim=True)
    opt.zero_grad()
    loss = (model(x) - target).square().mean()
    loss.backward()
    opt.step()
    return float(loss.detach())


def test_checkpoint_resume_preserves_optimizer_rng_and_output(tmp_path):
    cfg = {"seed": 7, "lr": .01, "wd": .01, "views": 2, "batch": 3}
    identity = {"world": "observed-fixture", "cfg": cfg, "epochs": 3}
    def model():
        torch.manual_seed(7)
        return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
    uninterrupted = model()
    fit_epochs(uninterrupted, None, step, cfg, 3, tmp_path / "continuous.pt", identity, np.arange(7))
    initial = model()
    path = tmp_path / "resume.pt"
    fit_epochs(initial, None, step, cfg, 3, path, identity, np.arange(7), stop_after=1)
    path.replace(path.with_suffix(".previous.pt"))
    restored = model()
    assert fit_epochs(restored, None, step, cfg, 3, path, identity, np.arange(7)) == 3
    for key, value in uninterrupted.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(ValueError):
        fit_epochs(restored, None, step, cfg, 3, path, {**identity, "world": "different"}, np.arange(7))


def test_compact_checkpoint_reconstructs_exact_scores_and_rejects_changed_buffers(tmp_path, monkeypatch):
    np.save(tmp_path / "item_fixture.npy", np.arange(24, dtype=np.float32).reshape(6, 4))
    monkeypatch.setattr(train, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(train, "N_ITEMS", 6)
    cfg = {"d": 8, "layers": 1, "heads": 2, "dropout": 0., "pooling": "attention", "meta": "fixture",
           "cats": False, "use_rating": True, "max_len": 8}
    model = train.build_model(cfg).eval()
    path = tmp_path / "model.pt"
    save_base(path, model, cfg, 1)
    loaded, _ = train.load_checkpoint(path, torch.device("cpu"))
    items, ratings = torch.tensor([[0, 1]]), torch.tensor([[5, 4]])
    torch.testing.assert_close(model(items, ratings), loaded(items, ratings), rtol=0, atol=0)
    np.save(tmp_path / "item_fixture.npy", np.zeros((6, 4), np.float32))
    with pytest.raises(ValueError):
        train.load_checkpoint(path, torch.device("cpu"))


def test_frame_modes_select_matching_candidate_rows_and_metadata(tmp_path, monkeypatch):
    from src.gpu import candidate_frames as F
    monkeypatch.setattr(F.S, "fpath", lambda world: tmp_path)
    base = np.ones((5, len(F.S.FEATS)), np.float32)
    arrays = {"X": base, "user": np.zeros(5, np.int32), "item": np.arange(1, 6, dtype=np.int32),
              "flags": np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 1], [0, 1, 0, 0, 1],
                                 [0, 0, 1, 0, 1], [0, 0, 0, 1, 1]], np.float32),
              "label": np.array([0, 1, 0, 1, 0], np.float32), "metadata": np.tile([3., 7.], (6, 1)),
              "extra": np.arange(5, dtype=np.float32)[:, None], "ordering_observed": np.full((5, 5), 2, np.float32),
              "ordering_shuffled": np.full((5, 5), 9, np.float32), "rt": np.ones((5, 2), np.float32)}
    for name, values in arrays.items():
        save_array(tmp_path / f"{name}.npy", values)
    (tmp_path / "names.json").write_text(json.dumps(["expert_fixture"]))
    actual = Frame("s0", "union")
    shuffled = Frame("s0", "union", "shuffled")
    removed = Frame("s0", "union", "none")
    assert actual.item.tolist() == [1, 2, 3, 4]
    assert shuffled.item.tolist() == [1, 2, 3, 5]
    assert removed.item.tolist() == [1, 2, 3]
    values = actual.values(slice(None), np.zeros((6, 2)), False)
    assert values[:, actual.names.index("meta_avg_rating")].tolist() == [3.] * 4
    assert values[:, actual.names.index("candidate_from_order")].tolist() == [0., 0., 0., 1.]
    assert np.all(shuffled.values(slice(None), None, False)[:, -5:] == 9)
    assert "order_nearest" not in removed.names
    assert np.all(removed.values(slice(None), None, False)[:, removed.names.index("candidate_from_order")] == 0)


def test_full_truth_denominator_and_invalid_export_rows(tmp_path, monkeypatch):
    from src.gpu import candidate_upgrade as U
    monkeypatch.setattr(U, "N_USERS", 2)
    monkeypatch.setattr(U, "N_ITEMS", 50)
    path = tmp_path / "top.csv"
    pd.DataFrame({"user_id": [0, 1], "item_id": [" ".join(map(str, range(20))), " ".join(map(str, range(20, 40)))]}).to_csv(path, index=False)
    truth = pd.DataFrame({"user_id": [0, 0, 1], "item_id": [3, 45, 25]})
    hits, _ = table_hits(path, truth)
    assert hits.tolist() == [1, 1]
    pd.DataFrame({"user_id": [0, 0], "item_id": ["1", "2"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        table_hits(path, truth)


def test_reranker_rejects_changed_candidate_identity_before_training(tmp_path, monkeypatch):
    from src.gpu import candidate_upgrade as U
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(U, "ALL_WORLDS", ("s0",))
    monkeypatch.setattr(U.S, "fpath", lambda world: tmp_path / "frame")
    monkeypatch.setattr(U.worlds, "verify", lambda world: {"observed": "locked"})
    directory = tmp_path / "frame"
    directory.mkdir()
    save_array(directory / "item.npy", np.array([1, 2]))
    checksum = U.worlds.digest(directory / "item.npy")
    (directory / "complete.json").write_text(json.dumps(
        {"world_identity": {"observed": "locked"}, "files": {"item.npy": checksum}}))
    save_array(directory / "item.npy", np.array([2, 1]))
    with pytest.raises(ValueError):
        U.fit_arm("base", "observed", [0], 1)


def test_finished_cache_cleanup_is_repeatable_and_preserves_results(tmp_path):
    import hashlib

    from src.gpu.candidate_upgrade import cleanup_case
    root = tmp_path / "experiment"
    case = root / "cases/dev"
    case.mkdir(parents=True)
    scratch = tmp_path / ("cf-candidate-" + hashlib.sha256(str(root).encode()).hexdigest()[:12]) / "dev"
    (scratch / "runs").mkdir(parents=True)
    (case / "runs").symlink_to(scratch / "runs")
    (case / "raw.npy").write_bytes(b"cache")
    (case / "submission.csv").write_text("preserve")
    cleanup_case(root, case, {"raw.npy": "recorded-before-cleanup"})
    cleanup_case(root, case, {"raw.npy": "recorded-before-cleanup"})
    assert not scratch.exists() and not (case / "raw.npy").exists()
    assert (case / "submission.csv").read_text() == "preserve"


def test_isolated_world_initialization_needs_no_historical_run_modules(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from src.gpu.candidate_upgrade import record
    shutil.copytree(Path(__file__).resolve().parents[1] / "src", tmp_path / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    data = tmp_path / "data"
    data.mkdir()
    observed = pd.DataFrame({"user_id": [0, 0, 0, 1, 1, 1], "item_id": [0, 1, 2, 1, 3, 4],
                             "rating": [5] * 6, "timestamp": np.arange(6)})
    observed.to_csv(data / "train.csv", index=False)
    raw = tmp_path / "reviews.jsonl"
    raw.write_text("".join(json.dumps({"user_id": int(u), "item_id": int(i)}) + "\n"
                           for u, i in zip(observed.user_id, observed.item_id)))
    review = filter_reviews(raw, data / "train_reviews.jsonl", observed)
    record(tmp_path / "ordering.lock.json", review)
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "REC_DATA_DIR": str(data),
           "REC_WORLD_LOCK": str(tmp_path / "worlds.lock.json"),
           "REC_ORDERING_LOCK": str(tmp_path / "ordering.lock.json"), "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-m", "src.gpu.candidate_upgrade", "worker-init", "--root", str(tmp_path)],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    locked = json.loads((tmp_path / "worlds.lock.json").read_text())
    assert locked["test"]["observed_rows"] == 6 and locked["s3"]["heldout_rows"] == 2


def test_review_aggregation_creates_new_world_and_excludes_hidden(tmp_path, monkeypatch):
    from src import boost_split as BS
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(BS.R, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(BS, "N_ITEMS", 4)
    np.savez(tmp_path / "review_minilm.npz", user=np.array([0, 1, 2]), item=np.array([1, 1, 2]),
             emb=np.array([[2., 4.], [4., 8.], [99., 99.]], np.float32))
    observed = pd.DataFrame({"user_id": [0, 1], "item_id": [1, 1]})
    path = BS.review_agg(17, observed)
    np.testing.assert_array_equal(np.load(path), np.array([[0., 0.], [3., 6.], [0., 0.], [0., 0.]]))
    assert not path.with_suffix(".partial.npy").exists()
