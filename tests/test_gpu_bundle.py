import gzip
import hashlib
import shutil
from pathlib import Path

import pytest

from src.gpu import bundle


def _content(size: int) -> bytes:
    return bytes((i * 31 + i // 251) % 256 for i in range(size))


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(bundle, "BLOCK", 1000)


def test_gzip_round_trip_over_many_blocks_preserves_bytes_and_hash(tmp_path, small_blocks):
    source = tmp_path / "x.bin"
    source.write_bytes(_content(7321))
    gz_bytes = bundle.gzip_file(source, tmp_path / "out" / "x.bin.gz")
    assert gz_bytes == (tmp_path / "out" / "x.bin.gz").stat().st_size
    sha, size = bundle.gunzip_file(tmp_path / "out" / "x.bin.gz", tmp_path / "back.bin")
    assert (tmp_path / "back.bin").read_bytes() == source.read_bytes()
    assert (sha, size) == (hashlib.sha256(source.read_bytes()).hexdigest(), 7321) == (bundle.digest(source), source.stat().st_size)


def test_gzip_stream_is_reproducible_and_standard(tmp_path):
    source = tmp_path / "x.bin"
    source.write_bytes(_content(5000))
    bundle.gzip_file(source, tmp_path / "a.gz")
    bundle.gzip_file(source, tmp_path / "b.gz")
    assert (tmp_path / "a.gz").read_bytes() == (tmp_path / "b.gz").read_bytes()
    assert gzip.decompress((tmp_path / "a.gz").read_bytes()) == source.read_bytes()


def test_asset_names_are_reversible_and_reject_double_underscores():
    for paths in bundle.GROUPS.values():
        for path in paths:
            name = bundle.asset_name(path)
            assert "/" not in name and name.endswith(".gz")
            assert bundle.asset_path(name) == path
    assert bundle.asset_name(Path("runs/sim_v1/inner1/X.npy")) == "runs__sim_v1__inner1__X.npy.gz"
    for bad in (Path("runs/a__b/X.npy"), Path("runs/_a/X.npy"), Path("runs/a_/X.npy"), Path("/abs/X.npy")):
        with pytest.raises(ValueError):
            bundle.asset_name(bad)
    with pytest.raises(ValueError):
        bundle.asset_path("runs__X.npy")


@pytest.fixture
def lock(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "LOCK", tmp_path / "locks" / "stack.lock.json")
    return bundle.LOCK


def test_lock_merge_keeps_other_groups_and_paths(lock):
    assert bundle.read_lock() == {}
    bundle.write_lock(bundle.merge_lock(bundle.read_lock(), "gram", Path("a/x.npy"), {"sha256": "1", "bytes": 1}))
    bundle.write_lock(bundle.merge_lock(bundle.read_lock(), "stack", Path("b/y.npy"), {"sha256": "2", "bytes": 2}))
    bundle.write_lock(bundle.merge_lock(bundle.read_lock(), "gram", Path("a/z.npy"), {"sha256": "3", "bytes": 3}))
    bundle.write_lock(bundle.merge_lock(bundle.read_lock(), "gram", Path("a/x.npy"), {"sha256": "4", "bytes": 4}))
    saved = bundle.read_lock()
    assert saved["stack"] == {"b/y.npy": {"sha256": "2", "bytes": 2}}
    assert saved["gram"] == {"a/x.npy": {"sha256": "4", "bytes": 4}, "a/z.npy": {"sha256": "3", "bytes": 3}}
    assert not list(lock.parent.glob("*.partial"))


def test_skip_decision_matrix():
    entry = {"sha256": "abc", "bytes": 3}
    assert bundle.can_skip(entry, "abc", "a.gz", {"a.gz"})
    assert not bundle.can_skip(entry, "abc", "a.gz", set())
    assert not bundle.can_skip(None, "abc", "a.gz", {"a.gz"})
    assert not bundle.can_skip(entry, "abd", "a.gz", {"a.gz"})


def test_gh_failure_surfaces_stderr(monkeypatch):
    class Failed:
        returncode, stdout, stderr = 4, "", "HTTP 401 bad credentials\n"

    monkeypatch.setattr(bundle.subprocess, "run", lambda *args, **kwargs: Failed())
    with pytest.raises(ValueError, match="exit code 4: HTTP 401 bad credentials"):
        bundle.upload(Path("x.gz"))
    with pytest.raises(ValueError, match="HTTP 401 bad credentials"):
        bundle.release_assets()


def test_pack_uploads_only_changed_files_and_locks_after_each(tmp_path, monkeypatch, lock):
    monkeypatch.chdir(tmp_path)
    files = [Path("d/a.bin"), Path("d/b.bin")]
    for index, path in enumerate(files):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(_content(3000 + index))
    monkeypatch.setitem(bundle.GROUPS, "tiny", files)
    uploaded, assets = [], set()

    def upload(path):
        assert path.is_file()
        uploaded.append(path.name)
        if len(uploaded) == 2:
            raise ValueError("interrupted")
        assets.add(path.name)

    monkeypatch.setattr(bundle, "release_assets", lambda: set(assets))
    monkeypatch.setattr(bundle, "upload", upload)
    with pytest.raises(ValueError, match="interrupted"):
        bundle.pack("tiny")
    assert list(bundle.read_lock()["tiny"]) == ["d/a.bin"]
    assert bundle.read_lock()["tiny"]["d/a.bin"] == {"sha256": bundle.digest(files[0]), "bytes": 3000}

    uploaded.clear()
    monkeypatch.setattr(bundle, "upload", lambda path: (uploaded.append(path.name), assets.add(path.name)))
    assert bundle.pack("tiny") == 2
    assert uploaded == ["d__b.bin.gz"]
    assert sorted(bundle.read_lock()["tiny"]) == ["d/a.bin", "d/b.bin"]
    assert not list(bundle.BUNDLES.glob("*.gz"))


def test_pack_rejects_a_missing_source_before_any_upload(tmp_path, monkeypatch, lock):
    monkeypatch.chdir(tmp_path)
    Path("present.bin").write_bytes(b"x")
    monkeypatch.setitem(bundle.GROUPS, "tiny", [Path("present.bin"), Path("absent.bin")])
    monkeypatch.setattr(bundle, "release_assets", lambda: pytest.fail("touched the release"))
    with pytest.raises(ValueError, match="1 tiny source files are missing"):
        bundle.pack("tiny")


@pytest.fixture
def served(tmp_path, monkeypatch, small_blocks):
    """A fetch-side checkout: lock built from 'server-side' originals, downloads replaced by a local copy of their gzip."""
    release = tmp_path / "release"
    release.mkdir()
    originals = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bundle, "LOCK", tmp_path / "stack.lock.json")
    monkeypatch.setitem(bundle.GROUPS, "tiny", [Path("d/a.bin"), Path("d/e/b.bin")])
    for path in (Path("d/a.bin"), Path("d/e/b.bin")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_content(4000 + len(path.name)))
        originals[path] = path.read_bytes()
        bundle.gzip_file(path, release / bundle.asset_name(path))
        bundle.write_lock(bundle.merge_lock(bundle.read_lock(), "tiny", path, {"sha256": bundle.digest(path), "bytes": path.stat().st_size}))
        path.unlink()

    def download(asset, directory):
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy(release / asset, directory / asset)

    monkeypatch.setattr(bundle, "download", download)
    return originals, release


def test_fetch_restores_files_and_skips_intact_ones(served, capsys):
    originals, _ = served
    assert bundle.fetch("tiny") == 2
    assert {path: path.read_bytes() for path in originals} == originals
    assert bundle.verify("tiny") == 2
    assert not list(bundle.BUNDLES.glob("*.gz")) and not list(Path("d").rglob("*.partial"))
    capsys.readouterr()
    bundle.fetch("tiny")
    assert '"skipped": true' in capsys.readouterr().out


def test_fetch_replaces_a_corrupted_target_and_verify_flags_it(served):
    originals, _ = served
    bundle.fetch("tiny")
    victim = Path("d/a.bin")
    victim.write_bytes(originals[victim][:-1] + bytes([originals[victim][-1] ^ 0xFF]))
    with pytest.raises(ValueError, match=r"1 tiny files differ from .*\['d/a.bin'\]"):
        bundle.verify("tiny")
    bundle.fetch("tiny")
    assert victim.read_bytes() == originals[victim]


def test_fetch_rejects_a_corrupted_download_and_keeps_no_target(served):
    originals, release = served
    asset = release / bundle.asset_name(Path("d/a.bin"))
    asset.write_bytes(gzip.compress(originals[Path("d/a.bin")][:-1] + bytes([originals[Path("d/a.bin")][-1] ^ 0xFF]), compresslevel=1))
    with pytest.raises(ValueError, match="extracted to 4005 bytes"):
        bundle.fetch("tiny")
    assert not Path("d/a.bin").exists() and not list(Path("d").rglob("*.partial"))


def test_verify_names_count_and_first_three_offenders(served):
    with pytest.raises(ValueError, match=r"2 tiny files differ from .*\['d/a.bin', 'd/e/b.bin'\]"):
        bundle.verify("tiny")

@pytest.mark.parametrize("command", [bundle.fetch, bundle.verify])
@pytest.mark.parametrize("change", ["missing", "extra", "empty"])
def test_incomplete_lock_is_rejected_before_fetching(served, monkeypatch, command, change):
    lock = bundle.read_lock()
    if change == "missing":
        del lock["tiny"]["d/e/b.bin"]
    elif change == "extra":
        lock["tiny"]["../unexpected.bin"] = lock["tiny"]["d/a.bin"]
    else:
        lock["tiny"] = {}
    bundle.write_lock(lock)
    monkeypatch.setattr(bundle, "download", lambda *args: pytest.fail("incomplete lock started downloading"))
    with pytest.raises(ValueError, match="incomplete tiny lock"):
        command("tiny")



@pytest.mark.parametrize("present", [0, 1, 2])
def test_selected_group_works_with_unfetched_optional_inputs(served, monkeypatch, present):
    originals, _ = served
    paths = [Path("optional/a.bin"), Path("optional/b.bin")]
    payload = b"optional input"
    monkeypatch.setitem(bundle.GROUPS, "optional", paths)
    lock = bundle.read_lock()
    lock["optional"] = {
        str(path): {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)} for path in paths
    }
    bundle.write_lock(lock)
    for path in paths[:present]:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(payload)

    assert bundle.fetch("tiny") == 2
    assert bundle.verify("tiny") == 2
    assert {path: path.read_bytes() for path in originals} == originals
    if present < len(paths):
        with pytest.raises(ValueError, match=f"{len(paths) - present} optional files differ"):
            bundle.verify("optional")
    else:
        assert bundle.verify("optional") == 2


def test_frame_table_equals_sim_deploy_fpath():
    try:
        from src import sim_deploy
    except (ImportError, OSError):
        pytest.skip("xgboost cannot be imported")
    assert set(bundle.FRAMES) == {"g1", "g2", "g3", "s0", "s1", "s2", "test"}
    for world, frame in bundle.FRAMES.items():
        assert sim_deploy.fpath(world) == frame


def test_stack_group_layout():
    stack = bundle.GROUPS["stack"]
    assert len(stack) == len(set(stack))
    assert sum(path.name == "label.npy" for path in stack) == 6
    assert sum(path == Path("runs/attn2_v1/frames/test/X.npy") for path in stack) == 1
    assert Path("runs/attn2_v1/frames/test/label.npy") not in stack
    assert len(bundle.GROUPS["gram"]) == 8
