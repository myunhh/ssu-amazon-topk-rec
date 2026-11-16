import hashlib
import json

import pytest

from src.gpu import inputs


@pytest.fixture
def tree(tmp_path, monkeypatch):
    fashion = tmp_path / "fashion"
    (fashion / "images").mkdir(parents=True)
    records = []
    for item, status in enumerate(["ok", "ok", "missing", "ok"]):
        content = f"image {item}".encode()
        if status == "ok":
            (fashion / "images" / f"{item}.image").write_bytes(content)
        records.append({"item": item, "status": status, "sha256": hashlib.sha256(content).hexdigest()})
    manifest = fashion / "images_manifest.json"
    manifest.write_text(json.dumps({"items": records}))
    model = fashion / "model"
    (model / ".cache/huggingface/download").mkdir(parents=True)
    for name in ("open_clip_model.safetensors", "open_clip_config.json"):
        (model / name).write_bytes(name.encode())
        (model / ".cache/huggingface/download" / f"{name}.metadata").write_text("revision")
    monkeypatch.setattr(inputs, "FASHION", fashion)
    monkeypatch.setattr(inputs, "MODEL", model)
    monkeypatch.setattr(inputs, "IMAGES_MANIFEST", manifest)
    monkeypatch.setattr(inputs, "LOCK", tmp_path / "inputs.lock.json")
    return fashion


def test_images_lock_holds_only_the_manifest_and_model_files(tree):
    assert inputs.lock("images") == 5
    assert len(json.loads(inputs.LOCK.read_text())["images"]) == 5
    assert inputs.verify("images") == 5 + 3


def test_images_verify_rejects_a_modified_image(tree):
    inputs.lock("images")
    (tree / "images" / "1.image").write_bytes(b"image 9")
    with pytest.raises(ValueError, match="1 images differ"):
        inputs.verify("images")


def test_images_verify_rejects_a_missing_image(tree):
    inputs.lock("images")
    (tree / "images" / "3.image").unlink()
    with pytest.raises(ValueError, match="1 images differ"):
        inputs.verify("images")


def test_images_verify_rejects_a_changed_manifest_or_model_file(tree):
    inputs.lock("images")
    (inputs.MODEL / "open_clip_config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="1 images inputs differ"):
        inputs.verify("images")
