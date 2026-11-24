from __future__ import annotations

import argparse
import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from src.data import N_ITEMS, data_dir, load_item_meta

OUT = Path("runs/leaderboard_push_20261114/fashion")
LOCAL = threading.local()


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def urls(row: dict) -> list[str]:
    images = row.get("images") or []
    chosen = next((image for image in images if image.get("variant") == "MAIN"), images[0] if images else {})
    return list(dict.fromkeys(chosen[key] for key in ("large", "hi_res") if chosen.get(key)))


def fetch_one(record: tuple[int, list[str]]) -> dict:
    item, candidates = record
    directory = OUT / "images"
    path, receipt = directory / f"{item}.image", directory / f"{item}.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["candidates"] != candidates:
            raise ValueError("provided image URL changed")
        if previous["status"] == "ok":
            if not path.exists() or digest(path) != previous["sha256"]:
                raise ValueError("cached image changed")
            return previous
    session = getattr(LOCAL, "session", None)
    if session is None:
        session = LOCAL.session = requests.Session()
    errors = []
    for url in candidates:
        if not url.startswith("https://m.media-amazon.com/"):
            raise ValueError("image URL is not on the provided Amazon image host")
        try:
            with session.get(url, timeout=(8, 20), stream=True) as response:
                response.raise_for_status()
                parts, size = [], 0
                for block in response.iter_content(128 * 1024):
                    size += len(block)
                    if size > 16 * 1024 * 1024:
                        raise ValueError("image exceeds16MB")
                    parts.append(block)
            content = b"".join(parts)
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                dimensions = list(image.size)
            partial = path.with_suffix(".partial")
            partial.write_bytes(content)
            partial.replace(path)
            result = {"item": item, "candidates": candidates, "url": url, "status": "ok",
                      "sha256": digest(path), "bytes": len(content), "dimensions": dimensions}
            receipt.write_text(json.dumps(result))
            return result
        except (requests.RequestException, OSError, ValueError) as error:
            errors.append({"url": url, "error": f"{type(error).__name__}: {error}"})
    result = {"item": item, "candidates": candidates, "status": "missing", "errors": errors}
    receipt.write_text(json.dumps(result))
    return result


def fetch(workers: int) -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    metadata = load_item_meta()
    if [row["item_id"] for row in metadata] != list(range(N_ITEMS)):
        raise ValueError("item order mismatch")
    source = {"metadata": digest(data_dir() / "item_meta.jsonl"), "source": digest(Path(__file__)),
              "rule": "MAIN or first provided image; provided large then hi_res URLs only"}
    spec = OUT / "images_identity.json"
    if spec.exists() and json.loads(spec.read_text()) != source:
        raise ValueError("image download identity changed")
    spec.write_text(json.dumps(source, indent=2))
    started, records = time.monotonic(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(fetch_one, [(row["item_id"], urls(row)) for row in metadata]):
            records.append(result)
            if len(records) % 1000 == 0:
                print(json.dumps({"images": len(records), "missing": sum(r["status"] != "ok" for r in records),
                                  "seconds": round(time.monotonic() - started)}), flush=True)
    report = {"identity": source, "items": records, "missing": sum(r["status"] != "ok" for r in records),
              "bytes": sum(r.get("bytes", 0) for r in records), "seconds": time.monotonic() - started}
    partial = OUT / "images_manifest.partial.json"
    partial.write_text(json.dumps(report, indent=2))
    partial.replace(OUT / "images_manifest.json")
    print(json.dumps({"download_complete": len(records), "missing": report["missing"], "bytes": report["bytes"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    fetch(args.workers)
