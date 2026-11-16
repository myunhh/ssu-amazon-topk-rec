#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "pandas", "scipy", "torch", "lightgbm", "sentence-transformers", "kagglehub"]
# ///
# --- How to run ---
# Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# Run from the project root: uv run runs/finish_attn_variants.py
# Existing project environment: .venv/bin/python -u runs/finish_attn_variants.py
# ------------------
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd  # noqa: PANDAS_OK -- existing reranker APIs require pandas frames.

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import rerank as R
from src import train as T
from src.data import N_ITEMS, Histories, load_test_users, load_train, split
from src.validate_submission import validate


def main() -> None:
    configs = {"ev": (), "ev+cross": ("cross",), "ev+cgb": ("cgb",), "ev+both": ("cross", "cgb")}
    matches = re.findall(r"^CVRESULT (\S+) ([0-9.]+) ", Path("runs/rerank_attnvar2.log").read_text(), re.MULTILINE)
    scores = {name: float(score) for name, score in matches}
    if set(scores) != set(configs):
        raise SystemExit(f"CV comparison is incomplete: {scores}")
    selected = max(scores, key=scores.__getitem__)
    variants = configs[selected]
    output = f"submissions/25_rerank_v3_cgev_{selected.replace('+', '_')}_bag5_calib0.15_edge1.5.csv"
    print(json.dumps({"stage": "selected", "selected": selected, "cv": scores}), flush=True)
    if variants:
        full = load_train()
        hist = Histories.from_df(full)
        if "cgb" in variants:
            bias_path = Path("runs/cg_bsym_full.npy")
            if not bias_path.exists():
                bias = R.fit_cg(hist, "item_review_full.npy").B
                bias += bias.T
                bias *= 0.5
                rng = np.random.default_rng(0)
                sampled = bias[rng.integers(0, len(bias), 200_000), rng.integers(0, len(bias), 200_000)]
                bias *= 3.0 / np.quantile(np.abs(sampled), 0.999)
                np.clip(bias, -5, 5, out=bias)
                np.save(bias_path, bias.astype(np.float16))
                del bias
        checkpoints: dict[str, list[str]] = {}
        for variant in variants:
            checkpoints[variant] = []
            for seed in range(3):
                record = json.loads(Path(f"runs/a20_{variant}_s{seed}/summary.json").read_text())
                cfg = record["cfg"] | {"full": True, "epochs": record["best_epoch"], "out": f"runs/{variant}_full_s{seed}"}
                if variant == "cgb":
                    cfg["cg_bias"] = "runs/cg_bsym_full.npy"
                completion = Path(cfg["out"]) / "summary.json"
                if not completion.exists():
                    print(json.dumps({"stage": "full_training", "variant": variant, "seed": seed}), flush=True)
                    T.run(cfg)
                checkpoints[variant].append(f"{cfg['out']}/model.pt")
        tr, va = split(full, "random", 0.2, 0)
        local_hist = Histories.from_df(tr)
        frame = pd.read_pickle("runs/rerank_v3_frame.pkl")
        R.add_time_feats(frame, tr)
        R.add_episode_feats(frame, local_hist)
        R.add_cg_feats(frame, local_hist, "item_review_val20.npy", "ev")
        R.add_attn_feats(frame, local_hist, {v: [f"runs/a20_{v}_s{s}/model.pt" for s in range(3)] for v in variants}, T.pick_device())
        feats = R.FEATS_V3 + R.CG_FEATS["ev"] + [f"z_{v}" for v in variants]
        print(json.dumps({"stage": "fit_final_rankers", "features": len(feats)}), flush=True)
        models = [R.fit_ranker(frame, 600, feats, seed) for seed in range(5)]
        del frame
        comp = R.Components(hist, R.FULL_ATTN, "item_review_full.npy", T.pick_device(), {v: (checkpoints[v], 0.0) for v in variants})
        users = load_test_users()
        frame = R.candidate_frame(comp, R.item_stats(full), users, 200, 30)
        R.add_time_feats(frame, full)
        R.add_episode_feats(frame, hist)
        R.add_cg_feats(frame, hist, "item_review_full.npy", "ev")
        predicted = np.mean([model.predict(frame[feats]) for model in models], axis=0)
        items = frame["item"].to_numpy()
        np.savez("runs/test_scores_25_attn_selected.npz", user=frame["user"].to_numpy(), item=items, score=predicted)
        frame["rr"] = R.calibrate(predicted, items, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15)
        frame["rr"] *= (R.edge_ratio(full, tr, va) ** 1.5)[items]
        top = frame.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
        rec = top.groupby("user")["item"].apply(lambda row: " ".join(map(str, row)))
        pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(output, index=False)
    else:
        subprocess.run([sys.executable, "-u", "-m", "src.rerank", "--mode", "test", "--feats", "v3", "--cg", "ev", "--bag", "5", "--calib-gamma", "0.15", "--edge-boost", "1.5", "--n-cand", "200", "--extra-k", "30", "--cache", "runs/rerank_v3_frame.pkl", "--dump-test", "runs/test_scores_25_attn_selected.npz", "--out", output], check=True)
    errors = validate(output)
    with Path(output).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [int(row["user_id"]) for row in rows] != load_test_users().tolist():
        errors.append("submission users do not exactly match test.csv order")
    if errors:
        raise SystemExit("\n".join(errors))
    result = {"selected": selected, "cv": scores, "output": output, "users": len(rows), "validation": "OK"}
    Path("runs/attn_variants_submission.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"stage": "submission_ready", **result}), flush=True)


if __name__ == "__main__":
    main()
