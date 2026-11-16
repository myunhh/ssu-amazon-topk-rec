"""LB probe for the metadata-leak repair (Astra r4).

x_d5N = x_d5L recipe (depth 5, eta .02) with meta_log_nrating / meta_avg_rating constant in training.
Local (repaired) eval is NOT comparable to the leaky references, so this is submitted as a probe regardless of the
local delta; the paired leaky twin is submission 31 (single x_d5L, same recipe otherwise).
Steps: pick best bag-3 cf checkpoint -> test twin on s0/s1/s2 -> 33 single CSV -> validate -> submit 31 and 33.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/myunhh/orca/workspaces/DataScience")
sys.path[:0] = [str(ROOT), str(ROOT / "runs/auto_submit")]
import auto31  # noqa: E402
from src import kaggle_submit as K  # noqa: E402

PY = [str(ROOT / ".venv/bin/python"), "-u", "-m"]


def main() -> None:
    cfgs = json.loads((ROOT / "runs/rr_v2/result.json").read_text())["configs"]
    rows = {k: v for k, v in cfgs.items() if k.startswith("x_d5N_b3_") and k.endswith("_cf")}
    best = max(rows, key=lambda k: rows[k]["recall"])
    it = int(best.split("_it")[1].split("_")[0])
    summary = {k: round(v["recall"], 6) for k, v in sorted(rows.items())}
    ref = cfgs.get("x_d5L_b3_it1500_cf", {}).get("recall")
    print(json.dumps({"x_d5N_cf": summary, "best": best, "leaky_x_d5L_b3_it1500_cf": ref}), flush=True)
    raw = ROOT / "runs/rr_v2/test_raw_count0.8_d5N.npy"
    if not raw.exists():
        subprocess.run(PY + ["src.rr_v2", "test", "--cfgs", "x_d5N", "--its", str(it), "--frames", "s0", "s1", "s2",
                             "--seeds", "0", "1", "2", "--tag", "d5N"], cwd=ROOT, check=True)
    name = f"33_rerank_xgbd5N_nometa_it{it}_countfix0.8_calib0.15_edgecons1.5.csv"
    p33 = ROOT / "submissions" / name
    if not p33.exists():
        auto31.build(it, raw, names=(name, ""))
    # 2026-11-13: the user declined the Kaggle token setup ("kaggle은 귀찮고"), so they submit 31 and 33 manually.
    r = subprocess.run(PY + ["src.validate_submission", str(p33)], cwd=ROOT, capture_output=True, text=True)
    print(json.dumps({"ready_for_manual_submit": [str(p33), "submissions/31_rerank_xgbd5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv"],
                      "validate": (r.stdout + r.stderr).strip()[-200:]}), flush=True)


if __name__ == "__main__":
    main()
