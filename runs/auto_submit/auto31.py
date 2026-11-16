"""Auto pipeline after the x_d5L clean evaluation (set up 2026-11-13 at the user's request: "submit it yourself").

1. Gate: best bag-3 checkpoint of x_d5L (count fix) must beat C2_count0.8_J3 by >= +0.0003 on the clean protocol.
2. Test twin: XGB x_d5L at that checkpoint, trained on s0/s1/s2 frames (seeds 0-2), applied to the test frame (count fix).
3. CSVs with submission 29/30's exact post-processing (calibration 0.15, consistent edge ratio ^1.5):
     31 = single d5L model            (twin of 29, LB 0.07539)
     32 = 30's rank-blend3 with sub26 replaced by d5L (twin of 30, LB 0.07566)
4. Validate, sanity-check overlap with 30, submit both to Kaggle, poll public scores into runs/auto_submit/lb.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/myunhh/orca/workspaces/DataScience")
OUT = ROOT / "runs/auto_submit"
SLUG = "ssu-data-science-amazon-top-k-recommendation"
GATE = 0.0003
PY = [str(ROOT / ".venv/bin/python"), "-u", "-m"]


def log(**kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kw}), flush=True)


def gate() -> int | None:
    cfgs = json.loads((ROOT / "runs/rr_v2/result.json").read_text())["configs"]
    rows = {k: v for k, v in cfgs.items() if k.startswith("x_d5L_b3_") and k.endswith("_cf")}
    table = {k: {"recall": v["recall"], "vs_C2": v["vs_C2_count0.8_J3"]["delta"],
                 "ci95": v["vs_C2_count0.8_J3"]["ci95"]} for k, v in rows.items()}
    best = max(rows, key=lambda k: rows[k]["recall"])
    ok = rows[best]["vs_C2_count0.8_J3"]["delta"] >= GATE
    dec = {"table": table, "best": best, "pass": ok, "gate": GATE}
    (OUT / "decision.json").write_text(json.dumps(dec, indent=2))
    log(gate=dec)
    return int(best.split("_it")[1].split("_")[0]) if ok else None


def build(it: int, rd_path: Path = ROOT / "runs/rr_v2/test_raw_count0.8_d5L.npy",
          sub_dir: Path = ROOT / "submissions",
          names: tuple[str, str] | None = None) -> list[Path]:
    from scipy.stats import binom
    from src import attn2_rerank as A2, boost_cv as B, rerank as R, sim_deploy as SD
    from src.data import N_ITEMS, load_test_users, load_train

    full = load_train(); tr, va = B.split0()
    t = np.bincount(full.item_id, minlength=N_ITEMS); ht = np.bincount(t); ts = np.flatnonzero(ht)
    M = np.arange(15, 6000); L = binom.pmf(ts[:, None], M[None, :], 0.8); pi = np.full(len(M), 1 / len(M))
    for _ in range(300):
        post = L * pi; post /= post.sum(1, keepdims=True) + 1e-300; pi = (ht[ts][:, None] * post).sum(0); pi /= pi.sum()
    post = L * pi; post /= post.sum(1, keepdims=True)
    e_test = dict(zip(ts, (post * (M[None, :] - ts[:, None])).sum(1)))
    e_loc = pd.Series(np.bincount(va.item_id, minlength=N_ITEMS)).groupby(np.bincount(tr.item_id, minlength=N_ITEMS)).mean()
    ratio = np.ones(t.max() + 1)
    for c in range(t.min(), 15):
        x = 0.8 * c; lo, hi = int(np.floor(x)), int(np.ceil(x))
        ratio[c] = np.clip(e_test[c] / (e_loc[lo] + (e_loc[hi] - e_loc[lo]) * (x - lo)) / 1.25, 1.0, 3.0)
    boost = (ratio ** 1.5)[t]
    u = np.load(A2.fdir("test") / "user.npy"); itm = np.load(A2.fdir("test") / "item.npy").astype(np.int64)
    users = load_test_users()

    def recs(score):
        rr = R.calibrate(score.astype(np.float64), itm, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15) * boost[itm]
        d = pd.DataFrame({"user": u, "item": itm, "rr": rr})
        top = d.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
        rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
        assert rec.reindex(users).notna().all()
        return rec.reindex(users).to_numpy()

    rd = np.load(rd_path)
    r123, rrt = (np.load(SD.SIM / f"test_raw_count0.8_{n}.npy") for n in ("aug123", "aug12_rt"))
    avg = sum(pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in (rd, r123, rrt)) / 3
    blend = np.sort(rd)[np.argsort(np.argsort(avg, kind="stable"), kind="stable")]
    ref30 = pd.read_csv(ROOT / "submissions/30_rerank_blend3_countfix0.8_calib0.15_edgecons1.5.csv").set_index("user_id")
    out = []
    names = names or (f"31_rerank_xgbd5L_it{it}_countfix0.8_calib0.15_edgecons1.5.csv",
                      f"32_rerank_blend3d5L_it{it}_countfix0.8_calib0.15_edgecons1.5.csv")
    for name, score in zip(names, (rd, blend)):
        if not name:
            continue
        p = sub_dir / name
        assert not p.exists(), p
        items = recs(score)
        ov = np.mean([len(set(a.split()) & set(b.split())) / 20 for a, b in zip(items, ref30.loc[users, "item_id"])])
        log(file=name, overlap_with_30=round(float(ov), 4))
        assert ov > 0.6, f"suspicious overlap {ov}"
        pd.DataFrame({"user_id": users, "item_id": items}).to_csv(p, index=False)
        out.append(p)
    return out


def creds_ok() -> bool:
    k = Path.home() / ".kaggle"
    return (k / "kaggle.json").exists() or (k / "access_token").exists()


def main():
    it = gate()
    if it is None:
        log(stop="gate failed: submission 30 stays the best candidate; nothing submitted")
        return
    raw = ROOT / "runs/rr_v2/test_raw_count0.8_d5L.npy"
    if not raw.exists():
        subprocess.run(PY + ["src.rr_v2", "test", "--cfgs", "x_d5L", "--its", str(it), "--frames", "s0", "s1", "s2",
                             "--seeds", "0", "1", "2", "--tag", "d5L"], cwd=ROOT, check=True)
    files = build(it)
    for f in files:
        r = subprocess.run(PY + ["src.validate_submission", str(f)], cwd=ROOT, capture_output=True, text=True)
        log(validate=f.name, rc=r.returncode, out=(r.stdout + r.stderr)[-300:])
        assert r.returncode == 0
    while not creds_ok():
        log(waiting="Kaggle credentials (~/.kaggle/kaggle.json or ~/.kaggle/access_token)")
        time.sleep(300)
    kag = str(ROOT / ".venv/bin/kaggle")
    for f in files:
        r = subprocess.run([kag, "competitions", "submit", "-c", SLUG, "-f", str(f), "-m", f"auto: {f.stem}"],
                           capture_output=True, text=True)
        log(submit=f.name, rc=r.returncode, out=(r.stdout + r.stderr)[-500:])
    for _ in range(60):  # poll public scores up to ~1h
        time.sleep(60)
        r = subprocess.run([kag, "competitions", "submissions", "-c", SLUG, "--csv"], capture_output=True, text=True)
        if r.returncode != 0:
            continue
        lines = r.stdout.splitlines()
        mine = [l for l in lines if any(f.name in l for f in files)]
        (OUT / "lb.txt").write_text("\n".join(lines[:12]))
        if len(mine) == len(files) and not any("pending" in l.lower() for l in mine):
            log(lb=mine)
            break


if __name__ == "__main__":
    sys.exit(main())
