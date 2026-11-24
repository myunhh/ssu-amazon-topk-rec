"""Kaggle auto-submission with a daily cap (competition limit: 5/day, resets at 00:00 UTC).

Auth: KAGGLE_API_TOKEN env var or ~/.kaggle/access_token (Kaggle CLI 2.x).
  python -m src.kaggle_submit status
  python -m src.kaggle_submit submit submissions/33_xxx.csv -m "what changed"   # validates, caps, submits, polls score
  python -m src.kaggle_submit watch      # submit every CSV dropped into submissions/queue/ (moved to submissions/ first)
Every submission and its public score is appended to artifacts/lb_auto.jsonl.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SLUG = "ssu-data-science-amazon-top-k-recommendation"
KAGGLE = str(ROOT / ".venv/bin/kaggle")
LOG = ROOT / "artifacts/lb_auto.jsonl"
QUEUE = ROOT / "submissions/queue"
DAILY_LIMIT = 5
AUTO_CAP = 4  # leave one slot per UTC day for the user's manual submissions


def _kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([KAGGLE, *args], capture_output=True, text=True)


def submissions() -> pd.DataFrame:
    r = _kaggle("competitions", "submissions", "-c", SLUG, "--csv")
    if r.returncode != 0:
        raise RuntimeError(f"kaggle submissions failed: {(r.stdout + r.stderr)[-400:]}")
    df = pd.read_csv(io.StringIO(r.stdout))
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df


def used_today(df: pd.DataFrame) -> int:
    today = datetime.now(timezone.utc).date()
    return int((df["date"].dt.date == today).sum())


def record(**kw) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"logged": datetime.now(timezone.utc).isoformat(timespec="seconds"), **kw}) + "\n")
    print(json.dumps(kw), flush=True)


def submit(path: Path, msg: str, cap: int = AUTO_CAP, poll_min: int = 30) -> float | None:
    path = path.resolve()
    v = subprocess.run([sys.executable, "-m", "src.validate_submission", str(path)], cwd=ROOT,
                       capture_output=True, text=True)
    if v.returncode != 0:
        record(event="invalid", file=path.name, out=(v.stdout + v.stderr)[-300:])
        return None
    df = submissions()
    if (df["fileName"] == path.name).any():
        record(event="skip_duplicate", file=path.name)
        return None
    n = used_today(df)
    if n >= min(cap, DAILY_LIMIT):
        record(event="skip_cap", file=path.name, used_today_utc=n, cap=cap)
        return None
    r = _kaggle("competitions", "submit", "-c", SLUG, "-f", str(path), "-m", msg)
    record(event="submitted", file=path.name, msg=msg, rc=r.returncode, out=(r.stdout + r.stderr)[-300:],
           used_today_utc=n + 1)
    if r.returncode != 0:
        return None
    for _ in range(poll_min * 2):
        time.sleep(30)
        try:
            row = submissions().query("fileName == @path.name").head(1)
        except RuntimeError:
            continue
        if len(row) and str(row["status"].iloc[0]).lower().endswith("complete"):
            score = float(row["publicScore"].iloc[0])
            record(event="scored", file=path.name, public=score)
            return score
        if len(row) and "error" in str(row["status"].iloc[0]).lower():
            record(event="error", file=path.name, status=str(row["status"].iloc[0]))
            return None
    record(event="poll_timeout", file=path.name)
    return None


def watch(interval: int = 120) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    while True:
        for f in sorted(QUEUE.glob("*.csv")):
            dest = ROOT / "submissions" / f.name
            if dest.exists():
                record(event="skip_exists", file=f.name)
                f.rename(f.with_suffix(".csv.done"))
                continue
            shutil.move(str(f), dest)
            note = f.with_suffix(".msg")
            msg = note.read_text().strip() if note.exists() else f"auto: {f.stem}"
            submit(dest, msg)
        time.sleep(interval)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["status", "submit", "watch"])
    p.add_argument("path", nargs="?")
    p.add_argument("-m", "--msg", default=None)
    p.add_argument("--cap", type=int, default=AUTO_CAP)
    a = p.parse_args()
    if a.cmd == "status":
        df = submissions()
        print(df[["fileName", "date", "status", "publicScore"]].head(10).to_string(index=False))
        print(f"used today (UTC): {used_today(df)}/{DAILY_LIMIT}, auto cap {AUTO_CAP}")
    elif a.cmd == "submit":
        submit(Path(a.path), a.msg or f"auto: {Path(a.path).stem}", a.cap)
    else:
        watch()


if __name__ == "__main__":
    main()
