"""Write submission variants from dumped test scores: item-marginal calibration (gamma) then k-core edge boost (eta)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data import N_ITEMS, load_test_users, load_train, split
from src.rerank import calibrate, edge_ratio


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--gamma", type=float, required=True)
    p.add_argument("--eta", type=float, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = np.load(a.scores)
    user, item, score = d["user"], d["item"], d["score"]
    full = load_train()
    if a.gamma > 0:
        score = calibrate(score, item, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), a.gamma)
    if a.eta > 0:
        tr, va = split(full, "random", 0.2, 0)
        score = score * (edge_ratio(full, tr, va) ** a.eta)[item]
    tf = pd.DataFrame({"user": user, "item": item, "rr": score})
    top = tf.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    users = load_test_users()
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(a.out, index=False)
    print(json.dumps({"wrote": a.out, "gamma": a.gamma, "eta": a.eta}), flush=True)


if __name__ == "__main__":
    main()
