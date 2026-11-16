"""Per-user top-20 overlap between submission CSVs: mean shared items / 20 and users with a different set."""
import itertools
import json
import sys

import pandas as pd


def sets(p):
    d = pd.read_csv(p)
    return {u: set(map(int, s.split())) for u, s in zip(d.user_id, d.item_id)}


files = sys.argv[1:]
S = {f: sets(f) for f in files}
out = {}
for a, b in itertools.combinations(files, 2):
    sh = [len(S[a][u] & S[b][u]) / 20 for u in S[a]]
    diff = sum(S[a][u] != S[b][u] for u in S[a])
    out[f"{a} | {b}"] = {"mean_shared_frac": round(sum(sh) / len(sh), 4), "users_with_different_set": diff,
                         "n_users": len(sh)}
print(json.dumps(out, indent=1))
