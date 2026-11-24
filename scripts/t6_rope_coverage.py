"""Compare the frozen confirm RoPE Top100 with T6's entire order candidate pool (no RoPE fit or export).

From the repo root: OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=4 PYTHONPATH=. python scripts/t6_rope_coverage.py
"""
import hashlib
import io
import json
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from t6_one_swap import top20

from src import boost_split as BS
from src import rerank as R
from src.candidate_expansion import membership
from src.data import N_ITEMS, N_USERS, Histories
from src.gpu.candidate_frames import neighbor_candidates
from src.gpu.ordering import make_index
from src.new_baselines.common import file_digest, frame_digest, write_json
from src.new_baselines.order_rope import load_review_keys


def npy_digest(values):
    stream = io.BytesIO()
    np.save(stream, values, allow_pickle=False)
    return hashlib.sha256(stream.getbuffer()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1] / "runs"
    case = root / "cf_candidate_upgrade/cases/confirm"
    out = root / "t6_followup"
    out.mkdir(exist_ok=True)
    rope = root / "ordering_rope_T5_confirm"
    observed = pd.read_csv(case / "data/train.csv")
    truth = pd.read_csv(root / "cf_candidate_upgrade/evaluation/confirm.csv")
    manifest = json.loads((rope / "manifest.json").read_text())
    assert frame_digest(observed) == manifest['observed_sha256'] and frame_digest(truth) == manifest['held_out_sha256']
    pred = rope / "order_rope/predictions.npz"
    official = json.loads((rope / "order_rope/metrics.json").read_text())
    assert file_digest(pred) == official['predictions_sha256']
    with np.load(pred, allow_pickle=False) as pack:
        order = np.argsort(pack['users'])
        assert np.array_equal(pack['users'][order], np.arange(N_USERS))
        top = pack['candidates'][order]
        assert np.array_equal(top[:, :20], pack['topk'][order]) and top.shape == (N_USERS, 100)
    assert top.min() >= 0 and top.max() < N_ITEMS and not (np.diff(np.sort(top, axis=1)) == 0).any()
    truth_keys = np.sort(truth.user_id.to_numpy(np.int64) * N_ITEMS + truth.item_id.to_numpy())
    user_key = np.arange(N_USERS, dtype=np.int64)[:, None] * N_ITEMS
    correct = membership(truth_keys, user_key + top)
    assert int(np.minimum(correct.sum(axis=1), 20).sum()) == official['candidate_oracle_hits']
    assert int(correct[:, :20].sum()) == official['hits']
    hit_u, hit_r = np.nonzero(correct)
    hit_key = hit_u * N_ITEMS + top[hit_u, hit_r]
    t3 = top20(case / 'results/order_observed/bag3_main.csv')
    t6 = top20(case / 'results/t6_near6/bag3_main.csv')
    t3_hit = membership(np.sort((user_key + t3).ravel()), hit_key)
    t6_hit = membership(np.sort((user_key + t6).ravel()), hit_key)

    reviews = load_review_keys(case / 'data/train_reviews.jsonl', N_USERS, N_ITEMS)
    assert reviews.sha256 == json.loads((case / 'ordering.lock.json').read_text())['sha256']
    index = make_index(reviews.keys // N_ITEMS, reviews.keys % N_ITEMS, observed.user_id.to_numpy(),
                       observed.item_id.to_numpy(), 'observed', len(observed))
    hist = Histories.from_df(observed)
    neighbors = neighbor_candidates(index, hist.csr())
    models = [case / f'models/test/base{s}/model.pt' for s in range(10)]
    for p in models:
        assert file_digest(p) == json.loads((p.parent / 'complete.json').read_text())['files']['model.pt']
    with TemporaryDirectory(dir=out) as tmp, chdir(tmp):
        review = BS.review_agg(4, observed).resolve()
        comp = R.Components(hist, [str(p) for p in models], str(review), torch.device('cpu'))

    # Only the candidate mask from candidate_frame: blend Top200 + each expert Top30 + order Top50.
    user_parts, item_parts = [], []
    in_pool = np.empty_like(correct)
    outside_t6 = 0
    for start in range(0, N_USERS, 128):
        u = np.arange(start, min(start + 128, N_USERS))
        rr = np.arange(len(u))[:, None]
        z = comp.zscores(u)
        seen = comp.X[u]
        rows = np.repeat(np.arange(len(u)), np.diff(seen.indptr))
        mask = np.zeros((len(u), N_ITEMS), dtype=bool)
        for name, k in [('blend', 200), *((expert, 30) for expert in R.EXPERTS)]:
            z[name][rows, seen.indices] = -np.inf
            mask[rr, np.argsort(-z[name], axis=1)[:, :k]] = True
        row, col = np.nonzero(neighbors[u] >= 0)
        mask[row, neighbors[u][row, col]] = True
        mask[rows, seen.indices] = False
        in_pool[u] = mask[rr, top[u]]
        outside_t6 += int((~mask[rr, t6[u]]).sum())
        row, col = np.nonzero(mask)
        user_parts.append(u[row].astype(np.int32))
        item_parts.append(col.astype(np.int32))
    users, items = np.concatenate(user_parts), np.concatenate(item_parts)
    frozen = json.loads((case / 'finished.json').read_text())['pruned_regenerable_arrays']
    sha = {k: npy_digest(a) for k, a in [('candidate_user.npy', users), ('candidate_item.npy', items)]}
    matches = {k: value == frozen['results/order_observed/' + k] for k, value in sha.items()}
    receipt = json.loads((case / 'results/order_observed/evaluation_bag3.json').read_text())
    replay_hits = int(membership(truth_keys, users.astype(np.int64) * N_ITEMS + items).sum())
    inside = in_pool[hit_u, hit_r]
    assert not (t6_hit & ~inside).any()
    result = {'split': 'confirm', 'kind': 'retrieval_coverage_not_top20_gain', 'device': 'cpu',
              'source_key_sha256': sha, 'matches_frozen_keys': matches,
              'replay_rows': len(users), 'frozen_rows': receipt['rows'], 'replay_positive_pairs': replay_hits,
              'frozen_positive_pairs': receipt['candidate_truth_hits'], 't6_top20_outside_replay': outside_t6,
              'rope_positive_pairs': len(hit_key), 'not_in_t3_top20': int((~t3_hit).sum()),
              'in_t6_top20': int(t6_hit.sum()), 'not_in_t6_top20': int((~t6_hit).sum()),
              'in_pool_not_t6_top20': int((inside & ~t6_hit).sum()), 'outside_pool': int((~inside).sum()),
              'outside_pool_by_rope_rank': {f'{lo + 1}-{hi}': {'slots': int((~in_pool[:, lo:hi]).sum()),
                                             'hits': int((correct[:, lo:hi] & ~in_pool[:, lo:hi]).sum())}
                                             for lo, hi in ((0, 20), (20, 100))}}
    write_json(out / 'rope_coverage_confirm.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
