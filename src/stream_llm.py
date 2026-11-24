"""Qwen3-14B + LoRA + RAG reranking of time-ordered stream candidates.

Reads `runs/stream_llm/stream/llm_samples.jsonl` from `src.stream_eval`. Each prompt shows the user's
retrieved past reviews and the generator's top 50 candidates labelled A-Z, a-x; the score of a candidate
is the logit of its label token at the answer position.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import string
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from src.data import data_dir
from src.stream_eval import ROOT, USER_EDGES, USER_NAMES, cluster_bootstrap

PYDEPS = ROOT / ".pydeps"  # PEFT and accelerate, kept out of the shared Conda env

MODEL = Path("/home/bangsan/model_download/Qwen3-14B")
STREAM = ROOT / "runs/stream_llm/stream"
OUT = ROOT / "runs/stream_llm/llm"
LABELS = list(string.ascii_uppercase) + list(string.ascii_lowercase[:24])
RAG_MAX, RAG_RECENT = 15, 5
EVAL_SPLITS = ("test", "test_low")
ARMS = {"zeroshot": (False, True), "lora": (True, True), "lora_nohist": (True, False)}  # adapter, history
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NO_HISTORY = "No history is available for this shopper."
ACCUM, WARMUP, LR, CAP, HIST_DROP = 16, 30, 1e-4, 3000, 0.15
MIN_AVAILABLE_GIB, MIN_FREE_DISK = 45, 1.5e9


class Catalog:
    def __init__(self) -> None:
        self.titles: dict[int, str] = {}
        with open(data_dir() / "item_meta.jsonl") as f:
            for line in f:
                r = json.loads(line)
                self.titles[r["item_id"]] = " ".join((r.get("title") or "").split())
        self.reviews: dict[tuple[int, int], str] = {}
        with open(data_dir() / "train_reviews.jsonl") as f:
            for line in f:
                r = json.loads(line)
                title = " ".join((r.get("title") or "").split())
                if title:
                    self.reviews[(r["user_id"], r["item_id"])] = title
        self.emb = np.load(ROOT / "artifacts/item_bge.npy").astype(np.float32)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).date().isoformat()


def rag_history(row: dict, cat: Catalog) -> list[list]:
    """All earlier reviews if few; else the 5 latest plus the 10 most similar to the top-10 candidates."""
    hist = row["history"]
    if len(hist) <= RAG_MAX:
        return hist
    older, recent = hist[:-RAG_RECENT], hist[-RAG_RECENT:]
    cands = [c for c in row["cands"][:10] if c >= 0]
    sims = cat.emb[[h[0] for h in older]] @ cat.emb[cands].mean(0)
    keep = np.sort(np.argsort(-sims, kind="stable")[: RAG_MAX - RAG_RECENT])
    return [older[i] for i in keep] + recent


def build_prompt(row: dict, cat: Catalog, tok, history: bool) -> str:
    lines = [f"Today is {_date(row['ts'])}."]
    past = rag_history(row, cat) if history else []
    if past:
        lines.append("This shopper's earlier reviews, oldest first:")
        for n, (item, rating, ts) in enumerate(past, 1):
            line = f"{n}. {_date(ts)} rated {int(rating)}/5: {_clip(cat.titles.get(item, ''), 70)}"
            review = cat.reviews.get((row["user"], item))
            if review:
                line += f' | review title: "{_clip(review, 60)}"'
            lines.append(line)
    else:
        lines.append(NO_HISTORY)
    lines += ["", "Candidate products:"]
    lines += [f"{lab}. {_clip(cat.titles.get(item, ''), 90)}" for lab, item in zip(LABELS, row["cands"]) if item >= 0]
    lines += ["", "Which candidate will this shopper review next? Answer with the letter only."]
    return tok.apply_chat_template(
        [{"role": "user", "content": "\n".join(lines)}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load_samples(splits: tuple[str, ...]) -> list[dict]:
    with open(STREAM / "llm_samples.jsonl") as f:
        return [r for r in map(json.loads, f) if r["split"] in splits]


def _available_gib() -> float:
    """GB10 memory is unified: page cache is reclaimable, so MemAvailable, not cudaMemGetInfo's MemFree, is the budget."""
    with open("/proc/meminfo") as f:
        kib = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
    return kib / 2**20


def gpu_guard() -> None:
    for _ in range(24):
        avail = _available_gib()
        if avail >= MIN_AVAILABLE_GIB:
            return
        print(f"waiting: {avail:.0f} GiB available memory < {MIN_AVAILABLE_GIB}", flush=True)
        time.sleep(300)
    raise SystemExit("available memory stayed below the guard for 2 hours")


def load_model(adapter: Path | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda")
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tok, model


def label_ids(tok) -> torch.Tensor:
    ids = [tok.encode(c, add_special_tokens=False) for c in LABELS]
    assert all(len(i) == 1 for i in ids), "every label must be one token"
    return torch.tensor([i[0] for i in ids], device="cuda")


def label_logits(model, enc, labels: torch.Tensor) -> torch.Tensor:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    mask = enc["attention_mask"]
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    hidden = base.model(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
    return base.lm_head(hidden)[:, labels].float()


def _rank_of_gt(logits: np.ndarray, rows: list[dict], scored: list[int]) -> np.ndarray:
    """Position of the true item in the LLM order; -1 for rows not scored (generator missed it, or smoke limit)."""
    out = np.full(len(rows), -1)
    for i in scored:
        out[i] = int((logits[i] > logits[i, rows[i]["gt_rank"]]).sum())
    return out


def content_free_bias(model, tok, labels: torch.Tensor) -> np.ndarray:
    """Label prior under content-free prompts (Zhao et al. 2021): no history and every title 'N/A'."""
    blank = SimpleNamespace(titles=dict.fromkeys(range(len(LABELS)), "N/A"), reviews={})
    rows = [
        {"ts": int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000), "user": -1, "history": [],
         "cands": list(range(len(LABELS)))}
        for y in (2020, 2021, 2022, 2023)
    ]
    prompts = [build_prompt(r, blank, tok, False) for r in rows]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    return torch.log_softmax(label_logits(model, enc, labels), -1).mean(0).cpu().numpy()


@torch.no_grad()
def cmd_eval(args) -> None:
    splits = tuple(args.split.split(","))
    if splits != EVAL_SPLITS and args.limit == 0:
        raise SystemExit("non-test splits are for smoke runs; pass --limit")
    rows = load_samples(splits)
    use_adapter, history = ARMS[args.arm]
    todo = [i for i, r in enumerate(rows) if r["gt_rank"] >= 0][: args.limit or None]
    gpu_guard()
    tok, model = load_model(OUT / "adapter" if use_adapter else None)
    model.eval()
    cat, labels = Catalog(), label_ids(tok)
    bias = content_free_bias(model, tok, labels)
    prompts = {i: build_prompt(rows[i], cat, tok, history) for i in todo}
    lengths = {i: len(tok.encode(p, add_special_tokens=False)) for i, p in prompts.items()}
    order = sorted(todo, key=lengths.get)
    logits = np.full((len(rows), len(LABELS)), -np.inf, dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(order), args.batch):
        idx = order[b : b + args.batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = label_logits(model, enc, labels).cpu().numpy()
        for i, row in zip(idx, out):
            valid = sum(c >= 0 for c in rows[i]["cands"])
            logits[i, :valid] = row[:valid]
        if (b // args.batch) % 50 == 0:
            done = b + len(idx)
            print(f"{args.arm} {done}/{len(order)} {time.time() - t0:.0f}s, eta {(time.time() - t0) / done * (len(order) - done):.0f}s", flush=True)
    rank = _rank_of_gt(logits, rows, todo)
    suffix = "_smoke" if args.limit else ""
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{args.arm}{suffix}.npz",
        event=np.array([r["event"] for r in rows]),
        split=np.array([r["split"] for r in rows]),
        logits=logits,
        bias=bias,
        rank=rank,
        scored=np.isin(np.arange(len(rows)), todo),
    )
    tok_lens = np.array(list(lengths.values()))
    print(f"{args.arm}: scored {len(todo)} of {len(rows)} rows in {time.time() - t0:.0f}s; "
          f"prompt tokens mean {tok_lens.mean():.0f} max {tok_lens.max()}", flush=True)


def cmd_train(args) -> None:
    stream = json.loads((STREAM / "results.json").read_text())
    test_start = stream["periods"]["test_start_ts"]
    rows = load_samples(("train_pool",))
    rng = np.random.default_rng(0)
    rng.shuffle(rows)
    rows = rows[: args.limit or CAP]
    max_ts = max(r["ts"] for r in rows)
    if not max_ts < test_start:
        raise SystemExit(f"training row at {max_ts} is not before the test period at {test_start}")
    if shutil.disk_usage(OUT.parent).free < MIN_FREE_DISK:
        raise SystemExit("less than 1.5 GB free disk")
    gpu_guard()
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model

    tok, model = load_model(None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = math.ceil(len(rows) / ACCUM)

    def lr_scale(step: int) -> float:
        if step < WARMUP:
            return (step + 1) / WARMUP
        return 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, steps - WARMUP)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    cat, labels = Catalog(), label_ids(tok)
    keep_history = rng.random(len(rows)) >= HIST_DROP
    losses, acc, in_step, t0 = [], 0.0, 0, time.time()
    for i, (row, hist) in enumerate(zip(rows, keep_history)):
        enc = tok(build_prompt(row, cat, tok, bool(hist)), return_tensors="pt", add_special_tokens=False).to("cuda")
        loss = F.cross_entropy(label_logits(model, enc, labels), torch.tensor([row["gt_rank"]], device="cuda"))
        (loss / ACCUM).backward()
        acc, in_step = acc + loss.item(), in_step + 1
        if in_step == ACCUM or i + 1 == len(rows):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(acc / in_step)
            acc, in_step = 0.0, 0
            if len(losses) % 5 == 0 or i + 1 == len(rows):
                eta = (time.time() - t0) / (i + 1) * (len(rows) - i - 1)
                print(f"step {len(losses)}/{steps} loss {np.mean(losses[-5:]):.4f} {time.time() - t0:.0f}s eta {eta:.0f}s", flush=True)
    adapter = OUT / ("adapter_smoke" if args.dry_out else "adapter")
    model.save_pretrained(adapter)
    log = {
        "rows": len(rows), "steps": steps, "max_train_ts": int(max_ts), "test_start_ts": int(test_start),
        "losses": losses, "peft": peft.__version__, "transformers": transformers.__version__,
        "adapter": str(adapter.relative_to(ROOT)), "seconds": round(time.time() - t0, 1),
        "config": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": TARGETS, "lr": LR, "warmup": WARMUP,
                   "accum": ACCUM, "history_drop": HIST_DROP},
    }
    (OUT / ("train_log_smoke.json" if args.dry_out else "train_log.json")).write_text(json.dumps(log, indent=1))
    print(f"saved {adapter}; first loss {losses[0]:.4f} last loss {losses[-1]:.4f}", flush=True)


def cmd_report(args) -> None:
    rows = load_samples(EVAL_SPLITS)
    split = np.array([r["split"] for r in rows])
    users = np.array([r["user"] for r in rows])
    gt = np.array([r["gt_rank"] for r in rows])
    bucket = np.digitize([r["hist_n"] for r in rows], USER_EDGES)
    hits = {"base": (gt >= 0) & (gt < 20)}
    for arm in ARMS:
        path = OUT / f"{arm}.npz"
        if path.exists():
            z = np.load(path)
            assert np.array_equal(z["event"], [r["event"] for r in rows]), f"{arm} rows differ from samples"
            hits[arm] = (z["rank"] >= 0) & (z["rank"] < 20)
            scored = np.flatnonzero(z["scored"])
            adj = z["logits"] - z["bias"]
            cal = np.full(len(rows), -1)
            cal[scored] = (adj[scored] > adj[scored, gt[scored]][:, None]).sum(1)
            hits[f"{arm}_cal"] = (cal >= 0) & (cal < 20)
    results = {}
    for s in EVAL_SPLITS:
        m = split == s
        results[s] = {
            "n": int(m.sum()),
            "generator_recall50": float((gt[m] >= 0).mean()),
            "arms": {
                arm: {
                    "hits": int(h[m].sum()),
                    "recall20": float(h[m].mean()),
                    "minus_base": None if arm == "base" else cluster_bootstrap(
                        h[m].astype(np.float64) - hits["base"][m], users[m]),
                    "by_user_bucket": {
                        USER_NAMES[b]: {"n": int((m & (bucket == b)).sum()),
                                        "recall20": float(h[m & (bucket == b)].mean())}
                        for b in range(len(USER_NAMES)) if (m & (bucket == b)).any()
                    },
                }
                for arm, h in hits.items()
            },
            "contrasts": {
                f"{a}-{b}": cluster_bootstrap(hits[a][m].astype(np.float64) - hits[b][m], users[m])
                for a, b in (("lora", "zeroshot"), ("lora", "lora_nohist"))
                if a in hits and b in hits
            },
        }
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    for s, res in results.items():
        print(f"{s}: n={res['n']} generator recall@50={res['generator_recall50']:.4f}")
        for arm, a in res["arms"].items():
            ci = "" if a["minus_base"] is None else " minus base {:+.4f} [{:+.4f}, {:+.4f}]".format(*a["minus_base"])
            print(f"  {arm:12s} recall@20={a['recall20']:.4f} hits={a['hits']}{ci}")
        for name, (d, lo, hi) in res["contrasts"].items():
            print(f"  {name}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--arm", choices=list(ARMS), required=True)
    e.add_argument("--split", default=",".join(EVAL_SPLITS))
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--batch", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--dry-out", action="store_true", help="write the adapter and log to smoke paths")
    sub.add_parser("report")
    args = ap.parse_args()
    sys.path.insert(0, str(PYDEPS))
    {"eval": cmd_eval, "train": cmd_train, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
