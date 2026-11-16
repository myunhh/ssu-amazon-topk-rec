"""Collects attention-variant val recalls and the scaling table into runs/attn2_v1/result.json."""
import json
import sys
from pathlib import Path

D = Path("runs/attn2_v1")
res = json.loads((D / "result.json").read_text())


def summ(name):
    p = D / name / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    c = s["cfg"]
    return {"best_epoch": s["best_epoch"], "val_recall20": s["best_recall20"], "meta": c["meta"], "review": c["review"],
            "time": c["time"], "tq": c["tq"], "d": c["d"], "layers": c["layers"], "user_frac": c.get("user_frac", 1.0),
            "seed": c["seed"], "sec_per_epoch": round(sum(r["sec"] for r in s["log"]) / len(s["log"]), 1)}


base = {}
for i, sfx in enumerate(["", *[f"_s{k}" for k in range(1, 10)]]):
    s = json.loads(Path(f"runs/a20_base_random{sfx}/summary.json").read_text())
    base[f"seed{i}"] = s["best_recall20"]
res["attention_reference_base_model_val_recall20"] = base
res["attention_variants"] = {n: summ(n) for n in ["v_rev_s0", "v_rt_s0", "v_rt_s1", "v_rt_s2", "v_rtq_s0", "v_rt_bgel_s0"]
                             if summ(n)}
res["scaling"] = {n: summ(n) for n in ["v_rt_s0", "sc_d256_u100", "sc_d512_u100", "sc_d128_u50", "sc_d256_u50",
                                       "sc_d512_u50", "sc_d128_l4_u100"] if summ(n)}
if len(sys.argv) > 1:
    res["decision"] = json.loads(Path(sys.argv[1]).read_text())
(D / "result.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ("attention_variants", "scaling")}, indent=1))
