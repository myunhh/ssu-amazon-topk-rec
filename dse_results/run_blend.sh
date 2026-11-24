#!/bin/bash
# usage: run_blend.sh <label>   (scores dse_results/configs/<label>.json, prints name hits delta ci)
repo=/home/yhmin/ssu-amazon-topk-rec
cd $repo/runs/cf_candidate_upgrade/execution
PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u $repo/scripts/dse_rerank.py blend $repo/dse_results/configs/$1.json 2>&1 | tee $repo/dse_results/logs/$1.log | grep -E '"kind"|Error' | /home/yhmin/anaconda3/bin/python -c "
import sys,json
for l in sys.stdin:
    try: r=json.loads(l); print(r['name'],r['hits'],r['delta_hits'],'[%.6f,%.6f]'%(r['ci_low'],r['ci_high']))
    except Exception: print(l.strip()[:300])"
