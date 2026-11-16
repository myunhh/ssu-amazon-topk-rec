#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python -u"
EASE_LAMBDA="${EASE_LAMBDA:-500}"
GRID="${GRID:-0,0.25,0.5,1}"
mkdir -p runs artifacts

best_epoch() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['best_epoch'])" "$1"; }
best_lgcn_epoch() { $PY -c "import json,sys; l=[r for r in json.load(open(sys.argv[1]))['log'] if 'recall20' in r]; print(max(l,key=lambda r:r['recall20'])['epoch'])" "$1"; }

[ -f artifacts/item_text.npy ] && [ -f artifacts/item_cat_tokens.npy ] || env -u SSL_CERT_FILE -u SSL_CERT_DIR $PY -m src.features --what all

[ -f runs/attn_meta/summary.json ] || $PY -m src.train --out runs/attn_meta --meta text --cats
[ -f runs/attn_meta_full/model.pt ] || $PY -m src.train --out runs/attn_meta_full --meta text --cats --full --epochs "$(best_epoch runs/attn_meta/summary.json)"

[ -f runs/lgcn_val/summary.json ] || $PY -m src.train_lightgcn --out runs/lgcn_val
[ -f runs/lgcn_full/item_emb.npy ] || $PY -m src.train_lightgcn --out runs/lgcn_full --full --epochs "$(best_lgcn_epoch runs/lgcn_val/summary.json)"

$PY -m src.predict --mode val --grid "$GRID" \
  --component "ease:$EASE_LAMBDA" --component lightgcn:runs/lgcn_val --component attn:runs/attn_meta/model.pt \
  | tee runs/ensemble_val.log
WEIGHTS=$(tail -1 runs/ensemble_val.log | $PY -c "import json,sys; print(','.join(map(str, json.loads(sys.stdin.read())['weights'])))")

$PY -m src.predict --mode test --weights "$WEIGHTS" --out submissions/01_ensemble3_ease500_lgcn_attnmeta.csv \
  --component "ease:$EASE_LAMBDA" --component lightgcn:runs/lgcn_full --component attn:runs/attn_meta_full/model.pt
$PY -m src.validate_submission submissions/01_ensemble3_ease500_lgcn_attnmeta.csv
