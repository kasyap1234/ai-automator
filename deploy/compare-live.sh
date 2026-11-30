#!/usr/bin/env bash
# Live vs backtest comparison. Run on your machine (not the VM: the backtest needs ~2 GB RAM).
#   1. copy the VM's advisory DB to data/live_state.db
#   2. download new NSE F&O bhavcopy days and rebuild data/nse_bhavcopy/fo_daily.parquet
#   3. replay the live window in the daily backtest and match trades
# Usage: deploy/compare-live.sh [START_DATE]   (default 2026-12-01, the first positional session)
set -euo pipefail
cd "$(dirname "$0")/.."
VM=instance-20261122-144735
ZONE=us-central1-f
START=${1:-2026-12-01}

echo "== pulling state.db from $VM"
gcloud compute ssh "$VM" --zone "$ZONE" --command 'cat /opt/ai-automator/data/state.db' \
  > data/live_state.db.tmp
mv data/live_state.db.tmp data/live_state.db

echo "== updating NSE bhavcopy"
uv run python -m ai_automator.data.nse_bhavcopy download --start "$START"
uv run python -m ai_automator.data.nse_bhavcopy build

echo "== comparing"
mkdir -p data/live_compare
uv run ai-automator compare-live --db data/live_state.db --start "$START" \
  --csv "data/live_compare/$(date +%F).csv" | tee "data/live_compare/$(date +%F).txt"
