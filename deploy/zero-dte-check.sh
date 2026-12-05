#!/usr/bin/env bash
# Expiry-day (0DTE) check: are the bhavcopy open prints the 0DTE backtest sells at reachable?
# Run on your machine after the close (docs/strategy-review-0dte-2026-12-05.md).
#   1. copy finished recording days (option_chains.parquet only) from the VM to data/recordings/vm
#   2. download new NSE/BSE F&O bhavcopy days and rebuild data/nse_bhavcopy/fo_daily.parquet
#   3. compare open prints with the recorded 09:15+ quotes on every expiry day
# Usage: deploy/zero-dte-check.sh [START_DATE]   (default 2026-12-01, first recorded expiry)
set -euo pipefail
cd "$(dirname "$0")/.."
VM=instance-20261122-144735
ZONE=us-central1-f
START=${1:-2026-12-01}
DEST=data/recordings/vm
mkdir -p "$DEST"

echo "== copying recorded option chains from $VM"
have=$(ls "$DEST" 2>/dev/null | tr '\n' ' ')
gcloud compute ssh "$VM" --zone "$ZONE" --command "
  cd /opt/ai-automator/data/recordings/live && for d in 20*; do
    [ -f \"\$d/option_chains.parquet\" ] || continue      # day not consolidated yet
    case ' $have ' in *\" \$d \"*) continue;; esac
    echo \"\$d/option_chains.parquet\"
  done | tar -cf - -T -" | tar -xf - -C "$DEST"
ls "$DEST"

echo "== updating NSE bhavcopy"
uv run python -m ai_automator.data.nse_bhavcopy download --start "$START"
uv run python -m ai_automator.data.nse_bhavcopy build

mkdir -p data/zero_dte_check
for ENTRY in 09:15 09:20; do   # first snapshot after the open, and the classic 9:20 entry
  echo "== comparing, entry at the first snapshot at/after $ENTRY"
  uv run python -m ai_automator.backtest.zero_dte_check --recordings "$DEST" --start "$START" \
    --entry "$ENTRY" --csv "data/zero_dte_check/$(date +%F)-${ENTRY/:/}.csv"
done | tee "data/zero_dte_check/$(date +%F).txt"
