#!/usr/bin/env bash
# Retrain the five anchors of the paper (seeds 0-4) with the authors' training script.
#
#   bash replication/train_anchors.sh            # seeds 0-4 -> runs/anchors/seed_<s>.pt
#   bash replication/train_anchors.sh 0 1        # only some seeds
#
# Recipe (paper Appendix F.1): Adam, lr 1e-3, gradient norm clipped at 1, on one fixed batch of
# 256 trials of 100 steps, until the MSE is below 5e-5 at the end of two consecutive epochs of
# 128 steps. The walks use the authors' shipped anchors; these retrained networks only check that
# the training recipe reproduces them. They match statistically, not bit for bit (the authors
# trained on a GPU). Compare them with: uv run python replication/analyze.py --retrained runs/anchors
set -euo pipefail
cd "$(dirname "$0")/.."
A=external/hnc-authors
[ -d "$A/hnc" ] || { echo "Run 'bash replication/setup.sh' first."; exit 1; }

SEEDS=${*:-0 1 2 3 4}
mkdir -p runs/anchors/logs
for s in $SEEDS; do
  if [ -f "runs/anchors/seed_$s.pt" ]; then
    echo "skip  seed $s (already trained)"
    continue
  fi
  echo "train seed $s  $(date +%H:%M)"
  uv run python "$A/scripts/train_flipflop.py" --seed "$s" --out "runs/anchors/seed_$s.pt" \
    > "runs/anchors/logs/seed_$s.log" 2>&1
  echo "      $(grep epoch "runs/anchors/logs/seed_$s.log" | tail -1)"
done
