#!/usr/bin/env bash
# Download the authors' code (pinned to the version we checked) and add its dependencies.
#
#   bash replication/setup.sh
#
# The authors' repository contains the method (hnc/), the walk configs of the paper
# (configs/fig2), the 50 trained flip-flop RNNs (seeds 0-4 are the paper's anchors) and the
# walks behind Fig. 2 of the paper, which analyze.py uses as the reference.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=https://github.com/Ann-Huang-0/hessian-null-space-continuation.git
COMMIT=8fa8e94
DEST=external/hnc-authors

if [ ! -d "$DEST/.git" ]; then
  echo "Cloning the authors' repository into $DEST (about 75 MB)..."
  git clone "$REPO" "$DEST"
fi
git -C "$DEST" checkout -q "$COMMIT"

echo "Adding dependencies (pyyaml, pot)..."
uv add pyyaml pot

for line in 'external/' 'runs/'; do
  grep -qxF "$line" .gitignore 2>/dev/null || echo "$line" >> .gitignore
done

uv run python - <<EOF
import sys
sys.path.insert(0, "$DEST")
from hnc.tasks import flipflop as F
theta = F.load_anchor(0)
print(f"OK: authors' code imports, anchor 0 has {theta.numel()} parameters")
EOF
