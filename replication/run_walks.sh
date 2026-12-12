#!/usr/bin/env bash
# Run the Fig. 2 walks of the paper with the authors' code, configs and anchors.
#
#   bash replication/run_walks.sh quick            # smoke test: anchor 0, 30 steps per walk
#   bash replication/run_walks.sh anchor0          # anchor 0: flattest + 3 undirected + 3 CKA walks
#   bash replication/run_walks.sh full             # anchors 0-4, as in the paper (without DSA)
#   bash replication/run_walks.sh full --dsa       # also the DSA-steered walks (needs the DSA package)
#   bash replication/run_walks.sh anchor0 --jobs 2 # run two walks at the same time
#   bash replication/run_walks.sh full --device cuda   # force the GPU (default: GPU if available)
#   bash replication/run_walks.sh full --arms cka      # only some arms: flattest, undirected, cka, dsa
#
# The CKA and DSA walks run in float64, where gaming GPUs are slow, so it can pay to run them on
# the CPU while the GPU does the float32 undirected walks, in two terminals:
#   bash replication/run_walks.sh full --arms "flattest undirected" --device cuda
#   bash replication/run_walks.sh full --arms cka --device cpu --jobs 2
#
# Each walk writes runs/<mode>/<name>.pt and a log in runs/<mode>/logs/<name>.log
# (follow it with: tail -f runs/fig2/logs/a0_cka_k0.log).
# A finished walk is skipped when the script is run again, and an interrupted walk
# continues from its last checkpoint (every 50 steps).
set -euo pipefail
cd "$(dirname "$0")/.."
export A=external/hnc-authors
[ -d "$A/hnc" ] || { echo "Run 'bash replication/setup.sh' first."; exit 1; }

MODE=${1:-anchor0}
[ $# -gt 0 ] && shift
DSA=0
JOBS=1
ARMS_OPT=""
export DEVICE=""          # empty: the GPU (cuda) when PyTorch sees one, otherwise the CPU
while [ $# -gt 0 ]; do
  case $1 in
    --dsa) DSA=1 ;;
    --jobs) JOBS=$2; shift ;;
    --device) DEVICE="--device $2"; shift ;;
    --arms) ARMS_OPT=$2; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done

case $MODE in
  quick)   ANCHORS="0";         SEEDS="0";     OUT=runs/quick; export STEPS="--steps 30"; FLATTEST=0 ;;
  anchor0) ANCHORS="0";         SEEDS="0 1 2"; OUT=runs/fig2;  export STEPS="";           FLATTEST=1 ;;
  full)    ANCHORS="0 1 2 3 4"; SEEDS="0 1 2"; OUT=runs/fig2;  export STEPS="";           FLATTEST=1 ;;
  *) echo "Mode must be quick, anchor0 or full."; exit 1 ;;
esac
ARMS="undirected cka"
[ "$FLATTEST" = 1 ] && ARMS="flattest $ARMS"
[ "$DSA" = 1 ] && ARMS="$ARMS dsa"
[ -n "$ARMS_OPT" ] && ARMS=$ARMS_OPT       # e.g. --arms "flattest undirected" or --arms cka
mkdir -p "$OUT/logs"

# The undirected walks build the full Hessian in blocks; smaller blocks fit a 10 GB GPU.
export HNC_DENSE_CHUNK=${HNC_DENSE_CHUNK:-64}

# With several parallel walks, split the CPU cores between them.
NCPU=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
export OMP_NUM_THREADS=$(( NCPU / JOBS > 0 ? NCPU / JOBS : 1 ))

# One line per walk: config, anchor, seed, output name
LIST=$(mktemp)
for a in $ANCHORS; do
  case " $ARMS " in
    *" flattest "*) echo "$A/configs/fig2/flattest.yaml $a 0 $OUT a${a}_flattest" >> "$LIST" ;;
  esac
  for k in $SEEDS; do
    for arm in $ARMS; do
      [ "$arm" = flattest ] && continue
      echo "$A/configs/fig2/$arm.yaml $a $k $OUT a${a}_${arm}_k$k" >> "$LIST"
    done
  done
done

run_one() {
  local cfg=$1 anchor=$2 seed=$3 out=$4 name=$5
  if [ -f "$out/$name.pt" ]; then
    echo "skip   $name (already done)"
    return 0
  fi
  echo "start  $name  $(date +%H:%M)"
  # shellcheck disable=SC2086
  if uv run python replication/run_walk.py "$cfg" --anchor "$anchor" --seed "$seed" \
       --out "$out/$name.pt" $DEVICE $STEPS > "$out/logs/$name.log" 2>&1; then
    echo "done   $name  $(date +%H:%M)  ($(tail -1 "$out/logs/$name.log"))"
  else
    echo "FAILED $name, see $out/logs/$name.log"
  fi
}
export -f run_one

GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')")
echo "GPU: $GPU   (override with --device cpu or --device cuda)"
echo "$(wc -l < "$LIST" | tr -d ' ') walks, $JOBS at a time, $OMP_NUM_THREADS threads each -> $OUT"
xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ < "$LIST"
rm -f "$LIST"
echo "Finished. Analyse with: uv run python replication/analyze.py --runs $OUT"
