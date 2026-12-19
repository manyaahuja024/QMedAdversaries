#!/usr/bin/env bash
# usage: bash run_combined.sh <profile> <seed> <seed> ...   e.g. bash run_combined.sh full 11 22 33 44 55
set -euo pipefail
PROFILE=$1; shift; SEEDS="$@"; DS=${DS:-pneumoniamnist}
python scripts/06_transfer.py --profile $PROFILE --dataset $DS --seeds $SEEDS
for st in 08_statistics 09_figures 10_make_report; do
  python scripts/$st.py --profile $PROFILE --dataset $DS --seeds $SEEDS
done
echo "Combined results -> results/$DS/combined"
