#!/usr/bin/env bash
# usage: bash run_seed.sh <seed> [profile] [dataset]
set -euo pipefail
SEED=$1; PROFILE=${2:-full}; DS=${3:-pneumoniamnist}
python scripts/01_download_data.py     --profile $PROFILE --dataset $DS
python scripts/02_preprocess_report.py --profile $PROFILE --dataset $DS
for st in 04_train 05_attacks 06_transfer 07_mechanistic 08_statistics 09_figures 10_make_report; do
  python scripts/$st.py --profile $PROFILE --dataset $DS --seeds $SEED
done
echo "Seed $SEED finished -> results/$DS/by_seed/seed_$SEED"
