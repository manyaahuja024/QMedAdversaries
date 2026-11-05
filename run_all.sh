#!/usr/bin/env bash
# Usage: ./run_all.sh [profile] [extra args, e.g. --dataset breastmnist]
#   profile: full (confirmatory, 5 seeds) | dev (seed 11, reduced) | smoke (synthetic pipeline test)
set -euo pipefail
P="${1:-full}"; shift || true
PY="${PYTHON:-python}"
$PY scripts/00_check_env.py
$PY scripts/03_verify_quantum.py --profile "$P"
$PY -m pytest tests -q
$PY scripts/01_download_data.py      --profile "$P" "$@"
$PY scripts/02_preprocess_report.py  --profile "$P" "$@"
$PY scripts/04_train.py              --profile "$P" "$@"
$PY scripts/05_attacks.py            --profile "$P" "$@"
$PY scripts/06_transfer.py           --profile "$P" "$@"
$PY scripts/07_mechanistic.py        --profile "$P" "$@"
$PY scripts/08_statistics.py         --profile "$P" "$@"
$PY scripts/09_figures.py            --profile "$P" "$@"
$PY scripts/10_make_report.py        --profile "$P" "$@"
echo "ALL STAGES FINISHED (profile=$P)"
