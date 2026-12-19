# Run the WHOLE per-seed pipeline for ONE seed (training -> attacks -> transfer -> mechanistic -> per-seed stats/figures/report).
# Usage:  .\run_seed.ps1 -Seed 22 -Profile full [-Dataset pneumoniamnist]
param([Parameter(Mandatory=$true)][int]$Seed, [string]$Profile = "full", [string]$Dataset = "pneumoniamnist")
$ErrorActionPreference = "Stop"
foreach ($s in "01_download_data","02_preprocess_report") { python scripts/$s.py --profile $Profile --dataset $Dataset; if ($LASTEXITCODE) { throw "$s failed" } }
foreach ($s in "04_train","05_attacks","06_transfer","07_mechanistic","08_statistics","09_figures","10_make_report") {
  python scripts/$s.py --profile $Profile --dataset $Dataset --seeds $Seed; if ($LASTEXITCODE) { throw "$s failed" } }
Write-Host "Seed $Seed finished -> results\$Dataset\by_seed\seed_$Seed"
