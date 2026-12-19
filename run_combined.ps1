# After all seeds are finished: build the COMBINED statistics/figures/report (separate folder, per-seed folders untouched).
# Usage:  .\run_combined.ps1 -Profile full -Seeds 11,22,33,44,55 [-Dataset pneumoniamnist]
param([string]$Profile = "full", [int[]]$Seeds = @(11,22,33,44,55), [string]$Dataset = "pneumoniamnist")
$ErrorActionPreference = "Stop"
python scripts/06_transfer.py     --profile $Profile --dataset $Dataset --seeds $Seeds
foreach ($s in "08_statistics","09_figures","10_make_report") { python scripts/$s.py --profile $Profile --dataset $Dataset --seeds $Seeds; if ($LASTEXITCODE) { throw "$s failed" } }
Write-Host "Combined results -> results\$Dataset\combined , figures\$Dataset\combined , reports\combined"
