# Usage (PowerShell):  .\run_all.ps1 -Profile dev      |  .\run_all.ps1 -Profile full -Extra "--dataset","breastmnist"
param([string]$Profile = "full", [string[]]$Extra = @())
$ErrorActionPreference = "Stop"
function Run($cmd) { Write-Host ">> python $cmd $Extra"; & python @($cmd -split " ") @Extra; if ($LASTEXITCODE -ne 0) { throw "failed: $cmd" } }
python scripts/00_check_env.py
python scripts/03_verify_quantum.py --profile $Profile; if ($LASTEXITCODE -ne 0) { throw "quantum verification failed" }
python -m pytest tests -q;                                if ($LASTEXITCODE -ne 0) { throw "tests failed" }
foreach ($s in "01_download_data","02_preprocess_report","04_train","05_attacks","06_transfer","07_mechanistic","08_statistics","09_figures","10_make_report") {
  Run "scripts/$s.py --profile $Profile"
}
Write-Host "ALL STAGES FINISHED (profile=$Profile)"
