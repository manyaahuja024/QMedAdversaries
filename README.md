# QMedAdv v2 - controlled classical-vs-quantum robustness benchmark for medical image classification

One command downloads the exact official MedMNIST data, trains 13 models, attacks them, runs all mechanistic analyses and
statistics, and writes figures and a report. Start with `CHANGELOG_FIXES.md` (the `q_all` bug) and `NOVELTY.md` (hypotheses, limits).

## 1. Setup (Windows PowerShell - same commands work on Linux/macOS with `source .venv/bin/activate`)
```powershell
cd qmedadv
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt          # for a GPU, install the CUDA build of torch first from pytorch.org
python scripts/00_check_env.py
```

## 2. Sanity checks (no data needed, ~1 min)
```powershell
python scripts/03_verify_quantum.py --profile dev     # exact quantum equivalences + re-upload spectrum truncation
python -m pytest tests -q                             # 34 tests (1 skipped unless pennylane installed)
```

## 3. Run everything
```powershell
.\run_all.ps1 -Profile dev                            # seed 11 only, reduced attack budget: development / debugging
.\run_all.ps1 -Profile full                           # CONFIRMATORY: seeds 11,22,33,44,55, full budgets
.\run_all.ps1 -Profile full -Extra "--dataset","breastmnist"     # secondary datasets (also: octmnist)
```
Linux/macOS: `./run_all.sh dev`, `./run_all.sh full`, `./run_all.sh full --dataset breastmnist`.
Pipeline test on synthetic stand-in data (NOT medical, never report it): `./run_all.sh smoke`.

## 4. Stage by stage (all stages are resumable; add `--force` to recompute; `--profile dev|full`, `--seeds 11 22`, `--models q_all smallcnn`, `--dataset ...`)
| Stage | Command | Writes |
|---|---|---|
| download + verify | `python scripts/01_download_data.py --profile full` | `data/raw/<ds>.npz`, `data/metadata/<ds>_metadata.json` (md5, split sizes, official-split check) |
| preprocessing report | `python scripts/02_preprocess_report.py --profile full` | `data/processed/<ds>/*.npy`; `results/<ds>/preprocessing/` (split stats, class weights, duplicate-leakage check, patch check, figures) |
| quantum verification | `python scripts/03_verify_quantum.py --profile full` | `results/quantum_verification/` |
| train + clean eval | `python scripts/04_train.py --profile full` | `experiments/<ds>/seed_<s>/<model>/{best.pt,last.pt,history.json,clean_metrics.json,clean_predictions.npz}`; `results/<ds>/clean/` (per-seed comparison, `clean_all_seeds.csv`, clean gates, config, environment) |
| attacks | `python scripts/05_attacks.py --profile full` | `results/<ds>/attacks/seed_<s>/` cohort, `sparse_<model>_<attack>.csv` (per image x budget: success, queries, runtime, L0/L2/Linf, pixel coordinates, control results), `pgd_<model>.csv` + adversarial images |
| transferability | `python scripts/06_transfer.py --profile full` | `results/<ds>/transfer/` |
| mechanistic | `python scripts/07_mechanistic.py --profile full` | `results/<ds>/mechanistic/seed_<s>/` spatial, sensitivity, frequency, CKA; explainability figures |
| statistics | `python scripts/08_statistics.py --profile full` | `results/<ds>/statistics/` (ASR/CRA tables, per-class, controls, summaries over seeds, paired tests, image-level tests) |
| figures | `python scripts/09_figures.py --profile full` | `figures/<ds>/*.png + *.pdf` |
| report | `python scripts/10_make_report.py --profile full` | `reports/results_<ds>.md` (auto-generated tables) |
Dev/smoke profiles write under `runs/<profile>/` so they never overwrite confirmatory results.

## 5. Models
Track A (common frozen head 784->64->K, Adam): frozen_conv, frozen_mlp, fourier, trig_chain, q_noent, q_chain, q_all.
Track B (AdamW + plateau LR): smallcnn, resnet18, fouriernet, trainable_vqc, reupload_vqc, hybrid_qcnn; optional `amplitude_vqc` (10 qubits; enable via `models.optional` in `configs/default.yaml`).
Quantum circuits are simulated exactly in torch (`src/representations/qsim.py`), no PennyLane required.

## 6. Honest status of this code
* **Verified in my sandbox:** 34 unit tests; exact equivalences (state vector vs analytic: <4e-7; q_chain==trig_chain; fixed q_all); re-upload spectrum truncation; every pipeline stage ran end-to-end for 2 seeds and 13 models on the *synthetic* smoke dataset.
* **NOT verified:** I had no network access to Zenodo, so I never ran on real PneumoniaMNIST. The URL (`zenodo.org/records/10519652`) and md5 constants come from the MedMNIST release; `01_download_data.py` warns (does not crash) if the md5 or split sizes differ - check that output. No real results exist yet: every number in your paper must come from your own run.
* **Compute:** I only measured smoke timings. Do a `dev` run first and read the per-stage timings before launching `full`. Training ResNet18 and the attack stage dominate; use a GPU if you can. Reduce with `--models`, or lower `attack.cohort_size` / `max_queries` in a copy of the config (and then it is not the confirmatory protocol).
* Lock the "to be fixed" hyper-parameters (PGD eps, FourierNet size, re-upload depth, hybrid widths) **before** the confirmatory run; they are marked in `configs/default.yaml`.

## 7. Layout
`src/` library (data, representations, models, training, attacks, analysis) | `scripts/` one script per stage | `configs/` | `tests/` | `legacy_v0/` your original code (do not cite its numbers) | `paper/outline.md`
