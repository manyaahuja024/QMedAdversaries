# Manuscript skeleton (fill ONLY from files in results/ and figures/)
1. Introduction - motivation, gap, contributions C1-C4 (NOVELTY.md)
2. Related work - verify via literature search (list in NOVELTY.md)
3. Benchmark design - Fig: 4-layer architecture; Table: models/params (`results/<ds>/clean/clean_all_seeds.csv`)
4. Analytic structure of fixed quantum encodings - `results/quantum_verification/verification.json`, `reupload_spectrum.png`
5. Experimental protocol - datasets (`results/<ds>/preprocessing/`), training, cohorts, attacks, seeds, statistics
6. Results
   6.1 Clean performance & calibration - fig 01
   6.2 Sparse L0 robustness - fig 02, `statistics/summary_over_seeds.csv`, `paired_seed_tests.csv`
   6.3 L-inf PGD - fig 03 (separate from L0)
   6.4 Random controls - fig 09
   6.5 Transferability and CKA - fig 04, 08, 08b
   6.6 Spatial / sensitivity / frequency / explainability - fig 05, 06, 07, explain_*
   6.7 Secondary datasets (BreastMNIST, OCTMNIST)
7. Discussion - H1-H5 verdicts (including null results), limitations (NOVELTY.md threats)
8. Reproducibility - `run_all.*`, `config_used.json`, `environment.json`, seeds
