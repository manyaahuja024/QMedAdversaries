# QMedAdv results - pneumoniamnist

Profile: `full`  |  seeds: [44]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.846 ± 0.000 | 0.803 ± 0.000 | 0.922 ± 0.000 | 0.084 ± 0.000 | 50390 |
| frozen_mlp | track_a | 0.838 ± 0.000 | 0.798 ± 0.000 | 0.917 ± 0.000 | 0.074 ± 0.000 | 50446 |
| fourier | track_a | 0.878 ± 0.000 | 0.849 ± 0.000 | 0.944 ± 0.000 | 0.054 ± 0.000 | 50370 |
| trig_chain | track_a | 0.896 ± 0.000 | 0.876 ± 0.000 | 0.943 ± 0.000 | 0.054 ± 0.000 | 50370 |
| q_noent | track_a | 0.888 ± 0.000 | 0.867 ± 0.000 | 0.945 ± 0.000 | 0.065 ± 0.000 | 50370 |
| q_chain | track_a | 0.896 ± 0.000 | 0.876 ± 0.000 | 0.943 ± 0.000 | 0.054 ± 0.000 | 50370 |
| q_all | track_a | 0.894 ± 0.000 | 0.868 ± 0.000 | 0.940 ± 0.000 | 0.063 ± 0.000 | 50370 |
| smallcnn | track_b | 0.899 ± 0.000 | 0.875 ± 0.000 | 0.948 ± 0.000 | 0.057 ± 0.000 | 420610 |
| resnet18 | track_b | 0.833 ± 0.000 | 0.779 ± 0.000 | 0.958 ± 0.000 | 0.133 ± 0.000 | 11168706 |
| fouriernet | track_b | 0.878 ± 0.000 | 0.848 ± 0.000 | 0.946 ± 0.000 | 0.066 ± 0.000 | 266882 |
| trainable_vqc | track_b | 0.894 ± 0.000 | 0.868 ± 0.000 | 0.941 ± 0.000 | 0.069 ± 0.000 | 50386 |
| reupload_vqc | track_b | 0.873 ± 0.000 | 0.843 ± 0.000 | 0.925 ± 0.000 | 0.081 ± 0.000 | 50394 |
| hybrid_qcnn | track_b | 0.880 ± 0.000 | 0.847 ± 0.000 | 0.943 ± 0.000 | 0.067 ± 0.000 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 44 | 0.058 | 0.078 | False |
| track_b | 44 | 0.066 | 0.096 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k2 | asr_any_k3 | asr_any_k5 | asr_any_k10 | asr_any_auc |
|---|---|---|---|---|---|---|
| frozen_conv | 0.033 ± 0.000 | 0.113 ± 0.000 | 0.233 ± 0.000 | 0.427 ± 0.000 | 0.933 ± 0.000 | 0.348 ± 0.000 |
| frozen_mlp | 0.047 ± 0.000 | 0.087 ± 0.000 | 0.180 ± 0.000 | 0.333 ± 0.000 | 0.720 ± 0.000 | 0.273 ± 0.000 |
| fourier | 0.013 ± 0.000 | 0.033 ± 0.000 | 0.053 ± 0.000 | 0.073 ± 0.000 | 0.273 ± 0.000 | 0.089 ± 0.000 |
| trig_chain | 0.053 ± 0.000 | 0.173 ± 0.000 | 0.333 ± 0.000 | 0.673 ± 0.000 | 0.993 ± 0.000 | 0.445 ± 0.000 |
| q_noent | 0.000 ± 0.000 | 0.007 ± 0.000 | 0.027 ± 0.000 | 0.053 ± 0.000 | 0.260 ± 0.000 | 0.069 ± 0.000 |
| q_chain | 0.053 ± 0.000 | 0.173 ± 0.000 | 0.333 ± 0.000 | 0.673 ± 0.000 | 0.993 ± 0.000 | 0.445 ± 0.000 |
| q_all | 0.027 ± 0.000 | 0.067 ± 0.000 | 0.167 ± 0.000 | 0.380 ± 0.000 | 0.893 ± 0.000 | 0.307 ± 0.000 |
| smallcnn | 0.013 ± 0.000 | 0.047 ± 0.000 | 0.127 ± 0.000 | 0.287 ± 0.000 | 0.733 ± 0.000 | 0.241 ± 0.000 |
| resnet18 | 0.067 ± 0.000 | 0.193 ± 0.000 | 0.360 ± 0.000 | 0.713 ± 0.000 | 0.980 ± 0.000 | 0.463 ± 0.000 |
| fouriernet | 0.007 ± 0.000 | 0.020 ± 0.000 | 0.060 ± 0.000 | 0.173 ± 0.000 | 0.513 ± 0.000 | 0.155 ± 0.000 |
| trainable_vqc | 0.020 ± 0.000 | 0.053 ± 0.000 | 0.113 ± 0.000 | 0.220 ± 0.000 | 0.693 ± 0.000 | 0.220 ± 0.000 |
| reupload_vqc | 0.020 ± 0.000 | 0.060 ± 0.000 | 0.107 ± 0.000 | 0.273 ± 0.000 | 0.733 ± 0.000 | 0.239 ± 0.000 |
| hybrid_qcnn | 0.033 ± 0.000 | 0.073 ± 0.000 | 0.107 ± 0.000 | 0.200 ± 0.000 | 0.487 ± 0.000 | 0.180 ± 0.000 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.120 ± 0.000 | 0.333 ± 0.000 | 0.900 ± 0.000 | 1.000 ± 0.000 |
| frozen_mlp | 0.073 ± 0.000 | 0.227 ± 0.000 | 0.500 ± 0.000 | 0.993 ± 0.000 |
| fourier | 0.093 ± 0.000 | 0.367 ± 0.000 | 0.933 ± 0.000 | 1.000 ± 0.000 |
| trig_chain | 0.100 ± 0.000 | 0.367 ± 0.000 | 0.947 ± 0.000 | 1.000 ± 0.000 |
| q_noent | 0.047 ± 0.000 | 0.240 ± 0.000 | 0.767 ± 0.000 | 1.000 ± 0.000 |
| q_chain | 0.100 ± 0.000 | 0.367 ± 0.000 | 0.947 ± 0.000 | 1.000 ± 0.000 |
| q_all | 0.087 ± 0.000 | 0.427 ± 0.000 | 0.993 ± 0.000 | 1.000 ± 0.000 |
| smallcnn | 0.087 ± 0.000 | 0.340 ± 0.000 | 0.973 ± 0.000 | 1.000 ± 0.000 |
| resnet18 | 0.280 ± 0.000 | 0.900 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fouriernet | 0.067 ± 0.000 | 0.313 ± 0.000 | 0.833 ± 0.000 | 1.000 ± 0.000 |
| trainable_vqc | 0.087 ± 0.000 | 0.327 ± 0.000 | 0.973 ± 0.000 | 1.000 ± 0.000 |
| reupload_vqc | 0.273 ± 0.000 | 0.887 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.107 ± 0.000 | 0.407 ± 0.000 | 0.880 ± 0.000 | 0.900 ± 0.000 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=1 seeds the smallest attainable two-sided exact p is 1.0000. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 1 | -0.376 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_connectivity | q_chain | q_all | 1 | 0.139 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_all | q_noent | q_all | 1 | -0.237 |  |  |  | 1.000 | 1.000 |
| H2_equivalence_control | q_chain | trig_chain | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 1 | -0.020 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 1 | 0.172 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 1 | -0.041 |  |  |  | 1.000 | 1.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 1 | -0.021 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 1 | 0.019 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 1 | 0.084 |  |  |  | 1.000 | 1.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 1 | -0.061 |  |  |  | 1.000 | 1.000 |
| H5_depth | resnet18 | smallcnn | 1 | 0.221 |  |  |  | 1.000 | 1.000 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 150 | -0.376 | -0.403 | -0.349 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 150 | 0.139 | 0.119 | 0.159 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 150 | -0.237 | -0.260 | -0.215 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 150 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 150 | -0.020 | -0.051 | 0.009 | 0.224 | 0.269 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 150 | 0.172 | 0.137 | 0.204 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 150 | -0.041 | -0.069 | -0.012 | 0.007 | 0.011 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 150 | -0.021 | -0.045 | 0.003 | 0.102 | 0.135 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 150 | 0.019 | -0.015 | 0.051 | 0.292 | 0.318 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 150 | 0.084 | 0.052 | 0.116 | 0.000 | 0.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 150 | -0.061 | -0.087 | -0.035 | 0.000 | 0.000 |
| H5_depth | resnet18 | smallcnn | 150 | 0.221 | 0.187 | 0.256 | 0.000 | 0.000 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.098 | 0.099 | 42 |
| classical→quantum | 0.116 | 0.173 | 42 |
| quantum→classical | 0.168 | 0.219 | 42 |
| quantum→quantum | 0.187 | 0.200 | 30 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.161 | 0.609 |
| fouriernet | 0.290 | 0.622 |
| frozen_conv | 0.029 | 0.767 |
| frozen_mlp | 0.056 | 0.565 |
| hybrid_qcnn | 0.043 | 0.486 |
| q_all | 0.031 | 0.680 |
| q_chain | 0.026 | 0.717 |
| q_noent | 0.002 | 0.549 |
| resnet18 | 0.063 | 0.630 |
| reupload_vqc | 0.041 | 0.541 |
| smallcnn | 0.021 | 0.529 |
| trainable_vqc | 0.016 | 0.719 |
| trig_chain | 0.026 | 0.717 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 44.000 | 57.500 | 4.836 | 0.726 | 0.736 | 11.131 | 1.000 | 10.708 |
| fouriernet | 44.000 | 100.000 | 4.727 | 0.709 | 0.761 | 11.711 | 1.000 | 10.708 |
| frozen_conv | 44.000 | 245.000 | 4.686 | 0.703 | 0.717 | 10.196 | 1.000 | 10.708 |
| frozen_mlp | 44.000 | 186.500 | 4.447 | 0.667 | 0.758 | 10.370 | 1.000 | 10.708 |
| hybrid_qcnn | 44.000 | 137.500 | 5.382 | 0.808 | 0.561 | 11.080 | 1.000 | 10.708 |
| q_all | 44.000 | 221.500 | 4.671 | 0.701 | 0.729 | 11.151 | 1.000 | 10.708 |
| q_chain | 44.000 | 337.500 | 4.827 | 0.724 | 0.720 | 11.048 | 1.000 | 10.708 |
| q_noent | 44.000 | 49.000 | 4.291 | 0.644 | 0.845 | 11.490 | 1.000 | 10.708 |
| resnet18 | 44.000 | 374.000 | 5.619 | 0.843 | 0.524 | 9.643 | 1.000 | 10.708 |
| reupload_vqc | 44.000 | 131.000 | 5.217 | 0.783 | 0.608 | 11.445 | 1.000 | 10.708 |
| smallcnn | 44.000 | 168.000 | 5.593 | 0.839 | 0.495 | 11.411 | 1.000 | 10.708 |
| trainable_vqc | 44.000 | 160.000 | 4.638 | 0.696 | 0.754 | 11.476 | 1.000 | 10.708 |
| trig_chain | 44.000 | 337.500 | 4.827 | 0.724 | 0.720 | 11.048 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 44.000 | 4.200 | 0.416 | 0.003 | 150.000 |
| fouriernet | 44.000 | 4.200 | 0.455 | 0.018 | 150.000 |
| frozen_conv | 44.000 | 4.200 | 0.571 | 0.000 | 150.000 |
| frozen_mlp | 44.000 | 4.200 | 0.620 | 0.000 | 150.000 |
| hybrid_qcnn | 44.000 | 4.200 | 0.516 | 0.000 | 150.000 |
| q_all | 44.000 | 4.200 | 0.534 | 0.000 | 150.000 |
| q_chain | 44.000 | 4.200 | 0.547 | 0.021 | 150.000 |
| q_noent | 44.000 | 4.200 | 0.387 | 0.021 | 150.000 |
| resnet18 | 44.000 | 4.200 | 0.492 | 0.031 | 150.000 |
| reupload_vqc | 44.000 | 4.200 | 0.485 | 0.001 | 150.000 |
| smallcnn | 44.000 | 4.200 | 0.437 | 0.003 | 150.000 |
| trainable_vqc | 44.000 | 4.200 | 0.533 | 0.001 | 150.000 |
| trig_chain | 44.000 | 4.200 | 0.547 | 0.021 | 150.000 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 44.000 | 0.512 | 0.000 | 78.000 |

## Figures

See `/kaggle/working/QMedAdversaries/figures/pneumoniamnist/by_seed/seed_44` (PNG + vector PDF).
