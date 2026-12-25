# QMedAdv results - pneumoniamnist

Profile: `full`  |  seeds: [22]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.873 ± 0.000 | 0.842 ± 0.000 | 0.937 ± 0.000 | 0.077 ± 0.000 | 50390 |
| frozen_mlp | track_a | 0.837 ± 0.000 | 0.794 ± 0.000 | 0.904 ± 0.000 | 0.084 ± 0.000 | 50446 |
| fourier | track_a | 0.886 ± 0.000 | 0.865 ± 0.000 | 0.941 ± 0.000 | 0.065 ± 0.000 | 50370 |
| trig_chain | track_a | 0.893 ± 0.000 | 0.868 ± 0.000 | 0.936 ± 0.000 | 0.064 ± 0.000 | 50370 |
| q_noent | track_a | 0.885 ± 0.000 | 0.862 ± 0.000 | 0.942 ± 0.000 | 0.064 ± 0.000 | 50370 |
| q_chain | track_a | 0.893 ± 0.000 | 0.868 ± 0.000 | 0.936 ± 0.000 | 0.064 ± 0.000 | 50370 |
| q_all | track_a | 0.897 ± 0.000 | 0.873 ± 0.000 | 0.946 ± 0.000 | 0.057 ± 0.000 | 50370 |
| smallcnn | track_b | 0.894 ± 0.000 | 0.871 ± 0.000 | 0.945 ± 0.000 | 0.062 ± 0.000 | 420610 |
| resnet18 | track_b | 0.878 ± 0.000 | 0.843 ± 0.000 | 0.959 ± 0.000 | 0.097 ± 0.000 | 11168706 |
| fouriernet | track_b | 0.880 ± 0.000 | 0.850 ± 0.000 | 0.947 ± 0.000 | 0.072 ± 0.000 | 266882 |
| trainable_vqc | track_b | 0.899 ± 0.000 | 0.876 ± 0.000 | 0.938 ± 0.000 | 0.068 ± 0.000 | 50386 |
| reupload_vqc | track_b | 0.867 ± 0.000 | 0.839 ± 0.000 | 0.935 ± 0.000 | 0.068 ± 0.000 | 50394 |
| hybrid_qcnn | track_b | 0.889 ± 0.000 | 0.860 ± 0.000 | 0.943 ± 0.000 | 0.066 ± 0.000 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 22 | 0.061 | 0.079 | False |
| track_b | 22 | 0.032 | 0.038 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k2 | asr_any_k3 | asr_any_k5 | asr_any_k10 | asr_any_auc |
|---|---|---|---|---|---|---|
| frozen_conv | 0.007 ± 0.000 | 0.068 ± 0.000 | 0.178 ± 0.000 | 0.295 ± 0.000 | 0.815 ± 0.000 | 0.273 ± 0.000 |
| frozen_mlp | 0.151 ± 0.000 | 0.329 ± 0.000 | 0.555 ± 0.000 | 0.918 ± 0.000 | 1.000 ± 0.000 | 0.590 ± 0.000 |
| fourier | 0.041 ± 0.000 | 0.082 ± 0.000 | 0.144 ± 0.000 | 0.219 ± 0.000 | 0.555 ± 0.000 | 0.208 ± 0.000 |
| trig_chain | 0.062 ± 0.000 | 0.226 ± 0.000 | 0.349 ± 0.000 | 0.616 ± 0.000 | 1.000 ± 0.000 | 0.451 ± 0.000 |
| q_noent | 0.007 ± 0.000 | 0.021 ± 0.000 | 0.055 ± 0.000 | 0.089 ± 0.000 | 0.329 ± 0.000 | 0.100 ± 0.000 |
| q_chain | 0.062 ± 0.000 | 0.226 ± 0.000 | 0.349 ± 0.000 | 0.616 ± 0.000 | 1.000 ± 0.000 | 0.451 ± 0.000 |
| q_all | 0.034 ± 0.000 | 0.178 ± 0.000 | 0.260 ± 0.000 | 0.459 ± 0.000 | 0.932 ± 0.000 | 0.373 ± 0.000 |
| smallcnn | 0.027 ± 0.000 | 0.123 ± 0.000 | 0.219 ± 0.000 | 0.390 ± 0.000 | 0.767 ± 0.000 | 0.305 ± 0.000 |
| resnet18 | 0.048 ± 0.000 | 0.130 ± 0.000 | 0.281 ± 0.000 | 0.459 ± 0.000 | 0.884 ± 0.000 | 0.360 ± 0.000 |
| fouriernet | 0.000 ± 0.000 | 0.014 ± 0.000 | 0.068 ± 0.000 | 0.205 ± 0.000 | 0.582 ± 0.000 | 0.174 ± 0.000 |
| trainable_vqc | 0.041 ± 0.000 | 0.068 ± 0.000 | 0.192 ± 0.000 | 0.342 ± 0.000 | 0.801 ± 0.000 | 0.289 ± 0.000 |
| reupload_vqc | 0.034 ± 0.000 | 0.075 ± 0.000 | 0.164 ± 0.000 | 0.274 ± 0.000 | 0.842 ± 0.000 | 0.278 ± 0.000 |
| hybrid_qcnn | 0.041 ± 0.000 | 0.137 ± 0.000 | 0.226 ± 0.000 | 0.363 ± 0.000 | 0.685 ± 0.000 | 0.290 ± 0.000 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.158 ± 0.000 | 0.390 ± 0.000 | 0.973 ± 0.000 | 1.000 ± 0.000 |
| frozen_mlp | 0.363 ± 0.000 | 0.911 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fourier | 0.199 ± 0.000 | 0.637 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| trig_chain | 0.082 ± 0.000 | 0.349 ± 0.000 | 0.904 ± 0.000 | 1.000 ± 0.000 |
| q_noent | 0.075 ± 0.000 | 0.322 ± 0.000 | 0.842 ± 0.000 | 1.000 ± 0.000 |
| q_chain | 0.082 ± 0.000 | 0.349 ± 0.000 | 0.904 ± 0.000 | 1.000 ± 0.000 |
| q_all | 0.205 ± 0.000 | 0.541 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| smallcnn | 0.144 ± 0.000 | 0.425 ± 0.000 | 0.979 ± 0.000 | 1.000 ± 0.000 |
| resnet18 | 0.233 ± 0.000 | 0.767 ± 0.000 | 0.993 ± 0.000 | 1.000 ± 0.000 |
| fouriernet | 0.089 ± 0.000 | 0.322 ± 0.000 | 0.911 ± 0.000 | 1.000 ± 0.000 |
| trainable_vqc | 0.158 ± 0.000 | 0.459 ± 0.000 | 0.979 ± 0.000 | 1.000 ± 0.000 |
| reupload_vqc | 0.295 ± 0.000 | 0.918 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.151 ± 0.000 | 0.418 ± 0.000 | 0.808 ± 0.000 | 0.808 ± 0.000 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=1 seeds the smallest attainable two-sided exact p is 1.0000. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 1 | -0.351 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_connectivity | q_chain | q_all | 1 | 0.078 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_all | q_noent | q_all | 1 | -0.273 |  |  |  | 1.000 | 1.000 |
| H2_equivalence_control | q_chain | trig_chain | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 1 | -0.108 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 1 | -0.140 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 1 | 0.100 |  |  |  | 1.000 | 1.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 1 | -0.016 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 1 | -0.011 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 1 | 0.104 |  |  |  | 1.000 | 1.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 1 | -0.015 |  |  |  | 1.000 | 1.000 |
| H5_depth | resnet18 | smallcnn | 1 | 0.055 |  |  |  | 1.000 | 1.000 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 146 | -0.351 | -0.379 | -0.323 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 146 | 0.078 | 0.058 | 0.097 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 146 | -0.273 | -0.301 | -0.244 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 146 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 146 | -0.108 | -0.140 | -0.077 | 0.000 | 0.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 146 | -0.140 | -0.168 | -0.111 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 146 | 0.100 | 0.071 | 0.129 | 0.000 | 0.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 146 | -0.016 | -0.045 | 0.012 | 0.313 | 0.418 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 146 | -0.011 | -0.041 | 0.022 | 0.557 | 0.607 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 146 | 0.104 | 0.070 | 0.138 | 0.000 | 0.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 146 | -0.015 | -0.047 | 0.016 | 0.408 | 0.489 |
| H5_depth | resnet18 | smallcnn | 146 | 0.055 | 0.016 | 0.092 | 0.006 | 0.008 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.114 | 0.136 | 42 |
| classical→quantum | 0.140 | 0.189 | 42 |
| quantum→classical | 0.168 | 0.212 | 42 |
| quantum→quantum | 0.175 | 0.167 | 30 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.025 | 0.629 |
| fouriernet | 0.001 | 0.493 |
| frozen_conv | 0.018 | 0.438 |
| frozen_mlp | 0.044 | 0.634 |
| hybrid_qcnn | 0.053 | 0.619 |
| q_all | 0.014 | 0.655 |
| q_chain | 0.011 | 0.690 |
| q_noent | 0.106 | 0.573 |
| resnet18 | 0.022 | 0.568 |
| reupload_vqc | 0.072 | 0.590 |
| smallcnn | 0.013 | 0.427 |
| trainable_vqc | 0.012 | 0.619 |
| trig_chain | 0.011 | 0.690 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 22.000 | 170.500 | 5.111 | 0.767 | 0.643 | 11.479 | 1.000 | 10.708 |
| fouriernet | 22.000 | 109.000 | 4.569 | 0.686 | 0.797 | 12.360 | 1.000 | 10.708 |
| frozen_conv | 22.000 | 176.000 | 4.508 | 0.676 | 0.765 | 11.773 | 1.000 | 10.708 |
| frozen_mlp | 22.000 | 471.500 | 4.917 | 0.738 | 0.663 | 11.171 | 1.000 | 10.708 |
| hybrid_qcnn | 22.000 | 237.000 | 5.695 | 0.855 | 0.476 | 11.021 | 1.000 | 10.708 |
| q_all | 22.000 | 286.500 | 4.763 | 0.715 | 0.721 | 11.225 | 1.000 | 10.708 |
| q_chain | 22.000 | 330.500 | 4.791 | 0.719 | 0.724 | 10.676 | 1.000 | 10.708 |
| q_noent | 22.000 | 69.500 | 4.378 | 0.657 | 0.839 | 11.839 | 1.000 | 10.708 |
| resnet18 | 22.000 | 277.500 | 5.531 | 0.830 | 0.541 | 9.579 | 1.000 | 10.708 |
| reupload_vqc | 22.000 | 147.000 | 5.275 | 0.791 | 0.590 | 11.581 | 1.000 | 10.708 |
| smallcnn | 22.000 | 232.000 | 5.549 | 0.833 | 0.521 | 11.719 | 1.000 | 10.708 |
| trainable_vqc | 22.000 | 213.500 | 4.598 | 0.690 | 0.751 | 10.917 | 1.000 | 10.708 |
| trig_chain | 22.000 | 330.500 | 4.791 | 0.719 | 0.724 | 10.676 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 22.000 | 4.200 | 0.586 | 0.000 | 146.000 |
| fouriernet | 22.000 | 4.200 | 0.544 | 0.004 | 146.000 |
| frozen_conv | 22.000 | 4.200 | 0.535 | 0.017 | 146.000 |
| frozen_mlp | 22.000 | 4.200 | 0.675 | 0.000 | 146.000 |
| hybrid_qcnn | 22.000 | 4.200 | 0.638 | 0.000 | 146.000 |
| q_all | 22.000 | 4.200 | 0.590 | 0.000 | 146.000 |
| q_chain | 22.000 | 4.200 | 0.685 | 0.000 | 146.000 |
| q_noent | 22.000 | 4.200 | 0.415 | 0.018 | 146.000 |
| resnet18 | 22.000 | 4.200 | 0.491 | 0.000 | 146.000 |
| reupload_vqc | 22.000 | 4.200 | 0.547 | 0.000 | 146.000 |
| smallcnn | 22.000 | 4.200 | 0.532 | 0.000 | 146.000 |
| trainable_vqc | 22.000 | 4.200 | 0.584 | 0.000 | 146.000 |
| trig_chain | 22.000 | 4.200 | 0.685 | 0.000 | 146.000 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 22.000 | 0.461 | 0.000 | 78.000 |

## Figures

See `/kaggle/working/QMedAdversaries/figures/pneumoniamnist/by_seed/seed_22` (PNG + vector PDF).
