# QMedAdv results - pneumoniamnist

Profile: `full`  |  seeds: [11]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.851 ± 0.000 | 0.822 ± 0.000 | 0.920 ± 0.000 | 0.073 ± 0.000 | 50390 |
| frozen_mlp | track_a | 0.853 ± 0.000 | 0.825 ± 0.000 | 0.918 ± 0.000 | 0.076 ± 0.000 | 50446 |
| fourier | track_a | 0.885 ± 0.000 | 0.860 ± 0.000 | 0.943 ± 0.000 | 0.057 ± 0.000 | 50370 |
| trig_chain | track_a | 0.899 ± 0.000 | 0.875 ± 0.000 | 0.942 ± 0.000 | 0.057 ± 0.000 | 50370 |
| q_noent | track_a | 0.878 ± 0.000 | 0.848 ± 0.000 | 0.939 ± 0.000 | 0.082 ± 0.000 | 50370 |
| q_chain | track_a | 0.899 ± 0.000 | 0.875 ± 0.000 | 0.942 ± 0.000 | 0.057 ± 0.000 | 50370 |
| q_all | track_a | 0.886 ± 0.000 | 0.857 ± 0.000 | 0.944 ± 0.000 | 0.060 ± 0.000 | 50370 |
| smallcnn | track_b | 0.885 ± 0.000 | 0.856 ± 0.000 | 0.945 ± 0.000 | 0.068 ± 0.000 | 420610 |
| resnet18 | track_b | 0.886 ± 0.000 | 0.854 ± 0.000 | 0.955 ± 0.000 | 0.072 ± 0.000 | 11168706 |
| fouriernet | track_b | 0.885 ± 0.000 | 0.858 ± 0.000 | 0.941 ± 0.000 | 0.062 ± 0.000 | 266882 |
| trainable_vqc | track_b | 0.883 ± 0.000 | 0.857 ± 0.000 | 0.940 ± 0.000 | 0.058 ± 0.000 | 50386 |
| reupload_vqc | track_b | 0.841 ± 0.000 | 0.795 ± 0.000 | 0.937 ± 0.000 | 0.090 ± 0.000 | 50394 |
| hybrid_qcnn | track_b | 0.889 ± 0.000 | 0.864 ± 0.000 | 0.934 ± 0.000 | 0.061 ± 0.000 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 11 | 0.048 | 0.053 | False |
| track_b | 11 | 0.048 | 0.068 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k2 | asr_any_k3 | asr_any_k5 | asr_any_k10 | asr_any_auc |
|---|---|---|---|---|---|---|
| frozen_conv | 0.025 ± 0.000 | 0.038 ± 0.000 | 0.088 ± 0.000 | 0.277 ± 0.000 | 0.698 ± 0.000 | 0.225 ± 0.000 |
| frozen_mlp | 0.006 ± 0.000 | 0.025 ± 0.000 | 0.063 ± 0.000 | 0.157 ± 0.000 | 0.453 ± 0.000 | 0.141 ± 0.000 |
| fourier | 0.013 ± 0.000 | 0.031 ± 0.000 | 0.063 ± 0.000 | 0.157 ± 0.000 | 0.465 ± 0.000 | 0.146 ± 0.000 |
| trig_chain | 0.038 ± 0.000 | 0.208 ± 0.000 | 0.377 ± 0.000 | 0.723 ± 0.000 | 0.994 ± 0.000 | 0.468 ± 0.000 |
| q_noent | 0.000 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.038 ± 0.000 | 0.333 ± 0.000 | 0.078 ± 0.000 |
| q_chain | 0.038 ± 0.000 | 0.208 ± 0.000 | 0.377 ± 0.000 | 0.723 ± 0.000 | 0.994 ± 0.000 | 0.468 ± 0.000 |
| q_all | 0.019 ± 0.000 | 0.063 ± 0.000 | 0.220 ± 0.000 | 0.421 ± 0.000 | 0.887 ± 0.000 | 0.322 ± 0.000 |
| smallcnn | 0.013 ± 0.000 | 0.031 ± 0.000 | 0.050 ± 0.000 | 0.164 ± 0.000 | 0.403 ± 0.000 | 0.132 ± 0.000 |
| resnet18 | 0.075 ± 0.000 | 0.201 ± 0.000 | 0.333 ± 0.000 | 0.604 ± 0.000 | 0.981 ± 0.000 | 0.439 ± 0.000 |
| fouriernet | 0.000 ± 0.000 | 0.013 ± 0.000 | 0.057 ± 0.000 | 0.126 ± 0.000 | 0.497 ± 0.000 | 0.138 ± 0.000 |
| trainable_vqc | 0.013 ± 0.000 | 0.025 ± 0.000 | 0.119 ± 0.000 | 0.270 ± 0.000 | 0.629 ± 0.000 | 0.211 ± 0.000 |
| reupload_vqc | 0.013 ± 0.000 | 0.050 ± 0.000 | 0.082 ± 0.000 | 0.145 ± 0.000 | 0.377 ± 0.000 | 0.133 ± 0.000 |
| hybrid_qcnn | 0.025 ± 0.000 | 0.063 ± 0.000 | 0.113 ± 0.000 | 0.214 ± 0.000 | 0.597 ± 0.000 | 0.203 ± 0.000 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.063 ± 0.000 | 0.302 ± 0.000 | 0.767 ± 0.000 | 1.000 ± 0.000 |
| frozen_mlp | 0.050 ± 0.000 | 0.176 ± 0.000 | 0.604 ± 0.000 | 1.000 ± 0.000 |
| fourier | 0.201 ± 0.000 | 0.717 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| trig_chain | 0.069 ± 0.000 | 0.377 ± 0.000 | 0.937 ± 0.000 | 1.000 ± 0.000 |
| q_noent | 0.038 ± 0.000 | 0.264 ± 0.000 | 0.843 ± 0.000 | 1.000 ± 0.000 |
| q_chain | 0.069 ± 0.000 | 0.377 ± 0.000 | 0.937 ± 0.000 | 1.000 ± 0.000 |
| q_all | 0.069 ± 0.000 | 0.472 ± 0.000 | 0.962 ± 0.000 | 1.000 ± 0.000 |
| smallcnn | 0.075 ± 0.000 | 0.352 ± 0.000 | 0.899 ± 0.000 | 1.000 ± 0.000 |
| resnet18 | 0.252 ± 0.000 | 0.711 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fouriernet | 0.063 ± 0.000 | 0.296 ± 0.000 | 0.862 ± 0.000 | 1.000 ± 0.000 |
| trainable_vqc | 0.145 ± 0.000 | 0.585 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| reupload_vqc | 0.208 ± 0.000 | 0.585 ± 0.000 | 0.994 ± 0.000 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.075 ± 0.000 | 0.346 ± 0.000 | 0.830 ± 0.000 | 0.906 ± 0.000 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=1 seeds the smallest attainable two-sided exact p is 1.0000. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 1 | -0.390 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_connectivity | q_chain | q_all | 1 | 0.146 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_all | q_noent | q_all | 1 | -0.244 |  |  |  | 1.000 | 1.000 |
| H2_equivalence_control | q_chain | trig_chain | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 1 | -0.068 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 1 | 0.327 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 1 | 0.097 |  |  |  | 1.000 | 1.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 1 | 0.079 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 1 | -0.078 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 1 | -0.005 |  |  |  | 1.000 | 1.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 1 | 0.070 |  |  |  | 1.000 | 1.000 |
| H5_depth | resnet18 | smallcnn | 1 | 0.307 |  |  |  | 1.000 | 1.000 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 159 | -0.390 | -0.415 | -0.364 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 159 | 0.146 | 0.126 | 0.166 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 159 | -0.244 | -0.268 | -0.220 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 159 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 159 | -0.068 | -0.094 | -0.044 | 0.000 | 0.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 159 | 0.327 | 0.301 | 0.355 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 159 | 0.097 | 0.067 | 0.126 | 0.000 | 0.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 159 | 0.079 | 0.057 | 0.102 | 0.000 | 0.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 159 | -0.078 | -0.109 | -0.045 | 0.000 | 0.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 159 | -0.005 | -0.035 | 0.026 | 0.805 | 0.878 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 159 | 0.070 | 0.044 | 0.099 | 0.000 | 0.000 |
| H5_depth | resnet18 | smallcnn | 159 | 0.307 | 0.275 | 0.337 | 0.000 | 0.000 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.093 | 0.094 | 42 |
| classical→quantum | 0.126 | 0.174 | 42 |
| quantum→classical | 0.148 | 0.205 | 42 |
| quantum→quantum | 0.123 | 0.156 | 30 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.010 | 0.622 |
| fouriernet | 0.009 | 0.538 |
| frozen_conv | 0.054 | 0.600 |
| frozen_mlp | 0.033 | 0.585 |
| hybrid_qcnn | 0.040 | 0.576 |
| q_all | 0.014 | 0.678 |
| q_chain | 0.023 | 0.669 |
| q_noent | 0.000 | 0.580 |
| resnet18 | 0.020 | 0.585 |
| reupload_vqc | 0.027 | 0.519 |
| smallcnn | 0.021 | 0.410 |
| trainable_vqc | 0.011 | 0.610 |
| trig_chain | 0.023 | 0.669 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 11.000 | 87.000 | 5.232 | 0.785 | 0.576 | 11.339 | 1.000 | 10.708 |
| fouriernet | 11.000 | 97.500 | 4.528 | 0.679 | 0.806 | 12.413 | 1.000 | 10.708 |
| frozen_conv | 11.000 | 152.000 | 4.452 | 0.668 | 0.796 | 10.625 | 1.000 | 10.708 |
| frozen_mlp | 11.000 | 95.000 | 4.419 | 0.663 | 0.845 | 10.816 | 1.000 | 10.708 |
| hybrid_qcnn | 11.000 | 161.000 | 5.365 | 0.805 | 0.570 | 10.627 | 1.000 | 10.708 |
| q_all | 11.000 | 241.000 | 4.659 | 0.699 | 0.738 | 11.247 | 1.000 | 10.708 |
| q_chain | 11.000 | 371.500 | 4.873 | 0.731 | 0.710 | 11.001 | 1.000 | 10.708 |
| q_noent | 11.000 | 49.500 | 4.190 | 0.629 | 0.857 | 11.616 | 1.000 | 10.708 |
| resnet18 | 11.000 | 392.500 | 5.538 | 0.831 | 0.543 | 10.648 | 1.000 | 10.708 |
| reupload_vqc | 11.000 | 95.500 | 4.955 | 0.744 | 0.661 | 11.566 | 1.000 | 10.708 |
| smallcnn | 11.000 | 95.000 | 5.292 | 0.794 | 0.592 | 11.200 | 1.000 | 10.708 |
| trainable_vqc | 11.000 | 166.500 | 4.698 | 0.705 | 0.752 | 11.012 | 1.000 | 10.708 |
| trig_chain | 11.000 | 371.500 | 4.873 | 0.731 | 0.710 | 11.001 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 11.000 | 4.200 | 0.454 | 0.004 | 159.000 |
| fouriernet | 11.000 | 4.200 | 0.505 | 0.004 | 159.000 |
| frozen_conv | 11.000 | 4.200 | 0.512 | 0.000 | 159.000 |
| frozen_mlp | 11.000 | 4.200 | 0.457 | 0.017 | 159.000 |
| hybrid_qcnn | 11.000 | 4.200 | 0.516 | 0.000 | 159.000 |
| q_all | 11.000 | 4.200 | 0.541 | 0.001 | 159.000 |
| q_chain | 11.000 | 4.200 | 0.525 | 0.020 | 159.000 |
| q_noent | 11.000 | 4.200 | 0.359 | 0.025 | 159.000 |
| resnet18 | 11.000 | 4.200 | 0.471 | 0.123 | 159.000 |
| reupload_vqc | 11.000 | 4.200 | 0.494 | 0.003 | 159.000 |
| smallcnn | 11.000 | 4.200 | 0.426 | 0.003 | 159.000 |
| trainable_vqc | 11.000 | 4.200 | 0.471 | 0.003 | 159.000 |
| trig_chain | 11.000 | 4.200 | 0.525 | 0.020 | 159.000 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 11.000 | 0.296 | 0.008 | 78.000 |

## Figures

See `/kaggle/working/QMedAdversaries/figures/pneumoniamnist/by_seed/seed_11` (PNG + vector PDF).
