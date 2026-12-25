# QMedAdv results - pneumoniamnist

Profile: `full`  |  seeds: [33]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.859 ± 0.000 | 0.821 ± 0.000 | 0.920 ± 0.000 | 0.083 ± 0.000 | 50390 |
| frozen_mlp | track_a | 0.849 ± 0.000 | 0.810 ± 0.000 | 0.919 ± 0.000 | 0.085 ± 0.000 | 50446 |
| fourier | track_a | 0.891 ± 0.000 | 0.868 ± 0.000 | 0.942 ± 0.000 | 0.054 ± 0.000 | 50370 |
| trig_chain | track_a | 0.886 ± 0.000 | 0.857 ± 0.000 | 0.941 ± 0.000 | 0.067 ± 0.000 | 50370 |
| q_noent | track_a | 0.881 ± 0.000 | 0.850 ± 0.000 | 0.941 ± 0.000 | 0.067 ± 0.000 | 50370 |
| q_chain | track_a | 0.886 ± 0.000 | 0.857 ± 0.000 | 0.941 ± 0.000 | 0.067 ± 0.000 | 50370 |
| q_all | track_a | 0.896 ± 0.000 | 0.870 ± 0.000 | 0.940 ± 0.000 | 0.063 ± 0.000 | 50370 |
| smallcnn | track_b | 0.875 ± 0.000 | 0.839 ± 0.000 | 0.944 ± 0.000 | 0.075 ± 0.000 | 420610 |
| resnet18 | track_b | 0.896 ± 0.000 | 0.867 ± 0.000 | 0.966 ± 0.000 | 0.075 ± 0.000 | 11168706 |
| fouriernet | track_b | 0.878 ± 0.000 | 0.850 ± 0.000 | 0.945 ± 0.000 | 0.069 ± 0.000 | 266882 |
| trainable_vqc | track_b | 0.877 ± 0.000 | 0.847 ± 0.000 | 0.933 ± 0.000 | 0.064 ± 0.000 | 50386 |
| reupload_vqc | track_b | 0.883 ± 0.000 | 0.856 ± 0.000 | 0.941 ± 0.000 | 0.067 ± 0.000 | 50394 |
| hybrid_qcnn | track_b | 0.875 ± 0.000 | 0.841 ± 0.000 | 0.942 ± 0.000 | 0.062 ± 0.000 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 33 | 0.046 | 0.059 | False |
| track_b | 33 | 0.021 | 0.028 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k2 | asr_any_k3 | asr_any_k5 | asr_any_k10 | asr_any_auc |
|---|---|---|---|---|---|---|
| frozen_conv | 0.026 ± 0.000 | 0.065 ± 0.000 | 0.116 ± 0.000 | 0.206 ± 0.000 | 0.490 ± 0.000 | 0.181 ± 0.000 |
| frozen_mlp | 0.039 ± 0.000 | 0.084 ± 0.000 | 0.129 ± 0.000 | 0.265 ± 0.000 | 0.632 ± 0.000 | 0.230 ± 0.000 |
| fourier | 0.019 ± 0.000 | 0.032 ± 0.000 | 0.065 ± 0.000 | 0.135 ± 0.000 | 0.381 ± 0.000 | 0.126 ± 0.000 |
| trig_chain | 0.058 ± 0.000 | 0.181 ± 0.000 | 0.310 ± 0.000 | 0.716 ± 0.000 | 0.994 ± 0.000 | 0.452 ± 0.000 |
| q_noent | 0.013 ± 0.000 | 0.019 ± 0.000 | 0.032 ± 0.000 | 0.077 ± 0.000 | 0.239 ± 0.000 | 0.076 ± 0.000 |
| q_chain | 0.058 ± 0.000 | 0.181 ± 0.000 | 0.310 ± 0.000 | 0.716 ± 0.000 | 0.994 ± 0.000 | 0.452 ± 0.000 |
| q_all | 0.032 ± 0.000 | 0.065 ± 0.000 | 0.129 ± 0.000 | 0.355 ± 0.000 | 0.871 ± 0.000 | 0.290 ± 0.000 |
| smallcnn | 0.026 ± 0.000 | 0.058 ± 0.000 | 0.110 ± 0.000 | 0.174 ± 0.000 | 0.458 ± 0.000 | 0.165 ± 0.000 |
| resnet18 | 0.045 ± 0.000 | 0.148 ± 0.000 | 0.265 ± 0.000 | 0.568 ± 0.000 | 0.987 ± 0.000 | 0.403 ± 0.000 |
| fouriernet | 0.000 ± 0.000 | 0.039 ± 0.000 | 0.084 ± 0.000 | 0.168 ± 0.000 | 0.594 ± 0.000 | 0.177 ± 0.000 |
| trainable_vqc | 0.006 ± 0.000 | 0.039 ± 0.000 | 0.084 ± 0.000 | 0.181 ± 0.000 | 0.516 ± 0.000 | 0.165 ± 0.000 |
| reupload_vqc | 0.013 ± 0.000 | 0.039 ± 0.000 | 0.116 ± 0.000 | 0.226 ± 0.000 | 0.574 ± 0.000 | 0.194 ± 0.000 |
| hybrid_qcnn | 0.026 ± 0.000 | 0.181 ± 0.000 | 0.303 ± 0.000 | 0.613 ± 0.000 | 0.981 ± 0.000 | 0.421 ± 0.000 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.071 ± 0.000 | 0.213 ± 0.000 | 0.626 ± 0.000 | 1.000 ± 0.000 |
| frozen_mlp | 0.084 ± 0.000 | 0.245 ± 0.000 | 0.703 ± 0.000 | 1.000 ± 0.000 |
| fourier | 0.161 ± 0.000 | 0.677 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| trig_chain | 0.071 ± 0.000 | 0.323 ± 0.000 | 0.968 ± 0.000 | 1.000 ± 0.000 |
| q_noent | 0.058 ± 0.000 | 0.226 ± 0.000 | 0.781 ± 0.000 | 1.000 ± 0.000 |
| q_chain | 0.071 ± 0.000 | 0.323 ± 0.000 | 0.968 ± 0.000 | 1.000 ± 0.000 |
| q_all | 0.058 ± 0.000 | 0.361 ± 0.000 | 0.987 ± 0.000 | 1.000 ± 0.000 |
| smallcnn | 0.110 ± 0.000 | 0.323 ± 0.000 | 0.916 ± 0.000 | 1.000 ± 0.000 |
| resnet18 | 0.239 ± 0.000 | 0.865 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fouriernet | 0.084 ± 0.000 | 0.258 ± 0.000 | 0.884 ± 0.000 | 1.000 ± 0.000 |
| trainable_vqc | 0.052 ± 0.000 | 0.226 ± 0.000 | 0.748 ± 0.000 | 1.000 ± 0.000 |
| reupload_vqc | 0.245 ± 0.000 | 0.794 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.181 ± 0.000 | 0.561 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=1 seeds the smallest attainable two-sided exact p is 1.0000. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 1 | -0.375 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_connectivity | q_chain | q_all | 1 | 0.161 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_all | q_noent | q_all | 1 | -0.214 |  |  |  | 1.000 | 1.000 |
| H2_equivalence_control | q_chain | trig_chain | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 1 | -0.050 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 1 | 0.222 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 1 | 0.110 |  |  |  | 1.000 | 1.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 1 | 0.028 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 1 | 0.017 |  |  |  | 1.000 | 1.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 1 | 0.255 |  |  |  | 1.000 | 1.000 |
| H5_depth | resnet18 | smallcnn | 1 | 0.237 |  |  |  | 1.000 | 1.000 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 155 | -0.375 | -0.405 | -0.346 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 155 | 0.161 | 0.142 | 0.181 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 155 | -0.214 | -0.241 | -0.187 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 155 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 155 | -0.050 | -0.077 | -0.023 | 0.000 | 0.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 155 | 0.222 | 0.192 | 0.250 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 155 | 0.110 | 0.080 | 0.138 | 0.000 | 0.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 155 | -0.000 | -0.027 | 0.026 | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 155 | 0.028 | -0.001 | 0.058 | 0.075 | 0.100 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 155 | 0.017 | -0.009 | 0.044 | 0.269 | 0.323 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 155 | 0.255 | 0.225 | 0.285 | 0.000 | 0.000 |
| H5_depth | resnet18 | smallcnn | 155 | 0.237 | 0.205 | 0.268 | 0.000 | 0.000 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.105 | 0.098 | 42 |
| classical→quantum | 0.142 | 0.168 | 42 |
| quantum→classical | 0.165 | 0.221 | 42 |
| quantum→quantum | 0.189 | 0.175 | 30 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.006 | 0.616 |
| fouriernet | 0.013 | 0.568 |
| frozen_conv | 0.034 | 0.612 |
| frozen_mlp | 0.054 | 0.607 |
| hybrid_qcnn | 0.039 | 0.738 |
| q_all | 0.053 | 0.678 |
| q_chain | 0.047 | 0.685 |
| q_noent | 0.078 | 0.654 |
| resnet18 | 0.035 | 0.578 |
| reupload_vqc | 0.007 | 0.583 |
| smallcnn | 0.041 | 0.576 |
| trainable_vqc | 0.008 | 0.675 |
| trig_chain | 0.047 | 0.685 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 33.000 | 84.000 | 4.940 | 0.741 | 0.688 | 11.393 | 1.000 | 10.708 |
| fouriernet | 33.000 | 111.000 | 4.626 | 0.694 | 0.793 | 11.655 | 1.000 | 10.708 |
| frozen_conv | 33.000 | 130.000 | 4.466 | 0.670 | 0.759 | 11.505 | 1.000 | 10.708 |
| frozen_mlp | 33.000 | 173.500 | 4.568 | 0.685 | 0.740 | 11.349 | 1.000 | 10.708 |
| hybrid_qcnn | 33.000 | 379.500 | 5.851 | 0.878 | 0.449 | 10.340 | 1.000 | 10.708 |
| q_all | 33.000 | 198.500 | 4.595 | 0.690 | 0.745 | 11.039 | 1.000 | 10.708 |
| q_chain | 33.000 | 334.500 | 4.839 | 0.726 | 0.712 | 10.968 | 1.000 | 10.708 |
| q_noent | 33.000 | 58.500 | 4.465 | 0.670 | 0.835 | 11.303 | 1.000 | 10.708 |
| resnet18 | 33.000 | 331.500 | 5.588 | 0.838 | 0.533 | 10.226 | 1.000 | 10.708 |
| reupload_vqc | 33.000 | 126.000 | 5.025 | 0.754 | 0.662 | 11.014 | 1.000 | 10.708 |
| smallcnn | 33.000 | 132.500 | 5.526 | 0.829 | 0.502 | 11.246 | 1.000 | 10.708 |
| trainable_vqc | 33.000 | 126.000 | 4.641 | 0.696 | 0.740 | 12.295 | 1.000 | 10.708 |
| trig_chain | 33.000 | 334.500 | 4.839 | 0.726 | 0.712 | 10.968 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 33.000 | 4.200 | 0.475 | 0.001 | 155.000 |
| fouriernet | 33.000 | 4.200 | 0.576 | 0.000 | 155.000 |
| frozen_conv | 33.000 | 4.200 | 0.564 | 0.000 | 155.000 |
| frozen_mlp | 33.000 | 4.200 | 0.598 | 0.000 | 155.000 |
| hybrid_qcnn | 33.000 | 4.200 | 0.475 | 0.036 | 155.000 |
| q_all | 33.000 | 4.200 | 0.534 | 0.000 | 155.000 |
| q_chain | 33.000 | 4.200 | 0.539 | 0.017 | 155.000 |
| q_noent | 33.000 | 4.200 | 0.384 | 0.004 | 155.000 |
| resnet18 | 33.000 | 4.200 | 0.456 | 0.084 | 155.000 |
| reupload_vqc | 33.000 | 4.200 | 0.519 | 0.003 | 155.000 |
| smallcnn | 33.000 | 4.200 | 0.496 | 0.000 | 155.000 |
| trainable_vqc | 33.000 | 4.200 | 0.477 | 0.017 | 155.000 |
| trig_chain | 33.000 | 4.200 | 0.539 | 0.017 | 155.000 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 33.000 | 0.474 | 0.000 | 78.000 |

## Figures

See `/kaggle/working/QMedAdversaries/figures/pneumoniamnist/by_seed/seed_33` (PNG + vector PDF).
