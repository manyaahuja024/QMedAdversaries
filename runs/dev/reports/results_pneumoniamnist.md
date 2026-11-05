# QMedAdv results - pneumoniamnist

Profile: `dev`  |  seeds: [11]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.854 ± 0.000 | 0.825 ± 0.000 | 0.921 ± 0.000 | 0.071 ± 0.000 | 50390 |
| frozen_mlp | track_a | 0.848 ± 0.000 | 0.810 ± 0.000 | 0.917 ± 0.000 | 0.080 ± 0.000 | 50446 |
| fourier | track_a | 0.883 ± 0.000 | 0.855 ± 0.000 | 0.950 ± 0.000 | 0.073 ± 0.000 | 50370 |
| trig_chain | track_a | 0.877 ± 0.000 | 0.842 ± 0.000 | 0.941 ± 0.000 | 0.074 ± 0.000 | 50370 |
| q_noent | track_a | 0.885 ± 0.000 | 0.855 ± 0.000 | 0.941 ± 0.000 | 0.067 ± 0.000 | 50370 |
| q_chain | track_a | 0.877 ± 0.000 | 0.842 ± 0.000 | 0.941 ± 0.000 | 0.074 ± 0.000 | 50370 |
| q_all | track_a | 0.893 ± 0.000 | 0.865 ± 0.000 | 0.941 ± 0.000 | 0.065 ± 0.000 | 50370 |
| smallcnn | track_b | 0.897 ± 0.000 | 0.874 ± 0.000 | 0.944 ± 0.000 | 0.055 ± 0.000 | 420610 |
| resnet18 | track_b | 0.883 ± 0.000 | 0.849 ± 0.000 | 0.953 ± 0.000 | 0.091 ± 0.000 | 11168706 |
| fouriernet | track_b | 0.881 ± 0.000 | 0.855 ± 0.000 | 0.940 ± 0.000 | 0.060 ± 0.000 | 266882 |
| trainable_vqc | track_b | 0.873 ± 0.000 | 0.837 ± 0.000 | 0.939 ± 0.000 | 0.077 ± 0.000 | 50386 |
| reupload_vqc | track_b | 0.845 ± 0.000 | 0.800 ± 0.000 | 0.936 ± 0.000 | 0.093 ± 0.000 | 50394 |
| hybrid_qcnn | track_b | 0.893 ± 0.000 | 0.867 ± 0.000 | 0.935 ± 0.000 | 0.058 ± 0.000 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 11 | 0.045 | 0.056 | False |
| track_b | 11 | 0.053 | 0.075 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k3 | asr_any_k5 | asr_any_auc |
|---|---|---|---|---|
| frozen_conv | 0.026 ± 0.000 | 0.105 ± 0.000 | 0.276 ± 0.000 | 0.136 ± 0.000 |
| frozen_mlp | 0.000 ± 0.000 | 0.053 ± 0.000 | 0.118 ± 0.000 | 0.057 ± 0.000 |
| fourier | 0.013 ± 0.000 | 0.039 ± 0.000 | 0.158 ± 0.000 | 0.070 ± 0.000 |
| trig_chain | 0.039 ± 0.000 | 0.434 ± 0.000 | 0.763 ± 0.000 | 0.412 ± 0.000 |
| q_noent | 0.013 ± 0.000 | 0.066 ± 0.000 | 0.105 ± 0.000 | 0.061 ± 0.000 |
| q_chain | 0.039 ± 0.000 | 0.434 ± 0.000 | 0.763 ± 0.000 | 0.412 ± 0.000 |
| q_all | 0.026 ± 0.000 | 0.237 ± 0.000 | 0.461 ± 0.000 | 0.241 ± 0.000 |
| smallcnn | 0.000 ± 0.000 | 0.053 ± 0.000 | 0.197 ± 0.000 | 0.083 ± 0.000 |
| resnet18 | 0.066 ± 0.000 | 0.342 ± 0.000 | 0.645 ± 0.000 | 0.351 ± 0.000 |
| fouriernet | 0.026 ± 0.000 | 0.105 ± 0.000 | 0.211 ± 0.000 | 0.114 ± 0.000 |
| trainable_vqc | 0.000 ± 0.000 | 0.079 ± 0.000 | 0.250 ± 0.000 | 0.110 ± 0.000 |
| reupload_vqc | 0.000 ± 0.000 | 0.079 ± 0.000 | 0.118 ± 0.000 | 0.066 ± 0.000 |
| hybrid_qcnn | 0.013 ± 0.000 | 0.105 ± 0.000 | 0.250 ± 0.000 | 0.123 ± 0.000 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.092 ± 0.000 | 0.303 ± 0.000 | 0.789 ± 0.000 | 1.000 ± 0.000 |
| frozen_mlp | 0.053 ± 0.000 | 0.145 ± 0.000 | 0.566 ± 0.000 | 1.000 ± 0.000 |
| fourier | 0.224 ± 0.000 | 0.816 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| trig_chain | 0.066 ± 0.000 | 0.421 ± 0.000 | 0.974 ± 0.000 | 1.000 ± 0.000 |
| q_noent | 0.092 ± 0.000 | 0.250 ± 0.000 | 0.842 ± 0.000 | 1.000 ± 0.000 |
| q_chain | 0.066 ± 0.000 | 0.421 ± 0.000 | 0.974 ± 0.000 | 1.000 ± 0.000 |
| q_all | 0.105 ± 0.000 | 0.500 ± 0.000 | 0.987 ± 0.000 | 1.000 ± 0.000 |
| smallcnn | 0.105 ± 0.000 | 0.382 ± 0.000 | 0.961 ± 0.000 | 1.000 ± 0.000 |
| resnet18 | 0.382 ± 0.000 | 0.934 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fouriernet | 0.105 ± 0.000 | 0.316 ± 0.000 | 0.921 ± 0.000 | 1.000 ± 0.000 |
| trainable_vqc | 0.158 ± 0.000 | 0.684 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| reupload_vqc | 0.171 ± 0.000 | 0.566 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.066 ± 0.000 | 0.342 ± 0.000 | 0.842 ± 0.000 | 0.974 ± 0.000 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=1 seeds the smallest attainable two-sided exact p is 1.0000. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 1 | -0.351 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_connectivity | q_chain | q_all | 1 | 0.171 |  |  |  | 1.000 | 1.000 |
| H1_entanglement_all | q_noent | q_all | 1 | -0.180 |  |  |  | 1.000 | 1.000 |
| H2_equivalence_control | q_chain | trig_chain | 1 | 0.000 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 1 | -0.009 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 1 | 0.355 |  |  |  | 1.000 | 1.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 1 | 0.105 |  |  |  | 1.000 | 1.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 1 | 0.026 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 1 | -0.044 |  |  |  | 1.000 | 1.000 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 1 | -0.048 |  |  |  | 1.000 | 1.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 1 | 0.039 |  |  |  | 1.000 | 1.000 |
| H5_depth | resnet18 | smallcnn | 1 | 0.268 |  |  |  | 1.000 | 1.000 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 76 | -0.351 | -0.412 | -0.289 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 76 | 0.171 | 0.123 | 0.215 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 76 | -0.180 | -0.241 | -0.123 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 76 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 76 | -0.009 | -0.053 | 0.035 | 0.851 | 0.928 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 76 | 0.355 | 0.298 | 0.417 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 76 | 0.105 | 0.057 | 0.154 | 0.000 | 0.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 76 | 0.026 | -0.013 | 0.066 | 0.264 | 0.317 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 76 | -0.044 | -0.092 | 0.004 | 0.099 | 0.149 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 76 | -0.048 | -0.105 | 0.009 | 0.135 | 0.180 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 76 | 0.039 | 0.004 | 0.079 | 0.078 | 0.134 |
| H5_depth | resnet18 | smallcnn | 76 | 0.268 | 0.202 | 0.329 | 0.000 | 0.000 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.061 | 0.078 | 42 |
| classical→quantum | 0.107 | 0.170 | 42 |
| quantum→classical | 0.116 | 0.199 | 42 |
| quantum→quantum | 0.094 | 0.155 | 30 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.005 | 0.676 |
| fouriernet | 0.056 | 0.620 |
| frozen_conv | 0.030 | 0.572 |
| frozen_mlp | 0.000 | 0.509 |
| hybrid_qcnn | 0.000 | 0.672 |
| q_all | 0.000 | 0.692 |
| q_chain | 0.241 | 0.742 |
| q_noent | 0.102 | 0.664 |
| resnet18 | 0.057 | 0.695 |
| reupload_vqc | 0.000 | 0.459 |
| smallcnn | 0.000 | 0.411 |
| trainable_vqc | 0.047 | 0.623 |
| trig_chain | 0.241 | 0.742 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 11.000 | 11.500 | 3.282 | 0.493 | 0.995 | 10.200 | 1.000 | 10.708 |
| fouriernet | 11.000 | 24.000 | 3.520 | 0.528 | 0.990 | 12.991 | 1.000 | 10.708 |
| frozen_conv | 11.000 | 26.500 | 3.314 | 0.497 | 1.000 | 10.875 | 1.000 | 10.708 |
| frozen_mlp | 11.000 | 11.500 | 2.927 | 0.439 | 1.000 | 11.307 | 1.000 | 10.708 |
| hybrid_qcnn | 11.000 | 26.500 | 4.010 | 0.602 | 0.932 | 10.540 | 1.000 | 10.708 |
| q_all | 11.000 | 46.000 | 3.519 | 0.528 | 0.948 | 11.873 | 1.000 | 10.708 |
| q_chain | 11.000 | 74.000 | 3.890 | 0.584 | 0.904 | 11.424 | 1.000 | 10.708 |
| q_noent | 11.000 | 14.500 | 3.344 | 0.502 | 1.000 | 10.580 | 1.000 | 10.708 |
| resnet18 | 11.000 | 80.500 | 4.746 | 0.712 | 0.755 | 9.566 | 1.000 | 10.708 |
| reupload_vqc | 11.000 | 13.000 | 3.589 | 0.539 | 1.000 | 10.696 | 1.000 | 10.708 |
| smallcnn | 11.000 | 14.000 | 3.468 | 0.520 | 0.961 | 11.499 | 1.000 | 10.708 |
| trainable_vqc | 11.000 | 22.000 | 3.635 | 0.545 | 0.975 | 11.397 | 1.000 | 10.708 |
| trig_chain | 11.000 | 74.000 | 3.890 | 0.584 | 0.904 | 11.424 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 11.000 | 3.000 | 0.369 | 0.030 | 76.000 |
| fouriernet | 11.000 | 3.000 | 0.504 | 0.005 | 76.000 |
| frozen_conv | 11.000 | 3.000 | 0.525 | 0.005 | 76.000 |
| frozen_mlp | 11.000 | 3.000 | 0.473 | 0.000 | 76.000 |
| hybrid_qcnn | 11.000 | 3.000 | 0.454 | 0.029 | 76.000 |
| q_all | 11.000 | 3.000 | 0.605 | 0.005 | 76.000 |
| q_chain | 11.000 | 3.000 | 0.578 | 0.001 | 76.000 |
| q_noent | 11.000 | 3.000 | 0.385 | 0.029 | 76.000 |
| resnet18 | 11.000 | 3.000 | 0.631 | 0.000 | 76.000 |
| reupload_vqc | 11.000 | 3.000 | 0.512 | 0.000 | 76.000 |
| smallcnn | 11.000 | 3.000 | 0.469 | 0.000 | 76.000 |
| trainable_vqc | 11.000 | 3.000 | 0.533 | 0.000 | 76.000 |
| trig_chain | 11.000 | 3.000 | 0.578 | 0.001 | 76.000 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 11.000 | 0.503 | 0.000 | 78.000 |

## Figures

See `C:\Users\Manya\Desktop\qmedadv_v2\qmedadv\runs\dev\figures\pneumoniamnist` (PNG + vector PDF).
