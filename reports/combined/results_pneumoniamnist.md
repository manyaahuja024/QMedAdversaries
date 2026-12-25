# QMedAdv results - pneumoniamnist

Profile: `full`  |  seeds: [11, 22, 33, 44, 55]  |  models: 13

## Data

- source: MedMNIST v3 (Zenodo 10519652)  | md5 match: True | split sizes match official: True

- train/val/test class weights (train only): [1.939, 0.674]; exact duplicate images between splits (train/test): 0

## Clean performance (mean ± SD over seeds)

| model | track | accuracy | balanced_accuracy | auroc | ece | params |
|---|---|---|---|---|---|---|
| frozen_conv | track_a | 0.859 ± 0.011 | 0.824 ± 0.015 | 0.925 ± 0.007 | 0.078 ± 0.005 | 50390 |
| frozen_mlp | track_a | 0.845 ± 0.007 | 0.809 ± 0.013 | 0.915 ± 0.006 | 0.080 ± 0.005 | 50446 |
| fourier | track_a | 0.886 ± 0.005 | 0.861 ± 0.008 | 0.942 ± 0.001 | 0.059 ± 0.005 | 50370 |
| trig_chain | track_a | 0.892 ± 0.006 | 0.866 ± 0.010 | 0.940 ± 0.003 | 0.061 ± 0.006 | 50370 |
| q_noent | track_a | 0.883 ± 0.004 | 0.856 ± 0.008 | 0.942 ± 0.002 | 0.067 ± 0.009 | 50370 |
| q_chain | track_a | 0.892 ± 0.006 | 0.866 ± 0.010 | 0.940 ± 0.003 | 0.061 ± 0.006 | 50370 |
| q_all | track_a | 0.892 ± 0.005 | 0.864 ± 0.008 | 0.941 ± 0.003 | 0.062 ± 0.005 | 50370 |
| smallcnn | track_b | 0.888 ± 0.009 | 0.859 ± 0.014 | 0.947 ± 0.003 | 0.064 ± 0.007 | 420610 |
| resnet18 | track_b | 0.878 ± 0.026 | 0.843 ± 0.038 | 0.962 ± 0.006 | 0.089 ± 0.027 | 11168706 |
| fouriernet | track_b | 0.881 ± 0.004 | 0.854 ± 0.006 | 0.945 ± 0.002 | 0.066 ± 0.005 | 266882 |
| trainable_vqc | track_b | 0.889 ± 0.009 | 0.862 ± 0.011 | 0.938 ± 0.003 | 0.064 ± 0.004 | 50386 |
| reupload_vqc | track_b | 0.865 ± 0.016 | 0.831 ± 0.023 | 0.935 ± 0.006 | 0.077 ± 0.010 | 50394 |
| hybrid_qcnn | track_b | 0.885 ± 0.007 | 0.855 ± 0.011 | 0.942 ± 0.004 | 0.065 ± 0.003 | 4414 |

### Clean-accuracy gate (max-min accuracy ≤ 0.02; failures are kept visible)

| track | seed | acc_gap | balanced_acc_gap | passed |
|---|---|---|---|---|
| track_a | 11 | 0.048 | 0.053 | False |
| track_b | 11 | 0.048 | 0.068 | False |
| track_a | 22 | 0.061 | 0.079 | False |
| track_b | 22 | 0.032 | 0.038 | False |
| track_a | 33 | 0.046 | 0.059 | False |
| track_b | 33 | 0.021 | 0.028 | False |
| track_a | 44 | 0.058 | 0.078 | False |
| track_b | 44 | 0.066 | 0.096 | False |
| track_a | 55 | 0.045 | 0.049 | False |
| track_b | 55 | 0.035 | 0.049 | False |

## Sparse L0 robustness - ASR (worst case over DE/SimBA/SparseFool; common-correct cohort)

| model | asr_any_k1 | asr_any_k2 | asr_any_k3 | asr_any_k5 | asr_any_k10 | asr_any_auc |
|---|---|---|---|---|---|---|
| frozen_conv | 0.023 ± 0.010 | 0.072 ± 0.027 | 0.158 ± 0.057 | 0.317 ± 0.087 | 0.767 ± 0.180 | 0.268 ± 0.067 |
| frozen_mlp | 0.051 ± 0.058 | 0.114 ± 0.123 | 0.205 ± 0.200 | 0.378 ± 0.308 | 0.670 ± 0.210 | 0.284 ± 0.179 |
| fourier | 0.017 ± 0.015 | 0.038 ± 0.026 | 0.072 ± 0.041 | 0.135 ± 0.058 | 0.399 ± 0.113 | 0.132 ± 0.049 |
| trig_chain | 0.046 ± 0.018 | 0.178 ± 0.048 | 0.331 ± 0.035 | 0.672 ± 0.048 | 0.994 ± 0.004 | 0.444 ± 0.023 |
| q_noent | 0.005 ± 0.005 | 0.012 ± 0.007 | 0.030 ± 0.015 | 0.059 ± 0.023 | 0.280 ± 0.048 | 0.077 ± 0.014 |
| q_chain | 0.046 ± 0.018 | 0.178 ± 0.048 | 0.331 ± 0.035 | 0.672 ± 0.048 | 0.994 ± 0.004 | 0.444 ± 0.023 |
| q_all | 0.025 ± 0.009 | 0.086 ± 0.052 | 0.185 ± 0.054 | 0.393 ± 0.046 | 0.887 ± 0.030 | 0.315 ± 0.035 |
| smallcnn | 0.018 ± 0.008 | 0.061 ± 0.036 | 0.131 ± 0.061 | 0.284 ± 0.115 | 0.641 ± 0.197 | 0.227 ± 0.076 |
| resnet18 | 0.056 ± 0.014 | 0.155 ± 0.043 | 0.289 ± 0.060 | 0.544 ± 0.131 | 0.919 ± 0.097 | 0.392 ± 0.066 |
| fouriernet | 0.001 ± 0.003 | 0.022 ± 0.011 | 0.063 ± 0.015 | 0.164 ± 0.029 | 0.535 ± 0.050 | 0.157 ± 0.018 |
| trainable_vqc | 0.016 ± 0.016 | 0.043 ± 0.018 | 0.114 ± 0.049 | 0.235 ± 0.073 | 0.637 ± 0.116 | 0.209 ± 0.052 |
| reupload_vqc | 0.021 ± 0.009 | 0.056 ± 0.013 | 0.123 ± 0.032 | 0.242 ± 0.060 | 0.630 ± 0.175 | 0.214 ± 0.054 |
| hybrid_qcnn | 0.032 ± 0.007 | 0.114 ± 0.048 | 0.203 ± 0.089 | 0.384 ± 0.185 | 0.709 ± 0.190 | 0.289 ± 0.100 |

## L-inf PGD - ASR (reported separately from L0)

| model | pgd_asr_eps0.01 | pgd_asr_eps0.02 | pgd_asr_eps0.04 | pgd_asr_eps0.08 |
|---|---|---|---|---|
| frozen_conv | 0.095 ± 0.042 | 0.296 ± 0.071 | 0.806 ± 0.135 | 1.000 ± 0.000 |
| frozen_mlp | 0.123 ± 0.135 | 0.352 ± 0.314 | 0.670 ± 0.200 | 0.999 ± 0.003 |
| fourier | 0.161 ± 0.044 | 0.588 ± 0.140 | 0.987 ± 0.030 | 1.000 ± 0.000 |
| trig_chain | 0.072 ± 0.023 | 0.346 ± 0.028 | 0.934 ± 0.026 | 1.000 ± 0.000 |
| q_noent | 0.050 ± 0.017 | 0.253 ± 0.043 | 0.799 ± 0.040 | 1.000 ± 0.000 |
| q_chain | 0.072 ± 0.023 | 0.346 ± 0.028 | 0.934 ± 0.026 | 1.000 ± 0.000 |
| q_all | 0.099 ± 0.060 | 0.431 ± 0.078 | 0.982 ± 0.016 | 1.000 ± 0.000 |
| smallcnn | 0.098 ± 0.029 | 0.368 ± 0.043 | 0.942 ± 0.035 | 1.000 ± 0.000 |
| resnet18 | 0.267 ± 0.040 | 0.822 ± 0.080 | 0.999 ± 0.003 | 1.000 ± 0.000 |
| fouriernet | 0.069 ± 0.018 | 0.294 ± 0.026 | 0.860 ± 0.039 | 1.000 ± 0.000 |
| trainable_vqc | 0.098 ± 0.051 | 0.378 ± 0.143 | 0.921 ± 0.103 | 1.000 ± 0.000 |
| reupload_vqc | 0.269 ± 0.045 | 0.817 ± 0.138 | 0.999 ± 0.003 | 1.000 ± 0.000 |
| hybrid_qcnn | 0.123 ± 0.042 | 0.439 ± 0.080 | 0.872 ± 0.076 | 0.889 ± 0.075 |

## Pre-registered paired comparisons on `asr_any_auc` (A − B; positive = A more vulnerable)

With n=5 seeds the smallest attainable two-sided exact p is 0.0625. Interpret effect sizes and intervals first.

| hypothesis | A | B | n_seeds | mean_diff | ci95_lo | ci95_hi | cohens_dz | p_signflip | p_bh |
|---|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 5 | -0.367 | -0.391 | -0.343 | -18.667 | 0.062 | 0.150 |
| H1_entanglement_connectivity | q_chain | q_all | 5 | 0.129 | 0.089 | 0.169 | 4.043 | 0.062 | 0.150 |
| H1_entanglement_all | q_noent | q_all | 5 | -0.238 | -0.266 | -0.210 | -10.428 | 0.062 | 0.150 |
| H2_equivalence_control | q_chain | trig_chain | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 5 | -0.055 | -0.099 | -0.011 | -1.567 | 0.062 | 0.150 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 5 | 0.161 | -0.059 | 0.380 | 0.906 | 0.125 | 0.214 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 5 | 0.048 | -0.046 | 0.141 | 0.633 | 0.250 | 0.375 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 5 | -0.018 | -0.111 | 0.075 | -0.239 | 0.625 | 0.750 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 5 | 0.005 | -0.062 | 0.073 | 0.098 | 0.812 | 0.886 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 5 | 0.057 | -0.003 | 0.117 | 1.189 | 0.125 | 0.214 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 5 | 0.062 | -0.089 | 0.212 | 0.508 | 0.438 | 0.583 |
| H5_depth | resnet18 | smallcnn | 5 | 0.165 | 0.006 | 0.325 | 1.288 | 0.062 | 0.150 |

### Image-level paired tests (supplementary; conditional on trained models)

| hypothesis | A | B | n_images | mean_diff_auc | ci95_lo | ci95_hi | p_perm | p_bh |
|---|---|---|---|---|---|---|---|---|
| H1_entanglement_chain | q_noent | q_chain | 770 | -0.367 | -0.379 | -0.355 | 0.000 | 0.000 |
| H1_entanglement_connectivity | q_chain | q_all | 770 | 0.130 | 0.121 | 0.138 | 0.000 | 0.000 |
| H1_entanglement_all | q_noent | q_all | 770 | -0.237 | -0.249 | -0.227 | 0.000 | 0.000 |
| H2_equivalence_control | q_chain | trig_chain | 770 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| H2_quantum_vs_fourier | q_noent | fourier | 770 | -0.055 | -0.067 | -0.043 | 0.000 | 0.000 |
| H2_quantum_vs_nonlinear_classical | q_chain | frozen_mlp | 770 | 0.165 | 0.147 | 0.173 | 0.000 | 0.000 |
| H2_quantum_vs_linear_classical | q_all | frozen_conv | 770 | 0.047 | 0.035 | 0.060 | 0.000 | 0.000 |
| H3_vqc_vs_cnn | trainable_vqc | smallcnn | 770 | -0.018 | -0.029 | -0.007 | 0.004 | 0.005 |
| H4_reupload_vs_single | reupload_vqc | trainable_vqc | 770 | 0.005 | -0.008 | 0.019 | 0.472 | 0.515 |
| H4_reupload_vs_fourier | reupload_vqc | fouriernet | 770 | 0.057 | 0.044 | 0.071 | 0.000 | 0.000 |
| H3_hybrid_vs_cnn | hybrid_qcnn | smallcnn | 770 | 0.062 | 0.047 | 0.073 | 0.000 | 0.000 |
| H5_depth | resnet18 | smallcnn | 770 | 0.166 | 0.150 | 0.181 | 0.000 | 0.000 |

## Transferability by family (sparse attacks pooled, off-diagonal)

| route | mean | std | count |
|---|---|---|---|
| classical→classical | 0.110 | 0.121 | 210 |
| classical→quantum | 0.140 | 0.180 | 210 |
| quantum→classical | 0.166 | 0.217 | 210 |
| quantum→quantum | 0.166 | 0.177 | 150 |

## Random controls (share of attack-broken images also broken by the control)

| model | ctrl_relocate | ctrl_sign |
|---|---|---|
| fourier | 0.033 | 0.606 |
| fouriernet | 0.207 | 0.592 |
| frozen_conv | 0.032 | 0.630 |
| frozen_mlp | 0.046 | 0.592 |
| hybrid_qcnn | 0.036 | 0.586 |
| q_all | 0.028 | 0.658 |
| q_chain | 0.025 | 0.695 |
| q_noent | 0.060 | 0.628 |
| resnet18 | 0.040 | 0.599 |
| reupload_vqc | 0.044 | 0.571 |
| smallcnn | 0.019 | 0.496 |
| trainable_vqc | 0.012 | 0.646 |
| trig_chain | 0.025 | 0.695 |

## Spatial vulnerability

| model | seed | n_success | entropy | entropy_norm | top10_concentration | mean_center_dist | uniform_entropy_norm | uniform_mean_center_dist |
|---|---|---|---|---|---|---|---|---|
| fourier | 33.000 | 91.400 | 4.975 | 0.746 | 0.683 | 11.301 | 1.000 | 10.708 |
| fouriernet | 33.000 | 103.200 | 4.599 | 0.690 | 0.797 | 11.989 | 1.000 | 10.708 |
| frozen_conv | 33.000 | 183.000 | 4.480 | 0.672 | 0.770 | 11.188 | 1.000 | 10.708 |
| frozen_mlp | 33.000 | 210.700 | 4.559 | 0.684 | 0.763 | 10.993 | 1.000 | 10.708 |
| hybrid_qcnn | 33.000 | 238.500 | 5.570 | 0.836 | 0.518 | 10.826 | 1.000 | 10.708 |
| q_all | 33.000 | 230.900 | 4.641 | 0.696 | 0.741 | 11.216 | 1.000 | 10.708 |
| q_chain | 33.000 | 334.600 | 4.806 | 0.721 | 0.722 | 10.937 | 1.000 | 10.708 |
| q_noent | 33.000 | 55.100 | 4.301 | 0.645 | 0.847 | 11.559 | 1.000 | 10.708 |
| resnet18 | 33.000 | 324.600 | 5.566 | 0.835 | 0.535 | 9.949 | 1.000 | 10.708 |
| reupload_vqc | 33.000 | 126.900 | 5.154 | 0.773 | 0.618 | 11.443 | 1.000 | 10.708 |
| smallcnn | 33.000 | 166.700 | 5.456 | 0.819 | 0.536 | 11.445 | 1.000 | 10.708 |
| trainable_vqc | 33.000 | 157.500 | 4.596 | 0.690 | 0.758 | 11.305 | 1.000 | 10.708 |
| trig_chain | 33.000 | 334.600 | 4.806 | 0.721 | 0.722 | 10.937 | 1.000 | 10.708 |

## First-order k-sparse prediction vs attack success

| model | seed | k | spearman_r | p | n |
|---|---|---|---|---|---|
| fourier | 33.000 | 4.200 | 0.470 | 0.005 | 153.800 |
| fouriernet | 33.000 | 4.200 | 0.514 | 0.006 | 153.800 |
| frozen_conv | 33.000 | 4.200 | 0.541 | 0.004 | 153.800 |
| frozen_mlp | 33.000 | 4.200 | 0.570 | 0.004 | 153.800 |
| hybrid_qcnn | 33.000 | 4.200 | 0.535 | 0.007 | 154.200 |
| q_all | 33.000 | 4.200 | 0.541 | 0.004 | 153.800 |
| q_chain | 33.000 | 4.200 | 0.551 | 0.013 | 153.800 |
| q_noent | 33.000 | 4.200 | 0.370 | 0.020 | 153.800 |
| resnet18 | 33.000 | 4.200 | 0.463 | 0.048 | 153.800 |
| reupload_vqc | 33.000 | 4.200 | 0.514 | 0.001 | 153.800 |
| smallcnn | 33.000 | 4.200 | 0.452 | 0.005 | 153.800 |
| trainable_vqc | 33.000 | 4.200 | 0.518 | 0.004 | 153.800 |
| trig_chain | 33.000 | 4.200 | 0.551 | 0.013 | 153.800 |

## CKA vs transfer correlation

| seed | spearman_r | p | n_pairs |
|---|---|---|---|
| 11.000 | 0.296 | 0.008 | 78.000 |
| 22.000 | 0.461 | 0.000 | 78.000 |
| 33.000 | 0.474 | 0.000 | 78.000 |
| 44.000 | 0.512 | 0.000 | 78.000 |
| 55.000 | 0.507 | 0.000 | 78.000 |

## Figures

See `/content/QMedAdversaries/figures/pneumoniamnist/combined` (PNG + vector PDF).
