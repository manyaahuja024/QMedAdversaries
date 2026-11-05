# What was wrong in v0 and what changed in v2

| # | v0 problem | Evidence | v2 fix |
|---|-----------|----------|--------|
| 1 | **`q_all` was a copy of `q_chain`** (cumulative cosine product). The real circuit (CNOT 01,02,03,12,13,23) gives `[c1, c1c2, c2c3, c3c4]`. The "entanglement connectivity" question was never tested; v0 `q_all` numbers are invalid. | Exact state-vector simulation: v0 formula differs from the circuit by up to 1.89 (`scripts/03_verify_quantum.py`, `tests/test_representations.py::test_q_all_is_not_q_chain...`). | Feature sets are *derived* from the CNOT list by GF(2) linear algebra (`parity_sets`) and cross-checked against a state-vector simulator (and PennyLane if installed). |
| 2 | Frozen conv/MLP weights were not seeded explicitly (depended on global RNG state). | code review | Each representation has its own deterministic seed (`seed*1000+offset`); head init is identical across representations within a seed. |
| 3 | Fourier control used sigma=1 while quantum angles are scaled by pi - frequency scale was a hidden confound. | code review | `fourier_sigma = pi` (configurable). |
| 4 | Weighted loss used PyTorch's weighted-mean (divides by sum of weights), not the specified `-(1/N) sum w_y log p`. | code review | Implemented exactly as specified. |
| 5 | DE: one candidate per forward pass (slow), stopped at the first non-improving generation, same RNG stream for every image, duplicate coordinates repaired from the top-left corner (spatial bias). | code review | Batched generational DE/rand/1/bin; query-shared restarts; per-(seed,image,k,attack) RNG; repair by advancing to the next free coordinate. |
| 6 | Only one sparse attack, no controls/transfer/spatial/sensitivity/frequency/CKA/statistics code. | - | All implemented (3 sparse attacks, PGD, 2 random controls, 6 mechanistic analyses, multi-seed statistics). |
| 7 | Quantum trainable models absent. | - | Exact torch state-vector simulator; Trainable VQC, Re-upload VQC, Hybrid Q-CNN, optional 10-qubit amplitude VQC (no PennyLane needed; PennyLane is only an optional test cross-check). |
| 8 | Statistics: with 5 seeds the exact sign-flip test cannot reach p<0.05 (min two-sided p = 0.0625). | `tests/test_statistics.py` | Reported explicitly; effect sizes + t-intervals primary; supplementary image-level permutation/bootstrap tests added. |

Everything else about the old design (patching, 4-layer structure, cohort gate, budgets, DE hyper-parameters) is preserved.

## Deliberate design decisions you should know about (all in `configs/default.yaml`)
* **Third sparse attack** = SparseFool/JSMA-*style* gradient-guided L0 projection (white-box). The architecture left this open ("SparseFool-style or boundary"). DE and SimBA are black-box; the white-box attack is a strong first-order reference.
* **ResNet18 stem stride 2** for CPU feasibility (`resnet_stem_stride: 1` for the CIFAR-style stem on GPU).
* **FourierNet** locked at 256 random-Fourier features, hidden 128, sigma 0.1; **Re-upload VQC** L=3; **Hybrid Q-CNN** conv 8/16 -> 4 qubits, 2 blocks; **PGD eps** = {0.01,0.02,0.04,0.08}. Lock these before looking at test results.
* **Primary robustness metric** = worst case over the three attacks (an image counts as broken if *any* attack succeeds at budget <= k), plus ASR-AUC over budgets; per-attack numbers are also stored.
