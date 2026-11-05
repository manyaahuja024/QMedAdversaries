# Research contribution, hypotheses and limits (read before writing the paper)

## What is genuinely new here (candidate contributions)
**C1. Exact analytic reduction of fixed quantum patch encodings.** For RY(pi p) product encodings followed by any CNOT
circuit, every <Z_i> is a product of cosines over a GF(2)-derived index set. Hence q_noent, q_chain, q_all are *classical
closed-form functions* (q_chain == trig_chain exactly; q_all = [c1, c1c2, c2c3, c3c4]). This turns "does entanglement
change robustness?" into a clean test of function-class differences, with an exact classical control (trig_chain) whose
difference from q_chain must be ~0.
**C2. Controlled classical-vs-quantum sparse-L0 robustness benchmark on medical images** with identical head, optimiser,
cohort, query budget, three mechanistically different sparse attacks, PGD reported separately, and location/sign random controls.
**C3. Mechanistic linkage** of vulnerability to (a) frequency content (DCT band response, single-pixel response spectrum,
and the exact degree-L Fourier truncation of re-upload circuits), (b) first-order k-sparse sensitivity, (c) CKA similarity vs transferability.
**C4. Statistically honest reporting for n=5 seeds** (resolution limit stated, effect sizes + intervals, BH, image-level supplement).

## Pre-registered hypotheses (falsifiable; results decide, not us)
* H1 entanglement connectivity (q_noent vs q_chain vs q_all) changes sparse-L0 ASR-AUC. Null: |diff| indistinguishable from the q_chain-vs-trig_chain training-noise floor (H2 control).
* H2 fixed "quantum" encodings behave like their matched classical analogues (Fourier / small MLP / conv) - i.e. quantum label alone confers no robustness.
* H3 trainable VQC / hybrid vs SmallCNN: parameter-matched quantum models are not more robust to sparse attacks.
* H4 re-uploading (higher accessible frequency degree) increases high-frequency sensitivity and sparse ASR vs single encoding.
* H5 larger learned models (ResNet18) are not uniformly more robust to sparse L0 attacks than SmallCNN.
Report negative results as results. Do not add or drop comparisons after seeing the test data.

## Claims you must NOT make without evidence from your own runs
* Any statement about which family is "more robust" before the 5-seed confirmatory run finishes.
* That local sensitivity/Jacobian numbers are robustness guarantees (they are not).
* "Quantum advantage". All quantum models are classically simulated, noiseless, 4 qubits.
* Seed-level p < 0.05 with n=5 (impossible with the exact test). Use effect sizes + CIs, and say the image-level tests are conditional on the trained models.
* Novelty relative to the literature: **I could not search the literature from my sandbox.** Check at least: Lu, Duan & Deng 2020 (quantum adversarial ML); Liu & Wittek 2020 (vulnerability of quantum classification); Schuld, Sweke & Meyer 2021 (data encoding and Fourier expressivity); Su et al. 2019 (one-pixel attack); Modas et al. 2019 (SparseFool); Croce et al. 2022 (Sparse-RS); Yang et al. 2023 (MedMNIST v2) - and add anything newer on quantum/hybrid medical-image robustness.

## Threats to validity (put these in the paper)
Small 28x28 images; one primary dataset (PneumoniaMNIST) + two secondary; simulated noiseless quantum models; Track A frozen
representations are not state-of-the-art classifiers; common-correct cohort selection conditions on all models being correct;
SparseFool-style attack is white-box while DE/SimBA are black-box; attack budgets are finite so "minimum L0" is an upper bound.
