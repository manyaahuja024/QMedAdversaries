"""Numerical verification of the quantum representations (no data needed).
 (1) state-vector simulation == analytic cosine-product form for q_noent / q_chain / q_all
 (2) q_chain == trig_chain exactly;   q_all != q_chain (corrects the v1 implementation)
 (3) data re-uploading: output is a trigonometric polynomial of degree <= L in the encoded angle (Fourier-spectrum check)"""
import math, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from _common import parse
from src.config import ROOT
from src.representations.quantum import QuantumFixed, parity_sets, CIRCUITS
from src.representations.classical import TrigChain
from src.representations.quantum_trainable import VariationalPatchCircuit
from src.utils.io import save_json

a, cfg = parse("Verify quantum representations"); out = ROOT / cfg["output_root"] / "results" / "quantum_verification"; out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0); x = torch.rand(64, 28, 28); res = {}
for n in CIRCUITS:
    an, sv = QuantumFixed(n, "analytic")(x), QuantumFixed(n, "statevector")(x)
    res[n] = dict(max_abs_err_statevector_vs_analytic=float((an - sv).abs().max()), parity_sets=parity_sets(CIRCUITS[n]).tolist())
res["q_chain_equals_trig_chain_max_err"] = float((QuantumFixed("q_chain")(x) - TrigChain()(x)).abs().max())
res["q_all_vs_q_chain_max_diff"] = float((QuantumFixed("q_all")(x) - QuantumFixed("q_chain")(x)).abs().max())
res["q_all_vs_v1_cumprod_implementation_max_diff"] = res["q_all_vs_q_chain_max_diff"]
res["feature_formulas"] = {"q_noent": "[c1, c2, c3, c4]", "q_chain": "[c1, c1c2, c1c2c3, c1c2c3c4] (== trig_chain)", "q_all": "[c1, c1c2, c2c3, c3c4]", "ci": "c_i = cos(pi p_i)"}
# ---- re-upload frequency degree ----
N = 64; alphas = torch.arange(N) * 2 * math.pi / N; spec = {}
for L in (1, 2, 3, 4):
    circ = VariationalPatchCircuit(blocks=L, reupload=True, init_std=1.0, seed=L)
    p = torch.rand(1, 4).repeat(N, 1); p[:, 0] = alphas / math.pi          # sweep pixel 0 angle over [0, 2pi)
    with torch.no_grad(): z = circ.run(math.pi * p)[:, 0].numpy()
    F = np.abs(np.fft.rfft(z)) ** 2 / N ** 2; spec[L] = F[:8].tolist()
    res[f"reupload_L{L}_energy_above_degree_L"] = float(F[L + 1:].sum())
fig, ax = plt.subplots(figsize=(5, 3))
for L, s in spec.items(): ax.semilogy(range(8), np.maximum(s, 1e-20), "o-", label=f"L={L}")
ax.set_xlabel("frequency (degree in encoded angle)"); ax.set_ylabel("spectral energy"); ax.set_title("Re-upload VQC: spectrum truncates at degree L"); ax.legend()
fig.tight_layout(); fig.savefig(out / "reupload_spectrum.png", dpi=200); plt.close(fig)
save_json(res, out / "verification.json")
ok = all(res[n]["max_abs_err_statevector_vs_analytic"] < 1e-5 for n in CIRCUITS) and res["q_chain_equals_trig_chain_max_err"] < 1e-5 and res["q_all_vs_q_chain_max_diff"] > 0.1 \
    and all(res[f"reupload_L{L}_energy_above_degree_L"] < 1e-10 for L in (1, 2, 3, 4))
print(__import__("json").dumps({k: v for k, v in res.items() if k not in ("feature_formulas",)}, indent=1)); print("ALL CHECKS PASSED" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
