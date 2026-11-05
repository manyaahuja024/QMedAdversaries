# Legacy v0 (your original code and seed-11 results) - kept for provenance only

Do **not** cite numbers from this folder:
* `q_all` was implemented as a copy of `q_chain` (cumulative cosine product). The true 6-CNOT circuit gives
  `[c1, c1c2, c2c3, c3c4]`. All v0 `q_all` results are therefore actually `q_chain` results.
* Frozen random representations were not seeded explicitly; the Fourier control used a fixed sigma=1.
* DE evaluated one candidate at a time, stopped on the first non-improving generation, used the same RNG stream
  for every image and repaired duplicate coordinates from the top-left corner.
These are all fixed in the v2 code (see ../CHANGELOG_FIXES.md).
