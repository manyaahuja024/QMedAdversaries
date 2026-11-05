import numpy as np
from src.analysis import statistics as S


def test_sign_flip_exact_resolution():
    p, pmin = S.sign_flip_exact([1, 1, 1, 1, 1]); assert abs(p - 2 / 32) < 1e-12 and abs(pmin - 2 / 32) < 1e-12   # n=5 can never reach 0.05
    p, _ = S.sign_flip_exact([1, -1, 1, -1]); assert p == 1.0


def test_bh_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.5]); adj = S.benjamini_hochberg(p)
    assert np.allclose(adj, [0.04, 0.0533333, 0.0533333, 0.5], atol=1e-5)


def test_cohens_dz_and_ci():
    d = np.array([1., 2., 3.]); assert abs(S.cohens_dz(d) - 2.0) < 1e-9
    m, sd, lo, hi, n = S.t_ci(d); assert lo < m < hi and n == 3
