"""Model grids leave off-grid corners of the prior box where ln L =
-inf. dynesty (>= 2.1) gets ln Z right there: rejected initial draws set its
starting volume and the -inf points die as a tie. That starting volume,
ln f_hat, is a binomial estimate whose noise was in neither the genealogical
nor Skilling's error (seed scatter 1.39x the quoted error at f = 0.05);
``dynesty_finite_fraction`` supplies it."""
import dynesty
import numpy as np
import pytest
from scipy.stats import norm

from astroARIADNE.genealogy import (dynesty_finite_fraction, genealogy_logz_err,
                                record_dynesty_genealogy)

F = 0.05
C = 10.0 - 20.0 * F
X0 = 0.5 * (10.0 + C)
TRUTH = -np.log(400.0) + np.log(2 * norm.cdf(10.0 * F) - 1)


def _ll(t):
    if t[0] < C:
        return -np.inf
    return -0.5 * ((t[0] - X0) ** 2 + t[1] ** 2) - np.log(2 * np.pi)


def _run(seed, nlive=200):
    s = dynesty.NestedSampler(_ll, lambda u: -10.0 + 20.0 * u, 2, nlive=nlive,
                              sample="rwalk", rstate=np.random.default_rng(seed))
    parent_of = record_dynesty_genealogy(s)
    s.run_nested(dlogz=0.05, print_progress=False)
    r = s.results
    err, _ = genealogy_logz_err(r, parent_of, seed, float(r.logzerr[-1]))
    lf, var = dynesty_finite_fraction(r.logl, nlive, s.logvol_init)
    return float(r.logz[-1]), float(np.hypot(err, np.sqrt(var))), lf


def test_ln_z_and_error_with_a_zero_likelihood_region():
    out = np.array([_run(s) for s in range(24)])
    z, e, lf = out.T
    assert abs(z.mean() - TRUTH) < 3 * z.std(ddof=1) / np.sqrt(len(z)) + 0.03
    ratio = z.std(ddof=1) / np.sqrt(np.mean(e ** 2))
    assert 0.75 < ratio < 1.3, ratio
    assert lf.mean() == pytest.approx(np.log(F), abs=0.1)


def test_finite_fraction_reads_the_leading_tie():
    logl = np.concatenate([np.full(40, -1e300), np.linspace(-50, 0, 500)])
    lf, var = dynesty_finite_fraction(logl, 100, -np.log(2.0))
    assert lf == pytest.approx(np.log(0.3)) and var == pytest.approx(0.7 / 60)
    assert dynesty_finite_fraction(np.linspace(-50, 0, 500), 100) == (0.0, 0.0)
