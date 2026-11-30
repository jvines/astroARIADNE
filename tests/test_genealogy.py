"""Genealogical bootstrap of the ln Z error (vendored from DAEDALUS d9e8af4).

rwalk replacements start from a copy of a live point, so the live set is a
branching population and its mode shares drift; resampling the founder
families of one run reproduces that drift, which Skilling's sqrt(H/n) and
dynesty's thread bootstrap (resample_run) miss.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dynesty
import numpy as np
import pytest

from astroARIADNE.genealogy import (GenealogyBootstrap, founders,
                                    genealogy_logz_err,
                                    record_dynesty_genealogy)

D = 3
MU = np.array([0.3, 0.7])
SIG = np.array([0.02, 0.05])


def _lng(x, m, s):
    return -0.5 * np.sum((x - m) ** 2) / s ** 2 - D * np.log(s * np.sqrt(2 * np.pi))


def _two_modes(b):
    return np.logaddexp(np.log(0.5) + _lng(b, MU[0], SIG[0]),
                        np.log(0.5) + _lng(b, MU[1], SIG[1]))


def _run(seed, nlive=100):
    s = dynesty.NestedSampler(_two_modes, lambda u: u, D, nlive=nlive,
                              bound='multi', sample='rwalk',
                              rstate=np.random.default_rng(seed))
    parent_of = record_dynesty_genealogy(s)
    s.run_nested(dlogz=0.01, print_progress=False)
    return s.results, parent_of


def test_founders_follow_parents():
    birth = np.array([0, 0, 1, 2, 3])
    parent = np.array([-1, -1, 1, 2, 0])
    assert founders(birth, parent).tolist() == [0, 1, 1, 1, 0]


def test_bootstrap_requires_aligned_genealogy():
    with pytest.raises(ValueError):
        GenealogyBootstrap(np.zeros(5), np.zeros(4, int), np.zeros(5, int), 2)


def test_dynesty_genealogy_and_unit_multiplicities():
    r, parent_of = _run(1)
    parent = parent_of(r)
    assert np.sum(parent >= 0) == r.niter        # every replacement has a parent
    sit = np.asarray(r.samples_it)
    kids = parent >= 0
    assert np.all(sit[parent[kids]] < sit[kids])  # parents are older
    g = GenealogyBootstrap(r.logl, sit, parent, r.niter)
    assert g.n_families == 100
    _, lz = g.weights(np.ones(len(r.logl)))
    assert lz == pytest.approx(r.logz[-1], abs=0.05)
    err = g.log_Z_err(100, 0)
    assert np.isfinite(err) and err > 0.5 * r.logzerr[-1]


def test_error_helper_and_fallback():
    r, parent_of = _run(2)
    e1, m1 = genealogy_logz_err(r, parent_of, 5, 0.123)
    e2, _ = genealogy_logz_err(r, parent_of, 5, 0.123)
    assert m1 == 'genealogy_bootstrap' and e1 == e2 and e1 > 0
    assert genealogy_logz_err(r, None, 5, 0.123) == (0.123, 'skilling')
    assert genealogy_logz_err(r, lambda res: np.zeros(3, int), 5, 0.123) == (
        0.123, 'skilling')


def _mode(x):
    return (np.asarray(x).mean(axis=-1) > 0.5).astype(int)


def _mode_agreement(r, parent):
    """Share of late children in the same mode as the recorded parent. The
    modes stop exchanging points early, so a correct genealogy agrees
    almost always and a shuffled one about half the time."""
    sit = np.asarray(r.samples_it)
    kids = np.flatnonzero((parent >= 0) & (r.logl > np.quantile(r.logl, 0.5)))
    m = _mode(r.samples)
    return np.mean(m[kids] == m[parent[kids]]), kids.size


def test_genealogy_under_a_proposal_pool():
    """With pool= and queue_size > 1 dynesty proposes a whole queue, evolves
    it in parallel and consumes it in order; every replacement still gets
    its own parent."""
    import multiprocessing as mp
    with mp.get_context('fork').Pool(3) as pool:
        s = dynesty.NestedSampler(_two_modes, _unit, D, nlive=100,
                                  bound='multi', sample='rwalk',
                                  pool=pool, queue_size=3,
                                  rstate=np.random.default_rng(4))
        parent_of = record_dynesty_genealogy(s)
        s.run_nested(dlogz=0.01, print_progress=False)
    r = s.results
    parent = parent_of(r)
    assert np.sum(parent >= 0) == r.niter
    sit = np.asarray(r.samples_it)
    kids = parent >= 0
    assert np.all(sit[parent[kids]] < sit[kids])
    agree, n = _mode_agreement(r, parent)
    assert n > 100 and agree > 0.98
    shuffled = parent.copy()
    shuffled[kids] = np.random.default_rng(0).permutation(parent[kids])
    assert _mode_agreement(r, shuffled)[0] < 0.8
    err, method = genealogy_logz_err(r, parent_of, 3, 0.01)
    assert method == 'genealogy_bootstrap' and np.isfinite(err) and err > 0


def _unit(u):
    return u
