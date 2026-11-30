"""ln Z and its error come from one dynesty run per grid, and every fit
records its provenance. There is no number-of-runs setting.

dynesty's quoted error is right for independent constrained-prior draws; the
excess seed-to-seed scatter seen on ARIADNE II M dwarfs (1.3-2.4x the quoted
error at walks max(25, 5 ndim)) came from rwalk proposals that had not
decorrelated. The defaults are now walks max(50, 10 ndim) at target acceptance
0.25 (tests/benchmarks/evidence_reproducibility.json).

The toy problem below is a 3-D Gaussian likelihood in a unit-cube prior, whose
evidence is known analytically; the fit goes through Fitter.fit_dynesty and
Fitter.save with the module globals the real fit uses.
"""
import os
import pickle
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import astroARIADNE.fitter as fitter_mod
import astroARIADNE.fitter as _fm
from astroARIADNE.fitter import (DEFAULT_DLOGZ, DEFAULT_FACC, DEFAULT_NLIVE,
                                 Fitter)
from astroARIADNE.provenance import code_provenance, git_commit

NDIM = 3
SIG = 0.05
LNZ_TRUE = 0.0        # normalised Gaussian well inside a unit-volume prior


def _loglike(cube):
    return float(-0.5 * np.sum(((cube - 0.5) / SIG) ** 2)
                 - NDIM * np.log(SIG * np.sqrt(2 * np.pi)))


def _identity(u):
    return u


def _toy_fitter(monkeypatch, setup, seed):
    monkeypatch.setattr(fitter_mod, 'dynesty_log_like', _loglike)
    monkeypatch.setattr(fitter_mod, 'pt_dynesty', _identity)
    monkeypatch.setattr(fitter_mod, 'star', SimpleNamespace(
        filter_mask=np.ones(1, bool), flux=np.ones(1), flux_er=np.ones(1),
        filter_names=np.array(['x']), wave=np.ones(1)), raising=False)
    saved = {}

    def _save(self, out_file, results=None):
        lnz, lnzer, _ = self.dynesty_results(results)
        ev = self._evidence
        saved.update(logz=ev['logz'], logzerr=ev['logzerr'],
                     merged_logz=lnz, prov=ev['provenance'],
                     nsamples=len(results.samples))

    monkeypatch.setattr(Fitter, 'save', _save)
    f = Fitter.__new__(Fitter)
    f.walks = None
    f.seed = seed
    f.setup = setup
    f.ndim = NDIM
    f._grid = 'toy'
    f.out_folder = '.'
    return f, saved


def test_defaults_and_setup_has_no_runs_slot():
    f = Fitter()
    assert (f._nlive, f._dlogz) == (2000, 0.01)
    assert (DEFAULT_NLIVE, DEFAULT_DLOGZ, DEFAULT_FACC) == (2000, 0.01, 0.25)
    assert not hasattr(f, 'nruns')
    assert not hasattr(_fm, 'DEFAULT_NRUNS')
    assert not hasattr(_fm, 'combine_run_evidences')
    f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False, 40]
    assert f.walks == 40 and not hasattr(f, 'nruns')
    with pytest.raises(BaseException):
        f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False, None, 4]


def test_one_run_and_its_provenance(monkeypatch):
    f, saved = _toy_fitter(
        monkeypatch, ['dynesty', 200, 0.1, 'multi', 'rwalk', 1, False],
        seed=11)
    seen = {}
    real = _fm.dynesty.NestedSampler

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(_fm.dynesty, 'NestedSampler', spy)
    f.fit_dynesty(out_file='unused')
    assert (seen['walks'], seen['facc']) == (50, 0.25)
    prov = saved['prov']
    s = prov['sampler']
    assert saved['logz'] == saved['merged_logz']   # the run's own ln Z
    assert saved['logz'] == pytest.approx(LNZ_TRUE, abs=4 * saved['logzerr'])
    assert (s['nlive'], s['dlogz'], s['seed']) == (200, 0.1, 11)
    assert (s['walks'], s['facc']) == (50, 0.25)
    # the reported error is the genealogical bootstrap; Skilling's is kept
    assert s['logzerr_method'] == 'genealogy_bootstrap'
    assert s['logzerr_skilling'] > 0 and saved['logzerr'] > 0
    assert saved['logzerr'] != s['logzerr_skilling']
    assert s['ndim'] == NDIM and s['ncall'] > 0 and s['niter'] > 0
    assert 'nruns' not in s and 'run_logz' not in s and 'run_logzerr' not in s
    assert prov['ariadne_commit'] == git_commit()
    assert prov['ariadne_version'] == code_provenance()['ariadne_version']
    assert f._evidence is None                   # consumed by save
    # the seed reproduces the fit
    g, again = _toy_fitter(
        monkeypatch, ['dynesty', 200, 0.1, 'multi', 'rwalk', 1, False],
        seed=11)
    g.fit_dynesty(out_file='unused')
    assert again['logz'] == saved['logz']


def test_seed_scatter_is_within_the_quoted_error(monkeypatch):
    """Across independent seeds one run's ln Z scatters by no more than its
    quoted error (roughly), and sits on the truth."""
    lnz, err = [], []
    for seed in range(6):
        f, saved = _toy_fitter(
            monkeypatch, ['dynesty', 250, 0.05, 'multi', 'rwalk', 1, False],
            seed=100 + seed)
        f.fit_dynesty(out_file='unused')
        lnz.append(saved['logz'])
        err.append(saved['logzerr'])
    sd, q = np.std(lnz, ddof=1), np.mean(err)
    assert sd <= 1.5 * q, (sd, q)
    assert abs(np.mean(lnz) - LNZ_TRUE) < 3 * q / np.sqrt(len(lnz)) + 0.02


def test_bma_mixture_weights_ignore_chain_length(tmp_path):
    """Each grid enters the averaged posterior with its model weight, not
    weight x chain length."""
    rng = np.random.default_rng(3)
    outs = []
    for g, mu, n, lnz in (('a', 0.0, 4000, 0.0), ('b', 10.0, 1000, 0.0)):
        d = {'global_lnZ': lnz, 'global_lnZerr': 0.1, 'model_grid': g,
             'posterior_samples': {'teff': rng.normal(mu, 0.1, n)},
             'provenance': {'ariadne_commit': 'x', 'sampler': {'nlive': 2000}}}
        p = tmp_path / f'{g}_out.pkl'
        pickle.dump(d, open(p, 'wb'))
        outs.append(str(p))
    avg = Fitter.bayesian_model_average(outs, ['a', 'b'], False, 20000)
    frac_b = np.mean(avg['weighted_samples']['teff'] > 5.0)
    assert frac_b == pytest.approx(0.5, abs=0.03)
    assert avg['provenance']['per_grid']['a']['sampler']['nlive'] == 2000
    assert avg['provenance']['ariadne_commit'] == git_commit()


def test_genealogy_error_with_a_proposal_pool(monkeypatch):
    """threads > 1 runs the proposals in a pool; the error is still the
    genealogical bootstrap, not Skilling's."""
    f, saved = _toy_fitter(
        monkeypatch, ['dynesty', 200, 0.1, 'multi', 'rwalk', 2, False],
        seed=5)
    f.fit_dynesty(out_file='unused')
    s = saved['prov']['sampler']
    assert s['threads'] == 2
    assert s['logzerr_method'] == 'genealogy_bootstrap'
    assert saved['logzerr'] > 0 and saved['logzerr'] != s['logzerr_skilling']
    assert saved['logz'] == pytest.approx(LNZ_TRUE, abs=4 * saved['logzerr'])


def test_dynamic_sampler_warns_and_quotes_skilling(monkeypatch):
    f, saved = _toy_fitter(
        monkeypatch, ['dynesty', 100, 0.5, 'multi', 'rwalk', 1, True],
        seed=6)
    with pytest.warns(RuntimeWarning, match='dynamic nested sampling'):
        f.fit_dynesty(out_file='unused')
    s = saved['prov']['sampler']
    assert s['logzerr_method'] == 'skilling'
    assert saved['logzerr'] == s['logzerr_skilling']
