"""ln Z is the mean of several independent dynesty runs, with an error that
covers the run-to-run scatter, and every fit records its provenance.

A single dynesty run's logzerr assumes perfect constrained-prior sampling. On
two ARIADNE II M dwarfs (nlive 500, dlogz 0.1, one run, four seeds) the ln Z
scatter was 1.1-2.3 times the quoted error, enough to move the BT-Settl/NewEra
model-averaging weights by ~0.5 nat between repeats (benchmark numbers in
tests/benchmarks/evidence_reproducibility.json). The defaults are now nlive
2000, dlogz 0.01 and four runs (MOIRAI 118f3bd, astroLACHESIS 7f68cca).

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
from astroARIADNE.fitter import (DEFAULT_DLOGZ, DEFAULT_NLIVE, DEFAULT_NRUNS,
                                 Fitter, combine_run_evidences)
from astroARIADNE.provenance import code_provenance, git_commit

NDIM = 3
SIG = 0.05
LNZ_TRUE = 0.0        # normalised Gaussian well inside a unit-volume prior


def _loglike(cube):
    return float(-0.5 * np.sum(((cube - 0.5) / SIG) ** 2)
                 - NDIM * np.log(SIG * np.sqrt(2 * np.pi)))


def _toy_fitter(monkeypatch, setup, seed):
    monkeypatch.setattr(fitter_mod, 'dynesty_log_like', _loglike)
    monkeypatch.setattr(fitter_mod, 'pt_dynesty', lambda u: u)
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


def test_combined_error_formula():
    z = [10.0, 10.4, 9.8, 10.2]
    e = [0.05, 0.05, 0.05, 0.05]
    lnz, err = combine_run_evidences(z, e)
    assert lnz == pytest.approx(10.1)
    assert err == pytest.approx(np.std(z, ddof=1) / 2)        # scatter wins
    lnz, err = combine_run_evidences([10.0, 10.001, 9.999, 10.0],
                                     [0.2, 0.2, 0.2, 0.2])
    assert err == pytest.approx(0.1)                          # quoted errors floor it
    assert combine_run_evidences([3.0], [0.4]) == (3.0, 0.4)  # one run: itself


def test_defaults_and_setup_slot_8():
    f = Fitter()
    assert (f._nlive, f._dlogz, f.nruns) == (2000, 0.01, 4)
    assert (DEFAULT_NLIVE, DEFAULT_DLOGZ, DEFAULT_NRUNS) == (2000, 0.01, 4)
    f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False]
    assert f.nruns == 4                         # absent slot -> default
    f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False, None, 2]
    assert f.nruns == 2 and f.walks is None
    f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False, 40, None]
    assert f.nruns == 4 and f.walks == 40
    with pytest.raises(BaseException):
        f.setup = ['dynesty', 500, 0.1, 'multi', 'rwalk', 1, False, None, 0]


def test_fit_signature_tracks_nruns():
    """A fit made with a different number of runs is not reused by fit_bma."""
    f = Fitter()
    f.priors, f.fixed, f.coordinator = {}, np.zeros(1), np.zeros(1)
    a = f._fit_signature()['setup']
    f.setup = ['dynesty', 2000, 0.01, 'multi', 'rwalk', 1, False, None, 1]
    assert f._fit_signature()['setup'] != a


def test_several_runs_average_and_record_provenance(monkeypatch):
    f, saved = _toy_fitter(
        monkeypatch, ['dynesty', 200, 0.1, 'multi', 'rwalk', 1, False, None, 4],
        seed=11)
    f.fit_dynesty(out_file='unused')
    prov = saved['prov']
    runs = np.array(prov['sampler']['run_logz'])
    errs = np.array(prov['sampler']['run_logzerr'])
    assert runs.shape == (4,) and len(set(runs.tolist())) == 4
    assert saved['logz'] == pytest.approx(runs.mean(), abs=1e-12)
    assert saved['logzerr'] == pytest.approx(
        max(runs.std(ddof=1) / 2, np.sqrt(np.mean(errs ** 2) / 4)))
    assert saved['logz'] == pytest.approx(LNZ_TRUE, abs=4 * saved['logzerr'])
    assert saved['nsamples'] > 3 * 200           # merged posterior: all runs
    s = prov['sampler']
    assert (s['nlive'], s['dlogz'], s['nruns'], s['seed']) == (200, 0.1, 4, 11)
    assert s['walks'] == 25 and s['ndim'] == NDIM and s['ncall'] > 0
    assert prov['ariadne_commit'] == git_commit()
    assert prov['ariadne_version'] == code_provenance()['ariadne_version']
    assert f._evidence is None                   # consumed by save
    # the seed reproduces the fit
    g, again = _toy_fitter(
        monkeypatch, ['dynesty', 200, 0.1, 'multi', 'rwalk', 1, False, None, 4],
        seed=11)
    g.fit_dynesty(out_file='unused')
    assert again['prov']['sampler']['run_logz'] == list(runs)


def test_seed_scatter_is_within_the_quoted_error(monkeypatch):
    """Reproducibility: across independent seeds the combined ln Z scatters
    by no more than its quoted error (roughly), and sits on the truth."""
    lnz, err = [], []
    for seed in range(6):
        f, saved = _toy_fitter(
            monkeypatch,
            ['dynesty', 250, 0.05, 'multi', 'rwalk', 1, False, None, 4],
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
             'provenance': {'ariadne_commit': 'x', 'sampler': {'nruns': 4}}}
        p = tmp_path / f'{g}_out.pkl'
        pickle.dump(d, open(p, 'wb'))
        outs.append(str(p))
    avg = Fitter.bayesian_model_average(outs, ['a', 'b'], False, 20000)
    frac_b = np.mean(avg['weighted_samples']['teff'] > 5.0)
    assert frac_b == pytest.approx(0.5, abs=0.03)
    assert avg['provenance']['per_grid']['a']['sampler']['nruns'] == 4
    assert avg['provenance']['ariadne_commit'] == git_commit()
