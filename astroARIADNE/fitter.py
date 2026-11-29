"""Main driver of the fitting routine."""

__all__ = ['Fitter', 'dynesty_log_like', 'dynesty_loglike_bma', 'pt_dynesty']

import copy
import json
import logging
import os
import pickle
import time
import warnings
import zlib

logger = logging.getLogger(__name__)
import multiprocessing as _mp
from tqdm import tqdm

import extinction
import astropy.units as u
import numpy as np
import scipy.stats as st
from numpy.random import choice
from astropy.constants import sigma_sb
from termcolor import colored

from .config import (filesdir, gridsdir, priorsdir, filter_names, colors,
                     iso_mask, iso_bands, grid_wave_coverage,
                     COOL_COMPANION_GRIDS, irx_bands)
from .error import *
# ``isochrones`` (and the MIST grids) are a heavy, optional dependency used
# only for the post-fit age/mass estimate (estimate_age=True). Import it
# lazily so the photosphere/IR-excess fit runs without it.
try:
    from .isochrone import estimate
except Exception:                       # isochrones not installed
    estimate = None
from .phot_utils import *
from .sed_library import *
from .utils import *
from .provenance import code_provenance, fit_provenance

try:
    import dynesty
    from dynesty.utils import resample_equal, merge_runs

    bma_flag = True
except ModuleNotFoundError:
    wrn = 'Dynesty package not found.\n'
    wrn += 'Install dynesty with `pip install dynesty`'
    warnings.warn(wrn)
    bma_flag = False


def _guard_dynesty_kmeans():
    """Keep a degenerate live set from segfaulting dynesty's ellipsoid split.

    dynesty.bounding._bounding_ellipsoids divides the live points by their
    per-dimension spread and passes them to scipy's kmeans2 with
    check_finite=False. When every live point shares one coordinate (a
    parameter driven to the edge of its prior: all 500 at u_dist = 1 - 2^-53
    in two survey fits, with an unfilled BT-Dusty grid), the spread is zero,
    the input is infinite and scipy's C code segfaults the whole process.
    Non-finite input now refuses the split instead -- dynesty keeps the parent
    ellipsoid, exactly as it does for a cluster too small to split.
    """
    try:
        import dynesty.bounding as _db
    except ImportError:
        return
    if getattr(_db.kmeans2, '_ariadne_guard', False):
        return
    _kmeans2 = _db.kmeans2

    def kmeans2(data, k, *args, **kwargs):
        d, c = np.asarray(data), np.asarray(k)
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(c))):
            return c, np.zeros(d.shape[0], dtype=int)
        return _kmeans2(data, k, *args, **kwargs)

    kmeans2._ariadne_guard = True
    _db.kmeans2 = kmeans2


_guard_dynesty_kmeans()

# Every Pool here hands its workers the photometry, priors and interpolator
# through module globals set just before the Pool is created, so the workers
# must be forked. Use a fork context rather than the process-wide start method:
# set_start_method(force=True) at import time can be undone by any later
# import or by user code, and spawned workers then die with
# "NameError: name 'flux' is not defined" (issue #58, PR #81). Passing the
# state through logl_args/ptform_args instead would re-pickle the model grid
# with every pool batch.
_MP_CTX = _mp.get_context('fork')
Pool = _MP_CTX.Pool


# ---------------------------------------------------------------------------
# Portable NetCDF (de)serialization of the BMA result dict (scipy only, no
# arviz/xarray/netCDF4). Numeric arrays -> NetCDF variables; the nested result
# structure, scalars and strings -> a single JSON `ariadne_result` attribute.
# Round-trips losslessly; a version-independent replacement for BMA.pkl.
# ---------------------------------------------------------------------------
def _nc_dtype(arr):
    """numpy dtype -> NetCDF3 type code, or None if not a numeric array."""
    k = arr.dtype.kind
    if k == 'f':
        return 'f8' if arr.dtype.itemsize >= 8 else 'f4'
    if k in 'iub':            # ints/uints/bools -> int32 (NetCDF3 has no int64)
        return 'i4'
    return None               # strings/objects -> kept inline in the JSON


def _result_dict_to_nc(d, path):
    """Serialize a (possibly nested) result dict to NetCDF via scipy.io."""
    from scipy.io import netcdf_file
    arrays = {}                                   # var name -> ndarray

    def enc(o):
        if isinstance(o, dict):
            return {'__d__': {str(k): enc(v) for k, v in o.items()}}
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, (str, bool, int, float)) or o is None:
            return o
        arr = o if isinstance(o, np.ndarray) else (
            np.asarray(o) if isinstance(o, (list, tuple)) else None)
        if arr is not None and _nc_dtype(arr) is not None and arr.ndim >= 1 \
                and arr.size > 0:
            name = f'v{len(arrays)}'
            arrays[name] = arr
            return {'__a__': name, 'shape': list(arr.shape),
                    'dtype': str(arr.dtype)}
        if isinstance(o, (list, tuple)):          # non-numeric / ragged / empty
            return [enc(x) for x in o]
        if isinstance(o, np.ndarray):             # string/object array -> list
            return enc(o.tolist())
        return str(o)                             # last-resort fallback

    meta = enc(d)
    f = netcdf_file(path, 'w')
    f.format = 'ariadne-bma-1'
    f.ariadne_result = json.dumps(meta)
    for name, arr in arrays.items():
        nct = _nc_dtype(arr)
        dims = []
        for j, s in enumerate(arr.shape):
            dn = f'{name}_{j}'
            f.createDimension(dn, int(s))
            dims.append(dn)
        f.createVariable(name, nct, tuple(dims))[:] = arr.astype(nct)
    f.close()


def _result_nc_to_dict(path):
    """Inverse of :func:`_result_dict_to_nc`."""
    from scipy.io import netcdf_file
    f = netcdf_file(path, 'r', mmap=False)
    meta_raw = f.ariadne_result
    meta = json.loads(meta_raw.decode() if isinstance(meta_raw, bytes)
                      else meta_raw)
    arrays = {name: np.array(var[:]) for name, var in f.variables.items()}
    f.close()

    def dec(o):
        if isinstance(o, dict):
            if '__a__' in o:
                return arrays[o['__a__']].astype(o['dtype']).reshape(o['shape'])
            if '__d__' in o:
                return {k: dec(v) for k, v in o['__d__'].items()}
            return {k: dec(v) for k, v in o.items()}
        if isinstance(o, list):
            return [dec(x) for x in o]
        return o

    return dec(meta)


# Module-level globals consumed by the dynesty wrappers; set per fit in
# Fitter.initialize. Defaults keep single-star fits free of binary state.
binary = False
contrast = None
# True when the noise model is a single shared jitter term (jitter='shared'),
# so the prior transform builds one 'shared_noise' instead of per-band terms.
jitter_shared = False


def _fm07_rv(wave, a_v, r_v=3.1):
    """Fitzpatrick & Massa (2007) extinction with the ARIADNE call signature.

    ``extinction.fm07`` is fixed at Rv=3.1 and takes ``(wave, a_v, unit)`` rather
    than ``(wave, a_v, r_v)``. ARIADNE always calls laws as ``law(wave, Av, Rv)``,
    so this wrapper absorbs (and ignores) ``r_v`` and forwards to ``fm07``. It is
    a single module-level function on purpose: ``sed_library._ext_attenuation_base``
    memoises on the law object's identity, so a stable callable is required for
    the cache to hit.
    """
    return extinction.fm07(wave, a_v)


# Modified-blackbody convention for the disk hypotheses (Wyatt 2008): pure
# blackbody blueward of lambda0, B_lambda * (lambda0/lambda)^beta beyond it.
# Small grains emit inefficiently at lambda >> grain size, so a pure BB
# over-predicts the submm tail (PACS160/SPIRE/FIS bands).
_MODBB_BETA = 1.0
_MODBB_LAM0 = 210.0     # um

# Absolute flux-calibration floor for the IR-excess bands. Unlike the
# photosphere-fit bands (which receive a fitted jitter noise term, scale
# >= 0.05*flux, see create_priors) the IR-excess bands are routed OUT of the
# fit by Star and compared to the model raw. Catalogue statistical errors omit
# the instrument's absolute calibration uncertainty, which for the mid/far-IR
# photometers used here is at least a few percent (Spitzer MIPS-24 ~2-4%, WISE
# W1-W4 2.4-5.7%, AKARI ~3-7%). Without a floor a band that reports an
# unphysically tiny error (a MIPS-24 point at 0.06% blew up to ~1350 sigma)
# produces a spurious huge excess that dominates the model-selection chi^2.
# Floor the *observed* error at this fraction of the observed flux.
_IRX_ABS_CAL_FLOOR = 0.02

# Per-survey absolute flux-calibration uncertainty (1 sigma, fraction of the
# flux) of the bands that can enter the IR-excess set, used by the
# 'covariant' and 'independent' error budgets: each value is added IN
# QUADRATURE to the catalogue error of the observed flux, replacing the flat 2% floor above (kept only for
# the 'legacy' budget and as the fallback for bands not listed here). A
# calibration error is multiplicative on the measured flux, so it is
# c_b * F_obs. Values are taken from the instrument papers / explanatory
# supplements; where a source quotes a reference-scale term and a transfer term
# separately they are combined in quadrature.
#   WISE W1-W4: 2.4, 2.8, 4.5, 5.7% -- Jarrett et al. 2011, ApJ 735, 112.
#   Spitzer IRAC (all four channels): 3% -- Reach et al. 2005, PASP 117, 978.
#   Spitzer MIPS 24/70/160: 2, 5, 12% -- Engelbracht et al. 2007, PASP 119,
#     994; Gordon et al. 2007, PASP 119, 1019; Stansberry et al. 2007, PASP
#     119, 1038.
#   Spitzer IRS low-res (CASSIS super-bands): 5% -- IRS Instrument Handbook
#     v5.0 Sect. 9.3 (synthetic IRS photometry of the calibrators reproduces
#     IRAC 8, PU16/22 and MIPS 24 to better than 5%).
#   AKARI IRC 9/18 um: 3, 4% -- Ishihara et al. 2010, A&A 514, A1.
#   AKARI FIS N60/WIDE-S/WIDE-L/N160: 20, 20, 30, 40% -- Kawada et al. 2007,
#     PASJ 59, S389 (signal-to-flux calibration uncertainties).
#   IRAS 12/25/60/100 um: 3.6, 5.8, 5.8, 10.4% -- IRAS Explanatory Supplement
#     (Beichman et al. 1988) Sect. VI.C.2.c: 2/5/5/10% relative to the 12 um
#     ground-based reference, whose own absolute scale is 3%, in quadrature.
#   Herschel PACS 70/100/160 um: 5% -- Balog et al. 2014, Exp. Astron. 37, 129.
#   Herschel SPIRE 250/350/500 um: 5.5% -- Bendo et al. 2013, MNRAS 433, 3062
#     (4% Neptune model + 1.5% random, summed linearly as recommended there).
#   SPHEREx: 1.4% for detector bands 1-4 (<= 3.82 um), 2.2% for bands 5-6
#     (3.82-5.0 um) -- SPHEREx Explanatory Supplement v2.0 (SSDC-DP-017,
#     2026-08-25) Sect. 4.2.1, which covers the DR1/QR3 gains that the
#     librarian's DR1 extraction uses: the CALSPEC scale is "of order 1% or
#     less" and the channels match it "to an accuracy of <1% ... with
#     uncertainties of similar magnitude", i.e. 1% common + 1% per channel.
#     Bands 5-6 are tied to only 1-6 standards (Table 26), most with 2-4%
#     model systematics, so their common term is taken as 2% rather than
#     averaged down to 1%. (The 3% term of Eq. 19 there is the catalogue's
#     repeatability scatter, not a calibration term.)
# These are each band's TOTAL calibration error. The 'independent' budget uses
# them as independent per band; the default 'covariant' budget splits them
# into an instrument-level absolute-scale term, fully correlated across the
# instrument's bands, and an independent band-to-band term (_IRX_CAL_SPLIT).
_IRX_ABS_CAL = {
    'WISE_RSR_W1': 0.024, 'WISE_RSR_W2': 0.028,
    'WISE_RSR_W3': 0.045, 'WISE_RSR_W4': 0.057,
    'SPITZER_IRAC_36': 0.03, 'SPITZER_IRAC_45': 0.03,
    'SPITZER_IRAC_58': 0.03, 'SPITZER_IRAC_80': 0.03,
    'SPITZER_MIPS_24': 0.02, 'SPITZER_MIPS_70': 0.05,
    'SPITZER_MIPS_160': 0.12,
    'AKARI_IRC_S9W': 0.03, 'AKARI_IRC_L18W': 0.04,
    'AKARI_FIS_N60': 0.20, 'AKARI_FIS_WIDE_S': 0.20,
    'AKARI_FIS_WIDE_L': 0.30, 'AKARI_FIS_N160': 0.40,
    'IRAS_12': 0.036, 'IRAS_25': 0.058, 'IRAS_60': 0.058, 'IRAS_100': 0.104,
    'HERSCHEL_PACS_BLUE': 0.05, 'HERSCHEL_PACS_GREEN': 0.05,
    'HERSCHEL_PACS_RED': 0.05,
    'HERSCHEL_SPIRE_PSW': 0.055, 'HERSCHEL_SPIRE_PMW': 0.055,
    'HERSCHEL_SPIRE_PLW': 0.055,
    **{f'IRS_{w}': 0.05 for w in (5500, 6500, 8000, 10000, 12000, 13000,
                                  15000, 18000, 23000, 30000, 35000)},
    **{f'SPHEREX_{w}': 0.014 for w in (1050, 1130, 1400, 1850, 2350, 2750,
                                       3050, 3350, 3700)},
    **{f'SPHEREX_{w}': 0.022 for w in (4050, 4300, 4650, 4900)},
}

# Instrument-level split of the calibration error: band -> (instrument,
# a_b, r_b), with a_b the fraction of the flux in the instrument's common
# absolute scale (fully correlated between its bands) and r_b the independent
# band-to-band part. Covariance of two bands b, b' of one instrument:
# a_b a_b' F_b F_b' (+ r_b^2 F_b^2 on the diagonal).
# Where a source documents the split it is used:
#   IRAS: 3% common (the 12 um ground-based reference scale) + 2/5/5/10%
#     relative (Explanatory Supplement VI.C.2.c).
#   Herschel SPIRE: 4% common (Neptune model) + 1.5% per band (Bendo et al.
#     2013). In this Gaussian model they add in quadrature (4.3%) rather than
#     linearly (5.5%, Bendo's conservative single-band recommendation).
#   SPHEREx: 1% common (CALSPEC scale; 2% in detector bands 5-6) + 1% per
#     channel (Explanatory Supplement v2.0 Sect. 4.2.1).
# Elsewhere no inter-band correlation is documented. Each instrument's bands
# are tied to one set of standard-star (or planet/asteroid) models, so the
# smallest total error among its bands is taken as the common absolute scale,
# a = min_b c_b, and the remainder r_b = sqrt(c_b^2 - a^2) as independent. For
# instruments with a single quoted value (IRAC 3%, IRS 5%, PACS 5%) this makes
# the bands fully correlated; WISE gets 2.4% common (W1's total) and
# 1.5/3.8/5.2% for W2/W3/W4; MIPS 2% common; AKARI IRC 3%, FIS 20%. The
# diagonal is then each band's total calibration error, as in the
# independent budget (except SPIRE, above). Bands of unknown instrument are
# independent (2%).
_IRX_INSTRUMENT_PREFIX = (
    ('WISE_RSR_', 'WISE'), ('SPITZER_IRAC_', 'IRAC'), ('SPITZER_MIPS_', 'MIPS'),
    ('IRS_', 'IRS'), ('AKARI_IRC_', 'AKARI_IRC'), ('AKARI_FIS_', 'AKARI_FIS'),
    ('IRAS_', 'IRAS'), ('HERSCHEL_PACS_', 'PACS'),
    ('HERSCHEL_SPIRE_', 'SPIRE'), ('SPHEREX_', 'SPHEREX'))


def _irx_instrument(band):
    """Instrument (calibration chain) of a band, or None if unknown."""
    band = str(band)
    for pre, inst in _IRX_INSTRUMENT_PREFIX:
        if band.startswith(pre):
            return inst
    return None


def _build_cal_split():
    split = {}
    groups = {}
    for b, c in _IRX_ABS_CAL.items():
        groups.setdefault(_irx_instrument(b), []).append(b)
    for inst, bands in groups.items():
        a = min(_IRX_ABS_CAL[b] for b in bands)
        for b in bands:
            c = _IRX_ABS_CAL[b]
            split[b] = (inst, a, float(np.sqrt(max(c * c - a * a, 0.0))))
    for b, r in (('IRAS_12', 0.02), ('IRAS_25', 0.05), ('IRAS_60', 0.05),
                 ('IRAS_100', 0.10)):
        split[b] = ('IRAS', 0.03, r)
    for b in ('HERSCHEL_SPIRE_PSW', 'HERSCHEL_SPIRE_PMW',
              'HERSCHEL_SPIRE_PLW'):
        split[b] = ('SPIRE', 0.04, 0.015)
    for b in _IRX_ABS_CAL:
        if b.startswith('SPHEREX_'):
            split[b] = ('SPHEREX', 0.02 if int(b.split('_')[1]) >= 3820
                        else 0.01, 0.01)
    return split


_IRX_CAL_SPLIT = _build_cal_split()

# IR-excess error budgets.
#   'covariant' (default): catalogue error, the band's calibration split into
#     an instrument-level common term (correlated between the instrument's
#     bands) and an independent band term (_IRX_CAL_SPLIT), the confusion
#     noise, and the photosphere-model term widened to the EQUAL-WEIGHT spread
#     of the ensemble grids (_irx_model_variance); the evidence uses the full
#     covariance matrix.
#   'independent': the same terms, with each band's total calibration error
#     (_IRX_ABS_CAL) treated as independent -- a diagonal covariance.
#   'legacy': the pre-2026-11 budget -- max(catalogue error, 2% of the flux)
#     and the evidence-weighted posterior-predictive spread only.
IRX_ERROR_BUDGETS = ('covariant', 'independent', 'legacy')
IRX_ERROR_BUDGET_DEFAULT = 'covariant'


def _irx_abs_cal_frac(band):
    """Fractional absolute-calibration uncertainty of a band (_IRX_ABS_CAL),
    falling back to the generic 2% floor for bands not tabulated."""
    return float(_IRX_ABS_CAL.get(str(band), _IRX_ABS_CAL_FLOOR))


def _irx_cal_total(band, budget):
    """Total fractional calibration error of a band under a budget."""
    if budget == 'covariant' and str(band) in _IRX_CAL_SPLIT:
        _, a, r = _IRX_CAL_SPLIT[str(band)]
        return float(np.hypot(a, r))
    if budget == 'legacy':
        return _IRX_ABS_CAL_FLOOR
    return _irx_abs_cal_frac(band)


def _irx_obs_error(band, obs, obs_err, budget=IRX_ERROR_BUDGET_DEFAULT):
    """Observed-side (marginal) error of an excess band before the confusion
    term.

    'covariant' / 'independent': catalogue error and the band's total
    calibration error in quadrature. 'legacy': the catalogue error floored at
    2% of the observed flux."""
    obs, obs_err = float(obs), float(obs_err)
    if budget == 'legacy':
        return max(obs_err, _IRX_ABS_CAL_FLOOR * obs)
    return float(np.hypot(obs_err, _irx_cal_total(band, budget) * abs(obs)))


def _irx_cal_offdiag(bands, obs):
    """Off-diagonal calibration covariance of the 'covariant' budget:
    a_b a_b' F_b F_b' for two different bands of one instrument, else 0
    (the diagonal carries each band's full variance already)."""
    bands = [str(b) for b in bands]
    obs = np.asarray(obs, float)
    n = len(bands)
    C = np.zeros((n, n))
    for i in range(n):
        si = _IRX_CAL_SPLIT.get(bands[i])
        if si is None:
            continue
        for j in range(i + 1, n):
            sj = _IRX_CAL_SPLIT.get(bands[j])
            if sj is None or sj[0] != si[0]:
                continue
            C[i, j] = C[j, i] = si[1] * sj[1] * obs[i] * obs[j]
    return C


def _irx_model_variance(pp_var, grid_means, grid_vars, weights, mean):
    """Photosphere-model variance of one excess band (the non-legacy budgets).

    The BMA posterior-predictive variance is, by the law of total variance,
    sum_g w_g var_g + sum_g w_g (mu_g - mean)^2: the between-grid term is
    weighted by the grid evidences. Those evidences come from the optical/NIR
    fit bands and say nothing about how well each grid's atmosphere physics
    holds in the mid/far-IR, so a weight that collapses onto one grid also
    collapses the model uncertainty at exactly the wavelengths it was never
    tested on. The full budget therefore uses the EQUAL-WEIGHT spread of the
    grids' predictions about the reported (BMA) mean for the between-grid
    term, keeps the evidence-weighted within-grid term, and never returns
    less than the posterior-predictive variance itself:

        var = max(pp_var, sum_g w_g var_g + mean_g (mu_g - mean)^2).

    With one grid the between-grid term is zero and the result is pp_var.
    """
    gm = np.asarray(grid_means, float)
    gv = np.asarray(grid_vars, float)
    w = np.asarray(weights, float)
    ok = np.isfinite(gm) & np.isfinite(gv) & np.isfinite(w)
    if not ok.any():
        return float(pp_var)
    gm, gv, w = gm[ok], gv[ok], w[ok]
    w = w / w.sum() if w.sum() > 0 else np.full(w.size, 1.0 / w.size)
    within = float(np.sum(w * gv))
    between_eq = float(np.mean((gm - float(mean)) ** 2))
    return float(max(float(pp_var), within + between_eq))

# Substellar companion radius ceiling (Rsun) for the IR-excess companion
# hypothesis on a COMPACT (WD / sdB) primary. A companion detectable ONLY as IR
# excess -- unresolved, not dominating the optical (the host still fits as a
# clean WD) -- must be a brown dwarf or giant planet: a luminous M dwarf would
# swamp the red optical and is the JOINT-BINARY regime, not an IR excess. ~1.5
# R_Jup is the substellar / young-giant radius plateau (BDs and giant planets
# pile up at ~1 R_Jup, young/inflated up to ~1.3-1.5); larger R2 is stellar and
# physically excluded. This is a PHYSICAL prior bound. Without it the compact-
# primary branch left R2 open to 1 Rsun, letting the companion build a luminous
# pseudo-star out of any red residual -- the 64% WD-companion over-call, with
# R2 railing to 0.5-0.72 Rsun. Validated WD+BD benchmarks sit well under it
# (GD 1400 L6 ~0.10 Rsun, WD 0137-349 BD). (MS primaries cap at R1 itself.)
_IRX_WD_R2_MAX = 0.15

# Disk fractional-luminosity ceiling for a WHITE-DWARF host: flat, i.e. the full
# L_dust/L_* prior range, no temperature-dependent truncation. The main-sequence
# ceiling (_disk_lmax) encodes the hot-exozodi argument -- sustained hot dust
# around an MS star is rare (Kral+2017) -- which does NOT transfer to a WD. WD
# debris sits inside the tidal-disruption radius, is continuously resupplied by
# disrupted planetesimals, and hot dust at 1000-1800 K is the norm rather than
# the exception; observed fractional luminosities reach ~3e-2 (G29-38). The MS
# ceiling at those temperatures is 1e-4 to 1.3e-3, one to two orders of
# magnitude BELOW real dusty WDs, so it removed the correct answer from the
# disk hypothesis' support and pushed the excess onto the companion. Widening
# the support is not a free win: the disk evidence is a mean over that support
# (see z_disk below), so the extra prior volume carries its own Occam penalty.
_IRX_WD_DISK_LMAX = 1e-1

# Per-band significance threshold for the "detected excess" flag (n_significant,
# has_excess >= 2 bands). 3 sigma is the conservative default that keeps the
# single-band false-positive rate low. Lowering it captures marginal excesses
# but raises false positives and (being a hard cut) only relocates the
# threshold-flip instability for bands sitting near the new value.
_IRX_SIG_THRESH = 3.0

# Disk-vs-companion is broadband-DEGENERATE for a compact (WD) primary when the
# excess is confined to the short-IR (<= W2, 4.6 um): warm circumstellar dust
# and a cool companion are indistinguishable without a longer-wavelength band to
# break the SED shape -- the Owens+2023 result (they needed NIR spectroscopy).
# So a WD whose quantified excess ENDS AT W2 (reddest band <= _IRX_RESOLVE_UM)
# is reported 'unresolved' rather than given a (coin-flip) disk/companion
# verdict. A band redward of this (W3 12 um and beyond, also Spitzer IRAC 5.8/8)
# breaks the degeneracy. At WISE all-sky depth only ~8% of WDs reach it, so this
# honestly bounds the classifiable WD sample. (MS primaries are NOT gated: a
# substellar companion can't compete with the host's brightness there, so a
# short-IR MS excess is unambiguously a disk.)
_IRX_RESOLVE_UM = 5.0

# Far-IR confusion noise (1 sigma, mJy/beam) by pyphot band. These are MEASURED
# instrument extragalactic confusion limits -- not tuned thresholds: a far-IR
# point near the confusion floor carries an irreducible uncertainty its
# catalogue error omits (the large beam is filled by unresolved background
# sources). Added in quadrature to the observed error, this lets the Bayesian
# evidence discount confusion-limited points CONTINUOUSLY -- no distance / SNR /
# wavelength cut. Distance enters only implicitly (a distant source is fainter,
# hence nearer the floor); nearby bright disks (eps Eri, eta Crv) sit far above
# it and are untouched.
# Sources (checked against the papers 2026-10-06): SPIRE 5.8/6.3/6.8 mJy,
# Nguyen+2010 (A&A 518, L5). PACS 100/160 um 0.15/0.68 mJy, Magnelli+2013
# (A&A 553, A132; deeper than and superseding Berta+2011's 0.27/0.92); PACS 70 um
# has NO measured confusion noise at any published depth (Berta+2011 Sect. 5.1),
# so it gets none. MIPS 70/160 um: Dole+2004 (ApJS 154, 93) quote 5-sigma
# confusion limits of 3.2 and 40 mJy, i.e. 0.64 and 8 mJy at 1 sigma. (Earlier
# values here put Magnelli's 100 um number in the 70 um slot, used an unsourced
# 0.9 mJy for MIPS 70, and Dole's 5-sigma 40 mJy as if it were 1 sigma.)
# NOTE: this is the extragalactic term only. Cirrus (position-dependent, scales
# with the local far-IR background) is the dominant contaminant for distant
# in-plane sources and is not yet folded in.
_IRX_CONF_MJY = {
    'HERSCHEL_SPIRE_PSW': 5.8, 'HERSCHEL_SPIRE_PMW': 6.3, 'HERSCHEL_SPIRE_PLW': 6.8,
    'HERSCHEL_PACS_GREEN': 0.15, 'HERSCHEL_PACS_RED': 0.68,
    'SPITZER_MIPS_70': 0.64, 'SPITZER_MIPS_160': 8.0,
}

# Empirical mid-IR photospheric baseline. The model-averaged photosphere
# over-predicts the WISE mid-IR flux of M dwarfs by ~10%: for 246 field dwarfs
# within 50 pc with no detected excess and W3 > 5 mag (clear of saturation), the
# median (obs - model)/model is -9% to -12% at W3 and -6% to -8% at W2 between
# 3000 and 4000 K, and -3% at W3 for FGK stars (IRX_experiment/injection_recovery/
# baseline_nulls, 2026-10-06). It is not a zero point -- the pyphot Vega zero
# points reproduce Jarrett+2011 to 0.8% (W3) and 1.9% (W4) -- and its size is
# what a ~330 K too cool photosphere gives once rescaled to the near-IR
# (cf. Stefanov+2026). Rows: bin-median residual and its bootstrap error at the
# Teff bin centres below; W2 has no unsaturated FGK star above 6000 K, so its
# last value is carried flat. Split-sample test (calibrate on one half, test on
# the other): M-dwarf W3 -10.0% -> -0.1 +/- 0.9%, W2 -6.7% -> +0.2%.
_IRX_BASELINE_TEFF = np.array([2750.0, 3250.0, 3750.0, 4500.0, 5500.0, 6750.0])
_IRX_BASELINE = {   # band: (effective wavelength um, residual, error)
    'WISE_RSR_W2': (4.6, [-0.0420, -0.0655, -0.0842, -0.0465, 0.0024, 0.0024],
                    [0.0135, 0.0040, 0.0112, 0.0081, 0.0060, 0.0060]),
    'WISE_RSR_W3': (11.6, [-0.0982, -0.0915, -0.1231, -0.0629, -0.0307, -0.0334],
                    [0.0424, 0.0043, 0.0069, 0.0060, 0.0055, 0.0109]),
    'WISE_RSR_W4': (22.1, [-0.1316, -0.0068, -0.0851, -0.0401, 0.0203, 0.0336],
                    [0.0925, 0.0179, 0.0301, 0.0268, 0.0102, 0.0267]),
}
# The calibration's domain, and nothing outside it is corrected: Teff <= 7500 K,
# the WISE bands themselves (other instruments carry their own, unmeasured,
# offsets), and magnitudes as faint as the calibration sample's, so that
# saturated photometry -- biased bright in W2 and faint in W3 -- is never
# "corrected" with a relation measured on unsaturated stars. (Extending it to
# saturated stars and to IRS/AKARI bands turned bright M-dwarf nulls into
# decisive pseudo-disks; 2026-10-06.)
_IRX_BASELINE_TMAX = 7500.0
_IRX_BASELINE_MAG_MIN = {'WISE_RSR_W2': 7.0, 'WISE_RSR_W3': 5.0, 'WISE_RSR_W4': 4.5}


def _irx_baseline(band, teff, mag):
    """Empirical fractional correction r (and its error) to the predicted
    WISE W2/W3/W4 photosphere: F_model -> F_model * (1 + r), r linear in Teff
    between bin centres and clamped at the ends. Returns (0, 0) for any other
    band, outside the calibrated Teff range, or for a magnitude brighter than
    the calibration sample's (saturation)."""
    band = str(band)
    if band not in _IRX_BASELINE or teff is None or mag is None:
        return 0.0, 0.0
    teff, mag = float(teff), float(mag)
    if not (np.isfinite(teff) and np.isfinite(mag)) or teff > _IRX_BASELINE_TMAX \
            or mag < _IRX_BASELINE_MAG_MIN[band]:
        return 0.0, 0.0
    _, r, e = _IRX_BASELINE[band]
    return (float(np.interp(teff, _IRX_BASELINE_TEFF, r)),
            float(np.interp(teff, _IRX_BASELINE_TEFF, e)))


def _irx_confusion_sigma(band, lam_um):
    """Far-IR confusion noise for a band as internal F_lambda (erg/s/cm^2/um);
    0 for bands without a confusion entry. Reuses the librarian's Jy->F_lambda
    conversion so it lands in the exact internal units."""
    c = _IRX_CONF_MJY.get(str(band))
    if not c or not np.isfinite(lam_um) or float(lam_um) <= 0:
        return 0.0
    from astropy import units as u
    return float(((c * 1e-3) * u.Jy).to(
        u.erg / u.s / u.cm ** 2 / u.um,
        equivalencies=u.spectral_density(float(lam_um) * u.um)).value)


# Companion models available for injection-recovery tests, and the default.
# Injecting from the BT family (BT-Settl) while recovering with BT-NextGen/
# BT-Cond/BT-Dusty and the BT-Settl fit grid makes the test circular: the
# recovery grids share the PHOENIX code, opacities and cloud treatment of the
# injected spectrum. Sonora Bobcat (Marley et al. 2021; its own radiative-
# convective code, cloudless) is the default injection model. The shipped
# Sonora cube is Bobcat only (Teff 200-2400 K, logg 3-5.5, [M/H] -0.5..+0.5);
# Diamondback and Elf Owl are not in the grid cache. Above Bobcat's 2400 K the
# injection falls back to ATMO 2020 (Phillips et al. 2020; the ATMO code,
# independent of PHOENIX, to 3000 K) -- the most independent non-BT model
# reaching the late-M regime. Both are also members of the recovery ensemble
# (one each of its five companion grids); for a fully held-out test set
# Fitter.irx_companion_grids to leave the injection grid out.
IRX_INJECTION_MODELS = ('sonora', 'atmo', 'btsettl', 'btnextgen', 'btcond',
                        'btdusty')
IRX_INJECTION_DEFAULT = 'sonora'
IRX_INJECTION_FALLBACK = 'atmo'


def _grid_teff_range(ig, logg, z):
    """Teff range of the finite nodes of a grid at the (snapped) logg / [M/H]
    nodes -- the injection support. Returns (lo, hi, logg_node, z_node)."""
    la, ta, fa = (np.asarray(a, float) for a in ig.index_columns)
    lg = float(la[int(np.argmin(np.abs(la - logg)))])
    zz = float(fa[int(np.argmin(np.abs(fa - z)))])
    il = int(np.argmin(np.abs(la - lg)))
    iz = int(np.argmin(np.abs(fa - zz)))
    fin = np.isfinite(ig.grid[il, :, iz, :]).any(axis=-1)
    if not fin.any():
        return np.nan, np.nan, lg, zz
    return float(ta[fin].min()), float(ta[fin].max()), lg, zz


def companion_injection_flux(names, wave, teff2, rad2, dist_pc,
                             model=IRX_INJECTION_DEFAULT,
                             fallback=IRX_INJECTION_FALLBACK, logg=5.0, z=0.0,
                             av=0.0, av_law=None, use_norm=False):
    """Band fluxes of an unresolved cool companion, for injection tests.

    Returns ``(flux, model_used)``: the companion's flux (erg/s/cm^2/um) in
    every band of ``names`` for a photosphere of ``teff2`` and radius ``rad2``
    (Rsun) at ``dist_pc``, drawn from grid ``model`` at the logg / [M/H]
    nodes nearest ``logg`` / ``z`` (snapped, as the recovery does, so sparse
    cubes never interpolate onto missing nodes). When ``teff2`` lies outside
    ``model``'s finite Teff range at those nodes, ``fallback`` is used instead
    (``None`` raises). Bands the grid has no flux for are filled with the
    same asymptotes the recovery uses: Rayleigh-Jeans from the reddest finite
    band at >= 8 um, zero below 1 um; anything else is zero.
    """
    from .sed_library import load_grid as _lg, model_grid as _mg
    if av_law is None:
        av_law = extinction.fitzpatrick99
    names = np.asarray(names)
    wave = np.asarray(wave, float)
    model = str(model).lower()
    if model not in IRX_INJECTION_MODELS:
        raise ValueError(f'injection model must be one of '
                         f'{IRX_INJECTION_MODELS}, got {model!r}')
    ig = _lg(model)
    lo, hi, lg, zz = _grid_teff_range(ig, logg, z)
    if not (np.isfinite(lo) and lo <= float(teff2) <= hi):
        if fallback is None or str(fallback).lower() == model:
            raise ValueError(f'Teff2 = {teff2:g} K is outside {model} '
                             f'({lo:g}-{hi:g} K at logg {lg:g}, [M/H] {zz:g})')
        return companion_injection_flux(names, wave, teff2, rad2, dist_pc,
                                        model=fallback, fallback=None,
                                        logg=logg, z=z, av=av, av_law=av_law,
                                        use_norm=use_norm)
    theta = (np.array([float(teff2), lg, zz, 1.0, float(av)]) if use_norm
             else np.array([float(teff2), lg, zz, float(dist_pc), 1.0,
                            float(av)]))
    funit = np.full(len(names), np.nan)
    in_cols = np.array([str(b) in ig.column_index for b in names])
    if in_cols.any():
        funit[in_cols] = np.asarray(_mg(theta, names[in_cols], wave[in_cols],
                                        ig, use_norm, av_law)).ravel()
    fin = np.isfinite(funit) & (funit > 0)
    if not fin.any():
        raise ValueError(f'{model}: no finite flux at Teff2 = {teff2:g} K')
    bad = ~fin
    if bad.any():
        iref = int(np.argmax(np.where(fin, wave, -np.inf)))
        rj = funit[iref] * (wave[iref] / wave) ** 4
        funit = np.where(bad & (wave >= 8.0) & (wave > wave[iref]), rj, funit)
    funit = np.where(np.isfinite(funit) & (funit > 0), funit, 0.0)
    return float(rad2) ** 2 * funit, model


# Flux of the re-fitted primary in bands its grid cannot model, in the joint
# (cool-host) branch of _excess_model_selection: 'model' (the model-averaged
# photosphere) or 'zero' (cal_run4 and earlier).
IRX_PRIMARY_FILLS = ('model', 'zero')
IRX_PRIMARY_FILL_DEFAULT = 'model'


# ---------------------------------------------------------------------------
# Companion prior from Gaia astrometry (Fitter.irx_companion_prior).
#
# The excess photometry alone cannot tell a weak dust excess from a second,
# near-twin photosphere: a companion grid at the primary's own Teff, added to
# a primary re-profiled to share the light, also reshapes the mid-IR. Whether
# such a companion exists is answered far better by Gaia than by the SED. A
# stellar companion of light ratio q = L2/L1 moves the photocentre by
# alpha = a |B - beta| / d around the centre of mass (B = M2/(M1+M2), beta =
# q/(1+q)), and a binary is overluminous for its Teff by log10(1+q). The prior
# is the likelihood of the observed astrometric and photometric diagnostics
# under a companion of (Teff2, q), relative to no companion, applied as a
# weight on every (Teff2, R2) node of the companion hypothesis. It is a
# likelihood factor, not a renormalised prior, so a companion Gaia would have
# seen loses evidence instead of moving it to fainter nodes:
#
#   w(Teff2, q) = [eps + (1 - eps)(1 - f_det)] * min(1, exp(-chi2_lum / 2))
#
# f_det, the probability that Gaia DR3 would have flagged the companion
# with a RUWE above what is observed, is the separation-averaged detection
# probability:
#   - separations a from the Raghavan et al. (2010) log-normal period
#     distribution (mean log P/d = 5.03, sigma 2.28), with Kepler's law at
#     M1 + M2, restricted to a < rho_res * d (an unresolved companion; a
#     wider one would be a separate Gaia source);
#   - the DR3 single-star solution absorbs orbital motion slower than its
#     T = 34 month baseline into the proper motion, leaving the curvature
#     alpha_eff = alpha * min(1, (2 pi T / P)^2 / 2);
#   - an unmodelled wobble adds alpha^2 / (2 sigma_AL^2) to UWE^2 (a single
#     star has RUWE 1), so the wobble the astrometry still allows is
#     alpha_thr = sigma_AL sqrt(2 (r^2 - 1)), r = max(RUWE, ruwe_threshold):
#     the detection threshold for a clean star, and for an elevated RUWE the
#     wobble that RUWE implies, so it supports a binary up to there and no
#     further. sigma_AL is the per-transit along-scan precision,
#     sigma_al_mas brightward of G = sigma_al_ref_g and photon-limited
#     (x 10^(0.2 (G - ref))) fainter;
#   - P_det = 1 - exp(-(alpha_eff / alpha_thr)^2), a smooth step.
# Masses come from the Mamajek main-sequence Teff-mass sequence, so the
# astrometric term applies to stellar companions only (Teff2 inside the
# table's mass column, i.e. above the hydrogen-burning limit): a substellar
# companion's mass, hence its wobble, is age-degenerate and the IR SED does not
# fix it, so the prior makes no claim there. beta uses the bolometric light
# ratio; Gaia's G-band ratio is smaller for a cooler companion, so this
# underestimates the wobble and errs towards allowing the companion.
#
# eps (1 - astrometric_reliability) is the probability that the astrometric
# solution is uninformative for reasons the model above omits (an orbit near
# the 1-yr parallax period, a poor solution); it bounds the suppression.
#
# chi2_lum compares the system's overluminosity, Delta = log L - log L_MS(Teff)
# (fitted L and Teff against the Mamajek sequence), with the log10(1+q) a
# companion of light ratio q produces, in units of the main-sequence width
# sigma_ms_dex combined with the Teff uncertainty (posterior error with a
# teff_sys_frac floor) times the local slope of log L_MS. It is capped at 1 (it
# only suppresses). Near-twins move the photocentre little, and this term is
# what constrains them.
#
# Hosts off the main sequence. Delta is evidence about a companion only for a
# main-sequence primary. A companion fainter than its primary (q < 1) adds at
# most log10(2) = 0.30 dex, so a system further above the sequence than that
# owes its luminosity to the primary's evolutionary state: a pre-main-sequence
# star still contracting (0.5-1.5 dex above the sequence for an M dwarf of
# 1-20 Myr), or an evolved one. The reference for such a host is its own
# isochrone, not the main sequence. Stars of one age and one Teff have one
# luminosity, and along a pre-main-sequence isochrone the cooler star is the
# further above the main sequence (it contracts more slowly), so a coeval
# stellar companion of Teff2 is at least as far above the sequence as the
# primary:
#   log q >= log q_c = log L_MS(Teff2) - log L_MS(Teff1).
# A companion fainter than that is older than its primary. The coeval term is
#   chi2_c = (max(0, log q_c - log q) / sigma_c)^2,
#   sigma_c^2 = 2 sigma_ms^2 + (s1 sigma_logT1)^2 + (s2 sigma_logT2)^2,
# with s the local slope of log L_MS and sigma_logT the Teff error (posterior
# with the teff_sys_frac floor for the primary, the floor alone for the
# companion). It applies to stellar companions only, as the astrometric term
# does: a brown dwarf has no main sequence. The two references are mixed by
# the probability that the host is off the sequence,
#   p_off = Phi((Delta - log10(2)) / sigma_lum - offms_gate_sigma),
#   w_lum = (1 - p_off) min(1, exp(-chi2_lum / 2)) + p_off exp(-chi2_c / 2).
# p_off is below 1e-4 for a star on the sequence (sigma_lum up to 0.23), 0.02
# for GJ 876 and above 0.8 for a star 1.2 dex above it, so main-sequence hosts
# keep chi2_lum and pre-main-sequence hosts get the coeval term.
#
# The astrometric term is switched off (factor 1) when Gaia reports a binary it
# does not quantify through RUWE: a DR3 non_single_star flag, or (when
# aen_sig_threshold is set) astrometric_excess_noise_sig above it. It is also
# off when no RUWE is known. Nothing here ever raises the companion evidence.
IRX_COMPANION_PRIORS = ('astrometric', 'legacy')
IRX_COMPANION_PRIOR_DEFAULT = 'astrometric'
IRX_COMPANION_PRIOR_SETTINGS = dict(
    ruwe_threshold=1.4,            # Lindegren et al. 2018/2021 binarity flag
    # astrometric_excess_noise_sig above this marks a binary. Off (None) by
    # default: in DR3 the excess noise of bright stars is dominated by
    # attitude and calibration errors (Lindegren et al. 2021), and 952 of the
    # 1533 cal_run5 stars, single or not, have a significance above 2. RUWE
    # is the renormalised form of the same information.
    aen_sig_threshold=None,
    sigma_al_mas=0.1,              # per-transit AL precision, bright end
    sigma_al_ref_g=13.0,           # G where photon noise takes over
    baseline_yr=34.0 / 12.0,       # Gaia DR3 time baseline
    rho_res_arcsec=1.0,            # closer pairs are one Gaia source
    log_p_mean=5.03,               # Raghavan et al. 2010, log10(P / d)
    log_p_sigma=2.28,
    astrometric_reliability=0.99,  # 1 - eps
    sigma_ms_dex=0.1,              # main-sequence width in log L at fixed Teff
    teff_sys_frac=0.02,            # Teff systematic floor (fractional)
    # A host is off the main sequence when its overluminosity exceeds what a
    # fainter companion can add, log10(2), by this many sigma (half-weight
    # point of the gate). The Teff scale of M-dwarf SED fits puts
    # main-sequence stars up to ~0.3 dex above the Mamajek sequence (GJ 876:
    # 0.37 dex, sigma 0.22), so the gate opens well clear of log10(2).
    offms_gate_sigma=2.5,
)


def _load_ms_sequence():
    """(Teff, log L, mass) of the Mamajek dwarf sequence, Teff ascending.
    Mass is NaN where the table has none (below the hydrogen-burning limit)."""
    def _num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan
    rows = []
    with open(os.path.join(filesdir, 'mamajek_spt.dat')) as fh:
        for ln in fh:
            if ln.startswith('#') or not ln.strip():
                continue
            p = ln.split()
            rows.append((_num(p[1]), _num(p[3]), _num(p[29])))
    a = np.array(rows, float)
    a = a[np.isfinite(a[:, 0])]
    return a[np.argsort(a[:, 0])]


_MS_SEQ = None


def _ms_sequence():
    global _MS_SEQ
    if _MS_SEQ is None:
        _MS_SEQ = _load_ms_sequence()
    return _MS_SEQ


def _ms_mass(teff):
    """Main-sequence mass (Msun) at ``teff``; NaN outside the table's mass
    column (substellar, or hotter than the sequence)."""
    s = _ms_sequence()
    ok = np.isfinite(s[:, 2])
    return np.interp(np.asarray(teff, float), s[ok, 0], s[ok, 2],
                     left=np.nan, right=np.nan)


def _ms_logl(teff):
    """Main-sequence log10(L/Lsun) at ``teff`` and the local slope
    d log L / d log Teff (finite difference over +-5%)."""
    s = _ms_sequence()
    ok = np.isfinite(s[:, 1])
    lt, ll = np.log10(s[ok, 0]), s[ok, 1]
    x = np.log10(float(teff))
    if not (lt[0] <= x <= lt[-1]):
        return np.nan, np.nan
    y = float(np.interp(x, lt, ll))
    h = np.log10(1.05)
    lo, hi = max(x - h, lt[0]), min(x + h, lt[-1])
    slope = float((np.interp(hi, lt, ll) - np.interp(lo, lt, ll)) / (hi - lo))
    return y, slope


def _finite_or_none(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# Cool-dwarf regime boundary in BP-RP (``Fitter._cool_dwarf_flags``).
_COOL_BP_RP = 1.8
_DWARF_COLOURS = None


def _dwarf_colours():
    """Mamajek dwarf sequence: BP-RP, G-RP, G-Ks and M_G, sorted by BP-RP."""
    global _DWARF_COLOURS
    if _DWARF_COLOURS is None:
        def _num(x):
            try:
                return float(x)
            except ValueError:
                return np.nan
        rows = []
        with open(os.path.join(filesdir, 'mamajek_spt.dat')) as fh:
            for ln in fh:
                if ln.startswith('#') or not ln.strip():
                    continue
                c = ln.split()
                # Bp-Rp, G-Rp, G-V + V-Ks, M_G
                rows.append((_num(c[10]), _num(c[11]),
                             _num(c[9]) + _num(c[17]), _num(c[12])))
        a = np.array(rows, float)
        a = a[np.isfinite(a[:, 0])]
        _DWARF_COLOURS = a[np.argsort(a[:, 0])]
    return _DWARF_COLOURS


def _bp_rp_equivalent(colour, which):
    """BP-RP of the dwarf with G-RP (``which='g_rp'``) or G-Ks (``'g_ks'``)
    equal to ``colour``, from the Mamajek sequence. Outside the tabulated
    range the end values are returned, which keeps the comparison with
    ``_COOL_BP_RP`` right on both sides."""
    t = _dwarf_colours()
    col = t[:, 1] if which == 'g_rp' else t[:, 2]
    ok = np.isfinite(col)
    x, y = col[ok], t[ok, 0]
    # the sequence is monotonic in both colours over the range that matters
    # (A to late M); keep the monotonic run through the boundary
    keep = np.concatenate([[True], np.diff(x) > 0])
    while not np.all(np.diff(x[keep]) > 0):
        x, y = x[keep], y[keep]
        keep = np.concatenate([[True], np.diff(x) > 0])
    x, y = x[keep], y[keep]
    return float(np.interp(colour, x, y))


def _cool_abs_g():
    """M_G of the dwarf with BP-RP = ``_COOL_BP_RP``."""
    t = _dwarf_colours()
    ok = np.isfinite(t[:, 3])
    return float(np.interp(_COOL_BP_RP, t[ok, 0], t[ok, 3]))


# Nested-sampling defaults (MOIRAI 118f3bd, astroLACHESIS 7f68cca). A single
# dynesty run's logzerr assumes perfect constrained-prior sampling. On ARIADNE II
# M dwarfs (Gaia DR3 5568864873853123456 and 147546080967742720; nlive 500,
# dlogz 0.1, one run, four seeds) the run-to-run ln Z scatter was 1.1-2.3 times
# the quoted error (BT-Settl 0.53 against 0.23), moving the BT-Settl/NewEra
# model-averaging weights by ~0.5 nat between repeats. Four runs at nlive 2000
# average that scatter down and quote an error that covers it.
DEFAULT_NLIVE = 2000
DEFAULT_DLOGZ = 0.01
DEFAULT_NRUNS = 4


def combine_run_evidences(run_logz, run_logzerr):
    """ln Z and its error from K independent nested-sampling runs.

    ln Z is the mean of the runs. Its error is the larger of the standard
    error from their scatter, ``SD / sqrt(K)``, and the quadrature mean of
    their quoted errors over ``sqrt(K)``, ``sqrt(mean(err**2) / K)``: the
    scatter catches what a single run's error misses, and the quoted errors
    floor it when K runs happen to agree by chance. K = 1 returns the run.
    """
    z = np.asarray(run_logz, dtype=float)
    e = np.asarray(run_logzerr, dtype=float)
    k = z.size
    if k == 1:
        return float(z[0]), float(e[0])
    return float(z.mean()), float(max(z.std(ddof=1) / np.sqrt(k),
                                      np.sqrt(np.mean(e ** 2) / k)))


def default_walks(ndim):
    """rwalk steps per proposal for a fit of ``ndim`` free parameters:
    ``max(25, 5 * ndim)``.

    A fit has six stellar parameters and one excess-noise term per band, 20 to
    40 dimensions. dynesty's flat 25 steps are too few there: a random walk
    that short stays close to the live point it started from, the live set
    loses its spread, and the run ends early. Measured on Gaia DR3
    6244258239317113088 (36 dimensions): with 25 steps ln Z of one grid
    ranged over 605-646 between repeats and the distance posterior collapsed
    to 93.9 +- 1.9 pc against a prior of 113.0 +- 4.9 pc, although the
    likelihood depends on R/d only; with 150 steps ln Z was 651-658 and the
    distance posterior was the prior. Five steps per dimension is the rule of
    MOIRAI's daedalus backend."""
    return max(25, 5 * int(ndim))


class CompanionAstrometricPrior:
    """Weight of a companion node (Teff2, q = L2/L1) given the Gaia astrometry
    and the system's overluminosity; see the block comment above
    ``IRX_COMPANION_PRIORS``. ``ln_weight`` is <= 0 everywhere."""

    def __init__(self, ruwe=None, aen_sig=None, non_single_star=None,
                 gmag=None, dist_pc=None, lum_sys=None, teff_sys=None,
                 teff_sys_err=None, settings=None):
        cfg = dict(IRX_COMPANION_PRIOR_SETTINGS)
        unknown = set(settings or {}) - set(cfg)
        if unknown:
            raise ValueError(f'unknown companion-prior settings: '
                             f'{sorted(unknown)}; valid: {sorted(cfg)}')
        cfg.update(settings or {})
        self.cfg = cfg
        self.ruwe = _finite_or_none(ruwe)
        self.aen_sig = _finite_or_none(aen_sig)
        nss = _finite_or_none(non_single_star)
        self.non_single_star = int(nss) if nss is not None else None
        self.gmag = _finite_or_none(gmag)
        self.dist_pc = _finite_or_none(dist_pc)
        if self.ruwe is None or self.dist_pc is None or self.dist_pc <= 0:
            self.astrometry = 'unknown'
        elif ((self.aen_sig is not None
               and cfg['aen_sig_threshold'] is not None
               and self.aen_sig > cfg['aen_sig_threshold'])
              or (self.non_single_star or 0) > 0):
            self.astrometry = 'binary'
        elif self.ruwe > cfg['ruwe_threshold']:
            self.astrometry = 'elevated'
        else:
            self.astrometry = 'clean'
        g = self.gmag if self.gmag is not None else cfg['sigma_al_ref_g']
        self.sigma_al_mas = cfg['sigma_al_mas'] * max(
            1.0, 10.0 ** (0.2 * (g - cfg['sigma_al_ref_g'])))
        # Wobble a companion may have without contradicting the astrometry:
        # the threshold wobble for a clean star; for an elevated RUWE, the
        # wobble that RUWE itself implies (it supports a binary up to there).
        r_eff = max(self.ruwe or 0.0, cfg['ruwe_threshold'])
        self.alpha_thr_mas = self.sigma_al_mas * np.sqrt(
            2.0 * (r_eff ** 2 - 1.0))
        self.eps = 1.0 - float(cfg['astrometric_reliability'])
        self.delta_lum = None
        self.sigma_lum = None
        self.p_offms = 0.0        # probability that the host is off the MS
        self._slt1 = 0.0          # sigma of log Teff of the primary
        L, T = _finite_or_none(lum_sys), _finite_or_none(teff_sys)
        if L is not None and L > 0 and T is not None and T > 0:
            llms, slope = _ms_logl(T)
            if np.isfinite(llms):
                te = _finite_or_none(teff_sys_err)
                te = te if te is not None and te > 0 else 0.0
                slt = np.hypot(te, cfg['teff_sys_frac'] * T) / (T * np.log(10))
                self.delta_lum = float(np.log10(L) - llms)
                self.sigma_lum = float(np.hypot(cfg['sigma_ms_dex'],
                                                slope * slt))
                self._slt1 = float(slt)
                from scipy.special import ndtr
                self.p_offms = float(ndtr(
                    (self.delta_lum - np.log10(2.0)) / self.sigma_lum
                    - cfg['offms_gate_sigma']))

    def summary(self):
        return dict(mode='astrometric', astrometry=self.astrometry,
                    ruwe=self.ruwe, astrometric_excess_noise_sig=self.aen_sig,
                    non_single_star=self.non_single_star,
                    alpha_thr_mas=float(self.alpha_thr_mas),
                    overluminosity_dex=self.delta_lum,
                    overluminosity_sigma_dex=self.sigma_lum,
                    p_off_main_sequence=self.p_offms,
                    settings=dict(self.cfg))

    def detection_probability(self, teff2, q, teff1):
        """f_det: probability that Gaia DR3 flags a stellar companion of
        Teff2 and light ratio q (array) around a primary of teff1. Zero for a
        substellar companion, or when the astrometry is unknown or reports a
        binary RUWE does not quantify."""
        q = np.atleast_1d(np.asarray(q, float))
        if self.astrometry not in ('clean', 'elevated'):
            return np.zeros_like(q)
        m1 = float(_ms_mass(teff1))
        m2 = float(_ms_mass(teff2))
        if not (np.isfinite(m1) and np.isfinite(m2)):
            return np.zeros_like(q)
        cfg = self.cfg
        mt = m1 + m2
        delta = np.abs(m2 / mt - q / (1.0 + q))                  # |B - beta|
        a_res = cfg['rho_res_arcsec'] * self.dist_pc              # au
        loga = np.linspace(np.log10(5e-3), np.log10(max(a_res, 6e-3)), 240)
        a = 10.0 ** loga
        # log-normal in log P -> log-normal in log a (a^3 = M P^2)
        mu_a = (np.log10(mt) + 2.0 * (cfg['log_p_mean']
                                      - np.log10(365.25))) / 3.0
        sd_a = 2.0 * cfg['log_p_sigma'] / 3.0
        pa = np.exp(-0.5 * ((loga - mu_a) / sd_a) ** 2)
        pa = pa / pa.sum()
        P = np.sqrt(a ** 3 / mt)                                  # yr
        kappa = np.minimum(1.0,
                           0.5 * (2 * np.pi * cfg['baseline_yr'] / P) ** 2)
        alpha = (1e3 * a[None, :] * delta[:, None] / self.dist_pc
                 * kappa[None, :])                                # mas
        pdet = 1.0 - np.exp(-(alpha / self.alpha_thr_mas) ** 2)
        return np.sum(pdet * pa[None, :], axis=1)

    def ln_weight(self, teff2, q, teff1):
        """ln w for companion nodes at Teff2 with light ratios q (array)."""
        q = np.atleast_1d(np.asarray(q, float))
        lw = np.zeros_like(q)
        if self.astrometry in ('clean', 'elevated'):
            fd = self.detection_probability(teff2, q, teff1)
            lw = lw + np.log(self.eps + (1.0 - self.eps) * (1.0 - fd))
        if self.delta_lum is not None:
            d = self.delta_lum
            c2 = ((d - np.log10(1.0 + q)) ** 2 - d ** 2) / self.sigma_lum ** 2
            lw_ms = np.minimum(0.0, -0.5 * c2)
            p = self.p_offms
            if p <= 0.0:
                lw = lw + lw_ms
            else:
                lw = lw + np.minimum(0.0, np.logaddexp(
                    np.log1p(-p) + lw_ms if p < 1.0
                    else np.full_like(q, -np.inf),
                    np.log(p) + self.ln_coeval(teff2, q, teff1)))
        return lw

    def ln_coeval(self, teff2, q, teff1):
        """ln of the coeval factor exp(-chi2_c / 2) for companion nodes of
        Teff2 and light ratios q (array): 0 for a substellar companion, or
        where the main sequence is undefined."""
        q = np.atleast_1d(np.asarray(q, float))
        if not np.isfinite(float(_ms_mass(teff2))):
            return np.zeros_like(q)
        l1, s1 = _ms_logl(teff1)
        l2, s2 = _ms_logl(teff2)
        if not (np.isfinite(l1) and np.isfinite(l2)):
            return np.zeros_like(q)
        cfg = self.cfg
        slt2 = cfg['teff_sys_frac'] / np.log(10)
        slt1 = self._slt1 if self._slt1 > 0 else slt2
        sig2 = (2.0 * cfg['sigma_ms_dex'] ** 2 + (s1 * slt1) ** 2
                + (s2 * slt2) ** 2)
        dev = np.maximum(0.0, (l2 - l1) - np.log10(np.maximum(q, 1e-300)))
        return -0.5 * dev ** 2 / sig2


def _apply_companion_prior(chi2, prior, teff2, r2sq, r1sq, teff1):
    """chi^2 of companion nodes (one Teff2, array of R2^2 with matching primary
    R1^2) with the companion prior folded in as -2 ln w. The light ratio
    q = R2^2 Teff2^4 / (R1^2 Teff1^4) must be < 1: the companion is the
    fainter body by definition, bolometrically."""
    r2sq = np.asarray(r2sq, float)
    q = r2sq * teff2 ** 4 / (np.asarray(r1sq, float) * teff1 ** 4)
    q = np.broadcast_to(q, np.shape(chi2))
    out = np.where(q >= 1.0, np.inf, chi2)
    ok = np.isfinite(out)
    if ok.any():
        lw = prior.ln_weight(teff2, q[ok], teff1)
        out = np.array(out, float)
        out[ok] = out[ok] - 2.0 * lw
    return out


def _modbb_factor(lam_um):
    """Emission-efficiency factor of the modified blackbody at lam_um."""
    lam = np.asarray(lam_um, float)
    return np.where(lam > _MODBB_LAM0, (_MODBB_LAM0 / lam) ** _MODBB_BETA, 1.0)


# Dust ceiling for hosts off the main sequence (pre-main-sequence stars). A
# primordial disk reprocesses and accretes far more than a debris disk emits:
# a flat passive disk intercepts a quarter of the stellar luminosity, flaring
# and accretion raise that, and an inclined disk that dims its star raises the
# ratio further, so L_dust/L_* reaches ~1. Its inner rim sits at the dust
# sublimation temperature and re-emits ~10% of L_* at ~1500 K.
_IRX_YOUNG_DISK_LMAX = 1.0        # at T <= 500 K
_IRX_YOUNG_DISK_LMAX_HOT = 1e-1   # at 1500 K
# A host is treated as young when the companion prior puts it off the main
# sequence with at least this probability (CompanionAstrometricPrior.p_offms).
IRX_YOUNG_HOST_P = 0.5


def _disk_lmax(T, wd_host=False, young_host=False):
    """Empirical ceiling on the disk fractional luminosity L_dust/L_* vs dust
    temperature. Cold/warm debris disks reach ~1e-1 only in extreme
    (giant-impact) systems; sustained HOT dust is observed only at hot-exozodi
    levels (~1e-4, Kral+2017). Log-linear decline from 1e-1 at <=500 K to 1e-4
    at 1500 K. Without this joint prior, a luminous companion photosphere can
    masquerade as an astrophysically impossible hot, ultra-luminous 'disk'
    (e.g. a T-dwarf secondary fit as a 1245 K, L/L*=0.16 blackbody).

    ``wd_host=True`` returns the flat ``_IRX_WD_DISK_LMAX`` instead: the
    hot-exozodi argument is main-sequence physics and does not apply to a white
    dwarf, around which hot, comparatively luminous dust is the norm (see
    ``_IRX_WD_DISK_LMAX``). Note the ceiling only ever binds above 500 K -- at
    or below it the MS branch already returns the top of the L grid."""
    T = np.asarray(T, float)
    if wd_host:
        return np.full_like(T, _IRX_WD_DISK_LMAX)
    frac = ((np.log10(np.clip(T, 500.0, 1500.0)) - np.log10(500.0))
            / (np.log10(1500.0) - np.log10(500.0)))
    if young_host:
        # primordial disk: 1 at <= 500 K, log-linear to 1e-1 at 1500 K
        lo, hi = np.log10(_IRX_YOUNG_DISK_LMAX), np.log10(_IRX_YOUNG_DISK_LMAX_HOT)
        return 10.0 ** (lo + (hi - lo) * frac)
    return 10.0 ** (-1.0 - 3.0 * frac)


def _modbb_bolo_frac(T):
    """Bolometric fraction int(B_mod)/int(B): corrects the Omega <-> L_dust
    relation for the flux the modification removes from the submm tail."""
    from scipy.constants import h, c, k as kB
    from scipy.integrate import trapezoid   # np.trapz is gone in numpy 2.4
    lam = np.geomspace(1.0, 5000.0, 400) * 1e-6        # m
    with np.errstate(over='ignore'):
        B = (2 * h * c ** 2 / lam ** 5) / np.expm1(h * c / (lam * kB * T))
    return float(trapezoid(B * _modbb_factor(lam * 1e6), lam)
                 / trapezoid(B, lam))


def _wquantiles(x, w, q=(0.16, 0.5, 0.84)):
    """Weighted quantiles of a posterior on a grid of positive nodes ``x``.

    Each node's weight is spread uniformly in log x over its own bin (bin edges
    at the geometric mid-points), so the quantiles interpolate between nodes
    instead of collapsing onto one when a node holds a large share of the mass.
    Duplicate node values are merged first. Used for the dust posterior
    summaries (median and 68% interval)."""
    x = np.asarray(x, float).ravel()
    w = np.asarray(w, float).ravel()
    m = (w > 0) & np.isfinite(x) & np.isfinite(w) & (x > 0)
    x, w = x[m], w[m]
    ux, inv = np.unique(x, return_inverse=True)
    uw = np.bincount(inv, weights=w)
    if ux.size == 1:
        return [float(ux[0])] * len(q)
    e = np.empty(ux.size + 1)
    e[1:-1] = np.sqrt(ux[:-1] * ux[1:])
    e[0] = ux[0] ** 2 / e[1]
    e[-1] = ux[-1] ** 2 / e[-2]
    cdf = np.concatenate([[0.0], np.cumsum(uw) / uw.sum()])
    return [float(np.exp(np.interp(qq, cdf, np.log(e)))) for qq in q]


def _fit_excess_blackbody(waves_um, excess, excess_err, dist_pc, lum_lsun):
    """Characterize an IR excess as a single-temperature (debris-disk) modified
    blackbody (beta=1 beyond 210 um, the field-standard convention).

    Fits ``F_exc(lambda) = Omega * B_mod(T)`` to the positive excess fluxes
    (``F_obs - F_model`` in erg/s/cm^2/um at the band wavelengths), then derives
    the dust temperature ``T`` and the fractional excess luminosity
    ``L_dust/L_*`` from the bolometric integral of the modified blackbody.

    Returns ``{t_dust, l_dust_over_lstar, n_bands, fit_chi2}`` or ``None`` when
    fewer than two positive bands are available (or distance/luminosity unknown)
    -- a single band cannot pin both temperature and solid angle.
    """
    from scipy.constants import h, c, k as kB, sigma as sigma_sb  # SI
    w = np.asarray(waves_um, float)
    F = np.asarray(excess, float)
    E = np.asarray(excess_err, float)
    m = (F > 0) & np.isfinite(F) & np.isfinite(E) & (E > 0)
    if m.sum() < 2 or not dist_pc or dist_pc <= 0 or not lum_lsun \
            or lum_lsun <= 0:
        return None
    lam = w[m] * 1e-6                                  # m
    F, E = F[m], E[m]
    mod_fac = _modbb_factor(w[m])

    def _planck_per_um(T):
        # SI B_lambda [W/m^2/m/sr] -> erg/s/cm^2/um/sr (x1e7 x1e-4 x1e-6)
        B = (2 * h * c ** 2 / lam ** 5) / np.expm1(h * c / (lam * kB * T))
        return B * 1e-3 * mod_fac

    best = None                                        # (chi2, T, Omega)
    for T in np.geomspace(30.0, 1500.0, 400):
        B = _planck_per_um(T)
        wts = 1.0 / E ** 2
        Omega = float(np.sum(F * B * wts) / np.sum(B * B * wts))  # sr (>0)
        if Omega <= 0:
            continue
        chi2 = float(np.sum(((F - Omega * B) * np.sqrt(wts)) ** 2))
        if best is None or chi2 < best[0]:
            best = (chi2, float(T), Omega)
    if best is None:
        return None
    chi2, T, Omega = best
    f_dust = Omega * sigma_sb * T ** 4 / np.pi * 1e3 * _modbb_bolo_frac(T)
    d_cm = dist_pc * 3.0856775815e18
    l_dust = 4.0 * np.pi * d_cm ** 2 * f_dust          # erg/s
    l_star = lum_lsun * 3.828e33                        # erg/s
    return dict(t_dust=T, l_dust_over_lstar=float(l_dust / l_star),
                omega_sr=Omega, n_bands=int(m.sum()), fit_chi2=chi2)


def _bb_fit_teff(w_um, F, E):
    """Raw blackbody Teff fit to band fluxes.

    Fits ``F_lambda = A * B_lambda(T)`` with the scale ``A`` optimal
    analytically at each ``T`` of a log-spaced scan, with one 4-sigma
    clipping pass so chromospheric UV or a mid-IR excess cannot drag the
    estimate. Returns ``(T, keep_mask)`` or ``None`` with fewer than 3
    usable bands.
    """
    from scipy.constants import h, c, k as kB  # SI
    w = np.asarray(w_um, float)
    F = np.asarray(F, float)
    E = np.asarray(E, float)
    good = np.isfinite(F) & np.isfinite(E) & (F > 0) & (E > 0)
    if good.sum() < 3:
        return None
    lam = w * 1e-6                             # m

    def _best_T(msk):
        # Fit in log-flux with RELATIVE-error weights. Linear-flux 1/sigma^2
        # weighting hands control to the faintest points (their absolute
        # errors are tiny), so five garbage catalog mags from a split
        # high-PM crossmatch can out-vote 2MASS+WISE; relative weighting is
        # scale-free. The calibration anchors are fit with flat 2% relative
        # errors, so this also puts both sides of the calibration on the
        # same convention.
        lamv, lnF = lam[msk], np.log(F[msk])
        wts = (F[msk] / E[msk]) ** 2           # 1/sigma_rel^2
        B0 = 2 * h * c ** 2 / lamv ** 5
        x0 = h * c / (lamv * kB)
        wsum = np.sum(wts)
        best = None                            # (chi2, T, A)
        for T in np.geomspace(1000.0, 60000.0, 600):
            B = B0 / np.expm1(x0 / T)
            if not np.all(B > 0):              # Planck underflow at scan edge
                continue
            lnB = np.log(B)
            lnA = float(np.sum(wts * (lnF - lnB)) / wsum)
            chi2 = float(np.sum(wts * (lnF - lnA - lnB) ** 2))
            if not np.isfinite(chi2):
                continue
            if best is None or chi2 < best[0]:
                best = (chi2, float(T), np.exp(lnA))
        return best

    best = _best_T(good)
    if best is None:
        return None
    # One clipping pass: drop bands deviating > 4 sigma from the first fit
    # (chromospheric GALEX UV on G dwarfs, IR excesses, bad catalogue points).
    _, T, A = best
    B = (2 * h * c ** 2 / lam ** 5) / np.expm1(h * c / (lam * kB * T))
    resid = np.where(good, np.abs(F - A * B) / np.where(E > 0, E, np.inf),
                     np.inf)
    keep = good & (resid < 4.0)
    if 3 <= keep.sum() < good.sum():
        refit = _best_T(keep)
        if refit is not None:
            return refit[1], keep
    return T, good


# Calibration anchors for the gate estimate. Blackbody fits to real stellar
# SEDs are biased: cool (by up to ~600 K around 4000-5000 K, from
# line/molecular blanketing) through the FGK range, and HOT (by ~+2000 K at
# 15000 K, once the optical/NIR bands slide onto the Rayleigh-Jeans tail)
# above ~8000 K -- both large enough to misgate at the 4000 and 16000 K
# boundaries. The bias is removed by fitting the same blackbody to BT-Settl
# synthetic photometry in the star's own band set at these anchor Teffs and
# inverting the curve; the anchor range spans every gate boundary
# (3000/4000/7000/15000/16000 K) with margin on both sides.
_BB_GATE_ANCHORS = (1200., 1600., 2000., 2400., 2800., 3000., 3200., 3500.,
                    4000., 4500., 5000., 5500., 6000., 6500., 7000., 8000.,
                    10000., 12000., 14000., 16000., 20000.)

# Bands blueward of this are excluded from the gate fit entirely: the Balmer
# jump makes the BB-vs-star bias non-monotonic in u (verified: an SDSS_u
# detection flips the 4000-4500 K calibration), and GALEX UV is chromospheric
# on late-type stars anyway. 0.4 um keeps B and g, drops u and GALEX.
_BB_GATE_MIN_UM = 0.4


def _bb_gate_teff(star):
    """Blackbody Teff estimate for grid gating, from the star's photometry.

    The Teff gates need *some* estimate to work with: when the librarian
    finds no catalogue Teff (``star.temp`` is 0/None), neither extreme is
    acceptable -- 0 K reads as ultra-cool and drops every warm grid, while
    skipping the gates multi-counts the BT family and admits
    regime-inappropriate grids. This estimate is used **only** for gating,
    never as a prior.

    The raw blackbody fit is calibrated on the fly against BT-Settl
    synthetic photometry generated for the very bands that survived the
    fit's clipping pass (see ``_BB_GATE_ANCHORS``), making the estimate
    accurate to ~100 K through the gate boundaries regardless of which
    bands the star happens to have. Bands blueward of ``_BB_GATE_MIN_UM``
    are excluded (Balmer jump / chromospheric UV). The calibrated value is
    clamped into the anchor range, so a Rayleigh-Jeans-degenerate fit
    railing the T scan cannot return an unphysical gate value. Returns
    Teff in K, or ``None`` with fewer than 3 usable bands.
    """
    m = (star.used_filters == 1) & \
        (np.asarray(star.wave, float) >= _BB_GATE_MIN_UM)
    w = np.asarray(star.wave, float)[m]        # um
    F = np.asarray(star.flux, float)[m]
    E = np.asarray(star.flux_er, float)[m]
    raw = _bb_fit_teff(w, F, E)
    if raw is None:
        return None
    t_bb, keep = raw
    # Calibration is best-effort: any failure falls back to the raw fit.
    try:
        from .sed_library import load_grid, get_interpolated_flux
        bands = np.asarray(star.filter_names)[m][keep]
        g = load_grid('btsettl')
        anchors, t_anchor_bb = [], []
        for t_true in _BB_GATE_ANCHORS:
            fl = np.asarray(get_interpolated_flux(t_true, 4.5, 0.0, bands, g),
                            dtype=float)
            r = _bb_fit_teff(w[keep], fl, 0.02 * fl)
            # Discard railed anchor fits (scan-edge temperatures): an anchor
            # whose SED is hopeless in this band set (e.g. a 1200 K model
            # observed only in the optical) produces garbage, not signal.
            if r is not None and 1100.0 < r[0] < 55000.0:
                anchors.append(t_true)
                t_anchor_bb.append(r[0])
        t_anchor_bb = np.asarray(t_anchor_bb)
        anchors = np.asarray(anchors)
        if len(anchors) >= 4:
            # Only the bias curve AROUND t_bb has to be invertible -- distant
            # anchors can be garbage (wrong-regime band sets) or carry kinks
            # (Rayleigh-Jeans-degenerate hot fits) without affecting the
            # local inversion. Start from the anchor whose blackbody
            # temperature is closest to t_bb and expand while strictly
            # increasing.
            i0 = int(np.argmin(np.abs(t_anchor_bb - t_bb)))
            lo = i0
            while lo > 0 and t_anchor_bb[lo - 1] < t_anchor_bb[lo]:
                lo -= 1
            hi = i0
            while hi + 1 < len(anchors) and \
                    t_anchor_bb[hi + 1] > t_anchor_bb[hi]:
                hi += 1
            if hi - lo + 1 >= 3:
                # np.interp clamps at both segment ends: a railed/degenerate
                # raw fit gates as the segment's hottest (or coolest) anchor
                # instead of a scan-edge temperature.
                return float(np.interp(t_bb, t_anchor_bb[lo:hi + 1],
                                       anchors[lo:hi + 1]))
    except Exception:
        logger.warning('blackbody gate calibration failed; using the raw '
                       'blackbody Teff', exc_info=True)
    return t_bb


# Host-temperature ceiling for the joint primary+companion marginalisation in
# the IRX companion hypothesis. Above this the host (FGK/WD) is spectrally
# distinct from any cool companion, so the frozen-primary residual fit is
# unbiased and keeps better null specificity; below it (mid/late-M and cooler)
# the host can absorb the companion and the joint fit is needed. ~4000 K spans
# all M dwarfs while excluding K and warmer. Override via the env var
# ARIADNE_COOL_HOST_GATE (e.g. 0 to force the frozen-primary path everywhere).
COOL_HOST_GATE_K = float(os.environ.get('ARIADNE_COOL_HOST_GATE', 4000.0))


def _excess_model_selection(names, waves_um, excess, excess_err, cool_interps,
                            z, av, dist_pc, lum_lsun, use_norm, av_law,
                            teff_primary, fit_names=None, fit_waves=None,
                            fit_errs=None, rad_primary=None, prim_ig=None,
                            logg_primary=None, teff_primary_err=None,
                            rad_primary_err=None, exc_obs=None, fit_obs=None,
                            wd_host=False, exc_corr=None, excess_cov=None,
                            comp_prior=None, primary_fill='model',
                            young_host=False, compact_primary=None):
    """Bayesian model selection on the IR excess.

    Compares three hypotheses for the excess fluxes by their Bayesian evidence:
    no excess (null, 0 parameters), a **debris-disk blackbody** (free dust
    temperature ``T`` and fractional luminosity ``L_dust/L_*``), and a **cool
    unresolved companion** (free ``Teff2`` and radius ``R2``, a grid photosphere
    sharing the primary's z/Av). The evidence integrals are done by direct 2-D
    quadrature over physical priors -- at two dimensions this is exact and
    noise-free, so it is preferable to nested sampling (which would only add
    Monte-Carlo error). This is the evidence-based analogue of ARIADNE's BMA,
    replacing a chi^2 point comparison: posterior model probabilities fall out
    as ``Z_i / sum Z`` (equal model priors), with the common data normalisation
    cancelling. Also returns marginal parameter posteriors (mean +/- std).

    Priors: log-uniform ``T`` in [30, 1500] K (silicates sublimate hotter) and
    ``L_dust/L_*`` in [1e-7, 1e-1]; uniform ``Teff2`` from each cool grid's
    lower limit to min(grid, T_primary) (a companion is cooler than the
    primary) and log-uniform ``R2`` in [0.03 R_sun, R2_max], with R2_max =
    max(R1, 0.12) for a main-sequence primary and _IRX_WD_R2_MAX for a compact
    one. Returns ``None`` if <2 finite bands
    or distance/luminosity are unknown. ``wd_host`` lifts the main-sequence
    hot-dust ceiling on the disk hypothesis (see ``_disk_lmax``).

    ``excess_cov`` (n x n, same band order as ``excess``) replaces the
    diagonal ``excess_err**2`` by a full covariance -- the instrument-level
    calibration term of the 'covariant' error budget. Every excess-band
    chi^2 then becomes r^T C^-1 r (and every profiled amplitude the matching
    generalised least-squares solution); log det C is common to all
    hypotheses and cancels, so the quadrature evidences stay exact.

    ``comp_prior`` (a :class:`CompanionAstrometricPrior`) weights every
    companion node by the Gaia astrometric / overluminosity likelihood of its
    light ratio q = L2/L1 and makes the companion strictly fainter than the
    primary (q < 1); ``None`` is the legacy companion hypothesis (q <= 1, no
    weight).

    ``young_host`` raises the dust ceiling to that of a primordial disk
    (``_IRX_YOUNG_DISK_LMAX``; see ``_disk_lmax``) and extends the L grid to it.

    ``compact_primary`` says whether the primary is a compact star (white
    dwarf branch), which sets the companion radius bound; ``None`` decides it
    from ``rad_primary <= 0.05``. The caller passes it from the FITTED radius:
    ``rad_primary`` is the radius at the catalogue distance and can fall below
    0.05 Rsun for a main-sequence fit railed at the radius floor.

    ``primary_fill`` ('model' or 'zero') sets the re-fitted primary's flux in
    bands its grid cannot model (joint, cool-host branch only): the
    model-averaged photosphere, or 0 as before 2026-11-23 (see the comment at
    the fill).
    """
    from scipy.constants import h as H, c as C, k as KB, sigma as SB
    w = np.asarray(waves_um, float)
    F = np.asarray(excess, float)
    E = np.asarray(excess_err, float)
    sel = np.isfinite(F) & np.isfinite(E) & (E > 0)
    if sel.sum() < 2 or not dist_pc or dist_pc <= 0 \
            or not lum_lsun or lum_lsun <= 0:
        return None
    names = np.asarray(names)[sel]
    w, F, E = w[sel], F[sel], E[sel]
    lam = w * 1e-6
    inv2 = 1.0 / E ** 2
    Ci = None
    if excess_cov is not None:
        Cm = np.asarray(excess_cov, float)[np.ix_(sel, sel)]
        try:
            Ci = np.linalg.inv(Cm)
        except np.linalg.LinAlgError:      # singular: fully correlated, no noise
            Ci = np.linalg.pinv(Cm)
        Ci = 0.5 * (Ci + Ci.T)

    def _qf(R):
        """Excess-band chi^2 of residual(s) R along the last axis."""
        if Ci is None:
            return np.sum(R ** 2 * inv2, axis=-1)
        return np.sum((R @ Ci) * R, axis=-1)

    def _bf(X, Y):
        """Excess-band inner product <X, Y> along the last axis."""
        if Ci is None:
            return np.sum(X * Y * inv2, axis=-1)
        return np.sum((X @ Ci) * Y, axis=-1)
    d_cm = dist_pc * 3.0856775815e18
    l_star = lum_lsun * 3.828e33

    chi2_null = float(_qf(F))             # model = 0

    # Fit-band consistency penalty. The photosphere fit converged on the fit
    # bands, so any flux an excess component adds there would have appeared as
    # a fit residual: each hypothesis pays sum((c_b/sigma_b)^2) over the fit
    # bands for the flux c_b it predicts in them. Without this, a companion
    # constrained only by W3/W4 can wander to (Teff2, R2) combinations that
    # wildly over-predict J/H/K -- the bright-companion bias. (The rigorous
    # treatment of a decisive companion remains the joint two-component fit.)
    have_fit = (fit_names is not None and fit_waves is not None
                and fit_errs is not None and len(np.atleast_1d(fit_names)) > 0)
    if have_fit:
        fn_b = np.asarray(fit_names)
        fw = np.asarray(fit_waves, float)
        fe_b = np.asarray(fit_errs, float)
        okf = np.isfinite(fw) & np.isfinite(fe_b) & (fe_b > 0)
        fn_b, fw, fe_b = fn_b[okf], fw[okf], fe_b[okf]
        have_fit = fw.size > 0
        flam_fit = fw * 1e-6
        finv2 = 1.0 / fe_b ** 2

    # Disk grid: log-uniform (T, L_dust/L_*), modified blackbody (beta=1 beyond
    # 210 um). Omega(T,L) inverts L_dust = 4 d^2 Omega sigma T^4 * X(T) * 1e3,
    # X(T) the modified bolometric fraction.
    mod_irx = _modbb_factor(w)
    mod_fit = _modbb_factor(fw) if have_fit else None

    def _bmod(lam_m, T, fac):
        with np.errstate(over='ignore'):
            B = (2 * H * C ** 2 / lam_m ** 5) \
                / np.expm1(H * C / (lam_m * KB * T)) * 1e-3
        return B * fac                                     # erg/s/cm^2/um/sr

    # L is sampled finely (0.006 dex): the likelihood is sharp in amplitude
    # (flux ~ L), and a coarse L grid quantizes the evidence -- a nested
    # two-component model would then win on interpolation alone.
    Tg = np.geomspace(30.0, 1500.0, 64)
    # (a young host's grid runs to its higher ceiling at the same spacing)
    _l_hi = _IRX_YOUNG_DISK_LMAX if young_host else 1e-1
    _l_dex = np.log10(_l_hi) + 7.0
    Lg = np.geomspace(1e-7, _l_hi, int(round(1024 * _l_dex / 6.0)))
    Xg = np.array([_modbb_bolo_frac(T) for T in Tg])
    chi2_disk = np.empty((Tg.size, Lg.size))
    omega_grid = np.empty((Tg.size, Lg.size))
    for i, T in enumerate(Tg):
        B = _bmod(lam, T, mod_irx)
        Omega = Lg * l_star / (4 * d_cm ** 2 * SB * T ** 4 * 1e3 * Xg[i])
        mod = Omega[:, None] * B[None, :]
        chi2_disk[i] = _qf(F[None, :] - mod)
        if have_fit:
            Bf = _bmod(flam_fit, T, mod_fit)
            chi2_disk[i] += Omega ** 2 * float(np.sum(Bf ** 2 * finv2))
        # Joint (T, L) prior: fractional luminosities above the empirical
        # ceiling are outside the disk hypothesis' support.
        chi2_disk[i, Lg > _disk_lmax(T, wd_host, young_host)] = np.inf
        omega_grid[i] = Omega

    # Two-temperature disk (warm + cold modified blackbodies, the asteroid- +
    # Kuiper-belt analogue pair): a 4-D quadrature on coarser axes, activated
    # only when the band count can justify the two extra parameters (>=5
    # quantified excess bands); the evidence comparison handles the Occam
    # penalty. T_warm > T_cold breaks the labeling degeneracy.
    chi2_disk2 = None
    Tflat = Lflat = Oflat = None
    if F.size >= 5:
        Tg2 = np.geomspace(30.0, 1500.0, 24)
        Lg2 = np.geomspace(1e-7, _l_hi, int(round(36 * _l_dex / 6.0)))
        X2 = np.array([_modbb_bolo_frac(T) for T in Tg2])
        ncomb = Tg2.size * Lg2.size
        Mc = np.empty((ncomb, F.size))
        Pf2 = np.empty((ncomb, fw.size)) if have_fit else None
        Oflat = np.empty(ncomb)
        Tflat = np.repeat(Tg2, Lg2.size)
        Lflat = np.tile(Lg2, Tg2.size)
        k = 0
        for i, T in enumerate(Tg2):
            B = _bmod(lam, T, mod_irx)
            Bf = _bmod(flam_fit, T, mod_fit) if have_fit else None
            Om = Lg2 * l_star / (4 * d_cm ** 2 * SB * T ** 4 * 1e3 * X2[i])
            for j in range(Lg2.size):
                Mc[k] = Om[j] * B
                if have_fit:
                    Pf2[k] = Om[j] * Bf
                Oflat[k] = Om[j]
                k += 1
        chi2_disk2 = np.full((ncomb, ncomb), np.inf)
        valid2 = Lflat <= _disk_lmax(Tflat, wd_host, young_host)  # same joint (T, L) ceiling
        for i in range(ncomb):
            if not valid2[i]:
                continue
            ordered = (Tflat[i] > Tflat) & valid2            # warm i, cold j
            if not ordered.any():
                continue
            mod2 = Mc[i][None, :] + Mc[ordered]
            c2 = _qf(F[None, :] - mod2)
            if have_fit:
                c2 += np.sum((Pf2[i][None, :] + Pf2[ordered]) ** 2
                             * finv2[None, :], axis=1)
            chi2_disk2[i, ordered] = c2

    # Companion BMA: each cool grid contributes a 2-D (Teff2 x R2) evidence at
    # the primary's [M/H]; the companion-hypothesis evidence is the across-grid
    # mean (equal grid priors) and the recovered Teff2/R2 are evidence-weighted
    # -- the IR-excess analogue of ARIADNE's photosphere BMA. Per-grid flux is
    # computed once per Teff2 (rad=1) and scaled by R2^2. A grid extended into
    # the L/T regime (cool BT-Settl) plus the dedicated BD grids (ATMO, Sonora)
    # lets a substellar companion outrun the free-blackbody disk, which would
    # otherwise absorb a BD photosphere as a too-hot, unphysical "disk".
    # Companion radius prior: an unresolved coeval companion to a
    # MAIN-SEQUENCE primary cannot be larger than the primary (MS mass-radius
    # is monotonic) -- without the cap, a tilted photosphere baseline lets
    # the quadrature build a luminous pseudo-companion out of the deficit
    # (SCR 1845 produced R2 = 0.114 against a 0.069 Rsun primary). The cap is
    # floored at 0.12 Rsun (~1.2 R_Jup): substellar companions are
    # degeneracy-supported, so a T dwarf at 0.09-0.10 Rsun is genuinely
    # larger than a late-M primary -- a literal R2 <= R1 against SCR 1845's
    # 0.07-0.10 Rsun primary excludes the true T6 solution and flips the
    # verdict to "disk". Compact (WD/sdB) primaries: a BD companion is genuinely
    # LARGER than the primary, so R2 <= R1 is wrong -- but leaving the range open
    # to 1 Rsun (the old behaviour) let the companion build a luminous pseudo-
    # star (R2 -> 0.5-0.72 Rsun) out of any red residual: the 64% WD-companion
    # over-call. The physical bound is SUBSTELLAR (an IR-excess-only companion to
    # a WD that doesn't dominate the optical must be a BD/giant planet; a
    # luminous dM is the joint-binary regime), so cap at _IRX_WD_R2_MAX.
    r2_hi = 1.0
    if rad_primary is not None and np.isfinite(rad_primary):
        _compact = (rad_primary <= 0.05 if compact_primary is None
                    else bool(compact_primary))
        if not _compact:
            r2_hi = max(float(rad_primary), 0.12)   # MS primary: cap at R1
        else:
            r2_hi = _IRX_WD_R2_MAX                   # compact: substellar ceiling
    R2g = np.geomspace(0.03, r2_hi, 64)
    t_hi_max = float(teff_primary) if teff_primary else 6000.0
    # --- Joint primary marginalisation (de-biases the companion Teff2) ---
    # The frozen-primary residual fit lets a COOL host photosphere absorb the
    # companion: the base SED fit, run on the near-IR fit bands the companion
    # also lights up, inflates the primary radius to soak up that flux, so the
    # residual the companion grid then fits is biased and Teff2 pins (~1700 K on
    # an M8 host, regardless of truth). Here the primary (teff1, rad1) is instead
    # re-marginalised against the FULL band set jointly with the companion: the
    # optical fit bands anchor the primary (it cannot inflate without breaking
    # them) and the companion explains the IR excess. rad1 enters the flux
    # linearly (model ~ rad1^2), so its amplitude A1 is profiled in closed form
    # per node; teff1 is gridded. Debris disks are far-IR (orthogonal to the
    # primary's optical/near-IR), so this marginalisation factorises for them
    # into a common volume V_prim -- multiplied into z_null/z_disk/z_disk2 below,
    # it cancels in disk-vs-disk ratios and only re-weights disk-vs-companion.
    # Falls back to the frozen-primary residual fit when the primary grid or the
    # observed fluxes are unavailable (e.g. the WD/Koester path).
    #
    # GATED TO COOL HOSTS (teff_primary < COOL_HOST_GATE_K): absorption only
    # happens when the host photosphere overlaps the companion in temperature
    # (both cool), i.e. mid/late-M and cooler primaries. On WARM (FGK) and WD
    # hosts the cool companion is spectrally distinct, the frozen primary cannot
    # absorb it, and the extra (teff1, rad1) freedom of the joint fit only adds
    # noise-fitting flexibility -- which costs NULL specificity (a clean solar
    # twin drifting to 'ambiguous') and perturbs WD+BD companion Teff2. So warm
    # and WD hosts stay on the validated frozen-primary path; only cool hosts,
    # where the bias is real, get the joint marginalisation.
    joint = (prim_ig is not None and have_fit and exc_obs is not None
             and fit_obs is not None and teff_primary
             and np.isfinite(teff_primary) and float(teff_primary) > 0
             and float(teff_primary) < COOL_HOST_GATE_K)
    V_prim = 1.0
    Tg1 = np.array([float(teff_primary) if teff_primary else 0.0])
    def _scalar_err(e, default):
        # posterior uncertainties are stored as asymmetric (lower, upper) pairs;
        # collapse to a single positive scalar (the wider side) for the grid span.
        try:
            arr = np.atleast_1d(np.asarray(e, float))
            arr = arr[np.isfinite(arr) & (arr > 0)]
            return float(np.max(arr)) if arr.size else float(default)
        except (TypeError, ValueError):
            return float(default)

    if joint:
        obs_e = np.asarray(exc_obs, float)[sel]          # obs flux, excess bands
        obs_f = np.asarray(fit_obs, float)[okf]          # obs flux, fit bands
        te = float(teff_primary)
        ts = _scalar_err(teff_primary_err, 0.03 * te)
        pta = np.asarray(prim_ig.index_columns[1], float)   # primary Teff axis
        t1_lo = max(te - 4 * ts, float(np.min(pta)))
        t1_hi = min(te + 4 * ts, float(np.max(pta)))
        Tg1 = (np.linspace(t1_lo, t1_hi, 11) if t1_hi > t1_lo + 1.0
               else np.array([te]))
        lg1 = float(logg_primary) if logg_primary is not None else 4.5
        zg1 = float(z)
        pcol_e = np.array([b in prim_ig.column_index for b in names])
        pcol_f = np.array([b in prim_ig.column_index for b in fn_b])
        Pe = np.zeros((Tg1.size, names.size))            # primary unit flux,
        Pf = np.zeros((Tg1.size, fn_b.size))             # excess + fit bands
        for k, t1 in enumerate(Tg1):
            th = (np.array([t1, lg1, zg1, 1.0, av]) if use_norm
                  else np.array([t1, lg1, zg1, dist_pc, 1.0, av]))
            if pcol_e.any():
                ve = np.asarray(model_grid(th, names[pcol_e], w[pcol_e],
                                           prim_ig, use_norm, av_law)).ravel()
                Pe[k, pcol_e] = np.where(np.isfinite(ve), ve, 0.0)
            if pcol_f.any():
                vf = np.asarray(model_grid(th, fn_b[pcol_f], fw[pcol_f],
                                           prim_ig, use_norm, av_law)).ravel()
                Pf[k, pcol_f] = np.where(np.isfinite(vf), vf, 0.0)
        # Bands the primary grid cannot model at these nodes (no column, or a
        # NaN column: the top-weight grid of an M dwarf has no finite IRS
        # synthetic bands, which other ensemble members do model). Zero-filling
        # them (primary_fill='zero', the cal_run4 behaviour) sets the
        # re-fitted primary's flux there to 0: the null then misses the whole
        # observed flux in those bands (Delta ln Z ~ -90 for GJ 876 with no
        # injected excess), and a near-twin companion or hot dust "wins" by
        # supplying it. With 'model' they take the model-averaged photosphere
        # the excess itself was measured against, per unit rad1^2 (the same at
        # every teff1 node); a fit band gets its observed flux per unit
        # rad1^2, i.e. the primary is taken to fit it.
        if primary_fill == 'model' and rad_primary is not None \
                and np.isfinite(rad_primary) and rad_primary > 0 \
                and not use_norm:
            a_ref = float(rad_primary) ** 2
            corr_e = (np.asarray(exc_corr, float)[sel] if exc_corr is not None
                      else np.ones(names.size))
            m_avg = (obs_e - F) / corr_e / a_ref       # averaged model / R1^2
            miss_e = ~(Pe > 0)
            if miss_e.any():
                Pe = np.where(miss_e, np.broadcast_to(m_avg, Pe.shape), Pe)
            miss_f = ~(Pf > 0)
            if miss_f.any():
                Pf = np.where(miss_f, np.broadcast_to(obs_f / a_ref, Pf.shape),
                              Pf)
        # The empirical mid-IR baseline (_IRX_BASELINE) applies to the re-fitted
        # primary exactly as to the model-averaged photosphere: without it the
        # joint branch -- every host below COOL_HOST_GATE_K, i.e. every M dwarf --
        # would compare hypotheses against the uncorrected photosphere.
        if exc_corr is not None:
            Pe = Pe * np.asarray(exc_corr, float)[sel][None, :]
        # rad1^2 (A1) clamp from the primary radius posterior.
        if rad_primary is not None and np.isfinite(rad_primary) \
                and rad_primary > 0:
            r1 = float(rad_primary)
            r1s = _scalar_err(rad_primary_err, 0.2 * r1)
            a1_lo = max(r1 - 4 * r1s, 0.3 * r1) ** 2
            a1_hi = (r1 + 4 * r1s) ** 2
        else:
            a1_lo, a1_hi = 1e-6, 1e6
        # Primary-only fit-band chi^2 profile over teff1 (A1 profiled) -> V_prim
        # (the primary nuisance volume the disk/null hypotheses also integrate).
        den_f = np.sum(Pf ** 2 * finv2, axis=1)          # per teff1 node
        num0_f = np.sum(obs_f[None, :] * Pf * finv2, axis=1)
        chi2_p = np.full(Tg1.size, np.inf)
        for k in range(Tg1.size):
            if den_f[k] <= 0:
                continue
            a1 = min(max(num0_f[k] / den_f[k], a1_lo), a1_hi)
            chi2_p[k] = float(np.sum((obs_f - a1 * Pf[k]) ** 2 * finv2))
        c_fit = float(np.min(chi2_p)) if np.isfinite(chi2_p).any() else 0.0
        V_prim = float(np.mean(np.exp(-(chi2_p - c_fit) / 2)))
        # Pre-summed primary terms for the joint A1 profile (teff1-only).
        num0 = (_bf(obs_e[None, :], Pe)
                + np.sum(obs_f[None, :] * Pf * finv2, axis=1))
        den = den_f + _qf(Pe)
        # Re-optimised NULL (the R2 -> 0 limit of the joint companion), on the
        # SAME [(fit - c_fit) + excess] scale as the companion chi^2. The null
        # MUST get the same primary (teff1, rad1) re-optimisation the companion
        # does -- otherwise the companion beats a clean photosphere purely by
        # re-fitting the primary the frozen null cannot (a false-positive
        # companion on null hosts; VB10 went none -> ambiguous without this).
        a1n = np.clip(np.where(den > 0, num0 / np.where(den > 0, den, 1.0),
                               np.nan), a1_lo, a1_hi)
        chi2_null_re = np.full(Tg1.size, np.inf)
        for k in range(Tg1.size):
            if not np.isfinite(a1n[k]):
                continue
            cf_k = float(np.sum((obs_f - a1n[k] * Pf[k]) ** 2 * finv2))
            ce_k = float(_qf(obs_e - a1n[k] * Pe[k]))
            chi2_null_re[k] = (cf_k - c_fit) + ce_k

    # Dust hypotheses on the same footing in the joint branch. The null and the
    # companion are scored against a primary re-fitted to all bands; scoring
    # dust against the frozen model-averaged residual instead (with the primary
    # volume V_prim as a common factor) made the comparison incommensurate:
    # whenever the re-fitted single-grid primary described the mid-IR worse than
    # the model average, the null lost and dust "won" without adding flux (Gl 1:
    # every mid-IR band 20-28% BELOW the model, yet p_null ~ 1e-150 when BT-Settl
    # carried the top weight and 0.75 when NewEra did). Here each dust model is
    # A1 P(T1) + dust in the excess bands, A1 profiled at each node over all
    # bands as for the null and companion. In the FIT bands dust only ever pays
    # the frozen-branch penalty (its flux there squared over the error): letting
    # it add flux to them while A1 is re-fitted turned hot dust into a fudge for
    # a photosphere whose optical/near-IR colours the single grid gets wrong
    # (Gl 1 again, and a detected companion, WISE J1002+0741, called dust). The
    # T1 axis is averaged into an effective chi^2 per (T, L) node so that
    # everything downstream is unchanged.
    disk_joint = False
    if joint:
        disk_joint = True
        n1 = Tg1.size
        ok1 = np.isfinite(den) & (den > 0)
        lse_m = np.full((Tg.size, Lg.size), -np.inf)     # running log-mean-exp
        lse_s = np.zeros((Tg.size, Lg.size))
        for i, T in enumerate(Tg):
            Be = _bmod(lam, T, mod_irx)
            Bfit = _bmod(flam_fit, T, mod_fit)
            Om = omega_grid[i]
            valid = np.isfinite(chi2_disk[i])
            for k in range(n1):
                if not ok1[k]:
                    continue
                cbp = float(_bf(Be, Pe[k]))
                a1 = np.clip((num0[k] - Om * cbp) / den[k], a1_lo, a1_hi)
                me = a1[:, None] * Pe[k][None, :] + Om[:, None] * Be[None, :]
                mf = a1[:, None] * Pf[k][None, :]
                c = ((np.sum((obs_f[None, :] - mf) ** 2 * finv2[None, :], axis=1) - c_fit)
                     + _qf(obs_e[None, :] - me)
                     + Om ** 2 * float(np.sum(Bfit ** 2 * finv2)))
                x = np.where(valid, -c / 2, -np.inf)
                mnew = np.maximum(lse_m[i], x)
                with np.errstate(invalid='ignore'):
                    lse_s[i] = (np.where(np.isfinite(lse_m[i]), lse_s[i] * np.exp(lse_m[i] - mnew), 0.0)
                                + np.where(np.isfinite(x), np.exp(x - mnew), 0.0))
                lse_m[i] = mnew
        with np.errstate(divide='ignore', invalid='ignore'):
            chi2_disk = np.where(np.isfinite(lse_m) & (lse_s > 0),
                                 -2 * (lse_m + np.log(lse_s / n1)), np.inf)
        if chi2_disk2 is not None:
            cB_all = [(Mc @ (Pe[k] * inv2)) if Ci is None
                      else _bf(Mc, Pe[k][None, :]) for k in range(n1)]
            m2 = np.full((ncomb, ncomb), -np.inf)
            s2 = np.zeros((ncomb, ncomb))
            for i in range(ncomb):
                if not valid2[i]:
                    continue
                ordered = (Tflat[i] > Tflat) & valid2
                if not ordered.any():
                    continue
                idx = np.where(ordered)[0]
                for k in range(n1):
                    if not ok1[k]:
                        continue
                    a1 = np.clip((num0[k] - cB_all[k][i] - cB_all[k][idx]) / den[k],
                                 a1_lo, a1_hi)
                    me = a1[:, None] * Pe[k][None, :] + Mc[i][None, :] + Mc[idx]
                    mf = a1[:, None] * Pf[k][None, :]
                    pen = np.sum((Pf2[i][None, :] + Pf2[idx]) ** 2 * finv2[None, :], axis=1)
                    x = -((np.sum((obs_f[None, :] - mf) ** 2 * finv2[None, :], axis=1) - c_fit)
                          + _qf(obs_e[None, :] - me)
                          + pen) / 2
                    mold = m2[i, idx]
                    mnew = np.maximum(mold, x)
                    s2[i, idx] = (np.where(np.isfinite(mold), s2[i, idx] * np.exp(mold - mnew), 0.0)
                                  + np.exp(x - mnew))
                    m2[i, idx] = mnew
            with np.errstate(divide='ignore', invalid='ignore'):
                chi2_disk2 = np.where(np.isfinite(m2) & (s2 > 0),
                                      -2 * (m2 + np.log(s2 / n1)), np.inf)

    comp_per_grid = []   # (gname, T2g, Tg1, chi2[nT1, 64, 64])
    for gname_g, ig in cool_interps:
        la, ta, fa = ig.index_columns
        t_lo = float(np.min(ta))
        t_hi = min(float(np.max(ta)), t_hi_max)
        if t_hi <= t_lo + 1.0:
            continue
        # Evaluate on exact grid nodes: z snapped to the nearest [M/H] node
        # (the companion is coeval -- the primary's z -- and the BD grids'
        # 0.5-dex feh resolution dwarfs the snap), logg at 5.0 (canonical field
        # BD) snapped to a node. Off-node values would put nonzero interpolation
        # weight on the sparse cubes' missing nodes (e.g. Sonora's non-solar
        # quarter-step logg holes) and NaN the whole grid out of the BMA.
        z_g = float(fa[int(np.argmin(np.abs(np.asarray(fa) - z)))])
        lg_g = float(la[int(np.argmin(np.abs(np.asarray(la) - 5.0)))])
        T2g = np.linspace(t_lo, t_hi, 64)
        chi2 = np.full((Tg1.size, T2g.size, R2g.size), np.inf)
        names_all = np.concatenate([names, fn_b]) if have_fit else names
        w_all = np.concatenate([w, fw]) if have_fit else w
        # Bands the BD grids carry no column for (they stop at ~30 um; the
        # far-IR set was added later) are modeled by their asymptotes, which
        # are exact for a cool photosphere: pure Rayleigh-Jeans at
        # lam >= 8 um (F_lambda ~ lam^-4, anchored on the reddest finite
        # band) and Wien-dead (~0) at lam < 1 um. Without this, a SPIRE
        # detection KeyErrors the whole quantification. Mid-range gaps stay
        # NaN and skip the node (none exist in the shipped grids).
        in_cols = np.array([b in ig.column_index for b in names_all])
        names_in, w_in = names_all[in_cols], w_all[in_cols]
        for i, T2 in enumerate(T2g):
            theta = (np.array([T2, lg_g, z_g, 1.0, av]) if use_norm
                     else np.array([T2, lg_g, z_g, dist_pc, 1.0, av]))
            funit_all = np.full(len(names_all), np.nan)
            funit_all[in_cols] = np.asarray(
                model_grid(theta, names_in, w_in, ig, use_norm,
                           av_law)).ravel()
            bad = ~np.isfinite(funit_all)
            if bad.any():
                fin = np.isfinite(funit_all) & (funit_all > 0)
                if fin.any():
                    iref = int(np.argmax(np.where(fin, w_all, -np.inf)))
                    rj = funit_all[iref] * (w_all[iref] / w_all) ** 4
                    funit_all = np.where(bad & (w_all >= 8.0), rj, funit_all)
                funit_all = np.where(
                    ~np.isfinite(funit_all) & (w_all < 1.0), 0.0, funit_all)
            funit = funit_all[:len(names)]
            if not np.all(np.isfinite(funit)) or np.all(funit <= 0):
                continue
            if joint:
                # Companion fit-band flux (rad=1); zero where the cool grid has
                # no column (already RJ/Wien-filled above for far-IR/blue).
                cf_b = funit_all[len(names):] if have_fit \
                    else np.zeros(fn_b.size)
                cf_b = np.where(np.isfinite(cf_b), cf_b, 0.0)
                R2sq = R2g ** 2
                cP = (_bf(funit[None, :], Pe)
                      + np.sum(cf_b[None, :] * Pf * finv2, axis=1))   # per t1
                for k in range(Tg1.size):
                    if not np.isfinite(den[k]) or den[k] <= 0:
                        continue
                    a1 = (num0[k] - R2sq * cP[k]) / den[k]          # per R2
                    a1 = np.clip(a1, a1_lo, a1_hi)
                    me = a1[:, None] * Pe[k][None, :] \
                        + R2sq[:, None] * funit[None, :]
                    mf = a1[:, None] * Pf[k][None, :] \
                        + R2sq[:, None] * cf_b[None, :]
                    ce = _qf(obs_e[None, :] - me)
                    cfit = np.sum((obs_f[None, :] - mf) ** 2 * finv2[None, :],
                                  axis=1)
                    chi2[k, i] = (cfit - c_fit) + ce      # Delta-fit + excess
                    # A companion cannot outshine its primary: reject (T2, R2)
                    # whose bolometric luminosity R2^2 T2^4 exceeds the
                    # (profiled) primary's R1^2 T1^4 -- a1 IS R1^2, T1 = Tg1[k].
                    # The brighter body would BE the primary.
                    chi2[k, i] = np.where(
                        R2sq * float(T2) ** 4 > a1 * float(Tg1[k]) ** 4,
                        np.inf, chi2[k, i])
                    if comp_prior is not None:
                        chi2[k, i] = _apply_companion_prior(
                            chi2[k, i], comp_prior, float(T2), R2sq,
                            a1, float(Tg1[k]))
            else:
                mod = (R2g ** 2)[:, None] * funit[None, :]
                c0 = _qf(F[None, :] - mod)
                if have_fit:
                    cf = funit_all[len(names):]
                    okc = np.isfinite(cf) & (cf > 0)
                    if okc.any():
                        c0 = c0 + (R2g ** 4) * float(
                            np.sum(cf[okc] ** 2 * finv2[okc]))
                # A companion cannot outshine its primary: reject (T2, R2) whose
                # bolometric luminosity R2^2 T2^4 exceeds the primary's
                # R1^2 T1^4 -- the brighter body would BE the primary.
                if rad_primary is not None and np.isfinite(rad_primary) \
                        and teff_primary and float(teff_primary) > 0:
                    c0 = np.where(
                        R2g ** 2 * float(T2) ** 4
                        > float(rad_primary) ** 2 * float(teff_primary) ** 4,
                        np.inf, c0)
                    if comp_prior is not None:
                        c0 = _apply_companion_prior(
                            c0, comp_prior, float(T2), R2g ** 2,
                            float(rad_primary) ** 2, float(teff_primary))
                chi2[0, i] = c0
        if np.isfinite(chi2).any():
            comp_per_grid.append((gname_g, T2g, Tg1, chi2))
    comp_ok = len(comp_per_grid) > 0

    # Evidence = mean likelihood over the (prior-uniform) grids; subtract the
    # global min chi^2 for numerical stability (cancels in the ratios).
    chi2_comp_min = min((float(np.min(c)) for _, _, _, c in comp_per_grid),
                        default=np.inf)
    chi2_d2_min = (float(np.min(chi2_disk2)) if chi2_disk2 is not None
                   else np.inf)
    # In joint mode the null is the re-optimised primary (R2 -> 0 companion);
    # otherwise the frozen-primary residual. V_prim is the primary (teff1, rad1)
    # nuisance volume the companion integrates explicitly (its teff1 axis); the
    # far-IR disk hypotheses do not interact with the primary, so they pick it
    # up as a common factor.
    null_joint = joint and np.isfinite(chi2_null_re).any()
    null_ref = float(np.min(chi2_null_re)) if null_joint else chi2_null
    m0 = min(null_ref, float(np.min(chi2_disk)), chi2_comp_min, chi2_d2_min)
    if null_joint:
        z_null = float(np.mean(np.exp(-(chi2_null_re - m0) / 2)))
    else:
        z_null = float(np.exp(-(chi2_null - m0) / 2)) * V_prim
    with np.errstate(invalid='ignore'):
        wd = np.where(np.isfinite(chi2_disk),
                      np.exp(-(chi2_disk - m0) / 2), 0.0)
    # Mean over the prior SUPPORT (the L<=L_max(T) region), not the full grid.
    # In joint mode the dust chi^2 already carries the primary's T1 axis.
    v_dust = 1.0 if disk_joint else V_prim
    z_disk = float(wd.sum() / max(np.isfinite(chi2_disk).sum(), 1)) * v_dust
    z_disk2 = 0.0
    wd2 = None
    if chi2_disk2 is not None and np.isfinite(chi2_disk2).any():
        ordered = np.isfinite(chi2_disk2)
        wd2 = np.where(ordered, np.exp(-(chi2_disk2 - m0) / 2), 0.0)
        z_disk2 = float(wd2.sum() / ordered.sum()) * v_dust   # prior half mean
    # Per-grid companion evidence; the hypothesis evidence is their mean. The
    # companion chi^2 is [teff1, Teff2, R2]; the mean over all three axes is the
    # primary-marginalised companion evidence (Occam-commensurable with V_prim).
    # The mean is over each grid's prior SUPPORT (its finite nodes), as for the
    # disk: nodes excluded by a physical bound (a companion brighter than its
    # primary) or missing from the grid lie outside the prior, not in a
    # zero-likelihood part of it. Averaging over them as well would charge the
    # companion for prior volume it never had.
    z_comp_g = [float(np.sum(np.where(np.isfinite(c), np.exp(-(c - m0) / 2), 0.0))
                      / max(int(np.isfinite(c).sum()), 1))
                for _, _, _, c in comp_per_grid]
    z_comp = float(np.mean(z_comp_g)) if comp_ok else 0.0
    tot = z_null + z_disk + z_disk2 + z_comp
    p_none, p_disk, p_comp = z_null / tot, z_disk / tot, z_comp / tot
    p_disk2 = z_disk2 / tot

    # Posterior SHAPE referenced to the disk's OWN chi^2 minimum, not the global
    # m0. After normalisation the two are identical (they differ by a constant
    # factor), but the m0-referenced weights underflow to all-zero when the disk
    # is catastrophically outfought by another hypothesis -- wd.sum() == 0 then
    # made every reported disk parameter silently NaN rather than "the best disk
    # that could be fit, which lost". The EVIDENCE (z_disk above) keeps using m0:
    # that is what makes the hypothesis ratios commensurable.
    _c2d_min = float(np.min(chi2_disk)) if np.isfinite(chi2_disk).any() else np.inf
    if np.isfinite(_c2d_min):
        with np.errstate(invalid='ignore'):
            _wshape = np.where(np.isfinite(chi2_disk),
                               np.exp(-(chi2_disk - _c2d_min) / 2), 0.0)
    else:                                   # no support at all (cannot normally happen)
        _wshape = wd
    wdn = _wshape / _wshape.sum()
    TT, LL = np.meshgrid(Tg, Lg, indexing='ij')
    t_dust = float(np.sum(wdn * TT))
    ld = float(np.sum(wdn * LL))
    def _omega_at(T, L):
        # solid angle of a modified blackbody of temperature T and fractional
        # luminosity L (the grid's own convention)
        return float(L * l_star / (4 * d_cm ** 2 * SB * T ** 4 * 1e3
                                   * _modbb_bolo_frac(T)))

    # Posterior medians and 68% intervals: the log-uniform prior skews the mean,
    # so these (not t_dust/l_dust_over_lstar) are the reported summaries and
    # what IRX_SED prints and draws.
    _t16, _tmed, _t84 = _wquantiles(Tg, wdn.sum(axis=1))
    _l16, _lmed, _l84 = _wquantiles(Lg, wdn.sum(axis=0))
    disk = dict(
        t_dust=t_dust, t_dust_err=float(np.sqrt(np.sum(wdn * (TT - t_dust) ** 2))),
        l_dust_over_lstar=ld,
        l_dust_over_lstar_err=float(np.sqrt(np.sum(wdn * (LL - ld) ** 2))),
        omega_sr=float(np.sum(wdn * omega_grid)),
        t_dust_med=_tmed, t_dust_lo=_t16, t_dust_hi=_t84,
        l_dust_over_lstar_med=_lmed, l_dust_over_lstar_lo=_l16,
        l_dust_over_lstar_hi=_l84, omega_med_sr=_omega_at(_tmed, _lmed))
    disk2 = None
    if wd2 is not None and wd2.sum() > 0:
        w2n = wd2 / wd2.sum()
        wi = w2n.sum(axis=1)            # marginal over the warm component
        wj = w2n.sum(axis=0)            # marginal over the cold component
        # MAP pair alongside the marginal means: when a component is weakly
        # constrained its marginal-mean (T, Omega) combination is NOT a real
        # posterior solution (it can badly violate the data); anything that
        # DISPLAYS the 2-T model must use the *_map values.
        im = np.unravel_index(int(np.argmin(chi2_disk2)), chi2_disk2.shape)
        disk2 = dict(
            t_warm=float(np.sum(wi * Tflat)),
            l_warm=float(np.sum(wi * Lflat)),
            omega_warm=float(np.sum(wi * Oflat)),
            t_cold=float(np.sum(wj * Tflat)),
            l_cold=float(np.sum(wj * Lflat)),
            omega_cold=float(np.sum(wj * Oflat)),
            t_warm_map=float(Tflat[im[0]]),
            l_warm_map=float(Lflat[im[0]]),
            omega_warm_map=float(Oflat[im[0]]),
            t_cold_map=float(Tflat[im[1]]),
            l_cold_map=float(Lflat[im[1]]),
            omega_cold_map=float(Oflat[im[1]]))
        for _nm, _wt in (('warm', wi), ('cold', wj)):
            _a, _b, _c = _wquantiles(Tflat, _wt)
            _d, _e, _f = _wquantiles(Lflat, _wt)
            disk2.update({f't_{_nm}_med': _b, f't_{_nm}_lo': _a, f't_{_nm}_hi': _c,
                          f'l_{_nm}_med': _e, f'l_{_nm}_lo': _d, f'l_{_nm}_hi': _f,
                          f'omega_{_nm}_med': _omega_at(_b, _e)})
        # total fractional luminosity of the pair, from the joint posterior
        _lt = _wquantiles((Lflat[:, None] + Lflat[None, :]), w2n)
        disk2.update(l_dust_over_lstar_lo=_lt[0], l_dust_over_lstar_med=_lt[1],
                     l_dust_over_lstar_hi=_lt[2])
    companion = None
    if comp_ok and z_comp > 0:
        # Per-grid posterior (within-grid mean/var), then BMA across grids by
        # evidence. The reported error folds the within-grid spread and the
        # across-grid disagreement -- the model uncertainty the BMA exposes.
        gp = []   # (gname, t2, t2var, r2, r2var, z_g, samples)
        _rng = np.random.default_rng(0)
        for (gname_g, T2g, _Tg1, c), zg in zip(comp_per_grid, z_comp_g):
            # c is [teff1, Teff2, R2]; marginalise the primary teff1 axis to get
            # the (Teff2, R2) posterior weights for this grid.
            wc = np.exp(-(c - m0) / 2).sum(axis=0)
            s = float(wc.sum())
            if not np.isfinite(s) or s <= 0:
                continue
            wcn = wc / s
            T2M, R2M = np.meshgrid(T2g, R2g, indexing='ij')
            t2 = float(np.sum(wcn * T2M))
            r2 = float(np.sum(wcn * R2M))
            # Correlated (Teff2, R2) posterior samples off the quadrature
            # weights -- T2 and R2 are strongly anticorrelated along the
            # constant-flux manifold, so independent marginal draws (mean +/-
            # std) badly over-disperse anything visualizing the posterior.
            idx = _rng.choice(wcn.size, size=40, p=wcn.ravel())
            samples = [[float(T2M.ravel()[i]), float(R2M.ravel()[i])]
                       for i in idx]
            gp.append((gname_g, t2, float(np.sum(wcn * (T2M - t2) ** 2)),
                       r2, float(np.sum(wcn * (R2M - r2) ** 2)), zg, samples))
        if gp:
            # MAP pair (global chi^2 minimum across grids / teff1 / Teff2 / R2):
            # the actual best-fit (Teff2, R2). The marginal MEAN below drifts
            # toward the grid centre (~1700 K) for a weakly-detected companion
            # -- a prior artefact, not a solution -- so quote teff2_map (like the
            # 2-T disk *_map values) when sigma/Teff is large.
            t2_map = r2_map = float('nan')
            _bestc = np.inf
            for (gname_g, T2g, _Tg1, c) in comp_per_grid:
                mi = int(np.argmin(c))
                cv = float(c.ravel()[mi])
                if cv < _bestc:
                    _bestc = cv
                    _, _i, _j = np.unravel_index(mi, c.shape)
                    t2_map, r2_map = float(T2g[_i]), float(R2g[_j])
            gw = np.array([g[5] for g in gp], float)
            gw = gw / gw.sum()
            t2a = np.array([g[1] for g in gp])
            r2a = np.array([g[3] for g in gp])
            t2v = np.array([g[2] for g in gp])
            r2v = np.array([g[4] for g in gp])
            teff2 = float(np.sum(gw * t2a))
            rad2 = float(np.sum(gw * r2a))
            companion = dict(
                teff2=teff2,
                teff2_map=t2_map,
                teff2_err=float(np.sqrt(np.sum(gw * (t2v + (t2a - teff2) ** 2)))),
                rad2=rad2,
                rad2_map=r2_map,
                rad2_err=float(np.sqrt(np.sum(gw * (r2v + (r2a - rad2) ** 2)))),
                n_grids=len(gp),
                per_grid={g[0]: dict(teff2=g[1],
                                     teff2_err=float(np.sqrt(g[2])),
                                     rad2=g[3],
                                     rad2_err=float(np.sqrt(g[4])),
                                     weight=float(wi),
                                     samples=g[6])
                          for g, wi in zip(gp, gw)})

    # Classification: the two disk variants jointly oppose the companion.
    p_dtot = p_disk + p_disk2
    pm = max(p_none, p_dtot, p_comp)
    if p_none == pm:
        cls = 'none'
    elif p_dtot >= p_comp and p_dtot / (p_dtot + p_comp) > 0.75:
        cls = 'disk'
    elif p_comp > p_dtot and p_comp / (p_dtot + p_comp) > 0.75:
        cls = 'companion'
    else:
        cls = 'ambiguous'
    z_dtot = z_disk + z_disk2
    lnbf = (float(np.log(z_dtot) - np.log(z_comp))
            if (z_dtot > 0 and z_comp > 0) else float('nan'))
    return dict(p_none=p_none, p_disk=p_disk, p_disk2=p_disk2,
                p_companion=p_comp, excess_class=cls, disk=disk, disk2=disk2,
                companion=companion, lnbf_disk_companion=lnbf,
                n_bands=int(sel.sum()))


_BOUND_CHECKED = ('teff', 'logg', 'z', 'dist', 'rad', 'norm', 'Av')


def _prior_bound_flags(samples, priors, frac=0.01):
    """Parameters whose posterior is truncated by a finite prior bound.

    A parameter is flagged when the gap between the upper (lower) prior
    bound and the 99.85th (0.15th) percentile, the edge of the 3-sigma
    interval, is less than ``frac`` of that interval's width: the posterior
    runs into the wall instead of tailing off before it. Posteriors wider
    than half the prior are prior-dominated and skipped. The prior span is
    no yardstick, as it is orders of magnitude wider than the posterior for
    rad or norm. A lower bound at exactly zero is a physical floor (Av,
    norm, dist), not a truncation, and is not checked. Only frozen scipy
    priors have a known support; spline priors are skipped.
    """
    flags = []
    for p in _BOUND_CHECKED:
        prior, s = priors.get(p), samples.get(p)
        if prior is None or s is None or not hasattr(prior, 'support'):
            continue
        s = np.asarray(s, dtype=float).ravel()
        s = s[np.isfinite(s)]
        if s.size < 2:
            continue
        try:
            lo, hi = (float(b) for b in prior.support())
        except Exception:
            continue
        q_lo, q_hi = np.percentile(s, [0.15, 99.85])
        span = q_hi - q_lo
        # A posterior that fills its prior (an unconstrained logg) is
        # prior-dominated, not railed.
        if span <= 0 or span > 0.5 * (hi - lo):
            continue
        if np.isfinite(hi) and q_hi >= hi - frac * span:
            flags.append({'param': p, 'edge': 'upper', 'quantile': q_hi,
                          'bound': hi})
        if np.isfinite(lo) and lo != 0 and q_lo <= lo + frac * span:
            flags.append({'param': p, 'edge': 'lower', 'quantile': q_lo,
                          'bound': lo})
    return flags


def _distance_mixing(samples, priors, shift_max=1.0, width_min=0.5,
                     width_max=2.0, edge_frac=0.05):
    """Mixing check of a fit from its distance posterior.

    The likelihood depends on R/d only, so the posterior of d is its prior
    unless the radius runs into a prior bound. A posterior displaced from the
    prior median by more than ``shift_max`` prior sigma, or narrower than
    ``width_min`` (wider than ``width_max``) times the prior, means the live
    points lost their spread along R/d: the sampler did not mix, and neither
    the evidence nor the parameters are converged.

    Returns ``dict(mixed, shift, width, reason)``. ``mixed`` is ``None`` when
    there is no verdict: no distance prior or samples (normalisation mode), a
    fixed distance, or a radius within ``edge_frac`` of a prior bound (the
    data then constrain d through the bound)."""
    out = dict(mixed=None, shift=None, width=None, reason=None)
    prior = (priors or {}).get('dist')
    d = (samples or {}).get('dist')
    if prior is None or d is None or not hasattr(prior, 'ppf'):
        out['reason'] = 'no distance prior'
        return out
    d = np.asarray(d, float).ravel()
    d = d[np.isfinite(d)]
    if d.size < 10 or np.ptp(d) == 0:
        out['reason'] = 'distance not sampled'
        return out
    lo, med, hi = (float(x) for x in prior.ppf([0.158655, 0.5, 0.841345]))
    sig = 0.5 * (hi - lo)
    if not (np.isfinite(sig) and sig > 0):
        out['reason'] = 'no distance prior'
        return out
    q = np.percentile(d, [15.8655, 50.0, 84.1345])
    out['shift'] = float((q[1] - med) / sig)
    out['width'] = float(0.5 * (q[2] - q[0]) / sig)
    r, rp = (samples or {}).get('rad'), (priors or {}).get('rad')
    if r is not None and rp is not None and hasattr(rp, 'support'):
        r = np.asarray(r, float).ravel()
        r = r[np.isfinite(r)]
        try:
            rlo, rhi = (float(b) for b in rp.support())
        except Exception:
            rlo, rhi = -np.inf, np.inf
        if r.size and ((np.isfinite(rlo) and np.median(r) <= rlo * (1 + edge_frac))
                       or (np.isfinite(rhi) and np.median(r) >= rhi * (1 - edge_frac))):
            out['reason'] = 'radius at a prior bound'
            return out
    out['mixed'] = bool(abs(out['shift']) <= shift_max
                        and width_min <= out['width'] <= width_max)
    if not out['mixed']:
        out['reason'] = ('distance posterior %.1f sigma from its prior median, '
                         '%.2f of its width' % (out['shift'], out['width']))
    return out


def _prior_flag_message(f):
    pct = '99.85' if f['edge'] == 'upper' else '0.15'
    return (f"{f['param']} posterior truncated by the {f['edge']} prior "
            f"bound ({pct}th percentile {f['quantile']:.4g}, bound "
            f"{f['bound']:.4g}): the fit and everything derived from it "
            f"may be biased. Widen the prior via prior_setup.")


def _prior_signature(prior):
    """A comparable description of one prior: frozen scipy distributions by
    name and parameters, spline priors by their coefficients."""
    if prior is None:
        return None
    if hasattr(prior, 'dist'):
        return (prior.dist.name,
                tuple(float(a) for a in getattr(prior, 'args', ())),
                tuple(sorted((k, float(v)) for k, v in
                             (getattr(prior, 'kwds', {}) or {}).items())))
    if hasattr(prior, 'get_coeffs'):
        return (type(prior).__name__,
                tuple(np.round(prior.get_coeffs(), 12).tolist()))
    return repr(prior)


class Fitter:
    """The Fitter class handles the fitting routines and parameter estimation.

    Examples
    --------
    The fitter isn't instantiaded with any arguments, rather you instantiate a
    Fitter object, then you set up the configurations and finally you
    initialize the object by running the initialize method.
    >>> f = Fitter()
    >>> f.star = s  # s must be a valid Star object.
    >>> f.initialize()

    Attributes
    ----------
    star : Star
        The ``Star`` object to fit.
    setup : list
        Sampler configuration. The first element selects the engine
        (``'dynesty'``); the remaining elements are
        ``[nlive, dlogz, bound, sample, threads, dynamic, walks, nruns]``.
        ``['dynesty']`` alone takes the defaults: nlive 2000, dlogz 0.01,
        ``'multi'``, ``'rwalk'``, one thread, static sampling, walks from the
        dimension and four runs. ``nruns`` (slot 8, absent or ``None`` -> 4)
        independent runs are made per grid: ln Z is their mean and its error
        the larger of their scatter over sqrt(nruns) and their quoted errors
        added in quadrature over nruns (:func:`combine_run_evidences`); the
        posterior is the merged run. ``nruns=1`` restores a single run.
    seed : int or None
        Seeds every dynesty run (independent streams per grid and per run).
        Default ``None``: fresh entropy.
    out_folder : str
        Folder where results and plots are written. Defaults to the star name.
    verbose : bool
        Program verbosity. Default ``True``.
    norm : bool
        If ``True``, fit a single normalisation constant instead of radius and
        distance; the radius is recovered afterwards from the Gaia parallax.
    grid : str
        Atmosphere grid for a single-grid fit (e.g. ``'phoenix'``,
        ``'btsettl'``, ``'ck04'``, ``'kurucz'``, ``'coelho'``, ``'bosz'``,
        ``'sphinx'``, ``'tlusty'``, ``'newera'``, ``'koester'``). ``'koester'``
        is a DA white-dwarf grid (standalone; pins [Fe/H]=0 and uses uniform
        WD Teff/logg priors).
    bma : bool
        If ``True``, run Bayesian Model Averaging across several grids. This
        loads every model interpolator and fits all of them, so it is slower.
    models : list
        The grids to average over when ``bma`` is ``True``.
    sequential : bool
        If ``True``, fit the BMA grids one after another. See also
        ``n_grid_jobs`` to fit grids concurrently. Default ``True``.
    n_grid_jobs : int
        Number of BMA grids fit concurrently, one core each. Default ``1``
        (sequential). Each job loads its own grid, so size this to the
        machine's core count and memory.
    n_samples : int or None
        Number of samples drawn from the BMA-averaged posterior. ``None`` uses
        the combined chain length.
    walks : int or None
        Number of ``rwalk`` MCMC steps per dynesty proposal; also settable as
        ``setup[7]``. Default ``None``: ``max(25, 5 * ndim)``
        (:func:`default_walks`).
    av_law : str
        Extinction law. Default ``'fitzpatrick'``.
    estimate_logg : bool
        If ``True``, treat log g as a derived quantity via the isochrone step.
        Default ``False``.
    estimate_age : bool
        If ``True``, run the MIST isochrone fit for age, mass and EEP after the
        SED fit. Default ``True``.
    isochrone_dlogz : float
        Evidence tolerance for the MIST isochrone age/mass fit (the dominant
        cost of a BMA run). Lower is more precise but slower. Default ``0.01``.
    prior_setup : dict or None
        Manual prior specification consumed by ``create_priors_from_setup``.
    experimental : bool
        Enable experimental code paths. Default ``False``.
    synthetic_filters : list or None
        Extra filters to predict at the best-fit SED, written to
        ``synthetic_user_filters.dat`` (and appended to
        ``synthetic_magnitudes.dat`` / ``synthetic_fluxes.dat`` with
        ``observed=0``). Entries may be a pyphot library filter name, a
        ``pyphot.Filter`` or a ``(name, wavelength_um, transmission)`` tuple
        (photon-counting detector unless a 4th element ``'energy'`` is given).
        ARIADNE grid bands are read from the band grid; any other filter is
        synthesized from the spectra cache (``fetch_spectra_cache()``) and is
        NaN where the cached BT-Settl spectra do not span it. Default ``None``.

    """

    colors = colors

    def __init__(self):

        # Default values for attributes
        self._interpolators = []
        self._grids = []
        self.out_folder = None
        self.verbose = True
        self.star = None
        self.setup = ['dynesty']
        self.norm = False
        self.grid = 'phoenix'
        self.estimate_logg = False
        self.estimate_age = True
        # Excess-noise (jitter) model. ``True`` (default): one jitter term per
        # band — the most flexible buffer for underestimated/heterogeneous
        # catalogue errors and model inadequacy, but N nuisance dimensions.
        # ``'shared'``: a single jitter term broadcast across all bands — keeps
        # the buffer (so the likelihood stays smooth) while collapsing those N
        # dimensions to 1. ``False``: fix all jitter to 0 (catalogue errors
        # only) — NOT recommended: removing the buffer makes the likelihood
        # stiff (slower, not faster) and biases the stellar parameters.
        self.jitter = True
        self.av_law = 'fitzpatrick'
        self.n_samples = None
        self.bma = False
        # Default BMA ensemble (override via ``f.models``). Listing every grid
        # is safe: ``initialize`` Teff-gates each one to its valid regime, so a
        # grid inappropriate for the star is skipped automatically (e.g. SPHINX
        # only contributes below 4000 K, CK04/Kurucz only above 4000 K,
        # BT-NextGen/BT-Cond only below 4000 K). Coelho (optical-only) and
        # TLUSTY (hot-star, needs its own uniform prior) are deliberately left
        # out — they are standalone-only and must be requested explicitly.
        self.models = ['phoenix', 'btsettl', 'newera', 'btnextgen', 'btcond',
                       'btdusty', 'kurucz', 'ck04', 'bosz', 'sphinx',
                       'stagger', 'coelho']
        self.prior_setup = None
        self.sequential = True
        self.experimental = False
        # Unresolved-binary / SB2 mode (opt-in, off by default). When True the
        # forward model sums two stellar components sharing distance, extinction
        # and metallicity (teff2/logg2/rad2 added). REQUIRES a flux-ratio
        # constraint -- ``contrast`` is a list of (filter_name, delta_mag,
        # sigma) tuples (|m2 - m1| in an ARIADNE filter) -- or the secondary is
        # degenerate. Use ``add_contrast`` or set ``contrast`` directly; the
        # binary gate in initialize enforces no-norm + a parallax + >=1 contrast.
        self.binary = False
        # IR-excess characterization: computed only by the fit_irx() endpoint.
        # The default fit endpoints never run it (the irx bands are still
        # routed out of the fit either way).
        self._do_irx = False
        self._force_wd = False        # set by fit_wd(); forces the WD path
        # IR-excess error budget (see IRX_ERROR_BUDGETS / docs/irx.md):
        # 'covariant' (default) adds each survey's calibration, correlated
        # between the bands of one instrument, and the equal-weight inter-grid
        # photosphere spread; 'independent' treats calibration as independent
        # per band; 'legacy' reproduces the pre-2026-11 budget (2% floor,
        # evidence-weighted spread only).
        self.irx_error_budget = IRX_ERROR_BUDGET_DEFAULT
        # Cool grids of the IRX companion hypothesis. None -> config
        # COOL_COMPANION_GRIDS. Set e.g. to leave out the grid an injection
        # was drawn from (a held-out injection-recovery test).
        self.irx_companion_grids = None
        # Companion prior of the IRX model selection (IRX_COMPANION_PRIORS):
        # 'astrometric' (default) weights companion nodes by the Gaia
        # astrometry (RUWE, excess noise, non-single-star flag) and the
        # system's overluminosity and keeps the companion strictly fainter
        # than the primary; 'legacy' is the cal_run4 (2026-11-22) companion
        # hypothesis with no weight. irx_companion_prior_settings overrides
        # entries of IRX_COMPANION_PRIOR_SETTINGS.
        self.irx_companion_prior = IRX_COMPANION_PRIOR_DEFAULT
        self.irx_companion_prior_settings = None
        # Joint (cool-host) branch: flux of the re-fitted primary in bands its
        # grid cannot model -- 'model' (default) the model-averaged
        # photosphere, 'zero' the cal_run4 behaviour (IRX_PRIMARY_FILLS).
        self.irx_primary_fill = IRX_PRIMARY_FILL_DEFAULT
        self.contrast = None
        # Spectro-photometry switch: when False, bands derived from spectra
        # (Gaia XP synthetic fills, SPHEREx super-bands) are dropped from the
        # fit at initialize() -- catalog photometry only.
        self._spectra = True
        # Number of MCMC steps per proposal for dynesty's rwalk sampler. None
        # (default) scales it with the dimension of the fit: default_walks().
        self.walks = None
        # Seed of the dynesty runs (None: fresh entropy). See _run_streams.
        self.seed = None
        # Number of BMA model grids to fit concurrently, each on a single
        # core. 1 (default) keeps the original sequential behaviour. Set this
        # to len(models) to run every grid at once. CAUTION: this spawns
        # ``n_grid_jobs`` processes, so choose a value your machine's core
        # count and memory can handle (each grid loads its own model grid).
        self.n_grid_jobs = 1
        # Re-fit every BMA grid even when a compatible ``<grid>_out.pkl``
        # already exists in ``out_folder`` (see ``refit``).
        self._refit = False
        # Evidence tolerance for the MIST isochrone age/mass nested sampling
        # (the dominant cost of a BMA run). Lower is more precise but slower;
        # the isochrone fit itself is parallelised across ``threads``.
        self.isochrone_dlogz = 0.01
        # Extra filters to predict at the best-fit SED (issue #88); see the
        # class docstring.
        self.synthetic_filters = None
        # Activate the typo guard now that all default attributes exist. After
        # this, assigning a *new* public attribute (e.g. ``f.bmaa = True`` for
        # ``f.bma``) raises instead of silently creating a dead attribute and
        # running the wrong kind of fit. See ``__setattr__``.
        self._guard_active = True

    # Public attributes set after __init__ (by initialize(), the fit methods
    # and the BMA worker). Allow-listed so the typo guard does not reject
    # ARIADNE's own internal writes.
    _ALLOWED_DYNAMIC = frozenset({
        'coordinator', 'default_priors', 'fixed', 'ndim', 'out',
        'prior_sources', 'priors', 'sampler', 'start', 'binary_comparison',
    })

    def __setattr__(self, name, value):
        """Guard against silently mistyped config attributes.

        Private (``_``-prefixed) names, declared ``@property`` setters, the
        public attributes created in ``__init__``, and the known post-init
        attributes (``_ALLOWED_DYNAMIC``) are all allowed. A *new* public name
        assigned after construction (e.g. ``f.bmaa`` for ``f.bma``) raises
        ``AttributeError`` rather than becoming a dead attribute. The guard is
        inactive until ``_guard_active`` is set at the end of ``__init__`` so
        construction, copying and unpickling (which start from a fresh
        ``__dict__``) are unaffected.
        """
        if (name.startswith('_')
                or not self.__dict__.get('_guard_active', False)
                or name in self.__dict__
                or name in self._ALLOWED_DYNAMIC
                or isinstance(getattr(type(self), name, None), property)):
            super().__setattr__(name, value)
            return
        raise AttributeError(
            f"{type(self).__name__!r} has no configuration attribute "
            f"{name!r}. Check for a typo (e.g. 'bma' not 'bmaa'). Valid "
            f"config options: av_law, binary, bma, contrast, estimate_age, "
            f"estimate_logg, experimental, grid, irx_companion_grids, "
            f"irx_companion_prior, irx_companion_prior_settings, "
            f"irx_primary_fill, "
            f"irx_error_budget, isochrone_dlogz, jitter, models, "
            f"n_grid_jobs, n_samples, norm, out_folder, prior_setup, "
            f"sequential, setup, star, verbose, walks."
        )

    @property
    def star(self):
        """Star to fit for."""
        return self._star

    @star.setter
    def star(self, star):
        self._star = star

    @property
    def setup(self):
        """Set up options."""
        return self._setup

    @setup.setter
    def setup(self, setup):
        err_msg = 'The setup has to contain at least the fitting engine'
        err_msg += f', which must be dynesty.\nThe setup was {setup}'
        if len(setup) < 1:
            InputError(err_msg).__raise__()
        self._setup = setup
        self._engine = setup[0]
        defaults = False
        if len(setup) == 1:
            defaults = True
        if self._engine == 'multinest':
            InputError(
                "The 'multinest' engine has been removed (deprecated since "
                "1.5.0). Use engine='dynesty' (the default), which also "
                "supports Bayesian Model Averaging."
            ).__raise__()
        if self._engine == 'dynesty':
            if defaults:
                self._nlive = DEFAULT_NLIVE
                self._dlogz = DEFAULT_DLOGZ
                self._bound = 'multi'
                self._sample = 'rwalk'
                self._threads = 1
                self._dynamic = False
                self.nruns = DEFAULT_NRUNS
            else:
                self._nlive = setup[1]
                self._dlogz = setup[2]
                self._bound = setup[3]
                self._sample = setup[4]
                self._threads = setup[5]
                self._dynamic = setup[6]
                # Optional 8th element: number of rwalk MCMC steps per
                # proposal. Omitted -> keep the current value (default None:
                # scaled with the dimension, see default_walks).
                if len(setup) > 7:
                    self.walks = setup[7]
                # Optional 9th element: independent runs per grid (absent or
                # None -> DEFAULT_NRUNS). See combine_run_evidences.
                nr = setup[8] if len(setup) > 8 else None
                self.nruns = DEFAULT_NRUNS if nr is None else int(nr)
            if self.nruns < 1:
                InputError(f'nruns must be >= 1, got {self.nruns}'
                           ).__raise__()

    @property
    def norm(self):
        """Bool to decide if a normalization constant will be fitted.

        Set as True to not fit for radius and distance and fit for a
        normalization constant. After the fit a radius is calculated using
        the Gaia parallax.
        """
        return self._norm

    @norm.setter
    def norm(self, norm):
        if type(norm) is not bool:
            InputError('norm must be True or False.').__raise__()
        self._norm = norm

    @property
    def grid(self):
        """Model grid selected."""
        return self._grid

    @grid.setter
    def grid(self, grid):
        assert type(grid) == str
        self._grid = grid
        self._interpolator = load_grid(grid)

    @property
    def bma(self):
        """Bayesian Model Averaging (BMA).

        Set to True if BMA is wanted. This loads every model grid interpolator
        and fits an SED to all of them, so the runtime will be slower!
        """
        return self._bma

    @bma.setter
    def bma(self, bma):
        self._bma = bma if bma_flag else False

    @property
    def models(self):
        """Models to be used in BMA.

        Defaults to the full Teff-gated ensemble
        ``['phoenix', 'btsettl', 'btnextgen', 'btcond', 'btdusty', 'kurucz',
        'ck04', 'bosz', 'sphinx', 'stagger', 'coelho']``; ``initialize``
        skips any grid outside its valid temperature range for the target
        (gating on the catalogue Teff, or on a calibrated blackbody fit to
        the photometry when none exists), plus any grid that cannot
        synthesize one of the star's observed bands. Assign a list to
        override which grids are candidates; the gates still apply.
        """
        return self._bma_models

    @models.setter
    def models(self, mods):
        self._bma_models = mods

    @property
    def refit(self):
        """Force ``fit_bma`` to re-fit every grid. Default ``False``.

        With ``False``, a grid whose ``<out_folder>/<grid>_out.pkl`` exists and
        was produced from the same photometry and parameter layout is loaded
        instead of re-fitted, so the BMA can be recomputed for a new
        ``models`` list without re-running dynesty.
        """
        return self._refit

    @refit.setter
    def refit(self, refit):
        self._refit = bool(refit)

    def _fit_signature(self):
        """Everything besides the photometry that shapes a grid's posterior:
        priors, sampler setup, extinction law and the pinned parameters.
        Saved in each ``<grid>_out.pkl`` so ``fit_bma`` only reuses a fit made
        with the same choices."""
        return {
            'priors': {k: _prior_signature(v) for k, v in
                       sorted((getattr(self, 'priors', None) or {}).items())},
            'setup': (self._engine, self._nlive, self._dlogz,
                      getattr(self, '_bound', None),
                      getattr(self, '_sample', None),
                      getattr(self, '_dynamic', None),
                      int(getattr(self, 'nruns', 1))),
            'av_law': str(getattr(self, '_av_law', None)),
            'fixed': [float(x) for x in np.ravel(self.fixed)],
            'coordinator': [int(x) for x in np.ravel(self.coordinator)],
        }

    def _reuse_problem(self, grid):
        """Return why ``<grid>_out.pkl`` cannot be reused, or None if it can."""
        path = f'{self.out_folder}/{grid}_out.pkl'
        if not os.path.isfile(path):
            return 'no previous output'
        try:
            with open(path, 'rb') as fh:
                prev = pickle.load(fh)
            prev_star = prev['star']
            prev_filts = list(prev_star.filter_names[prev_star.filter_mask])
            prev_norm = prev['norm']
            prev['global_lnZ'], prev['posterior_samples']
        except Exception as e:
            return f'unreadable previous output ({type(e).__name__})'
        if prev.get('model_grid', grid) != grid:
            return f'previous output is for grid {prev["model_grid"]}'
        cur_filts = list(self.star.filter_names[self.star.filter_mask])
        if prev_filts != cur_filts:
            return 'photometry/filters changed since the previous fit'
        prev_flux = np.asarray(prev_star.flux)[prev_star.filter_mask]
        cur_flux = np.asarray(self.star.flux)[self.star.filter_mask]
        if not np.allclose(prev_flux, cur_flux, rtol=1e-10, atol=0,
                           equal_nan=True):
            return 'photometry values changed since the previous fit'
        sig = prev.get('fit_signature')
        self._reuse_note = ('' if sig is not None else
                            ' (older output: priors and sampler settings '
                            'not recorded, so not checked)')
        if sig is not None:
            cur = self._fit_signature()
            for key, what in (('priors', 'priors'),
                              ('setup', 'sampler settings'),
                              ('av_law', 'extinction law'),
                              ('fixed', 'fixed parameters'),
                              ('coordinator', 'fixed parameters')):
                if sig.get(key) != cur[key]:
                    return f'{what} changed since the previous fit'
        if bool(prev_norm) != bool(self.norm):
            return ('fit parameters changed (norm vs dist/rad) since the '
                    'previous fit')
        if bool(prev.get('binary', False)) != bool(self.binary):
            return 'binary setting changed since the previous fit'
        return None

    @property
    def sequential(self):
        """Set to True to make BMA sequentially instead of parallel."""
        return self._sequential

    @sequential.setter
    def sequential(self, sequential):
        self._sequential = sequential

    @property
    def n_samples(self):
        """Set number of samples for BMA."""
        return self._nsamp

    @n_samples.setter
    def n_samples(self, nsamp):
        self._nsamp = nsamp

    @property
    def verbose(self):
        """Program verbosity. Default is True."""
        return self._verbose

    @verbose.setter
    def verbose(self, verbose):
        if type(verbose) is not bool:
            InputError('Verbose must be True or False.').__raise__()
        self._verbose = verbose

    @property
    def out_folder(self):
        """Output folder.

        If none is provided the default will be the starname.
        """
        return self._out_folder

    @out_folder.setter
    def out_folder(self, out_folder):
        if type(out_folder) is not str and out_folder is not None:
            err_msg = 'Output folder must be an address or None.'
            InputError(err_msg).__raise__()
        self._out_folder = out_folder

    @property
    def av_law(self):
        """Select extinction law."""
        return self._av_law

    @av_law.setter
    def av_law(self, law):
        laws = [
            'cardelli',
            'odonnell',
            'calzetti',
            'fitzpatrick',
            'fm07'
        ]
        law = law.lower()
        if law not in laws:
            err_msg = f'Extinction law {law} not recognized.'
            err_msg += 'Available extinction  laws are: `cardelli`, `odonnell`'
            err_msg += ', `calzetti`, `fitzpatrick`, and `fm07`'
            InputError(err_msg).__raise__()
        law_f = None
        if law == laws[0]:
            law_f = extinction.ccm89
        if law == laws[1]:
            law_f = extinction.odonnell94
        if law == laws[2]:
            law_f = extinction.calzetti00
        if law == laws[3]:
            law_f = extinction.fitzpatrick99
        if law == laws[4]:
            law_f = _fm07_rv  # fixed Rv=3.1; see module-level wrapper
        self._av_law = law_f

    @property
    def spectra(self):
        """Use spectro-photometry-derived bands (Gaia XP synthetic fills,
        SPHEREx super-bands)? Default True; set False for catalog-only fits.
        """
        return self._spectra

    @spectra.setter
    def spectra(self, val):
        self._spectra = bool(val)

    def _drop_spectra_bands(self):
        """Drop every spectro-photometry-derived band from the fit.

        Covers the Gaia XP synthetic fills (tracked by Star.xp_filled
        provenance) and any SPHEREX_* band. Same shallow-copy pattern as
        ``_apply_grid_coverage``: the user's Star is left untouched.
        """
        xp = set(getattr(self.star, 'xp_filled', ()) or ())
        names = self.star.filter_names
        used = self.star.used_filters == 1
        drop = used & np.array(
            [(n in xp) or n.startswith('SPHEREX_') for n in names])
        if not drop.any():
            return
        s = copy.copy(self.star)
        s.used_filters = self.star.used_filters.copy()
        s.used_filters[drop] = 0
        s.filter_mask = np.where(s.used_filters == 1)[0]
        self.star = s
        print(colored(
            '\t\t*** Fitter.spectra = False: dropped '
            f'{int(drop.sum())} spectro-photometric band(s): '
            f'{", ".join(names[drop])} ***', 'yellow'))

    def _apply_grid_coverage(self):
        """Drop bands outside the current grid's native wavelength coverage.

        Some grids (e.g. Coelho 2014) only cover the optical; their redder
        photometry was extrapolated when the grid was built and is unreliable.
        For a standalone fit we therefore exclude those bands. The user's Star
        is left untouched: a shallow copy with a restricted ``used_filters`` /
        ``filter_mask`` is substituted, so every downstream consumer
        (dimension count, priors, likelihood, output) sees the reduced set.
        """
        cov = grid_wave_coverage.get(self._grid.lower())
        if cov is None:
            return
        used = self.star.used_filters == 1
        outside = used & (self.star.wave > cov)
        if not outside.any():
            return
        dropped = self.star.filter_names[outside]
        s = copy.copy(self.star)
        s.used_filters = self.star.used_filters.copy()
        s.used_filters[outside] = 0
        s.filter_mask = np.where(s.used_filters == 1)[0]
        self.star = s
        logger.warning(
            "Grid '%s' only covers <= %.2f um; excluding %d out-of-coverage "
            "band(s) from the fit: %s", self._grid, cov, len(dropped),
            ', '.join(dropped))

    def add_contrast(self, filt, delta_mag, sigma):
        """Add a flux-ratio (delta-magnitude) constraint for a binary fit.

        ``filt`` is an ARIADNE filter name where a companion contrast was
        measured (speckle/AO/Gaia), ``delta_mag`` = |m2 - m1| > 0 in that band,
        ``sigma`` its 1-sigma uncertainty. At least one such constraint is
        required to enable ``binary`` mode (the secondary is otherwise
        degenerate). Multiple bands of differing colour additionally constrain
        the secondary Teff.
        """
        if self.contrast is None:
            self.contrast = []
        self.contrast.append((str(filt), float(delta_mag), float(sigma)))

    def _prep_contrast(self):
        """Validate ``self.contrast`` and pack it into the (cfilts, dmags,
        sigmas) array triple the likelihood consumes. The filter array is built
        once so the grid-interpolation cache keys on its identity.
        """
        cols = set(self._interpolator.column_index.keys())
        cfilts, dmags, sigmas = [], [], []
        for filt, dmag, sig in self.contrast:
            filt = str(filt)
            if filt not in cols:
                raise ValueError(
                    f"contrast filter {filt!r} is not a column in the model "
                    f"grid; use an ARIADNE filter name present in the grid.")
            cfilts.append(filt)
            dmags.append(float(dmag))
            sigmas.append(float(sig))
        return (np.array(cfilts), np.array(dmags), np.array(sigmas))

    def _add_binary_dilution(self, out):
        """Per-band host-flux fraction f1/(f1+f2) from the binary posterior.

        This is the Furlan & Howell planet-radius dilution / third-light
        correction -- the quantity exoplanet radius-vetting needs. Distance and
        the shared extinction cancel in the ratio, so the dilution in a band is
        ``f1*rad1^2 / (f1*rad1^2 + f2*rad2^2)``. Stored per fitted band in
        ``out['binary_dilution']`` (posterior samples). Also flags the secondary
        as prior-dominated when its Teff scatter is large -- a single-band
        contrast typically leaves teff2 weakly constrained, in which case the
        dilution is still reliable but teff2 should not be quoted.
        """
        ps = out['posterior_samples']
        t1, g1, z, r1 = (np.asarray(ps['teff']), np.asarray(ps['logg']),
                         np.asarray(ps['z']), np.asarray(ps['rad']))
        t2, g2, r2 = (np.asarray(ps['teff2']), np.asarray(ps['logg2']),
                      np.asarray(ps['rad2']))
        bands = self.star.filter_names[self.star.filter_mask]
        n = len(t1)
        host = np.empty((n, len(bands)))
        for i in range(n):
            f1 = get_interpolated_flux(
                t1[i], g1[i], z[i], bands, interpolator) * r1[i] ** 2
            f2 = get_interpolated_flux(
                t2[i], g2[i], z[i], bands, interpolator) * r2[i] ** 2
            host[i] = f1 / (f1 + f2)
        out['binary_dilution'] = {str(b): host[:, j]
                                  for j, b in enumerate(bands)}
        # Also expose each band's dilution as a posterior trace so the BMA
        # averager (which iterates posterior_samples) folds it across grids.
        for j, b in enumerate(bands):
            out['posterior_samples'][f'dilution_{b}'] = host[:, j]
        frac = float(np.std(t2) / np.median(t2)) if np.median(t2) else np.inf
        out['binary_secondary_unconstrained'] = bool(frac > 0.15)
        if self.verbose:
            med = ', '.join(
                f'{b} {np.median(host[:, j]):.3f}'
                for j, b in enumerate(bands))
            print(colored('\t\t\tBinary host-flux fraction (median): '
                          + med, 'cyan'))
            if out['binary_secondary_unconstrained']:
                print(colored(
                    '\t\t\tWARNING: secondary Teff is prior-dominated '
                    '(sigma/Teff > 15%); the dilution is reliable but teff2 is '
                    'weakly constrained. Add a second contrast band of '
                    'differing colour to constrain it.', 'yellow'))

    def _evidence_fit(self, binary, grids, subfolder):
        """Run an auxiliary SED-only fit (no contrast) and return per-grid
        log-evidence. Used by the model comparison; reuses this fit's star,
        sampler settings and primary priors. For ``binary=True`` the degenerate
        (contrast-free) binary is allowed via ``_skip_contrast_gate``.
        """
        sub = Fitter()
        sub.star = self.star
        sub.setup = list(self._setup)
        sub.seed = self.seed
        sub.norm = False
        sub._av_law = self._av_law            # resolved law (bypass setter)
        sub.binary = binary
        sub._skip_contrast_gate = True        # SED-only, no contrast term
        sub.estimate_logg = self.estimate_logg
        sub.estimate_age = False              # not needed for the evidence
        sub.n_samples = self.n_samples
        sub.n_grid_jobs = self.n_grid_jobs
        sub.prior_setup = {
            k: v for k, v in self.prior_setup.items()
            if k in ('teff', 'logg', 'z', 'dist', 'rad', 'Av', 'norm')}
        sub.out_folder = self.out_folder.rstrip('/') + '/' + subfolder
        sub.verbose = False
        if self._bma:
            sub.bma = True
            sub.models = grids
        else:
            sub.bma = False
            sub.grid = self._grid
        sub.initialize()
        if self._bma:
            sub.fit_bma()
        else:
            sub.fit_dynesty()
        ev = {}
        for g in grids:
            try:
                with open(f'{sub.out_folder}/{g}_out.pkl', 'rb') as fh:
                    ev[g] = float(pickle.load(fh)['global_lnZ'])
            except (FileNotFoundError, KeyError):
                pass
        return ev

    def _binary_model_comparison(self):
        """Does the broadband SED alone favour a binary? Reports, per grid, the
        SED-only Bayesian evidence of the two-component vs single-star model
        (``delta_lnZ > 0`` favours the binary).

        BOTH models condition on the same data -- the photometry, NOT the
        contrast. Including the contrast would trivially favour the binary (it
        is a companion detection), so this asks the separate, well-posed
        question of whether the SED shows two temperatures on its own. If
        ``delta_lnZ <= 0`` the secondary is established by the contrast rather
        than the SED, so trust the dilution but not the SED-derived teff2. The
        contrast still does its job in the main fit (the dilution). Roughly
        triples the run time; a failure here is logged, not fatal.
        """
        grids = list(self._bma_models) if self._bma else [self._grid]
        print(colored('\t\t*** SED-ONLY BINARY-vs-SINGLE EVIDENCE ***', 'cyan'))
        try:
            z_single = self._evidence_fit(False, grids, 'single_star_comparison')
            z_binary = self._evidence_fit(True, grids, 'binary_sed_comparison')
        except Exception as e:
            print(colored(f'\t\t\tmodel comparison failed ({e}); the binary '
                          f'fit is unaffected.', 'yellow'))
            return

        comp = {}
        for g in grids:
            if g not in z_binary or g not in z_single:
                continue
            zb, zs = z_binary[g], z_single[g]
            comp[g] = {'lnZ_binary_sed': zb, 'lnZ_single': zs,
                       'delta_lnZ': zb - zs}
            verdict = ('SED favours binary' if zb - zs > 0
                       else 'SED alone does not require binary')
            print(colored(f'\t\t\t{g}: ln Z  binary {zb:.2f}  single {zs:.2f}'
                          f'  ->  Delta {zb - zs:+.2f}  ({verdict})', 'cyan'))
        self.binary_comparison = comp
        for g, c in comp.items():
            p = f'{self.out_folder}/{g}_out.pkl'
            try:
                with open(p, 'rb') as fh:
                    o = pickle.load(fh)
                o['binary_vs_single'] = c
                with open(p, 'wb') as fh:
                    pickle.dump(o, fh)
            except FileNotFoundError:
                pass

    def initialize(self):
        """Initialize the fitter.

        To be run only after every input is added.
        This function calculates the number of dimensions, runs the prior
        creation, creates output directory, initializes coordinators and sets
        up global variables.
        """
        global prior_dict, coordinator, fixed, order, star, use_norm, av_law
        global binary, contrast, jitter_shared
        jitter_shared = (getattr(self, 'jitter', True) == 'shared')
        self.start = time.time()
        err_msg = 'No star is detected. Please create an instance of Star.'
        if self.star is None:
            er = InputError(err_msg)
            er.log(self.out + '/output.log')
            er.__raise__()

        # Unresolved-binary mode gate. The secondary is degenerate without a
        # flux-ratio constraint, so refuse to run without one; it also needs the
        # explicit rad/dist (non-norm) model and a parallax-based distance.
        binary = bool(self.binary)
        contrast = None
        if binary:
            if self.norm:
                raise ValueError('binary mode requires norm=False (explicit '
                                 'rad/dist), not the normalisation parametrisation.')
            if not self.contrast and not getattr(self, '_skip_contrast_gate',
                                                  False):
                raise ValueError('binary mode requires at least one flux-ratio '
                                 'constraint: Fitter.add_contrast(filter, '
                                 'delta_mag, sigma) or set Fitter.contrast.')
            if self.star.dist is None or self.star.dist == -1:
                raise ValueError('binary mode requires a parallax-based distance '
                                 '(shared between the two components).')
            # contrast is optional only for the internal SED-only comparison fit
            # (_skip_contrast_gate); a normal binary fit always has one.
            contrast = self._prep_contrast() if self.contrast else None
        # Spectro-photometry opt-out: Fitter.spectra = False drops every band
        # whose value came from a spectrum rather than a catalog measurement
        # (Gaia XP synthetic fills; SPHEREx super-bands when they land).
        if not self.spectra:
            self._drop_spectra_bands()
        # For a standalone fit with a grid of limited wavelength coverage,
        # exclude out-of-coverage bands (e.g. Coelho's extrapolated IR). Not
        # applied in BMA, where every grid must share the same band set.
        if not self._bma:
            self._apply_grid_coverage()
        star = self.star
        if not self._bma:
            global interpolator
            interpolator = self._interpolator
        use_norm = self.norm
        # Extinction law
        av_law = self._av_law

        # Declare order of parameters.
        if not self.norm:
            order = np.array(
                [
                    'teff', 'logg', 'z',
                    'dist', 'rad', 'Av'
                ]
            )
            if binary:
                order = np.append(order, ['teff2', 'logg2', 'rad2'])
        else:
            order = np.array(['teff', 'logg', 'z', 'norm', 'Av'])

        # Create output directory
        if self.out_folder is None:
            self.out_folder = self.star.starname + '/'
        create_dir(self.out_folder)

        self.star.save_mags(self.out_folder + '/')

        # Single-grid coverage pre-pass. A single-grid ensemble (e.g. a WD fit
        # via fit_wd, which forces koester) has no cross-grid evidence
        # comparison, so a fit band the grid cannot synthesize must be
        # DESELECTED -- dropped from the fit -- rather than dropping the only
        # grid, which would leave the band-coverage guard below with an empty
        # ensemble and abort the fit (a WD carrying a J-PLUS narrow band that
        # koester has no column for, JPLUS_J0515, did exactly this). Done before
        # the noise-term count so ndim stays consistent. (Multi-grid BMA keeps
        # the strict guard: evidences are only comparable when every member fits
        # the same band set.)
        if self._bma and len(self._bma_models) == 1:
            _fin = getattr(self.load_interpolator(self._bma_models[0].lower()),
                           'finite_bands', None)
            if _fin is not None:
                _fn = self.star.filter_names
                _miss = [str(b) for b, u in zip(_fn, self.star.used_filters)
                         if u == 1 and str(b) not in _fin]
                if _miss:
                    for _b in _miss:
                        self.star.used_filters[_fn == _b] = 0
                    print(colored(
                        f'\t\t*** single-grid fit ({self._bma_models[0]}): '
                        f'deselected {len(_miss)} uncovered fit band(s) '
                        f'{", ".join(_miss)} (no grid column). ***', 'yellow'))

        # Parameter coordination.
        # Order for the parameters are:
        # teff, logg, z, dist, rad, Av, noise
        # or
        # teff, logg, z, norm, Av, noise
        npars = 6 if not self.norm else 5
        if binary:
            npars += 3  # teff2, logg2, rad2
        # Noise model: one jitter term per band by default, or a single shared
        # jitter term when ``jitter == 'shared'``.
        npars += 1 if getattr(self, 'jitter', True) == 'shared' else self.star.used_filters.sum()
        npars = int(npars)
        self.coordinator = np.zeros(npars)  # 1 for fixed params
        self.fixed = np.zeros(npars)
        coordinator = self.coordinator
        fixed = self.fixed

        # Setup priors.
        self.default_priors = self._default_priors()
        self.create_priors_from_setup()
        prior_dict = self.priors

        # Fast / bulk mode: deactivate the per-band excess-noise (jitter) terms
        # by fixing every ``*_noise`` parameter to 0. This removes one sampling
        # dimension per band (the jitter terms dominate the dimensionality of a
        # well-covered SED) and makes the likelihood fall back to the catalogue
        # errors alone — no likelihood change needed, the fixed-parameter
        # machinery handles it. ``get_ndim`` below subtracts these from ndim.
        if not self.jitter:
            for i, p in enumerate(order):
                if str(p).endswith('_noise'):
                    self.coordinator[i] = 1
                    self.fixed[i] = 0.0

        # Get dimensions.
        self.ndim = self.get_ndim()

        # warnings
        if len(self._setup) == 1:
            logger.warning('Using default setup values')

        # BMA settings
        # if BMA is used, load all interpolators requested.
        if self._bma:
            if self.n_samples is None:
                self.n_samples = 'max'

            if self.star.offline:
                if self.star.temp is None:
                    self.star.temp = 4001
                off_msg = 'Offline mode assumes that the stellar'
                off_msg += ' temperature is greater than 4000 K'
                off_msg += '. If you believe this is not the case then please '
                off_msg += 'add a temperature to the Star constructor. '
                off_msg += f'The input temperature is {self.star.temp}'
                print(colored(off_msg, 'yellow'))

            # The Teff gates are not optional -- they exist so the ensemble
            # cannot multi-count one model family (the BT triplet is
            # identical above 2600 K by construction) or admit
            # regime-inappropriate grids.
            # When no catalogue Teff exists (no Gaia GSP-Phot ->
            # star.temp is 0 or None), gate on a blackbody fit to the
            # observed photometry instead: accurate to a few hundred K, far
            # tighter than any gate boundary needs.
            # 0, None and the offline -1 sentinel all mean "no estimate".
            gate_temp = self.star.temp
            if not gate_temp or gate_temp < 0:
                gate_temp = _bb_gate_teff(self.star)
                if gate_temp:
                    msg = '\t\t*** No catalogue Teff available: grid gating '
                    msg += 'uses a blackbody fit to the photometry, '
                    msg += f'Teff ~ {gate_temp:.0f} K (override by passing '
                    msg += 'temp to the Star constructor) ***'
                    print(colored(msg, 'yellow'))
                else:
                    # No catalogue Teff and no photometry to estimate one
                    # from; assume a warm star (the historical offline-mode
                    # default).
                    gate_temp = 4001.0
                    msg = '\t\t*** No Teff estimate possible: grid gating '
                    msg += 'assumes Teff > 4000 K (override by passing temp '
                    msg += 'to the Star constructor) ***'
                    print(colored(msg, 'yellow'))
            for mod in self._bma_models:
                # BT-NextGen and BT-Cond are identical to BT-Settl (and each
                # other) by construction above ~2600 K -- verified on the
                # genuine SVO data (2026-06): 18-20% apart at 2000 K,
                # converged at 2600 K. They participate only in the late-M/L
                # regime where the dust treatments actually differ.
                if (mod.lower() in ['btcond', 'btnextgen'] and
                    gate_temp > 2600) or \
                        (mod.lower() in ['ck04', 'kurucz'] and
                         gate_temp < 4000) or \
                        (mod.lower() == 'coelho' and gate_temp < 3000) or \
                        (mod.lower() == 'newera' and
                         (gate_temp < 2300 or gate_temp > 12000)) or \
                        (mod.lower() == 'bosz' and
                         (gate_temp < 2800 or gate_temp > 16000)) or \
                        (mod.lower() == 'sphinx' and gate_temp > 4000) or \
                        (mod.lower() == 'btdusty' and gate_temp > 2600) or \
                        (mod.lower() == 'stagger' and
                         (gate_temp < 4000 or gate_temp > 7000)) or \
                        (mod.lower() == 'tlusty' and gate_temp < 15000):
                    continue

                df = self.load_interpolator(mod.lower())

                # A grid that cannot synthesize one of the star's observed
                # bands (NaN at every node -- e.g. STAGGER's POLLUX spectra
                # lack GALEX UV and everything past ~13 um) returns -inf for
                # every likelihood call: a full sampler run wasted on a
                # structural zero weight. Skip it loudly instead. The band set
                # cannot be reduced per-grid in BMA mode -- evidences are only
                # comparable when every member fits the same bands.
                fin = getattr(df, 'finite_bands', None)
                if fin is not None:
                    used = self.star.filter_names[self.star.used_filters == 1]
                    miss = [b for b in used if b not in fin]
                    if miss:
                        print(colored(
                            f'\t\t*** {mod} dropped from the BMA ensemble: '
                            f'no grid coverage for fitted band(s) '
                            f'{", ".join(miss)} -- its evidence would be '
                            'zero. ***', 'yellow'))
                        continue

                self._interpolators.append(df)
                self._grids.append(mod)
            thr = self._threads if self._sequential else len(
                self._interpolators)
        else:
            thr = self._threads
        en = 'Bayesian Model Averaging' if self._bma else self._engine
        display_routine(en, self._nlive, self._dlogz, self.ndim, self._bound,
                        self._sample, thr, self._dynamic)
        self.show_priors()

    def get_ndim(self):
        """Calculate number of dimensions."""
        ndim = 6 if not self.norm else 5
        if self.binary:
            ndim += 3  # teff2, logg2, rad2
        ndim += 1 if getattr(self, 'jitter', True) == 'shared' else self.star.used_filters.sum()
        ndim -= self.coordinator.sum()
        return int(ndim)

    @staticmethod
    def _gaia_color_absmag(star):
        """Gaia BP-RP colour and absolute G magnitude from the star.

        Returns ``(bp_rp, abs_g)``, either being ``None`` when its inputs are
        missing (no Gaia photometry, or no parallax/distance). This is the
        cool-dwarf signal of ``_cool_dwarf_flags``.

        The faintest and reddest dwarfs often have no usable BP (too faint, or
        removed by the photometry QC) and no Gaia Teff either, and they are
        the stars that most need the cool-dwarf priors. Without BP the colour
        comes from G-RP, and without RP from G-Ks (2MASS), each converted to
        the BP-RP of a dwarf of that colour on the Mamajek sequence
        (``_bp_rp_equivalent``).
        """
        try:
            fn = list(star.filter_names)
            mags = star.mags
        except (AttributeError, TypeError):
            return None, None

        def _m(band):
            try:
                v = float(mags[fn.index(band)])
            except (ValueError, IndexError, TypeError):
                return None
            return v if (np.isfinite(v) and v != 0) else None

        bp, g, rp = _m('GaiaDR2v2_BP'), _m('GaiaDR2v2_G'), _m('GaiaDR2v2_RP')
        ks = _m('2MASS_Ks')
        bp_rp = None
        if bp is not None and rp is not None:
            bp_rp = bp - rp
        elif g is not None and rp is not None:
            bp_rp = _bp_rp_equivalent(g - rp, 'g_rp')
        elif g is not None and ks is not None:
            bp_rp = _bp_rp_equivalent(g - ks, 'g_ks')
        abs_g = None
        dist = getattr(star, 'dist', None)
        if g is not None and dist and dist > 0:
            abs_g = g + 5.0 - 5.0 * np.log10(dist)
        return bp_rp, abs_g

    @staticmethod
    def _is_wd_host(star):
        """True when the star sits on the Gaia white-dwarf cooling sequence
        (faint absolute G, blue colour: M_G > 10 and BP-RP < 1.5).

        A WD photosphere is Koester, whose spectra stop at ~3 um, so its
        IR-excess bands are predicted by Rayleigh-Jeans extrapolation (the WD
        continuum is pure RJ there). The main-sequence deep-IR ensemble would
        mis-fit the WD and mischaracterize a cool-companion excess as warm
        dust (WD 0137-349, GD 1400). The colour cut excludes the M-dwarf
        sequence, which is comparably faint but much redder.
        """
        bp_rp, abs_g = Fitter._gaia_color_absmag(star)
        return bool(abs_g is not None and abs_g > 10.0
                    and bp_rp is not None and bp_rp < 1.5)

    @staticmethod
    def _cool_dwarf_flags(temp, lum, bp_rp=None, abs_g=None):
        """Classify a star for regime-aware priors.

        Returns ``(is_cool, is_cool_dwarf)``. The FGK population priors mishandle
        M dwarfs (Teff pulled ~600 K hot into a hot-giant degeneracy; logg left
        wide), so cool stars get an M/late-K Teff prior and cool *dwarfs* a tight
        main-sequence logg prior.

        Primary signal is Gaia BP-RP colour (>1.8 -> M/late-K) and absolute G
        magnitude (>8 -> on the main sequence, excluding red giants), because M
        dwarfs frequently lack the Gaia Teff/luminosity estimates. ``bp_rp`` may
        be the BP-RP equivalent of G-RP or G-Ks (``_gaia_color_absmag``). Falls
        back to the Teff estimate (< 4000 K) and luminosity (< 0.5 Lsun) when
        no colour is available, and to the absolute G magnitude alone when
        there is no Teff either.
        """
        if bp_rp is not None:
            is_cool = bp_rp > _COOL_BP_RP
        elif temp is not None and temp > 0:
            # temp > 0 (not just != 0) so the -1 / -999 "no Gaia data" sentinels
            # are treated as unknown, NOT as cool (-1 < 4000 would misfire).
            is_cool = temp < 4000
        elif abs_g is not None:
            # No colour and no Teff: a main-sequence star fainter than the
            # dwarf of BP-RP = 1.8 (M_G = 8.1) is an M dwarf or cooler.
            is_cool = abs_g > _cool_abs_g()
        else:
            is_cool = False
        if abs_g is not None:
            dwarfish = abs_g > 8.0
        elif lum is not None and lum > 0:
            dwarfish = lum < 0.5
        else:
            dwarfish = False
        return is_cool, bool(is_cool and dwarfish)

    def _cool_teff_floor(self, cap=2300.0):
        """Coolest Teff node provided by any candidate BMA grid -- the lower
        edge of the cool-star uniform Teff prior.

        Read straight from each grid file's Teff axis (cheap: a 1-D dataset,
        no flux cube), so the prior never excludes a temperature the ensemble
        can collectively model. Capped at the historical M-dwarf floor
        (``cap``) so ensembles of only warm grids keep the 2300 K floor.
        Falls back to ``cap`` if no grid axis can be read.
        """
        import h5py
        from .config import gridsdir, GRID_BASENAMES
        mods = getattr(self, '_bma_models', None) or (
            [self._grid] if getattr(self, '_grid', None) else [])
        lo = None
        for m in mods:
            base = GRID_BASENAMES.get(str(m).lower())
            if base is None:
                continue
            try:
                with h5py.File(f'{gridsdir}/{base}.h5', 'r') as h:
                    t = float(np.min(h['teff'][:]))
            except Exception:
                continue
            lo = t if lo is None else min(lo, t)
        return float(cap if lo is None else min(lo, cap))

    def _default_priors(self):
        global order
        defaults = dict()

        # Initialize prior source tracking
        if not hasattr(self, 'prior_sources'):
            self.prior_sources = {}

        # Resolve spectroscopic parameters: prefer spectroscopic_params,
        # fall back to rave_params for backward compatibility.
        spec = getattr(self.star, 'spectroscopic_params', None)
        if spec is None:
            spec = getattr(self.star, 'rave_params', None)
        spec_source = spec.get('source', 'spectroscopic') if spec else None

        # Per-field null-safe helper: a spectroscopic field is usable only if
        # the spec dict exists and both the value and its error are not None.
        # This handles partial spec dicts (e.g. Hypatia [Fe/H]-only results
        # where teff/logg are None) by falling back per-field to the
        # population/default prior rather than crashing.
        def _spec_has(field):
            return (spec is not None and
                    spec.get(field) is not None and
                    spec.get(field + '_err') is not None)

        # Regime detection for cool stars: the FGK population priors are wrong
        # for M dwarfs (Teff pulled ~600 K hot into a hot-giant degeneracy; logg
        # left wide open). Use the Gaia Teff/luminosity estimates to switch in
        # M-dwarf-appropriate Teff/logg priors below. Spectroscopic priors, when
        # present, still take precedence over these.
        _bp_rp, _abs_g = self._gaia_color_absmag(self.star)
        is_cool, is_cool_dwarf = self._cool_dwarf_flags(
            getattr(self.star, 'temp', None), getattr(self.star, 'lum', None),
            _bp_rp, _abs_g)

        _grid_l = (getattr(self, '_grid', '') or '').lower()
        # A WD host in fit_irx is a koester-only BMA (self._grid is unset), so
        # also honour the _wd_host flag -- otherwise the WD gets the FGK/MS
        # Teff and logg priors and the fit rails off the koester grid edges.
        if getattr(self, '_wd_host', False):
            _grid_l = 'koester'
        # Teff: standalone grids that sit outside the FGK population prior need
        # their own wide uniform prior. Koester white dwarfs span 5000-80000 K;
        # TLUSTY hot stars 15-55 kK. The FGK population prior assigns ~zero
        # probability there, so it cannot reach either regime.
        if _grid_l == 'koester':
            defaults['teff'] = st.uniform(loc=5000, scale=75000)  # 5-80 kK (WD)
            self.prior_sources['teff'] = 'koester_wd_uniform'
            logger.info('Using uniform Teff prior for the Koester WD grid')
        elif _grid_l == 'tlusty':
            defaults['teff'] = st.uniform(loc=15000, scale=40000)  # 15-55 kK
            self.prior_sources['teff'] = 'tlusty_uniform'
            logger.info('Using uniform Teff prior for the TLUSTY hot-star grid')
        # Teff: spectroscopic star-specific or population prior
        elif _spec_has('teff'):
            defaults['teff'] = st.norm(loc=spec['teff'],
                                       scale=spec['teff_err'])
            self.prior_sources['teff'] = spec_source
            logger.info('Using %s Teff prior (star-specific)', spec_source)
        elif is_cool:
            # Cool dwarf: span the full cool/substellar Teff reach of the
            # in-play grids, not just the M-dwarf range. A hard 2300 K (M9)
            # floor pinned L/T primaries (e.g. an L0 at ~1900 K) at the edge
            # and let a cloudless grid win by default; with the cloudy/BD grids
            # in the ensemble reaching 400-1000 K the floor is artificial. Floor
            # at the coolest node any candidate grid provides so the DATA, not
            # the prior, sets the temperature -- grids that stop warmer simply
            # contribute no likelihood below their own edge. Capped at 2300 K so
            # warm-only ensembles are unchanged. uniform avoids the FGK centre.
            lo = self._cool_teff_floor()
            defaults['teff'] = st.uniform(loc=lo, scale=4200.0 - lo)
            self.prior_sources['teff'] = 'cool_dwarf_uniform'
            logger.info('Using cool-star uniform Teff prior [%.0f, 4200] K '
                        '(Gaia Teff < 4000 K)', lo)
        else:
            with open(priorsdir + '/teff_ppf.pkl', 'rb') as jar:
                defaults['teff'] = pickle.load(jar)
            self.prior_sources['teff'] = 'rave_population'
            logger.info('Using population Teff prior (no spectroscopic match)')

        # logg: spectroscopic, isochrone, or population prior
        if _grid_l == 'koester':
            defaults['logg'] = st.uniform(loc=6.5, scale=3.0)  # 6.5-9.5 (WD)
            self.prior_sources['logg'] = 'koester_wd_uniform'
            logger.info('Using uniform logg prior for the Koester WD grid')
        elif _spec_has('logg'):
            defaults['logg'] = st.norm(loc=spec['logg'],
                                       scale=spec['logg_err'])
            self.prior_sources['logg'] = spec_source
            logger.info('Using %s logg prior (star-specific)', spec_source)
        elif is_cool_dwarf:
            # M dwarfs sit tightly on the main sequence; this replaces both the
            # wide uniform default and the (typically uninformative, ~3 dex)
            # isochrone estimate, which is what let broadband fits drift to the
            # hot-giant solution.
            defaults['logg'] = st.norm(loc=5.0, scale=0.25)
            self.prior_sources['logg'] = 'mdwarf_main_sequence'
            logger.info('Using M-dwarf main-sequence logg prior N(5.0, 0.25)')
        elif self.star.get_logg:
            defaults['logg'] = st.norm(
                loc=self.star.logg, scale=self.star.logg_e)
            self.prior_sources['logg'] = 'isochrone'
            logger.info('Using isochrone logg estimate')
        else:
            defaults['logg'] = st.uniform(loc=3.5, scale=2.5)
            self.prior_sources['logg'] = 'uniform_default'
            logger.info('Using population logg prior')

        # [Fe/H]: spectroscopic or population prior
        if _grid_l == 'koester':
            # White dwarfs have no metallicity axis; the Koester grid carries a
            # single dummy z=0 node, so pin z to it. The trilinear interpolator
            # handles the resulting length-1 third axis as long as z is fixed at
            # exactly that node (z index is 2 in both norm and non-norm orders).
            z_idx = 2
            self.coordinator[z_idx] = 1
            self.fixed[z_idx] = 0.0
            defaults['z'] = None
            self.prior_sources['z'] = 'koester_fixed_zero'
            logger.info('Pinning [Fe/H]=0 for the Koester WD grid (no z axis)')
        elif _spec_has('feh'):
            defaults['z'] = st.norm(loc=spec['feh'], scale=spec['feh_err'])
            self.prior_sources['z'] = spec_source
            logger.info('Using %s [Fe/H] prior (star-specific)', spec_source)
        else:
            defaults['z'] = st.norm(loc=-0.125, scale=0.234)
            self.prior_sources['z'] = 'population'
            logger.info('Using population [Fe/H] prior')
        # Distance prior setup.
        if not self._norm:
            if self.star.dist != -1:
                # The Bailer-Jones distance with its own uncertainty. The SED
                # fixes R/d only, so the posterior of d is this prior; a
                # widened one (3 dist_e until 2026-11-24) let fits sit far
                # along the R/d degeneracy from the catalogue distance.
                _d_scale = self.star.dist_e
                defaults['dist'] = st.truncnorm(
                    a=-self.star.dist / _d_scale, b=1e100,
                    loc=self.star.dist, scale=_d_scale,
                )
                self.prior_sources['dist'] = 'gaia'
            else:
                defaults['dist'] = st.uniform(loc=1, scale=3000)
                self.prior_sources['dist'] = 'uniform_default'
            # Radius prior setup.
            if _grid_l == 'koester':
                # White dwarfs are ~0.004-0.02 R_sun; the main-sequence floor of
                # 0.05 R_sun would exclude every WD radius. Use a degenerate
                # range instead.
                defaults['rad'] = st.uniform(loc=0.003, scale=0.047)  # 0.003-0.05
                self.prior_sources['rad'] = 'koester_wd_uniform'
            else:
                defaults['rad'] = st.uniform(loc=0.05, scale=100)
                self.prior_sources['rad'] = 'uniform_default'
        # Normalization prior setup.
        else:
            # norm = (R / D)^2. A fixed 1e-20 ceiling (R/D < 1e-10) rails
            # every star nearer than ~225 pc * (R / R_sun) against the bound.
            # With a distance, scale the ceiling to the rad prior's upper
            # end, 100.05 R_sun, at the nearest plausible distance
            # (D - 5 sigma, floored at 1 pc). Without one, 1e-16 still covers
            # a 1 R_sun star out to ~2 pc.
            if self.star.dist != -1:
                d_min = max(self.star.dist - 5 * self.star.dist_e, 1.)
                up = (100.05 * u.solRad.to(u.pc) / d_min) ** 2
                defaults['norm'] = st.uniform(loc=0, scale=up)
                self.prior_sources['norm'] = 'uniform_distance'
            else:
                defaults['norm'] = st.uniform(loc=0, scale=1e-16)
                self.prior_sources['norm'] = 'uniform_default'
        # Extinction prior setup. Within the Local Bubble (~70 pc) extinction
        # is negligible and a free Av only absorbs blue model mismatch and
        # biases Teff hot, so the DEFAULT prior auto-pins Av=0 for d < 70 pc.
        # A user-supplied Av prior (via prior_setup) bypasses this entirely.
        d_est = getattr(self.star, 'dist', None)
        _av_is_default = (getattr(self, 'prior_setup', None) is None
                          or (isinstance(self.prior_setup, dict)
                              and self.prior_setup.get('Av', 'default')
                              == 'default'))
        auto_pin = bool(d_est and 0 < d_est < 70 and self.star.Av != 0.
                        and _av_is_default)
        if auto_pin:
            print(colored(
                '\t\t*** d = %.1f pc < 70 pc: Av auto-pinned to 0 (override '
                'by setting an explicit Av prior) ***' % d_est, 'yellow'))
        if self.star.Av == 0. or auto_pin:
            av_idx = 4 if self._norm else 5
            self.coordinator[av_idx] = 1
            self.fixed[av_idx] = 0
            defaults['Av'] = None
            self.prior_sources['Av'] = ('auto_pinned_d<70pc' if auto_pin
                                        else 'fixed_zero')
        else:
            # Av passed to Star by the user, or read from a dust map.
            user = getattr(self.star, 'Av_source', None) == 'user'
            if self.star.Av_e is None:
                defaults['Av'] = st.uniform(loc=0, scale=self.star.Av)
                self.prior_sources['Av'] = ('user_uniform' if user
                                            else 'dustmap_uniform')
            elif self.star.Av_e == 0:
                # Known exactly: pin it.
                av_idx = 4 if self._norm else 5
                self.coordinator[av_idx] = 1
                self.fixed[av_idx] = self.star.Av
                defaults['Av'] = None
                self.prior_sources['Av'] = ('user_fixed' if user
                                            else 'dustmap_fixed')
            else:
                mu = self.star.Av
                sig = self.star.Av_e
                low = 0
                up = 100
                b, a = (up - mu) / sig, (low - mu) / sig
                defaults['Av'] = st.truncnorm(loc=mu, scale=sig, a=a, b=b)
                self.prior_sources['Av'] = ('user_truncnorm' if user
                                            else 'dustmap')
        # Noise model prior setup. Per-band jitter by default; a single shared
        # jitter term when ``jitter == 'shared'`` -- the likelihood broadcasts
        # the one term across all bands, keeping the error/model-adequacy buffer
        # while collapsing N nuisance dimensions to 1.
        mask = self.star.filter_mask
        flxs = self.star.flux[mask]
        errs = self.star.flux_er[mask]
        # Jitter prior scale: 10x the catalog error, floored at 5% of the
        # band flux. The jitter absorbs MODEL inadequacy, whose size does not
        # care how precise the catalog is -- scaling with sigma_cat alone
        # prior-forbids millimag bands (Gaia G at 0.003 mag -> 3% ceiling)
        # from absorbing the ~5-10% systematics every atmosphere grid carries
        # for cool stars, and the likelihood then tilts the photosphere to
        # nail the precise bands at the expense of the rest (SCR 1845).
        if getattr(self, 'jitter', True) == 'shared':
            mflx, merr = float(np.median(flxs)), float(np.median(errs))
            sc = max(merr * 10, 0.05 * mflx)
            defaults['shared_noise'] = st.truncnorm(
                loc=0, scale=sc, a=0, b=(1 - mflx) / sc)
            order = np.append(order, 'shared_noise')
        else:
            for filt, flx, flx_e in zip(self.star.filter_names[mask], flxs, errs):
                p_ = get_noise_name(filt) + '_noise'
                sigma = max(flx_e * 10, 0.05 * flx)
                b = (1 - flx) / sigma
                defaults[p_] = st.truncnorm(loc=0, scale=sigma, a=0, b=b)
                order = np.append(order, p_)
        return defaults

    def create_priors_from_setup(self):
        """Create priors from the manual setup."""
        prior_dict = dict()
        keys = self.prior_setup.keys()
        noise = []
        mask = self.star.filter_mask
        flxs = self.star.flux[mask]
        errs = self.star.flux_er[mask]
        if getattr(self, 'jitter', True) == 'shared':
            noise = ['shared_noise']
        else:
            for filt, flx, flx_e in zip(self.star.filter_names[mask], flxs, errs):
                p_ = get_noise_name(filt) + '_noise'
                noise.append(p_)
        prior_out = 'Parameter\tPrior\tValues\n'
        if 'norm' in keys and ('rad' in keys or 'dist' in keys):
            er = PriorError('rad or dist', 1)
            er.log(self.out_folder + '/output.log')
            er.__raise__()
        for k in keys:
            if type(self.prior_setup[k]) == str:
                if self.prior_setup[k] == 'default':
                    prior_dict[k] = self.default_priors[k]
                    prior_out += k + '\tdefault\n'
                if self.prior_setup[k].lower() == 'rave':
                    # RAVE prior only available for teff and logg. It's already
                    # the default for [Fe/H]
                    if k == 'logg' or k == 'teff':
                        if k == 'teff':
                            with open(priorsdir + '/teff_ppf.pkl', 'rb') as jar:
                                prior_dict[k] = pickle.load(jar)
                        else:  # k == 'logg'
                            with open(priorsdir + '/logg_ppf.pkl', 'rb') as jar:
                                prior_dict[k] = pickle.load(jar)
                        prior_out += k + '\tRAVE\n'

            else:
                prior = self.prior_setup[k][0]
                if prior == 'fixed':
                    value = self.prior_setup[k][1]
                    idx = np.where(k == order)[0]
                    self.coordinator[idx] = 1
                    self.fixed[idx] = value
                    prior_out += k + f'\tfixed\t{value}\n'
                    if hasattr(self, 'prior_sources'):
                        self.prior_sources[k] = 'user_fixed'
                if prior == 'normal':
                    mu = self.prior_setup[k][1]
                    sig = self.prior_setup[k][2]
                    prior_dict[k] = st.norm(loc=mu, scale=sig)
                    prior_out += k + f'\tnormal\t{mu}\t{sig}\n'
                    if hasattr(self, 'prior_sources'):
                        self.prior_sources[k] = 'user_normal'
                if prior == 'truncnorm':
                    mu = self.prior_setup[k][1]
                    sig = self.prior_setup[k][2]
                    low = self.prior_setup[k][3]
                    up = self.prior_setup[k][4]
                    b, a = (up - mu) / sig, (low - mu) / sig
                    prior_dict[k] = st.truncnorm(a=a, b=b, loc=mu, scale=sig)
                    prior_out += k
                    prior_out += f'\ttruncatednormal\t{mu}\t{sig}\t{low}\t{up}\n'
                    if hasattr(self, 'prior_sources'):
                        self.prior_sources[k] = 'user_truncnorm'
                if prior == 'uniform':
                    low = self.prior_setup[k][1]
                    up = self.prior_setup[k][2]
                    prior_dict[k] = st.uniform(loc=low, scale=up - low)
                    prior_out += k + f'\tuniform\t{low}\t{up}\n'
                    if hasattr(self, 'prior_sources'):
                        self.prior_sources[k] = 'user_uniform'
        for par in noise:
            prior_dict[par] = self.default_priors[par]
        # Binary secondary shares the primary's resolved priors. Sharing the
        # exact prior keeps the teff1>=teff2 swap in the prior transform
        # measure-preserving (and gives a sensible default the user need not
        # restate). prior_out already records the primary entries.
        if self.binary:
            for tgt, src in (('teff2', 'teff'), ('logg2', 'logg'),
                             ('rad2', 'rad')):
                if src in prior_dict:
                    prior_dict[tgt] = prior_dict[src]
                    if hasattr(self, 'prior_sources'):
                        self.prior_sources[tgt] = self.prior_sources.get(src)
        ff = open(self.out_folder + '/prior.dat', 'w')
        ff.write(prior_out)
        ff.close()
        del ff
        self.priors = prior_dict
        pass

    def show_priors(self, return_string=False):
        """Display priors in statistical notation.

        Parameters
        ----------
        return_string : bool, optional
            If True, return the formatted string instead of printing.
            Default: False

        Returns
        -------
        str or None
            Formatted prior information if return_string=True, else None
        """
        global order
        _T = '\t\t\t'
        c = np.random.choice(colors)

        # Physical parameters to display (skip noise priors)
        physical_params = []
        for param_name in self.priors.keys():
            if param_name.endswith('_noise'):
                continue
            physical_params.append(param_name)

        # Format each prior
        prior_strs = {}
        for param_name in physical_params:
            prior_obj = self.priors[param_name]
            param_idx = np.where(order == param_name)[0]
            if len(param_idx) > 0 and self.coordinator[param_idx[0]] == 1:
                fixed_value = self.fixed[param_idx[0]]
                prior_str = f"Fixed({fixed_value:.4f})"
            else:
                prior_str = self._format_prior_notation(param_name, prior_obj)
            prior_strs[param_name] = prior_str

        # Sort parameters in logical order
        param_order = ['teff', 'logg', 'z', 'dist', 'rad', 'norm', 'Av']
        sorted_params = [p for p in param_order if p in physical_params]
        sorted_params.extend([p for p in physical_params if p not in param_order])

        # Build table
        lines = []
        lines.append(f'{_T}{"Parameter":24s}  {"Prior"}')
        lines.append(f'{_T}{"-" * 52}')
        for param_name in sorted_params:
            lines.append(f'{_T}{param_name:24s}  {prior_strs[param_name]}')

        output = '\n'.join(lines)

        if return_string:
            return output
        else:
            print(colored(output, c))
            print()
            return None

    def _format_prior_notation(self, param_name, prior_obj):
        """Format scipy.stats distribution in statistical notation.

        Parameters
        ----------
        param_name : str
            Parameter name (e.g., 'teff', 'logg')
        prior_obj : scipy.stats distribution
            The prior distribution object

        Returns
        -------
        str
            Formatted statistical notation
        """
        # RAVE population prior: loaded as an InterpolatedUnivariateSpline
        # from teff_ppf.pkl / logg_ppf.pkl. Detect by type since manual
        # prior setups don't populate prior_sources.
        if 'Spline' in type(prior_obj).__name__:
            return "RAVE (population)"
        if hasattr(self, 'prior_sources') and param_name in self.prior_sources:
            if self.prior_sources[param_name] == 'rave_population':
                return "RAVE (population)"

        # Frozen scipy distributions expose .dist (the class) and .kwds/.args
        # (the frozen parameters). Use the underlying class name to identify
        # the distribution.
        if hasattr(prior_obj, 'dist'):
            inner_name = type(prior_obj.dist).__name__
            kwds = dict(getattr(prior_obj, 'kwds', {}) or {})
            args = list(getattr(prior_obj, 'args', ()) or ())
        else:
            inner_name = type(prior_obj).__name__
            kwds, args = {}, []

        def _pop(key, idx, default=0.0):
            if key in kwds:
                return kwds[key]
            if idx < len(args):
                return args[idx]
            return default

        def _num(x, d=2):
            # Fixed point hides norm-sized values (1e-20 -> "0.00").
            if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e6):
                return f"{x:.{d}e}"
            return f"{x:.{d}f}"

        try:
            if 'norm_gen' in inner_name and 'truncnorm' not in inner_name:
                mu = _pop('loc', 0)
                sigma = _pop('scale', 1, 1.0)
                return f"N({_num(mu, 3)}, {_num(sigma, 3)})"

            if 'uniform_gen' in inner_name:
                a = _pop('loc', 0)
                scale = _pop('scale', 1, 1.0)
                b = a + scale
                return f"U({_num(a)}, {_num(b)})"

            if 'truncnorm_gen' in inner_name:
                a_std = _pop('a', 0)
                b_std = _pop('b', 1)
                mu = _pop('loc', 2)
                sigma = _pop('scale', 3, 1.0)
                a_act = mu + a_std * sigma
                b_act = mu + b_std * sigma
                a_str = "-inf" if a_std < -1e10 else _num(a_act)
                b_str = "inf" if b_std > 1e10 else _num(b_act)
                return f"TN({_num(mu)}, {_num(sigma)}, [{a_str}, {b_str}])"

            return inner_name

        except (AttributeError, TypeError):
            return f"{inner_name} (custom)"

    def fit(self):
        """Run fitting routine."""
        self.fit_dynesty()
        if self.binary:
            self._binary_model_comparison()
        elapsed_time = execution_time(self.start)
        end(self.coordinator, elapsed_time,
            self.out_folder, self._engine, self.norm, grid=self._grid)
        pass

    # -- Operating-mode endpoints -------------------------------------------
    # Four explicit, non-overlapping entry points:
    #   fit_bma()    -- the default: BMA photosphere fit, NO IR-excess.
    #   fit_single() -- one explicit grid (koester, tlusty, coelho, ...).
    #   fit_binary() -- the SB2 two-component fit.
    #   fit_irx()    -- BMA + IR-excess characterization, deep-IR ensemble
    #                   auto-selected (user override respected, validated).
    # The three new ones are one-call: they initialize() themselves.

    def fit_single(self, grid=None):
        """Fit one explicit model grid (no BMA, no IR-excess).

        The endpoint for the standalone-only grids (koester, tlusty, coelho)
        or any deliberate single-grid run. ``grid`` overrides ``self.grid``.
        """
        if grid is not None:
            self.grid = grid
        self.binary = False
        self.bma = False
        self._do_irx = False
        self.initialize()
        self.fit()

    def fit_binary(self, bma=False):
        """Fit the unresolved-binary (SB2) two-component model.

        Requires the binary configuration (contrast constraints etc.) to be
        set up beforehand; see the SB2 section of the README. With
        ``bma=True`` the two-component fit is model-averaged over the
        ensemble, else it runs on ``self.grid``.
        """
        self.binary = True
        self.bma = bool(bma)
        self._do_irx = False
        self.initialize()
        if bma:
            self.fit_bma()
        else:
            self.fit()

    def fit_wd(self, models=None, excess_from_um=1.0):
        """White-dwarf SED fit + IR-excess characterization (the WD endpoint).

        Fits the photosphere with the Koester DA grid under WD-appropriate
        priors (Teff 5-80 kK, logg 6.5-9.5) and characterizes any IR excess --
        an unresolved cool companion or a debris disk -- by Rayleigh-Jeans
        extrapolation of the WD continuum past Koester's ~3 um reach. Every
        band redward of ``excess_from_um`` (default 1.0 um, the WD/companion
        crossover) joins the excess set; the WD is fit on its UV-optical
        photometry, where Koester is excellent.

        ``fit_irx`` also auto-detects a WD host from the Gaia HR position and
        routes here; ``fit_wd`` is the deliberate, always-WD endpoint.
        """
        self._force_wd = True
        return self.fit_irx(models=models, excess_from_um=excess_from_um)

    def fit_irx(self, models=None, route_mid_ir=False, excess_from_um=None,
                error_budget=None, companion_prior=None):
        """BMA fit + IR-excess characterization -- the endpoint that
        quantifies and classifies IR excess.

        The ensemble is auto-selected for IR-excess work: among the candidate
        fit grids, find the deepest IR reach any grid achieves and keep EVERY
        grid that achieves it -- flux range is conserved first, member count
        maximized second, so the common (intersection) reach is clipped as
        little as possible. Passing ``models`` overrides the selection
        entirely and is respected to the full extent -- but grids with no
        IR-excess capability at all (e.g. phoenix, coelho) make the run fail
        loudly rather than silently clip the reach to nothing.

        ``excess_from_um`` sets the fit/excess wavelength boundary: every band
        redward of it joins the quantified-excess set. Default 4.4 um (the W2
        block); ``route_mid_ir=True`` is shorthand for 2.75 um; a WD host
        (auto-detected, or via fit_wd) uses 1.0 um. Pass any value for full
        control (e.g. 2.2 to route H/J/K to the excess for a veiled companion).

        A WD host is detected from the Gaia HR position and dispatched to the
        Koester photosphere + WD priors automatically; fit_wd() is the
        explicit WD endpoint.

        ``error_budget`` ('covariant', 'independent' or 'legacy') overrides
        ``self.irx_error_budget`` for this call; see docs/irx.md.
        ``companion_prior`` ('astrometric' or 'legacy') likewise overrides
        ``self.irx_companion_prior``.
        """
        if companion_prior is not None:
            if companion_prior not in IRX_COMPANION_PRIORS:
                raise ValueError(f'companion_prior must be one of '
                                 f'{IRX_COMPANION_PRIORS}, got '
                                 f'{companion_prior!r}')
            self.irx_companion_prior = companion_prior
        if error_budget is not None:
            if error_budget not in IRX_ERROR_BUDGETS:
                raise ValueError(f'error_budget must be one of '
                                 f'{IRX_ERROR_BUDGETS}, got {error_budget!r}')
            self.irx_error_budget = error_budget
        from .sed_library import grid_irx_reach, load_grid
        from .phot_utils import get_effective_wavelength

        def _reach_um(g):
            # Reddest EXCESS band the grid can model (grid_irx_reach returns
            # every in-coverage finite band, so intersect with irx_bands --
            # otherwise an IRX-blind grid like phoenix scores its reddest FIT
            # band and slips past validation).
            try:
                bands = grid_irx_reach(g, load_grid(g)) & set(irx_bands)
            except Exception:
                return 0.0
            w = [get_effective_wavelength(b) for b in bands]
            w = [x for x in w if np.isfinite(x)]
            return max(w) if w else 0.0

        # White-dwarf host: the photosphere is Koester (the only WD grid),
        # whose spectra stop at ~3 um. Koester has zero physical IR-excess
        # reach, but a WD's IR continuum is exactly Rayleigh-Jeans, so the
        # excess bands beyond 3 um are predicted by RJ extrapolation in
        # _compute_irx. Auto-detected from the Gaia HR position, or forced by
        # the dedicated fit_wd() endpoint.
        self._wd_host = (self._is_wd_host(self.star)
                         or getattr(self, '_force_wd', False))
        if self._wd_host:
            self.models = list(models) if models is not None else ['koester']
            _wd_reach = max((get_effective_wavelength(b) for b in irx_bands),
                            default=0.0)
            reaches = {g: (_wd_reach if g == 'koester' else _reach_um(g))
                       for g in self.models}
            print(colored(
                '\t\t*** WD host (Gaia HR position): photosphere = Koester; '
                'IR-excess bands predicted by Rayleigh-Jeans extrapolation '
                '(the WD continuum is pure RJ beyond ~3 um). ***', 'cyan'))
        elif models is not None:
            bad = [g for g in models if _reach_um(g) <= 0.0]
            if bad:
                raise ValueError(
                    'fit_irx: the following grids have no IR-excess reach and '
                    f'would clip the quantified band set to nothing: {bad}. '
                    'Remove them from `models` (or use fit_bma() if you do '
                    'not want IR-excess characterization).')
            self.models = list(models)
            reaches = {g: _reach_um(g) for g in self.models}
        else:
            candidates = ['btsettl', 'btnextgen', 'btcond', 'btdusty',
                          'sphinx', 'newera', 'bosz', 'ck04', 'kurucz',
                          'stagger', 'phoenix', 'atmo', 'sonora']
            reaches = {g: _reach_um(g) for g in candidates}
            # Keep every grid that reaches the STAR's reddest observed IR-excess
            # band -- NOT the deepest grid. A grid that can model every excess
            # band the star actually has (e.g. btdusty/sonora for a cool dwarf
            # whose excess stops at W4) must not be dropped just because another
            # grid reaches further into the UNobserved far-IR -- that silently
            # removes exactly the dusty/substellar photosphere grids cool and
            # L dwarfs need. Falls back to the deepest grids when the star has
            # no IR-excess band. (Teff gating + band-coverage guard run later in
            # initialize().)
            star_irx = [str(b) for b in np.asarray(self.star.filter_names)[
                self.star.used_filters == 1] if str(b) in set(irx_bands)]
            star_reach = max(
                (get_effective_wavelength(b) for b in star_irx
                 if np.isfinite(get_effective_wavelength(b))), default=0.0)
            deepest = max(reaches.values())
            thresh = min(star_reach, deepest) if star_reach > 0 else deepest
            self.models = [g for g in candidates
                           if reaches[g] >= 0.98 * thresh]
        sel = ', '.join(f'{g}({reaches[g]:.0f}um)' for g in self.models)
        print(colored(f'\t\t*** IRX ensemble: {sel} ***', 'cyan'))
        if self._norm:
            # Explicit degradation notice: without a physical distance the
            # excess can be detected but not characterized.
            print(colored(
                '\t\t*** fit_irx in norm mode: no physical distance, so the '
                'disk L_dust/L_* and the companion (Teff2, R2) BMA are '
                'UNAVAILABLE; per-band excess significances are still '
                'computed. ***', 'yellow'))
        self.binary = False
        self.bma = True
        self._do_irx = True
        # Band routing. In an IRX fit the W2 block (>= 4.4 um: W2, IRAC 4.5,
        # SPHEREx 4.65/4.90) ALWAYS joins the excess set: it is where a cool
        # companion peaks, so leaving it in the fit lets the photosphere
        # absorb exactly the signal fit_irx exists to quantify (SCR 1845's
        # T6 verdict went ambiguous this way). The photosphere stays anchored
        # through SPHEREX_4300 (4.4 um). Regular SED endpoints (fit_bma,
        # fit_single, fit_binary) are untouched -- W2 is a fit band there.
        # OPT-IN route_mid_ir=True widens routing to the full 2.75-5 um
        # block: maximal companion-vs-disk shape leverage (the W1-W2 CH4
        # color), at the cost of measuring everything beyond 2.4 um against
        # an extrapolated baseline -- any tilt becomes high-significance
        # pseudo-excess (SCR 1845 produced p=1.0 false companions this way
        # when the baseline carried bugs). Enable only when the <= 2.4 um
        # photosphere is demonstrably clean (XP + SPHEREx NIR anchored).
        # Excess-set routing is a single wavelength rule: every band redward of
        # `excess_from_um` joins the quantified-excess set (the photosphere is
        # fit blueward of it). The three built-in modes are just defaults of
        # this one knob, and the user can set any threshold (e.g. route H/J/K
        # to the excess for a heavily veiled NIR companion):
        #   - normal fit_irx : 4.4 um (the W2 block -- W2/IRAC 4.5/SPHEREx red)
        #   - route_mid_ir   : 2.75 um (the full W1-W2 CH4-colour block)
        #   - WD host        : 1.0 um (a hot WD + cool companion cross over at
        #                      ~1 um; Koester owns UV-optical, the companion
        #                      owns >= 1 um, RJ-extrapolated past Koester's
        #                      ~3 um reach -- this also moves every SPHEREx
        #                      band out of the fit so Koester is never
        #                      band-guarded).
        if excess_from_um is None:
            excess_from_um = (1.0 if self._wd_host
                              else 2.75 if route_mid_ir else 4.4)
        ex_bands = [str(b) for b in self.star.filter_names
                    if np.isfinite(get_effective_wavelength(str(b)))
                    and get_effective_wavelength(str(b)) >= excess_from_um]
        self._route_irx_extra(ex_bands, anchor_um=excess_from_um)
        self.initialize()
        # initialize() applies the Teff gate and the band-coverage guard, so
        # the surviving ensemble can be smaller than the roster announced
        # above (e.g. btnextgen/btcond drop out for any star above 4000 K).
        if list(self._grids) != list(self.models):
            print(colored('\t\t*** IRX ensemble after Teff gate / coverage '
                          f'guard: {", ".join(self._grids)} ***', 'cyan'))
        self.fit_bma()

    # Fit bands that fit_irx(route_mid_ir=True) re-routes to the excess set:
    # the full 2.75-5 um block, moved together so the fit/excess boundary
    # stays a wavelength rule rather than an instrument rule.
    _IRX_EXTRA_BANDS = ('SPHEREX_2750', 'SPHEREX_3050', 'SPHEREX_3350',
                        'WISE_RSR_W1', 'SPITZER_IRAC_36', 'SPHEREX_3700',
                        'SPHEREX_4050', 'SPHEREX_4300', 'SPITZER_IRAC_45',
                        'WISE_RSR_W2', 'SPHEREX_4650', 'SPHEREX_4900')

    # The W2 block (>= 4.4 um), routed to the excess set on EVERY fit_irx
    # call: the peak of a cool companion's SED. Regular SED endpoints keep
    # these as fit bands.
    _IRX_W2_BANDS = ('SPITZER_IRAC_45', 'WISE_RSR_W2',
                     'SPHEREX_4650', 'SPHEREX_4900')

    def _route_irx_extra(self, bands=None, anchor_um=2.4):
        """Move the given fit bands to the quantified-excess set (fit_irx
        endpoint only). Shallow-copy contract: the user's Star is untouched.
        """
        if bands is None:
            bands = self._IRX_EXTRA_BANDS
        star = self.star
        names = star.filter_names
        move = np.isin(names, np.asarray(bands)) & \
            (star.used_filters == 1)
        if not move.any():
            return
        s = copy.copy(star)
        s.used_filters = star.used_filters.copy()
        s.irx_used_filters = star.irx_used_filters.copy()
        s.used_filters[move] = 0
        s.irx_used_filters[move] = 1
        s.filter_mask = np.where(s.used_filters == 1)[0]
        s.irx_filter_mask = np.where(s.irx_used_filters == 1)[0]
        self.star = s
        print(colored(
            '\t\t*** fit_irx: routed %d band(s) to the excess set '
            '(the photosphere is fit from <= %.1f um): %s ***'
            % (int(move.sum()), anchor_um, ', '.join(names[move])), 'cyan'))

    def fit_bma(self):
        """Perform the fit with different models and the average the output.

        Only works with dynesty.
        """
        if not self._grids:
            if self._bma and getattr(self, '_bma_models', None):
                raise RuntimeError(
                    'fit_bma: every requested grid was dropped by the Teff '
                    'gate or the band-coverage guard for this star (see the '
                    'notices above). Choose grids valid for this regime, or '
                    'pass an explicit temp to the Star constructor if the '
                    'gate estimate looks wrong.')
            raise RuntimeError(
                'fit_bma: no grids were loaded at initialize(). If you are '
                'using the manual flow, set `f.bma = True` BEFORE calling '
                'initialize() (the one-call endpoints fit_irx/fit_binary '
                'handle this for you).')
        if len(self.star.filter_names[self.star.filter_mask]) <= 5:
            print(colored('\t\t\tNOT ENOUGH POINTS TO MAKE THE FIT! !', 'red'))
            return

        global interpolator, _BMA_FITTER

        # Reuse compatible ``<grid>_out.pkl`` files instead of re-running
        # dynesty (unless ``refit``); only the grids in ``todo`` are fitted.
        todo = []
        for i, gr in enumerate(self._grids):
            why = None if self.refit else self._reuse_problem(gr)
            if not self.refit and why is None:
                print(f'\t\t\tREUSING EXISTING FIT : {gr}'
                      f'{getattr(self, "_reuse_note", "")}')
                continue
            if not self.refit and why != 'no previous output':
                print(f'\t\t\tREFITTING {gr} : {why}')
            todo.append(i)

        n_jobs = min(max(int(self.n_grid_jobs), 1), max(len(todo), 1))
        if n_jobs > 1:
            # Across-grid parallelism: the grids are independent fits, so run
            # several at once (one core each). Each worker writes its own
            # ``_out.pkl``, which we read back below for averaging.
            ncpu = os.cpu_count() or 1
            if n_jobs > ncpu:
                logger.warning(
                    'n_grid_jobs=%d exceeds the %d available CPU cores; '
                    'this will oversubscribe the machine.', n_jobs, ncpu)
            _BMA_FITTER = self
            print(f'\t\t\tFITTING {len(todo)} MODELS, '
                  f'{n_jobs} CONCURRENTLY')
            with Pool(n_jobs) as pool:
                for gr, err in pool.map(_bma_grid_worker, todo):
                    if err is not None:
                        dump_out = self.out_folder + '/' + gr + '_DUMP.pkl'
                        DynestyError(dump_out, gr, err).__raise__()
        else:
            for i in todo:
                intp, gr = self._interpolators[i], self._grids[i]
                interpolator = intp
                self.grid = gr
                out_file = self.out_folder + '/' + gr + '_out.pkl'
                print('\t\t\tFITTING MODEL : ' + gr)
                try:
                    self.fit_dynesty(out_file=out_file)
                except ValueError as e:
                    dump_out = self.out_folder + '/' + gr + '_DUMP.pkl'
                    pickle.dump(self.sampler.results, open(dump_out, 'wb'))
                    DynestyError(dump_out, gr, e).__raise__()
                    continue

        # Now that the fitting finished, read the outputs and average
        # the posteriors
        outs = []
        for g in self._grids:
            in_folder = f'{self.out_folder}/{g}_out.pkl'
            outs.append(in_folder)
            # with open(in_folder, 'rb') as out:
            #     outs.append(pickle.load(out))
        c = np.random.choice(self.colors)
        avgd = self.bayesian_model_average(outs, self._grids, self._norm,
                                           self.n_samples, c)
        self.save_bma(avgd)

        if self.binary:
            self._binary_model_comparison()

        elapsed_time = execution_time(self.start)
        end(self.coordinator, elapsed_time, self.out_folder,
            'Bayesian Model Averaging', self.norm)
        pass

    def _run_streams(self, grid=None):
        """One random generator per run: independent child streams of
        ``seed`` keyed on the grid name, or fresh entropy when ``seed`` is
        None."""
        if self.seed is None:
            return [np.random.default_rng() for _ in range(self.nruns)]
        key = zlib.crc32(str(grid if grid is not None else self._grid)
                         .encode())
        ss = np.random.SeedSequence(int(self.seed), spawn_key=(key,))
        return [np.random.default_rng(c) for c in ss.spawn(self.nruns)]

    def _one_nested_run(self, rstate, pool=None):
        """One dynesty run with the configured sampler; returns its results.
        ``self.sampler`` keeps the sampler (dumped by fit_bma on failure)."""
        kw = dict(bound=self._bound, sample=self._sample,
                  walks=self._rwalk_steps(), rstate=rstate)
        if pool is not None:
            kw.update(pool=pool, queue_size=self._threads)
        if self._dynamic:
            self.sampler = dynesty.DynamicNestedSampler(
                dynesty_log_like, pt_dynesty, self.ndim, **kw)
            self.sampler.run_nested(dlogz_init=self._dlogz,
                                    nlive_init=self._nlive,
                                    wt_kwargs={'pfrac': 1})
        else:
            self.sampler = dynesty.NestedSampler(
                dynesty_log_like, pt_dynesty, self.ndim,
                nlive=self._nlive, **kw)
            self.sampler.run_nested(dlogz=self._dlogz)
        return self.sampler.results

    def sampler_settings(self):
        """The sampler set-up as run, for the fit provenance."""
        return {'engine': self._engine, 'dynesty_version': dynesty.__version__,
                'nlive': self._nlive, 'dlogz': self._dlogz,
                'bound': self._bound, 'sample': self._sample,
                'walks': (self._rwalk_steps() if self._sample == 'rwalk'
                          else self.walks),
                'threads': self._threads, 'dynamic': bool(self._dynamic),
                'nruns': self.nruns, 'seed': self.seed,
                'ndim': int(getattr(self, 'ndim', 0) or 0)}

    def fit_dynesty(self, out_file=None):
        """Run dynesty ``nruns`` times and save the combined result.

        ln Z is the mean of the runs with the error of
        :func:`combine_run_evidences`; the posterior is the merged run
        (``dynesty.utils.merge_runs``). The per-run ln Z and the sampler
        settings go into the output's provenance."""
        # Set up some globals
        global mask, flux, flux_er, filts, wave
        mask = star.filter_mask
        flux = star.flux[mask]
        flux_er = star.flux_er[mask]
        filts = star.filter_names[mask]
        wave = star.wave[mask]
        streams = self._run_streams()
        runs = []
        if self._threads > 1:
            with Pool(self._threads) as executor:
                for rs in streams:
                    runs.append(self._one_nested_run(rs, pool=executor))
        else:
            for rs in streams:
                runs.append(self._one_nested_run(rs))
        run_logz = [float(r.logz[-1]) for r in runs]
        run_logzerr = [float(r.logzerr[-1]) for r in runs]
        logz, logzerr = combine_run_evidences(run_logz, run_logzerr)
        results = runs[0] if len(runs) == 1 else merge_runs(runs)
        settings = self.sampler_settings()
        settings.update(
            run_logz=run_logz, run_logzerr=run_logzerr,
            ncall=int(sum(int(np.sum(r.ncall)) for r in runs)),
            niter=int(sum(int(r.niter) for r in runs)))
        self._evidence = {'logz': logz, 'logzerr': logzerr,
                          'provenance': fit_provenance(settings)}
        if out_file is None:
            out_file = f'{self.out_folder}/{self._grid}_out.pkl'
        try:
            self.save(out_file, results=results)
        finally:
            self._evidence = None

    def _rwalk_steps(self):
        """rwalk steps per proposal: ``self.walks`` if set, else
        :func:`default_walks` of the number of free parameters."""
        if self.walks is not None:
            return int(self.walks)
        return default_walks(self.ndim)

    def save(self, out_file, results=None):
        """Save the dynesty output and relevant information.

        Saves a dictionary as a pickle file. The dictionary contains the
        following:

        lnZ: The global evidence.
        lnZerr: The global evidence error.
        posterior_samples: A dictionary containing the samples of each
                            parameter (even if it's fixed), the evidence,
                            log likelihood, the prior, and the posterior
                            for each set of sampled parameters.
        fixed: An array with the fixed parameter values.
        coordinator : An array with the status of each parameter (1 for fixed
                      0 for free)
        best_fit: The best fit is chosen to be the median of each sample.
                   It also includes the log likelihood of the best fit.
        star: The Star object containing the information of the star (name,
               magnitudes, fluxes, coordinates, etc)
        engine: The fitting engine used (Dynesty)

        Also creates a log file with the best fit parameters and 1 sigma
        error bars.

        """
        out = dict()
        logdat = '#Parameter\tmedian\tupper\tlower\t3sig_CI\n'
        log_out = self.out_folder + '/' + 'best_fit.dat'
        lnz, lnzer, posterior_samples = self.dynesty_results(results)
        # Several runs (fit_dynesty): the evidence is their mean with the
        # combined error, not the merged run's own estimate.
        ev = getattr(self, '_evidence', None)
        if ev:
            lnz, lnzer = ev['logz'], ev['logzerr']
            out['provenance'] = ev['provenance']
        else:
            out['provenance'] = fit_provenance(self.sampler_settings())

        mask = self.star.filter_mask

        # Save global evidence
        out['dynesty'] = results
        out['global_lnZ'] = lnz
        out['global_lnZerr'] = lnzer

        # Create raw samples holder

        out['posterior_samples'] = dict()
        j = 0
        k = 0  # filter counter
        for i, param in enumerate(order):
            if not self.coordinator[i]:
                samples = posterior_samples[:, j]
                if 'noise' in param:
                    filt = self.star.filter_names[mask][k]
                    flx = self.star.flux[mask][k]
                    _, samples = flux_to_mag(flx, samples, filt)
                    k += 1
                out['posterior_samples'][param] = samples
                j += 1
            else:
                out['posterior_samples'][param] = self.fixed[i]

        # Save loglike, priors and posteriors.

        out['posterior_samples']['loglike'] = np.zeros(
            posterior_samples.shape[0]
        )

        # If normalization constant was fitted, derive the radius from the
        # distance. With no distance (2-parameter source) there is no radius:
        # set it NaN so mass and luminosity follow as NaN (unmeasurable) instead
        # of crashing the code that expects a 'rad' sample.
        if use_norm:
            if star.dist != -1:
                rad = self._get_rad(
                    out['posterior_samples']['norm'], star.dist, star.dist_e
                )
            else:
                rad = np.full_like(out['posterior_samples']['norm'], np.nan)
            out['posterior_samples']['rad'] = rad

        # Create a distribution of masses.

        logg_samp = out['posterior_samples']['logg']
        rad_samp = out['posterior_samples']['rad']
        mass_samp = self._get_mass(logg_samp, rad_samp)
        out['posterior_samples']['grav_mass'] = mass_samp

        # Create a distribution of luminosities.

        teff_samp = out['posterior_samples']['teff']
        lum_samp = self._get_lum(teff_samp, rad_samp)
        out['posterior_samples']['lum'] = lum_samp

        # Create a distribution of bolometric fluxes (distance-independent).

        out['posterior_samples']['f_bol'] = self._get_fbol(
            teff_samp, self._rd_squared(out['posterior_samples'], use_norm))

        # Create a distribution of angular diameters.

        if not use_norm:
            dist_samp = out['posterior_samples']['dist']
            ad_samp = self._get_angular_diameter(rad_samp, dist_samp)
            out['posterior_samples']['AD'] = ad_samp

        for i in range(posterior_samples.shape[0]):
            theta = build_params(
                posterior_samples[i, :], flux, flux_er, filts, coordinator,
                fixed, self.norm)
            out['posterior_samples']['loglike'][i] = log_likelihood(
                theta, flux, flux_er, wave, filts, interpolator, self.norm,
                av_law, binary=self.binary, contrast=contrast)

        if self.binary:
            self._add_binary_dilution(out)

        # Best fit
        # The logic is as follows:
        # Calculate KDE for each marginalized posterior distributions
        # Find peak
        # peak is best fit.
        # do only if not bma

        if not self.bma:
            out['best_fit_averaged'] = dict()
            out['uncertainties_averaged'] = dict()
            out['confidence_interval_averaged'] = dict()
            best_theta = np.zeros(order.shape[0])

            for i, param in enumerate(order):
                if not self.coordinator[i]:
                    if 'noise' in param:
                        continue
                    samp = out['posterior_samples'][param]

                    if param == 'z':
                        logdat = out_filler(samp, logdat, param, '[Fe/H]', out)
                    elif param == 'norm':
                        logdat = out_filler(samp, logdat, param, '(R/D)^2',
                                            out, fmt='e')
                        if star.dist != 1:
                            logdat = out_filler(
                                out['posterior_samples']['rad'], logdat, 'rad',
                                'R', out
                            )
                    else:
                        logdat = out_filler(samp, logdat, param, param, out)
                else:
                    logdat = out_filler(
                        0, logdat, param, param, out, fixed=self.fixed[i]
                    )
                best_theta[i] = out['best_fit_averaged'][param]

            # Add derived mass to best fit dictionary.

            samp = out['posterior_samples']['grav_mass']
            logdat = out_filler(
                samp, logdat, 'grav_mass', 'grav_mass', out
            )

            # Add derived luminosity to best fit dictionary.

            samp = out['posterior_samples']['lum']
            logdat = out_filler(samp, logdat, 'lum', 'lum', out)

            # Add derived bolometric flux (distance-independent) to best fit.

            samp = out['posterior_samples']['f_bol']
            logdat = out_filler(samp, logdat, 'f_bol', 'f_bol', out, fmt='e')

            # Add derived angular diameter to best fit dictionary.

            if not use_norm:
                samp = out['posterior_samples']['AD']
                logdat = out_filler(samp, logdat, 'AD', 'AD', out)

            for i, param in enumerate(order):
                if not self.coordinator[i]:
                    if 'noise' not in param:
                        continue
                    samp = out['posterior_samples'][param]
                    logdat = out_filler(samp, logdat, param,
                                        param, out, fmt='f')

            # Fill in best loglike, prior and posterior.

            out['best_fit_averaged']['loglike'] = log_likelihood(
                best_theta, flux, flux_er, wave,
                filts, interpolator, self.norm, av_law,
                binary=self.binary, contrast=contrast
            )

            # Spectral type
            # Load Mamajek spt table
            mamajek_spt = np.loadtxt(
                filesdir + '/mamajek_spt.dat', dtype=str, usecols=[0])
            mamajek_temp = np.loadtxt(
                filesdir + '/mamajek_spt.dat', usecols=[1])

            # Find spt
            spt_idx = np.argmin(abs(mamajek_temp - out['best_fit_averaged']['teff']))
            spt = mamajek_spt[spt_idx]
            out['spectral_type'] = spt

        # Utilities for plotting.

        out['fit_signature'] = self._fit_signature()
        out['fixed'] = self.fixed
        out['coordinator'] = self.coordinator
        out['star'] = self.star
        out['engine'] = self._engine
        out['norm'] = self.norm
        out['model_grid'] = self.grid
        out['av_law'] = av_law
        out['binary'] = self.binary

        # Fit-health diagnostics (additive; never changes the fit). Grid axes
        # come from the interpolator the fit used (free, no reload); the
        # grid-edge check is skipped gracefully if they can't be obtained.
        grid_axes = None
        _interp = globals().get('interpolator', None)
        if _interp is not None and hasattr(_interp, 'index_columns'):
            try:
                ii = _interp.index_columns          # (logg, teff, z)
                grid_axes = {'logg': ii[0], 'teff': ii[1], 'z': ii[2]}
            except Exception:
                grid_axes = None
        out['diagnostics'] = self._fit_health(
            results, param_samples=out['posterior_samples'],
            grid_axes=grid_axes, priors=getattr(self, 'priors', None))
        out['diagnostics']['logz'] = float(lnz)
        out['diagnostics']['logzerr'] = float(lnzer)
        _runs = out['provenance'].get('sampler', {}).get('run_logz')
        if _runs is not None:
            out['diagnostics']['run_logz'] = list(_runs)
        if self.verbose:
            self._print_fit_health(out['diagnostics'], self.grid)
        else:
            for f_ in out['diagnostics']['prior_flags']:
                warnings.warn(_prior_flag_message(f_), stacklevel=2)

        if not self.bma:
            with open(log_out, 'w') as logfile:
                logfile.write(logdat)
        try:
            out['irx'] = (self._compute_irx(out, [self._grid], av_law)
                          if getattr(self, '_do_irx', False) else {})
        except Exception as e:                       # never break the save
            logger.warning('IR-excess quantification skipped: %s', e)
            out['irx'] = {}
        # Predicted observed synthetic photometry (single-grid fit): flux + mag
        # for the full band set -> read off a magnitude the star lacks. BMA does
        # this in save_bma; the per-model saves during a BMA run skip it.
        if not self.bma:
            self._write_synthetic(out, out['posterior_samples'])
        pickle.dump(out, open(out_file, 'wb'))
        pass

    def _irx_theta(self, d):
        """Pack a best-fit / posterior-sample dict into the physical theta
        vector model_grid expects, in the same order the fit used."""
        if self._norm:
            order = ['teff', 'logg', 'z', 'norm', 'Av']
        else:
            order = ['teff', 'logg', 'z', 'dist', 'rad', 'Av']
            if self.binary:
                order += ['teff2', 'logg2', 'rad2']
        return np.array([float(d[k]) for k in order])

    def _irx_primary_fill_mode(self):
        mode = getattr(self, 'irx_primary_fill', None) \
            or IRX_PRIMARY_FILL_DEFAULT
        if mode not in IRX_PRIMARY_FILLS:
            raise ValueError(f'irx_primary_fill must be one of '
                             f'{IRX_PRIMARY_FILLS}, got {mode!r}')
        return mode

    def _irx_frame(self, bf, unc):
        """Primary radius, its error and the luminosity at the catalogue
        distance: (dist, rad, rad_err, lum, scale).

        The SED fixes the angular radius R/d, not R and d. The fit samples
        both, with the parallax distance as the prior on d, and its (R, d)
        can sit anywhere along that degeneracy: far from the catalogue
        distance when the parallax is poor (a RUWE of 5.7 trebles the
        distance error of a disk-bearing Upper Scorpius M dwarf, whose fits
        return 55-80 pc against 113 pc). The excess hypotheses are evaluated
        at the catalogue distance, so R and L are moved there along the
        degeneracy, scale = d_cat / d_fit: R scale, L scale^2. Mixing the
        fitted radius with the catalogue distance instead left the re-fitted
        primary too faint by scale^2 (4.3 for that star), which the null and
        the dust could not make up and a companion as bright as the primary
        could. Without a fitted distance (normalisation mode) or a catalogue
        one, scale = 1."""
        star = self.star
        dist = getattr(star, 'dist', None)
        rad, lum = bf.get('rad'), bf.get('lum')
        rad_err = unc.get('rad') if unc else None
        scale = 1.0
        d_fit = _finite_or_none(bf.get('dist'))
        d_cat = _finite_or_none(dist)
        if (not self._norm and d_fit is not None and d_fit > 0
                and d_cat is not None and d_cat > 0):
            scale = d_cat / d_fit
            if rad is not None:
                rad = float(rad) * scale
            if lum is not None:
                lum = float(lum) * scale ** 2
            if rad_err is not None:
                try:
                    rad_err = tuple(float(x) * scale
                                    for x in np.atleast_1d(rad_err))
                except (TypeError, ValueError):
                    pass
        return dist, rad, rad_err, lum, scale

    def _irx_companion_prior_obj(self, bf, unc, lum=None):
        """The CompanionAstrometricPrior for this star, or None for the
        'legacy' companion hypothesis. ``lum`` is the system luminosity at
        the catalogue distance (``_irx_frame``; default ``bf['lum']``)."""
        mode = getattr(self, 'irx_companion_prior', None) \
            or IRX_COMPANION_PRIOR_DEFAULT
        if mode not in IRX_COMPANION_PRIORS:
            raise ValueError(f'irx_companion_prior must be one of '
                             f'{IRX_COMPANION_PRIORS}, got {mode!r}')
        if mode == 'legacy':
            return None
        star = self.star
        gmag = None
        names = [str(b) for b in getattr(star, 'filter_names', [])]
        mags = np.asarray(getattr(star, 'mags', np.full(len(names), np.nan)),
                          float)
        for i, b in enumerate(names):
            if b.startswith('Gaia') and b.endswith('_G') and i < mags.size \
                    and np.isfinite(mags[i]):
                gmag = float(mags[i])
                break
        te = unc.get('teff') if unc else None
        try:
            te = np.atleast_1d(np.asarray(te, float))
            te = te[np.isfinite(te) & (te > 0)]
            te = float(np.max(te)) if te.size else None
        except (TypeError, ValueError):
            te = None
        return CompanionAstrometricPrior(
            ruwe=getattr(star, 'ruwe', None),
            aen_sig=getattr(star, 'astrometric_excess_noise_sig', None),
            non_single_star=getattr(star, 'non_single_star', None),
            gmag=gmag, dist_pc=getattr(star, 'dist', None),
            lum_sys=(lum if lum is not None else bf.get('lum')),
            teff_sys=bf.get('teff'), teff_sys_err=te,
            settings=getattr(self, 'irx_companion_prior_settings', None))

    def _compute_irx(self, out, grids, av_law):
        """Quantify IR excess on the bands every in-play grid reaches.

        The star's IR-excess bands (``config.irx_bands``, routed out of the
        photosphere fit by ``Star``) are compared to the model predicted at the
        best fit. Reach gating follows the BMA rule: a band is *quantified* only
        if every in-play grid reaches it -- the common-reach set is the
        intersection of the grids' ``finite_bands``. Bands the star has but that
        lie beyond the common reach are recorded plot-only (model = NaN), so the
        SED can still show them.

        The model flux and its uncertainty per band are the (evidence-weighted,
        for BMA) posterior-predictive: draws pick a grid by weight and a
        posterior sample from that grid, then evaluate the model on that grid.
        Reported per band: model, model_err, observed, excess = obs - model and
        its significance sigma = excess / sqrt(obs_err^2 + model_err^2). A
        '_summary' entry lists the quantified, plot-only and >=3 sigma bands.
        """
        star = self.star
        mask = np.asarray(getattr(star, 'irx_filter_mask', []), dtype=int)
        if mask.size == 0:
            return {}
        names = np.asarray(star.filter_names)
        irx_filt = names[mask]
        irx_wave = np.asarray(star.wave)[mask]
        irx_obs = np.asarray(star.flux)[mask]
        irx_obs_e = np.asarray(star.flux_er)[mask]
        # magnitudes decide whether the empirical baseline applies (saturation);
        # without them no correction is made
        irx_mag = np.asarray(getattr(star, 'mags', np.full(len(names), np.nan)),
                             float)[mask]

        interps = {g: load_grid(g) for g in grids}
        wd = getattr(self, '_wd_host', False)
        rj_ref_band, rj_ref_wl = None, None
        if wd:
            # WD photosphere: every excess band is quantifiable via RJ
            # extrapolation. Anchor RJ on the reddest FIT band Koester reaches
            # (<= its ~3 um coverage) -- the photosphere there is already deep
            # in the Rayleigh-Jeans tail, so F_lambda ~ lambda^-4 is exact.
            common = set(str(f) for f in irx_filt)
            kg = next((i for g, i in interps.items() if g == 'koester'), None)
            if kg is not None:
                fm = np.asarray(star.filter_mask, int)
                fb = np.asarray(star.filter_names)[fm]
                fw = np.asarray(star.wave)[fm]
                # anchor RJ on the reddest FIT band Koester models RELIABLY;
                # for a hot WD even ~0.8 um is already in the RJ tail (peak <<
                # 0.3 um). Cap at 2.5 um: the Koester model spectra stop at
                # ~3 um, so band fluxes redward of that are unreliable (W2 comes
                # out ~10x high, IRAC-4.5 = 0) and must not anchor the tail.
                cand = [(float(w), str(b)) for b, w in zip(fb, fw)
                        if str(b) in kg.finite_bands
                        and np.isfinite(w) and 0.6 <= w <= 2.5]
                if cand:
                    rj_ref_wl, rj_ref_band = max(cand)
        else:
            common = set.intersection(*[grid_irx_reach(g, i)
                                        for g, i in interps.items()])

        # Posterior mixture: (grid, weight, posterior_samples) per member.
        if out.get('weights') and out.get('originals'):
            members = [(g, float(out['weights'].get(g, 0.0)),
                        out['originals'][g])
                       for g in grids if g in out['originals']]
        else:
            members = [(grids[0], 1.0, out['posterior_samples'])]
        wsum = sum(w for _, w, _ in members) or 1.0
        members = [(g, w / wsum, ps) for g, w, ps in members]

        rng = np.random.default_rng(0)
        ndraw = 256
        gpick = rng.choice(len(members), size=ndraw,
                           p=[w for _, w, _ in members])
        budget = (getattr(self, 'irx_error_budget', None)
                  or IRX_ERROR_BUDGET_DEFAULT)
        if budget not in IRX_ERROR_BUDGETS:
            raise ValueError(f'irx_error_budget must be one of '
                             f'{IRX_ERROR_BUDGETS}, got {budget!r}')
        # Per-grid predictive draws for the equal-weight model spread of the
        # non-legacy budgets; a separate stream keeps the posterior-predictive
        # draws (and so the 'legacy' numbers) unchanged.
        rng_g = np.random.default_rng(1)
        ngrid_draw = 32

        def _predict(g, ps, j, f, wv):
            """Photosphere flux of grid g at posterior sample j in band f."""
            band = np.array([f])
            wl = np.array([float(wv)])
            # fixed parameters (e.g. a pinned Av) are stored as scalars, not
            # posterior arrays -- take the scalar; index the rest by draw.
            theta = self._irx_theta(
                {k: (ps[k][j] if hasattr(ps[k], '__len__') else ps[k])
                 for k in ps})
            try:
                m = model_grid(theta, band, wl, interps[g], self._norm,
                               av_law, binary=self.binary)
                val = float(np.asarray(m).ravel()[0])
            except (KeyError, ValueError, IndexError):
                # the grid carries no column for this band (e.g. Koester
                # has none of the >3 um IR-excess bands) -> RJ below.
                val = float('nan')
            if (wd and rj_ref_band is not None
                    and (not np.isfinite(val) or float(wv) > 2.9)):
                # Band beyond Koester's ~3 um spectral reach -> RJ-extrapolate
                # the WD photosphere from the reddest reliably-modeled band.
                # Force this for ALL bands > 2.9 um even when the grid returns
                # a (finite) value: the Koester band fluxes are unreliable
                # there (W2 ~10x high, IRAC-4.5 = 0). The WD continuum is pure
                # Rayleigh-Jeans there (F_lam ~ lam^-4), so this is exact.
                mref = model_grid(theta, np.array([rj_ref_band]),
                                  np.array([rj_ref_wl]), interps[g],
                                  self._norm, av_law, binary=self.binary)
                vref = float(np.asarray(mref).ravel()[0])
                if np.isfinite(vref) and vref > 0:
                    val = vref * (rj_ref_wl / float(wv)) ** 4
            return val

        result = {}
        for f, wv, fo, fe, fmag in zip(irx_filt, irx_wave, irx_obs, irx_obs_e, irx_mag):
            f = str(f)
            if f not in common:
                result[f] = dict(wave=float(wv), obs=float(fo),
                                 obs_err=float(fe), model=float('nan'),
                                 model_err=float('nan'), excess=float('nan'),
                                 sigma=float('nan'), quantified=False)
                continue
            draws = np.empty(ndraw)
            for d in range(ndraw):
                g, _w, ps = members[gpick[d]]
                j = int(rng.integers(len(ps['teff'])))
                draws[d] = _predict(g, ps, j, f, wv)
            model = float(np.nanmean(draws))
            model_err = float(np.nanstd(draws))
            model_err_pp = model_err
            model_err_grid = 0.0
            if budget != 'legacy' and len(members) > 1:
                gmu, gvar = [], []
                for g, _w, ps in members:
                    n = len(ps['teff'])
                    jj = rng_g.integers(n, size=ngrid_draw)
                    v = np.array([_predict(g, ps, int(j), f, wv) for j in jj])
                    v = v[np.isfinite(v)]
                    gmu.append(float(np.mean(v)) if v.size else np.nan)
                    gvar.append(float(np.var(v)) if v.size else np.nan)
                var_m = _irx_model_variance(model_err ** 2, gmu, gvar,
                                            [w for _, w, _ in members], model)
                model_err = float(np.sqrt(var_m))
                gmu = np.asarray(gmu, float)
                if np.isfinite(gmu).sum() > 1:
                    model_err_grid = float(np.sqrt(np.nanmean(
                        (gmu - model) ** 2)))
            # Empirical mid-IR baseline (see _IRX_BASELINE); main-sequence
            # hosts only -- the WD photosphere is a Rayleigh-Jeans extrapolation.
            r_base, e_base = (0.0, 0.0) if wd else _irx_baseline(
                f, (out.get('best_fit_averaged') or {}).get('teff'), fmag)
            if r_base or e_base:
                model_err = float(np.hypot(model_err * (1.0 + r_base),
                                           e_base * model))
                model = model * (1.0 + r_base)
            excess = float(fo) - model
            # Absolute calibration of the survey (see _IRX_ABS_CAL): in
            # quadrature with the catalogue error ('covariant', 'independent'),
            # or the old 2% floor on it ('legacy'). The raw catalogue error omits it and can be
            # unphysically small for bright IR points.
            obs_e_eff = _irx_obs_error(f, fo, fe, budget)
            # Add the far-IR confusion noise (see _IRX_CONF_MJY): the catalogue
            # error omits the unresolved background filling a large far-IR beam,
            # so a confusion-limited point would otherwise look spuriously
            # significant and could drive a false cold (2-T) component.
            obs_e_eff = float(np.hypot(obs_e_eff,
                                       _irx_confusion_sigma(f, float(wv))))
            denom = float(np.hypot(obs_e_eff, model_err))
            sigma = excess / denom if denom > 0 else float('nan')
            result[f] = dict(wave=float(wv), obs=float(fo), obs_err=float(fe),
                             obs_err_eff=obs_e_eff, model=model,
                             model_err=model_err, excess=excess,
                             sigma=sigma, quantified=True,
                             baseline_corr=r_base,
                             model_err_pp=model_err_pp,
                             model_err_grid=model_err_grid,
                             cal_frac=_irx_cal_total(f, budget))
        q = {k: v for k, v in result.items() if v['quantified']}
        sig = sorted(k for k, v in q.items()
                     if np.isfinite(v['sigma']) and v['sigma'] >= _IRX_SIG_THRESH)
        # Aggregate deviation from the photosphere across the IR bands.
        chi2 = float(np.nansum(
            [v['sigma'] ** 2 for v in q.values() if np.isfinite(v['sigma'])]))
        # Characterize the excess by Bayesian model selection over three
        # hypotheses -- no excess (null), a debris-disk blackbody, and a cool
        # unresolved companion -- returning posterior model probabilities and
        # marginal parameter posteriors (the evidence-based analogue of BMA).
        bf = out.get('best_fit_averaged', {})
        # R and L at the catalogue distance (see _irx_frame)
        f_dist, f_rad, f_rad_err, f_lum, f_scale = self._irx_frame(
            bf, out.get('uncertainties_averaged', {}) or {})
        waves = [v['wave'] for v in q.values()]
        exc = [v['excess'] for v in q.values()]
        errs = [float(np.hypot(v.get('obs_err_eff', v['obs_err']),
                               v['model_err']))
                for v in q.values()]
        # Full covariance of the excess bands ('covariant' budget): the
        # diagonal is errs^2; instrument-level calibration correlates bands of
        # one instrument.
        exc_cov = None
        if budget == 'covariant' and q:
            exc_cov = (np.diag(np.asarray(errs, float) ** 2)
                       + _irx_cal_offdiag(list(q),
                                          [v['obs'] for v in q.values()]))
        ms = {}
        comp_prior = None
        young = compact = False
        if members:
            gname = max(members, key=lambda mm: mm[1])[0]   # highest weight
            # Cool-grid ensemble for the companion BMA: the dedicated BD grids
            # (ATMO, Sonora) plus the fit grid when it reaches the cool regime
            # (e.g. cool-extended BT-Settl). Each is evaluated at the primary's
            # [M/H]; grids that fail to load are simply skipped.
            cool = []
            fitg = interps[gname]
            if float(np.min(fitg.index_columns[1])) < 2300.0:
                cool.append((gname, fitg))
            _cg = getattr(self, 'irx_companion_grids', None)
            for _bd in (COOL_COMPANION_GRIDS if _cg is None else _cg):
                try:
                    cool.append((_bd, load_grid(_bd)))
                except Exception as _e:
                    logger.warning('cool companion grid %s unavailable: %s',
                                   _bd, _e)
            # Fit-band budget for the consistency penalty: photometric error
            # inflated by the FITTED per-band noise terms (mag-space jitter ->
            # flux via mag_to_flux, the likelihood's own convention). Raw
            # photometric errors alone over-penalize -- M-dwarf fits carry
            # several-sigma model systematics that the noise terms absorb.
            fmask = getattr(star, 'filter_mask', None)
            fkw = {}
            if fmask is not None and len(fmask):
                fn_fit = star.filter_names[fmask]
                fe_fit = np.asarray(star.flux_er[fmask], float)
                infl = np.zeros(len(fn_fit))
                for _i, _b in enumerate(fn_fit):
                    nz = bf.get(get_noise_name(_b) + '_noise',
                                bf.get('shared_noise'))
                    try:
                        infl[_i] = float(mag_to_flux(
                            float(star.mags[fmask][_i]), float(nz), _b,
                            (getattr(star, 'mag_system', None) or {}).get(
                                _b))[1])
                    except (TypeError, ValueError):
                        infl[_i] = 0.0
                fkw = dict(fit_names=fn_fit, fit_waves=star.wave[fmask],
                           fit_errs=np.sqrt(fe_fit ** 2 + infl ** 2),
                           fit_obs=np.asarray(star.flux[fmask], float))
            # Joint primary marginalisation inputs (de-bias the companion Teff2
            # on cool hosts): the primary grid, its logg, and the teff/rad
            # posterior widths let the companion path re-fit (teff1, rad1)
            # against the full SED instead of inheriting the absorbed photosphere.
            unc = out.get('uncertainties_averaged', {}) or {}
            comp_prior = self._irx_companion_prior_obj(bf, unc, lum=f_lum)
            # young host: the dust prior of a primordial disk
            young = bool(comp_prior is not None and not wd
                         and comp_prior.p_offms >= IRX_YOUNG_HOST_P)
            # compact primary: decided by the FITTED radius (the white-dwarf
            # branch fits R <= 0.05 Rsun, the main-sequence branch R >= 0.05)
            _rfit = _finite_or_none(bf.get('rad'))
            compact = bool(wd or (_rfit is not None and _rfit < 0.05))
            ms = _excess_model_selection(
                list(q), waves, exc, errs, cool,
                float(bf.get('z', 0.0)), float(bf.get('Av', 0.0)),
                f_dist, f_lum, self._norm, av_law,
                bf.get('teff'), rad_primary=f_rad,
                prim_ig=interps.get(gname), logg_primary=bf.get('logg'),
                teff_primary_err=unc.get('teff'), rad_primary_err=f_rad_err,
                exc_obs=[v['obs'] for v in q.values()], wd_host=wd,
                exc_corr=[1.0 + v.get('baseline_corr', 0.0) for v in q.values()],
                excess_cov=exc_cov, comp_prior=comp_prior,
                primary_fill=self._irx_primary_fill_mode(),
                young_host=young, compact_primary=compact, **fkw) or {}
            # Compact-primary composite demotion: a companion whose radius RAILS
            # at the substellar cap (_IRX_WD_R2_MAX) is too luminous to be a
            # brown dwarf -- it is a luminous (dM) companion (the joint-binary
            # regime) or a blend/contaminant, NOT a clean IR-excess substellar
            # companion. Relabel it 'composite' so it leaves the companion
            # sample (the WD over-call: R2 pinned at the cap). A genuine BD/L/T
            # companion (e.g. GD 1400, R2 ~ 0.08) sits well below the cap and is
            # untouched; MS primaries (cap = R1) never reach this branch.
            _rp = f_rad
            if (ms.get('excess_class') == 'companion' and compact):
                _r2 = (ms.get('companion') or {}).get('rad2')
                if (_r2 is not None and np.isfinite(float(_r2))
                        and float(_r2) >= 0.95 * _IRX_WD_R2_MAX):
                    ms = dict(ms)
                    ms['excess_class'] = 'composite'
                    ms['composite_reason'] = (
                        'companion R2 railed at the substellar cap '
                        '(%.3f Rsun): excess too luminous for a brown dwarf -- '
                        'luminous (dM) companion or blend, not a clean IR-excess '
                        'substellar companion' % float(_r2))
            # Compact-primary degeneracy gate (see _IRX_RESOLVE_UM): a WD whose
            # quantified excess ends at W2 cannot be classified disk-vs-companion
            # in broadband -- report 'unresolved' instead of a coin-flip verdict.
            if (ms.get('excess_class') in ('companion', 'disk', 'disk2',
                                           'composite')
                    and compact):
                _reddest = max((v['wave'] for v in q.values()), default=0.0)
                if float(_reddest) <= _IRX_RESOLVE_UM:
                    ms = dict(ms)
                    ms['excess_class'] = 'unresolved'
                    ms['unresolved_reason'] = (
                        'excess confined to <= W2 (reddest quantified band '
                        '%.1f um): disk vs companion is broadband-degenerate '
                        'without a W3+ band' % float(_reddest))
        # Least-squares single-temperature blackbody fit to the measured
        # excess: a diagnostic that threads the excess by construction. It is
        # NOT what is reported or drawn: IRX_SED prints and draws the posterior
        # MEDIANS of `disk` / `disk2` (`*_med`; the posterior mean is skewed
        # high by the log-uniform prior).
        disk_bb = _fit_excess_blackbody(
            waves, exc, errs, f_dist, f_lum)
        result['_summary'] = dict(
            quantified=sorted(q),
            plot_only=sorted(k for k, v in result.items()
                             if k != '_summary' and not v['quantified']),
            significant=sig,
            n_significant=len(sig),
            # Detection claim: >= 2 independent bands at >= 3 sigma. A single
            # significant band is recorded as a caution, not a detection --
            # one band is exactly what a wrong far-IR crossmatch or a noisy
            # W4 produces (GJ 1214 showed a 48x PACS-100 "excess" this way).
            # excess_class stays the evidence verdict over ALL quantified
            # bands (characterization is reported separately from detection).
            has_excess=bool(len(sig) >= 2),
            single_band_caution=(sig[0] if len(sig) == 1 else None),
            excess_chi2=chi2,
            excess_class=ms.get('excess_class'),
            p_none=ms.get('p_none'),
            p_disk=ms.get('p_disk'),
            p_companion=ms.get('p_companion'),
            lnbf_disk_companion=ms.get('lnbf_disk_companion'),
            disk=ms.get('disk'),
            disk2=ms.get('disk2'),
            p_disk2=ms.get('p_disk2'),
            disk_bb=disk_bb,
            # Explicit degradation marker: without a physical distance +
            # luminosity (norm mode) the excess is detected per band but not
            # characterizable -- say so instead of silently returning Nones.
            degraded=(None if (getattr(star, 'dist', None) and bf.get('lum'))
                      else 'no physical distance/luminosity (norm mode): '
                           'per-band significances only; disk L_dust/L_* and '
                           'companion BMA unavailable'),
            companion=ms.get('companion'),
            error_budget=budget,
            primary_fill=self._irx_primary_fill_mode(),
            # d_cat / d_fit and the primary radius and luminosity at the
            # catalogue distance, as used by every hypothesis (_irx_frame)
            distance_scale=f_scale, rad_primary=f_rad, lum_primary=f_lum,
            young_host=young, compact_primary=compact,
            companion_prior=(comp_prior.summary() if comp_prior is not None
                             else {'mode': 'legacy'}),
            common_reach_um=(float(np.nanmax([v['wave'] for v in q.values()]))
                             if q else float('nan')))
        return result

    def _synth_thetas(self, samples, n_draws=3000):
        """Posterior draws (subsampled to ``n_draws``) packed as the theta
        rows ``model_grid`` expects: (ndraws, 5|6). Deterministic."""
        use_norm = self.norm

        def _col(key):
            return np.atleast_1d(np.asarray(samples[key], dtype=float))
        cols = ['teff', 'logg', 'z', 'Av'] + (['norm'] if use_norm
                                              else ['dist', 'rad'])
        arrs = {k: _col(k) for k in cols}
        n = max(a.size for a in arrs.values())
        arrs = {k: np.broadcast_to(a, (n,)) for k, a in arrs.items()}
        if n > n_draws:
            sel = np.random.default_rng(0).choice(n, n_draws, replace=False)
        else:
            sel = np.arange(n)
        if use_norm:
            return np.column_stack([arrs['teff'], arrs['logg'], arrs['z'],
                                    arrs['norm'], arrs['Av']])[sel]
        return np.column_stack([arrs['teff'], arrs['logg'], arrs['z'],
                                arrs['dist'], arrs['rad'], arrs['Av']])[sel]

    def _synthetic_photometry(self, samples, n_draws=3000):
        """Predicted observed photometry for the FULL filter set at the fitted SED.

        Propagates the posterior (subsampled to ``n_draws``) through the forward
        model on the BT-Settl grid -- which spans every ARIADNE band -- so every
        filter gets an observed synthetic flux and magnitude with 1-sigma errors,
        distance-, radius- and extinction-scaled exactly as the fit models the
        data. The point: predict a band the star lacks (a missing G, K, W1, ...)
        from the bands it has. Bands actually used in the fit are flagged
        ``observed``; the rest are predictions. For white-dwarf / hot-subdwarf
        fits the BT-Settl photosphere is only a rough proxy (noted in the header).

        Returns ``{filter: (wave_um, flux, flux_err, mag, mag_err, observed)}``
        in ``erg s-1 cm-2 um-1`` and the band's native (Vega or AB) mag system.
        """
        from .sed_library import model_grid
        from .phot_utils import flux_to_mag, get_effective_wavelength
        use_norm = self.norm
        av_law = self._av_law
        intp = self.load_interpolator('btsettl')
        names = [str(f) for f in filter_names]
        wave = np.array([get_effective_wavelength(f) for f in names])
        thetas = self._synth_thetas(samples, n_draws)
        fl = np.array([model_grid(th, filter_names, wave, intp, use_norm, av_law)
                       for th in thetas])                 # (ndraws, nbands)
        observed = {str(b) for b in
                    self.star.filter_names[self.star.used_filters == 1]}
        photom = {}
        for j, f in enumerate(names):
            c = fl[:, j]
            c = c[np.isfinite(c) & (c > 0)]
            if c.size < 10:
                continue
            fmed = float(np.median(c))
            ferr = float(0.5 * (np.percentile(c, 84) - np.percentile(c, 16)))
            mag, mag_err = flux_to_mag(fmed, ferr, f)
            if not (np.isfinite(mag) and np.isfinite(mag_err)):
                continue
            photom[f] = (float(wave[j]), fmed, ferr, float(mag), float(mag_err),
                         f in observed)
        return photom

    def _synthetic_user_filters(self, samples, grid_photom=None, n_draws=3000):
        """Predicted photometry in ``self.synthetic_filters`` (issue #88).

        Names that are ARIADNE grid bands are read from the band-grid result
        (``grid_photom``, source ``grid``); every other filter is synthesized
        from the spectra cache's BT-Settl spectra (source ``spectra_cache``)
        and the SAME posterior draws are pushed through the same forward model.
        Returns ``({name: record}, header_note)``; records are NaN where the
        filter is not covered by the cached spectra. Never raises for a missing
        cache: it warns once with the fetch command and skips those filters.
        """
        from . import synth_phot as sp
        from . import config
        from .sed_library import model_grid
        specs = getattr(self, 'synthetic_filters', None)
        if specs is None or (hasattr(specs, '__len__') and len(specs) == 0):
            return {}, ''
        filts = sp.resolve_filters(specs)
        gridnames = {str(f) for f in filter_names}
        todo = [sf for sf in filts if sf.name not in gridnames]
        out = {}
        gp = grid_photom if grid_photom is not None else {}
        for sf in filts:
            if sf.name in gridnames:
                if sf.name in gp:
                    _, fx, fxe, _, _, _ = gp[sf.name]
                    out[sf.name] = sp.user_record(sf, fx, fxe, 'grid')
                else:
                    out[sf.name] = sp.user_record(sf, np.nan, np.nan, 'grid')
        note = 'grid bands: BT-Settl band grid'
        if todo:
            path = getattr(config, 'spectra_cache', None)
            if not path or not os.path.isfile(path):
                logger.warning(
                    'synthetic_filters: %s are not ARIADNE grid bands and need '
                    'the spectra cache, which is missing. Fetch it with: %s '
                    '(or set $ARIADNE_SPECTRA_CACHE). Those filters are '
                    'skipped.', [s.name for s in todo], sp.FETCH_CMD)
            else:
                key = (path, tuple(s.key for s in todo))
                store = self.__dict__.setdefault('_synth_cube_cache', {})
                if key not in store:
                    store[key] = sp.build_cube(path, todo)
                cube = store[key]
                names = [s.name for s in todo]
                wave = np.array([s.wave_um for s in todo])
                thetas = self._synth_thetas(samples, n_draws)
                fl = np.array([model_grid(th, names, wave, cube, self.norm,
                                          self._av_law) for th in thetas])
                for j, sf in enumerate(todo):
                    c = fl[:, j]
                    c = c[np.isfinite(c) & (c > 0)]
                    if c.size < 10:
                        out[sf.name] = sp.user_record(sf, np.nan, np.nan,
                                                      'spectra_cache')
                        continue
                    fmed = float(np.median(c))
                    ferr = float(0.5 * (np.percentile(c, 84)
                                        - np.percentile(c, 16)))
                    out[sf.name] = sp.user_record(sf, fmed, ferr,
                                                  'spectra_cache')
                note += (f'; other filters: BT-Settl spectra cache '
                         f'({os.path.basename(path)}, groups '
                         f'{"+".join(sp.CACHE_GROUPS)})')
        # keep the user's order
        order = [s.name for s in filts]
        return {n: out[n] for n in order if n in out}, note

    def _write_synthetic(self, out, samples):
        """Compute and write the synthetic photometry files; never raises."""
        try:
            synphot = self._synthetic_photometry(samples)
        except Exception as e:
            logger.warning('synthetic photometry skipped: %s', e)
            synphot = {}
        user, note = {}, ''
        try:
            user, note = self._synthetic_user_filters(samples, synphot)
        except Exception as e:
            logger.warning('user-filter synthetic photometry skipped: %s', e)
        extra = {n: r for n, r in user.items()
                 if r['source'] == 'spectra_cache' and np.isfinite(r['mag_vega'])}
        photom = dict(synphot)
        for n, r in extra.items():
            photom[n] = (r['wavelength_um'], r['flux'], r['flux_err'],
                         r['mag_vega'], r['mag_vega_err'], False)
        out['synthetic_photometry'] = photom
        out['synthetic_user_filters'] = user
        try:
            synthdat, magdat = self._synth_phot_tables(photom, user_names=extra)
            with open(f'{self.out_folder}/synthetic_fluxes.dat', 'w') as fh:
                fh.write(synthdat)
            with open(f'{self.out_folder}/synthetic_magnitudes.dat', 'w') as fh:
                fh.write(magdat)
            if user:
                from . import synth_phot as sp
                with open(f'{self.out_folder}/synthetic_user_filters.dat',
                          'w') as fh:
                    fh.write(sp.user_table(user, note))
        except Exception as e:
            logger.warning('writing synthetic photometry files failed: %s', e)

    @staticmethod
    def _synth_phot_tables(photom, user_names=()):
        """(flux_table, mag_table) strings for the synthetic-photometry files.

        ``user_names``: names of user-specified (spectra-cache) filters in
        ``photom``; their magnitudes are Vega-system (noted in the header).
        """
        flux = 'Filter\tFlux\n'
        mag = ('# Predicted observed photometry from the best-fit SED (BT-Settl '
               'grid).\n# observed=1: band used in the fit; observed=0: '
               'prediction. Mag in the band native (Vega/AB) system.\n')
        if len(user_names):
            mag += ('# User-specified filters (Fitter.synthetic_filters) from '
                    'the spectra cache: Vega mags, see '
                    'synthetic_user_filters.dat for AB.\n')
        mag += ('# Filter\twavelength_um\tmag\tmag_err\tflux_erg_cm2_s_um\t'
                'flux_err\tobserved\n')
        for f, (w, fx, fxe, mg, mge, ob) in photom.items():
            flux += f'{f}\t{fx:.6e}\n'
            mag += (f'{f}\t{w:.4f}\t{mg:.4f}\t{mge:.4f}\t{fx:.6e}\t{fxe:.6e}\t'
                    f'{int(ob)}\n')
        return flux, mag

    def save_bma(self, avgd):
        """Save BMA output and relevant information.

        Saves a dictionary as a pickle file. The dictionary contains the
        following:

        lnZ : The global evidences.
        posterior_samples : A dictionary containing the samples of each
                            parameter (even if it's fixed), the evidence,
                            log likelihood, the prior, and the posterior
                            for each set of sampled parameters.
        fixed : An array with the fixed parameter values.
        coordinator : An array with the status of each parameter (1 for fixed
                      0 for free)
        best_fit : The best fit is chosen to be the median of each sample.
                   It also includes the log likelihood of the best fit.
        star : The Star object containing the information of the star (name,
               magnitudes, fluxes, coordinates, etc)

        Also creates a log file with the best fit parameters, 1 sigma
        error bars and 3 sigma CIs.

        """
        out = dict()
        logdat_samples = '#Parameter\tmedian\tupper\tlower\t3sig_low\t3sig_up\n'
        logdat_average = '#Parameter\tmedian\tupper\tlower\t3sig_low\t3sig_up\n'
        log_out_samples = f'{self.out_folder}/best_fit_sample.dat'
        log_out_average = f'{self.out_folder}/best_fit_average.dat'
        prob_out = f'{self.out_folder}/model_probabilities.dat'

        # Save global evidence of each model.
        out['lnZ'] = avgd['evidences']

        # Save original samples.
        out['originals'] = avgd['originals']

        # Save weights.
        out['weights'] = avgd['weights']

        # Fit health of every grid and the evidence errors.
        self._carry_fit_health(out, avgd)

        # Code commit and every grid's sampler settings and per-run ln Z.
        out['provenance'] = avgd.get('provenance') or code_provenance()
        out['ariadne_commit'] = out['provenance'].get('ariadne_commit')

        # Create raw samples holder
        out['weighted_samples'] = dict()
        out['weighted_average'] = dict()
        j = 0
        for i, par in enumerate(order):
            if not self.coordinator[i]:
                out['weighted_samples'][par] = avgd['weighted_samples'][par]
                out['weighted_average'][par] = avgd['weighted_average'][par]
                j += 1
            else:
                out['weighted_samples'][par] = self.fixed[i]
                out['weighted_average'][par] = self.fixed[i]
        # Carry over the binary per-band dilution traces (not in `order`).
        for par in avgd['weighted_samples']:
            if par.startswith('dilution_'):
                out['weighted_samples'][par] = avgd['weighted_samples'][par]
                out['weighted_average'][par] = avgd['weighted_average'][par]

        # If normalization constant was fitted, derive the radius from the
        # distance; with no distance there is no radius (NaN -> mass/lum NaN).
        if use_norm:
            if star.dist != -1:
                rad_sampled = self._get_rad(
                    out['weighted_samples']['norm'], star.dist, star.dist_e
                )
                rad_averageed = self._get_rad(
                    out['weighted_average']['norm'], star.dist, star.dist_e
                )
            else:
                rad_sampled = np.full_like(
                    out['weighted_samples']['norm'], np.nan)
                rad_averageed = np.nan
            out['weighted_samples']['rad'] = rad_sampled
            out['weighted_average']['rad'] = rad_averageed

        # Create a distribution of masses

        logg_samp = out['weighted_samples']['logg']
        logg_average = out['weighted_average']['logg']
        rad_samp = out['weighted_samples']['rad']
        rad_average = out['weighted_average']['rad']
        mass_samp = self._get_mass(logg_samp, rad_samp)
        mass_average = self._get_mass(logg_average, rad_average)
        out['weighted_samples']['grav_mass'] = mass_samp
        out['weighted_average']['grav_mass'] = mass_average

        # Create a distribution of luminosities.

        teff_samp = out['weighted_samples']['teff']
        teff_average = out['weighted_average']['teff']
        lum_samp = self._get_lum(teff_samp, rad_samp)
        lum_average = self._get_lum(teff_average, rad_average)
        out['weighted_samples']['lum'] = lum_samp
        out['weighted_average']['lum'] = lum_average

        # Create a distribution of bolometric fluxes (distance-independent, so
        # it is finite even in norm mode where the luminosity is NaN).

        out['weighted_samples']['f_bol'] = self._get_fbol(
            teff_samp, self._rd_squared(out['weighted_samples'], use_norm))
        out['weighted_average']['f_bol'] = self._get_fbol(
            teff_average, self._rd_squared(out['weighted_average'], use_norm))

        # Create a distribution of angular diameters.

        if not use_norm:
            dist_samp = out['weighted_samples']['dist']
            dist_average = out['weighted_average']['dist']
            ad_samp = self._get_angular_diameter(rad_samp, dist_samp)
            ad_average = self._get_angular_diameter(rad_average, dist_average)
            out['weighted_samples']['AD'] = ad_samp
            out['weighted_average']['AD'] = ad_average

        # Best fit
        # The logic is as follows:
        # Calculate KDE for each marginalized posterior distributions
        # Find peak
        # peak is best fit.

        out['best_fit_samples'] = dict()
        out['uncertainties_samples'] = dict()
        out['confidence_interval_samples'] = dict()
        out['best_fit_averaged'] = dict()
        out['uncertainties_averaged'] = dict()
        out['confidence_interval_averaged'] = dict()
        for i, param in enumerate(order):
            if not self.coordinator[i]:
                if 'noise' in param:
                    continue
                samp = out['weighted_samples'][param]
                sampw = out['weighted_average'][param]

                if param == 'z':
                    logdat_samples = out_filler(samp, logdat_samples, param,
                                                '[Fe/H]', out, method='samples')
                    logdat_average = out_filler(sampw, logdat_average, param,
                                                '[Fe/H]', out,
                                                method='averaged')
                elif param == 'norm':
                    logdat_samples = out_filler(samp, logdat_samples, param,
                                                '(R/D)^2', out, fmt='e',
                                                method='samples')
                    logdat_average = out_filler(sampw, logdat_average, param,
                                                '(R/D)^2', out, fmt='e',
                                                method='averaged')
                    if star.dist != 1:
                        logdat_samples = out_filler(
                            out['weighted_samples']['rad'], logdat_samples,
                            'rad', 'R', out, method='samples'
                        )
                        logdat_average = out_filler(
                            out['weighted_average']['rad'], logdat_average,
                            'rad', 'R', out, method='averaged'
                        )

                else:
                    logdat_samples = out_filler(samp, logdat_samples, param,
                                                param, out, method='samples')
                    logdat_average = out_filler(sampw, logdat_average, param,
                                                param, out, method='averaged')
            else:
                logdat_samples = out_filler(
                    0, logdat_samples, param, param, out, fixed=self.fixed[i],
                    method='samples'
                )
                logdat_average = out_filler(
                    0, logdat_average, param, param, out, fixed=self.fixed[i],
                    method='averaged'
                )

        # Add derived mass to best fit dictionary.

        samp = out['weighted_samples']['grav_mass']
        sampw = out['weighted_average']['grav_mass']
        logdat_samples = out_filler(samp, logdat_samples, 'grav_mass',
                                    'grav_mass', out, method='samples')
        logdat_average = out_filler(sampw, logdat_average, 'grav_mass',
                                    'grav_mass', out, method='averaged')

        # Add derived luminosity to best fit dictionary.

        samp = out['weighted_samples']['lum']
        sampw = out['weighted_average']['lum']
        logdat_samples = out_filler(samp, logdat_samples, 'lum', 'lum', out,
                                    method='samples')
        logdat_average = out_filler(sampw, logdat_average, 'lum', 'lum', out,
                                    method='averaged')

        # Add derived bolometric flux (distance-independent) to best fit dict.

        fb_s = out['weighted_samples']['f_bol']
        fb_w = out['weighted_average']['f_bol']
        logdat_samples = out_filler(fb_s, logdat_samples, 'f_bol', 'f_bol', out,
                                    fmt='e', method='samples')
        logdat_average = out_filler(fb_w, logdat_average, 'f_bol', 'f_bol', out,
                                    fmt='e', method='averaged')

        # Add derived angular diameter to best fit dictionary.

        if not use_norm:
            samp = out['weighted_samples']['AD']
            sampw = out['weighted_average']['AD']
            logdat_samples = out_filler(samp, logdat_samples, 'AD', 'AD', out,
                                        method='samples')
            logdat_average = out_filler(sampw, logdat_average, 'AD', 'AD', out,
                                        method='averaged')

        # Add estimated age to best fit dictionary. This is done with the wider
        # sampled distribution instead of the averaged one in order to save time

        if self.estimate_age and estimate is None:
            print(colored('\t\t*** estimate_age skipped: the optional '
                          '`isochrones` dependency is not installed. ***',
                          'yellow'))
        if self.estimate_age and estimate is not None:
            age_samp, mass_samp, eep_samp = self._run_estimate_age(
                out['best_fit_samples'],
                out['uncertainties_samples'],
                c=choice(self.colors)
            )
            # Create new thingy for MIST samples. Sadly now everything done before
            # this update will be incompatible :(
            out['mist_samples'] = dict()
            out['mist_samples']['age'] = age_samp
            out['mist_samples']['iso_mass'] = mass_samp
            out['mist_samples']['eep'] = eep_samp
            logdat_samples = out_filler(age_samp, logdat_samples, 'age', 'age', out,
                                        method='samples')
            logdat_samples = out_filler(mass_samp, logdat_samples, 'iso_mass',
                                        'iso_mass', out, method='samples')
            logdat_samples = out_filler(eep_samp, logdat_samples, 'eep', 'eep', out,
                                        method='samples')
            # Ugly... but faster than doing the kde 2x times...
            age = out['best_fit_samples']['age']
            age_unc = out['uncertainties_samples']['age']
            age_ci = out['confidence_interval_samples']['age']
            iso_mass = out['best_fit_samples']['iso_mass']
            iso_mass_unc = out['uncertainties_samples']['iso_mass']
            iso_mass_ci = out['confidence_interval_samples']['iso_mass']
            eep = out['best_fit_samples']['eep']
            eep_unc = out['uncertainties_samples']['eep']
            eep_ci = out['confidence_interval_samples']['eep']
            out['best_fit_averaged']['age'] = age
            out['best_fit_averaged']['iso_mass'] = iso_mass
            out['best_fit_averaged']['eep'] = eep
            out['uncertainties_averaged']['age'] = age_unc
            out['uncertainties_averaged']['iso_mass'] = iso_mass_unc
            out['uncertainties_averaged']['eep'] = eep_unc
            out['confidence_interval_averaged']['age'] = age_ci
            out['confidence_interval_averaged']['iso_mass'] = iso_mass_ci
            out['confidence_interval_averaged']['eep'] = eep_ci
            logdat_average += f'age\t{age:.4f}\t'
            logdat_average += f'{age_unc[1]:.4f}\t{age_unc[0]:.4f}\t'
            logdat_average += f'{age_ci[0]:.4f}\t{age_ci[1]}\n'
            logdat_average += f'iso_mas\t{iso_mass:.4f}\t'
            logdat_average += f'{iso_mass_unc[1]:.4f}\t{iso_mass_unc[0]:.4f}\t'
            logdat_average += f'{iso_mass_ci[0]:.4f}\t{iso_mass_ci[1]}\n'
            logdat_average += f'eep\t{eep:.4f}\t'
            logdat_average += f'{eep_unc[1]:.4f}\t{eep_unc[0]:.4f}\t'
            logdat_average += f'{eep_ci[0]:.4f}\t{eep_ci[1]}\n'
        else:
            out['mist_samples'] = {}
        ###
        probdat = ''

        max_prob = 0
        max_prob_mod = ''
        for k in avgd['weights'].keys():
            if avgd['weights'][k] > max_prob:
                max_prob = avgd['weights'][k]
                max_prob_mod = k
            probdat += f'{k}_probability\t{avgd["weights"][k]:.4f}\n'

        # Predicted OBSERVED synthetic photometry (flux + magnitude) for the
        # full band set at the fitted SED -- lets a user read off a magnitude
        # the star lacks (a missing G, K, W1, ...). The max-probability model's
        # posterior is propagated through the forward model (distance/radius/
        # extinction-scaled) on the BT-Settl grid. synthetic_fluxes.dat now holds
        # these OBSERVED fluxes (previously surface fluxes); synthetic_magnitudes
        # .dat adds the mags. Never break the save if it fails.
        self._write_synthetic(out, avgd['originals'][max_prob_mod])

        for i, param in enumerate(order):
            if not self.coordinator[i]:
                if 'noise' not in param:
                    continue
                samp = out['weighted_samples'][param]
                sampw = out['weighted_average'][param]
                logdat_samples = out_filler(samp, logdat_samples, param, param,
                                            out, fmt='f', method='samples')
                logdat_average = out_filler(sampw, logdat_average, param, param,
                                            out, fmt='f', method='averaged')

        out['fixed'] = self.fixed
        out['coordinator'] = self.coordinator
        out['star'] = self.star
        out['norm'] = self.norm
        out['engine'] = 'Bayesian Model Averaging'
        out['av_law'] = av_law
        out['binary'] = self.binary

        # Spectral type

        # Load Mamajek spt table
        mamajek_spt, mamajek_temp = np.loadtxt(f'{filesdir}/mamajek_spt.dat',
                                               dtype=str, usecols=[0, 1],
                                               unpack=True)

        mamajek_temp = mamajek_temp.astype(float)

        # Find spt
        spt_idx = np.argmin(
            abs(mamajek_temp - out['best_fit_averaged']['teff']))
        spt = mamajek_spt[spt_idx]
        out['spectral_type'] = spt
        out_file = f'{self.out_folder}/BMA.pkl'
        with open(log_out_samples, 'w') as logfile:
            logfile.write(logdat_samples)
        with open(log_out_average, 'w') as logfile:
            logfile.write(logdat_average)
        with open(prob_out, 'w') as logfile:
            logfile.write(probdat)
        try:
            out['irx'] = (self._compute_irx(out, list(self._grids), av_law)
                          if getattr(self, '_do_irx', False) else {})
        except Exception as e:                       # never break the save
            logger.warning('IR-excess quantification skipped: %s', e)
            out['irx'] = {}
        pickle.dump(out, open(out_file, 'wb'))
        self.out = out
        # NetCDF is an optional ecosystem-interop export. Don't let an export
        # failure discard the primary BMA.pkl result that was just written.
        nc_file = f'{self.out_folder}/ariadne_result.nc'
        try:
            self.to_netcdf(nc_file)
        except Exception as e:
            logger.warning('NetCDF export skipped (%s); BMA.pkl is written.', e)

    @staticmethod
    def _carry_fit_health(out, avgd):
        """Copy the per-grid fit health and evidence errors into ``out``.

        ``out['per_model_diagnostics'][grid]`` is the dictionary returned by
        ``_fit_health`` (``prior_flags``, ``distance_mixing`` and the sampler
        diagnostics); ``out['lnZerr'][grid]`` is the error of ln Z.
        """
        out['lnZerr'] = dict(avgd.get('evidences_err') or {})
        out['per_model_diagnostics'] = dict(
            avgd.get('per_model_diagnostics') or {})

    @staticmethod
    def bayesian_model_average(outputs, grids, norm, nsamples, c='white'):
        """Perform Bayesian Model Averaging.

        Parameters
        ----------
        outputs: array_like
            An array or list of output pickle files from the individual model
            fits.
        grids: array_like
            An array or list of the model grids used to model.
        norm: bool
            Flag indicating if the normalization factor was fit for.
        nsamples: int
            The number of samples to sample from the averaged distribution.
        c: str, optional
            Termcolor color.

        """
        evidences = []
        post_samples = []
        model_posteriors = []
        # Read each grid's posterior. A grid whose fit never completed leaves no
        # ``<grid>_out.pkl``; collect those as failures instead of letting a bare
        # FileNotFoundError (an internal path) surface to the user.
        failed = []
        for o, g in zip(outputs, grids):
            try:
                with open(o, 'rb') as f:
                    model_posteriors.append(pickle.load(f))
            except (FileNotFoundError, EOFError, pickle.UnpicklingError):
                failed.append(g)
        # Nothing to average -> report what happened and how to fix it, rather
        # than crashing downstream on an empty-array reduction (the opaque
        # "zero-size array to reduction operation minimum which has no identity").
        if not model_posteriors:
            grid_list = ', '.join(map(str, grids))
            raise RuntimeError(
                f'Bayesian Model Averaging has no models to average: none of '
                f'the {len(grids)} grid(s) ({grid_list}) produced a completed '
                f'fit. Every grid was skipped or failed before writing a '
                f'result. Check the per-grid messages above, make sure the '
                f'star has enough photometry the grids can synthesise (BMA '
                f'needs ~6+ in-coverage bands), and that `Fitter.bma = True` '
                f'was set before `initialize()`.')
        if failed:
            failed_list = ', '.join(map(str, failed))
            print(colored(
                f'\t\t\tWARNING: {len(failed)} grid(s) produced no fit and are '
                f'excluded from the average: {failed_list}', 'yellow'))
        # Extract the evidences of each model.
        for o in model_posteriors:
            evidences.append(o['global_lnZ'])
            post_samples.append(o['posterior_samples'])
        # Resolve the sample count. ``n_samples`` defaults to the sentinel
        # 'max' (set in ``initialize`` when the user leaves it unset); interpret
        # it as the largest per-model posterior length. Without this, 'max'
        # reaches ``np.zeros``/``choice`` below and raises "'str' object cannot
        # be interpreted as an integer" — so a BMA run used to crash at the
        # averaging step unless n_samples was set explicitly.
        if not isinstance(nsamples, (int, np.integer)):
            nsamples = max(len(v) for o in post_samples for v in o.values()
                           if hasattr(v, '__len__'))
        # Per-model fit-health diagnostics + evidence errors (additive).
        per_model_diag = {}
        evidence_err = {}
        per_grid_prov = {}
        for o in model_posteriors:
            g = o['model_grid']
            if 'diagnostics' in o:
                per_model_diag[g] = o['diagnostics']
            evidence_err[g] = o.get('global_lnZerr', float('nan'))
            if o.get('provenance'):
                per_grid_prov[g] = o['provenance']
        # Convert evidences to weights/probabilities via a softmax of the
        # log-evidences. Shift by the MAX (not the min) so the largest exponent
        # is 0: softmax is shift-invariant, so the weights are unchanged in the
        # normal regime, but shifting by the min lets exp() overflow to inf ->
        # nan when one grid's log-evidence dominates (delta lnZ > ~709).
        evidences = np.array(evidences)
        weights = evidences - evidences.max()
        weights = [np.exp(e) / np.exp(weights).sum() for e in weights]
        weights = np.array(weights)
        # We're not averaging these
        ban = ['loglike', 'priors', 'posteriors']
        if norm:  # if normalization was used, we won't average the radius
            ban.append('rad')
        # Create an output dictionary for the averaged samples.
        out = dict()
        out['originals'] = dict()
        out['weights'] = dict()
        # Populate the dict with the probabilities and individual model
        # posteriors
        for i, o in enumerate(model_posteriors):
            out['weights'][o['model_grid']] = weights[i]
            out['originals'][o['model_grid']] = o['posterior_samples']
        out['weighted_samples'] = dict()
        out['weighted_average'] = dict()

        print(colored('\t\t*** AVERAGING POSTERIOR SAMPLES ***', c))
        for k in tqdm(post_samples[0].keys()):
            if k in ban:  # Skip things that are not main parameters.
                continue
            try:  # Skip fixed params.
                len(post_samples[0][k])
            except TypeError:
                continue
            # A normalization fit with no distance has no radius/mass/luminosity
            # (all-NaN samples); a KDE can't be built on them, so carry the NaN
            # through rather than crash.
            if np.all(np.isnan(np.asarray(post_samples[0][k], dtype=float))):
                out['weighted_samples'][k] = np.full(nsamples, np.nan)
                out['weighted_average'][k] = np.full(nsamples, np.nan)
                continue
            traces = []
            extended_weights = []
            out['weighted_samples'][k] = np.zeros(nsamples)
            out['weighted_average'][k] = np.zeros(nsamples)
            for i, o in enumerate(post_samples):
                # This is for the weighted sampling. Each grid enters the
                # mixture with its model weight whatever its chain length:
                # per-sample weight w_i / n_i (a flat w_i per sample weighted
                # each grid by w_i * n_i, favouring the longer chain).
                traces.append(o[k])
                extended_weights.append(np.full(len(o[k]),
                                                weights[i] / len(o[k])))
                # This is for the weighted averaging.
                # The weighted averaging consists of taking the weighted
                # average of the posterior samples, supersampled to maked them
                # coincide in length.
                weighted_samples = choice(o[k], nsamples) * weights[i]
                out['weighted_average'][k] += weighted_samples
            # Do the weighted sampling. For this we're going to estimate the
            # KDE of the 'master' posterior built by taking random samples
            # from each model where the number of samples is proportional
            # to the model's relative probability. This is equivalent
            # to taking the KDE of each model and then do the weighted average
            avg_kde = st.gaussian_kde(np.concatenate(traces),
                                   weights=np.concatenate(extended_weights))
            out['weighted_samples'][k] = avg_kde.resample(nsamples)[0]
        # Now we save the evidences.
        out['evidences'] = dict()
        for e, g in zip(evidences, grids):
            out['evidences'][g] = e
        out['evidences_err'] = evidence_err
        out['per_model_diagnostics'] = per_model_diag
        out['provenance'] = dict(code_provenance(), per_grid=per_grid_prov)
        # Surface per-grid fit health to the user.
        if per_model_diag:
            print(colored('\t\t*** PER-GRID FIT HEALTH ***', c))
            for g in grids:
                if g in per_model_diag:
                    Fitter._print_fit_health(per_model_diag[g], g)
        return out

    @staticmethod
    def dynesty_results(results):
        """Extract posterior samples, global evidence and its error."""
        weights = np.exp(results['logwt'] - results['logz'][-1])
        posterior_samples = resample_equal(results.samples, weights)
        lnz = results.logz[-1]
        lnzer = results.logzerr[-1]
        return lnz, lnzer, posterior_samples

    @staticmethod
    def _fit_health(results, param_samples=None, grid_axes=None,
                    edge_frac=0.02, priors=None):
        """Compute additive fit-health diagnostics for a single grid fit.

        Purely diagnostic — it never alters the fit. Returns a dict with:

        - ``logz`` / ``logzerr`` : the grid's log-evidence and its error.
        - ``eff_samples`` : Kish effective sample size of the importance
          weights (a low value flags an under-sampled / unreliable posterior).
        - ``dlogz_final`` : the last log-evidence increment (a convergence
          proxy; small means the run had stopped accumulating evidence).
        - ``edge_flags`` : a list of teff/logg/z parameters whose posterior
          median sits within ``edge_frac`` of a grid boundary, i.e. the fit is
          pegged against the edge of the model grid and the (tight) error bar
          is not trustworthy. Empty when ``grid_axes`` is unavailable.

        Parameters
        ----------
        results : dynesty results
            The sampler results object.
        param_samples : dict, optional
            ``{param_name: samples}`` (e.g. the saved ``posterior_samples``),
            used for the grid-edge check.
        grid_axes : dict, optional
            ``{'teff': arr, 'logg': arr, 'z': arr}`` of grid node values.
        edge_frac : float
            Fraction of the grid span that counts as "at the edge".
        priors : dict, optional
            The prior dict; ``prior_flags`` lists parameters whose posterior
            is truncated by a finite prior bound (see ``_prior_bound_flags``).
        """
        diag = {}
        try:
            diag['logz'] = float(results.logz[-1])
            diag['logzerr'] = float(results.logzerr[-1])
        except Exception:
            diag['logz'] = float('nan')
            diag['logzerr'] = float('nan')
        try:
            logwt = np.asarray(results['logwt'])
            w = np.exp(logwt - results.logz[-1])
            w = w / w.sum()
            diag['eff_samples'] = int(round(1.0 / np.sum(w ** 2)))
        except Exception:
            diag['eff_samples'] = None
        try:
            diag['dlogz_final'] = float(results.logz[-1] - results.logz[-2])
        except Exception:
            diag['dlogz_final'] = None

        flags = []
        if param_samples is not None and grid_axes is not None:
            for p, axis in grid_axes.items():
                s = param_samples.get(p)
                if s is None:
                    continue
                s = np.atleast_1d(np.asarray(s, dtype=float))
                if s.size < 2:          # fixed parameter, nothing to flag
                    continue
                axis = np.asarray(axis, dtype=float)
                lo, hi = float(axis.min()), float(axis.max())
                span = hi - lo
                if span <= 0:
                    continue
                med = float(np.median(s))
                if med <= lo + edge_frac * span:
                    flags.append({'param': p, 'edge': 'lower',
                                  'median': med, 'bound': lo})
                elif med >= hi - edge_frac * span:
                    flags.append({'param': p, 'edge': 'upper',
                                  'median': med, 'bound': hi})
        diag['edge_flags'] = flags
        diag['prior_flags'] = (_prior_bound_flags(param_samples, priors)
                               if param_samples is not None and priors
                               else [])
        # mixing of the sampler, from the distance posterior (_distance_mixing)
        diag['distance_mixing'] = _distance_mixing(param_samples, priors)
        return diag

    @staticmethod
    def _print_fit_health(diag, grid_name=None):
        """Print a one-line fit-health summary plus any grid-edge warnings."""
        tag = f' — {grid_name}' if grid_name else ''
        lnz = diag.get('logz', float('nan'))
        lnzerr = diag.get('logzerr', float('nan'))
        neff = diag.get('eff_samples')
        neff_s = 'n/a' if neff is None else str(neff)
        runs = diag.get('run_logz') or []
        runs_s = (f' ({len(runs)} runs, SD {np.std(runs, ddof=1):.3f})'
                  if len(runs) > 1 else '')
        print(colored(
            f'\t\t\tFit health{tag}: log Z = {lnz:.3f} +/- {lnzerr:.3f}'
            f'{runs_s} | eff. samples {neff_s}', 'cyan'))
        for f in diag.get('edge_flags', []):
            print(colored(
                f"\t\t\t  WARNING: {f['param']} posterior pegged at the "
                f"{f['edge']} grid edge (median {f['median']:.4g}, "
                f"bound {f['bound']:.4g}) — error bar may be unreliable.",
                'yellow'))
        mix = diag.get('distance_mixing') or {}
        if mix.get('mixed') is False:
            print(colored(
                '\t\t\t  WARNING: the sampler did not mix (' + mix['reason']
                + '; the likelihood depends on R/d only). Evidence and '
                'parameters are not converged: raise walks (setup[7]).',
                'yellow'))
        for f in diag.get('prior_flags', []):
            print(colored('\t\t\t  WARNING: ' + _prior_flag_message(f),
                          'yellow'))

    @staticmethod
    def _get_mass(logg, rad):
        """Calculate mass from logg and radius."""
        # Solar logg = 4.437
        # g = g_Sol * M / R**2
        mass = logg + 2 * np.log10(rad) - 4.437
        mass = 10 ** mass
        return mass

    @staticmethod
    def _get_lum(teff, rad):
        sb = sigma_sb.to(u.solLum / u.K ** 4 / u.solRad ** 2).value
        L = 4 * np.pi * rad ** 2 * sb * teff ** 4
        return L

    @staticmethod
    def _rd_squared(samples, use_norm):
        """(R/d)^2 (dimensionless) from a results dict: the fitted ``norm`` in
        norm mode, or (rad/dist)^2 in distance mode. Works on both the
        per-sample arrays and the scalar averages."""
        if use_norm:
            return np.asarray(samples['norm'], float)
        rad_cm = np.asarray(samples['rad'], float) * u.solRad.to(u.cm)
        dist_cm = np.asarray(samples['dist'], float) * u.pc.to(u.cm)
        return (rad_cm / dist_cm) ** 2

    @staticmethod
    def _get_fbol(teff, scale):
        """Bolometric flux at Earth [erg/s/cm^2] = sigma_SB * Teff^4 * (R/d)^2.

        ``scale`` is (R/d)^2. F_bol is distance-independent, so unlike the
        luminosity it is defined even without a parallax (norm mode) -- the
        direct SED observable behind the bolometric-flux / IRFM Teff. Since
        ARIADNE's model flux integrates to sigma_SB*Teff^4 by construction, this
        is the full bolometric flux (no truncated-SED tail)."""
        sb = sigma_sb.to(u.erg / u.s / u.cm ** 2 / u.K ** 4).value
        return sb * np.asarray(teff, float) ** 4 * np.asarray(scale, float)

    @staticmethod
    def _get_rad(samples, dist, dist_e):
        """Calculate radius from the normalization constant and distance."""
        norm = samples
        # Create a synthetic distribution for distance.
        # N = (R / D) ** 2
        b, a = (np.inf - dist) / dist_e, (0 - dist) / dist_e
        d = st.truncnorm(loc=dist, scale=dist_e, a=a, b=b).rvs(
            size=norm.shape[0])
        n = np.sqrt(norm)
        r = n * d  # This is in pc
        r *= u.pc.to(u.solRad)  # Transform to Solar radii
        return r

    @staticmethod
    def _get_angular_diameter(rad, dist):
        diameter = 2 * rad
        ad = (diameter / (dist * u.pc.to(u.solRad))) * u.rad.to(u.marcsec)
        return ad

    @staticmethod
    def load_interpolator(model):
        """Load a grid interpolator by name."""
        return load_grid(model)

    def _run_estimate_age(self, bf, unc, c='white'):
        """Estimate age using MIST isochrones.

        Parameters
        ----------
        bf: dict
            A dictionary with the best fit parameters.
        unc: dict
            A dictionary with the uncertainties.

        """
        print(
            colored(
                '\t\t*** ESTIMATING AGE AND MASS USING MIST ISOCHRONES ***', c
            )
        )
        params = dict()  # params for isochrones.
        for i, k in enumerate(order):
            if k == 'logg' or 'noise' in k:
                continue
            if k == 'teff':
                par = 'Teff'
            if k == 'z':
                par = 'feh'
            if k == 'dist':
                par = 'distance'
            if k == 'rad':
                par = 'radius'
            if k == 'Av':
                par = 'AV'
            if not self.coordinator[i]:
                if k != 'norm':
                    params[par] = (bf[k], max(unc[k]))
                if k == 'norm' and self.star.dist != -1:
                    params['distance'] = (self.star.dist, self.star.dist_e)
                if par == 'distance':
                    err = max(unc[k])
                    params['parallax'] = (1000 / bf[k], 1000 * err / bf[k] ** 2)
            else:
                continue

        params['mass'] = (bf['grav_mass'], max(unc['grav_mass']))
        if self.star.lum != 0 and self.star.lum_e != 0:
            params['logL'] = (np.log10(bf['lum']),
                              abs(np.log10(max(unc['lum']))))
        mags = self.star.mags[iso_mask == 1]
        mags_e = self.star.mag_errs[iso_mask == 1]
        used_bands = []
        for m, e, b in zip(mags, mags_e, iso_bands):
            if m != 0:
                params[b] = (m, e)
                used_bands.append(b)

        age_samp, mass_samp, eep_samp = estimate(
            used_bands, params, logg=False,
            out_folder=self.out_folder,
            threads=self._threads, dlogz=self.isochrone_dlogz)

        return age_samp, mass_samp, eep_samp

    def to_dict(self):
        """Return BMA results as a structured dict matching the ecosystem spec.

        Returns a dictionary with keys ``posterior``, ``observed_data``, and
        ``sample_stats``, each containing numpy arrays ready for conversion to
        ``arviz.InferenceData``.

        Raises
        ------
        RuntimeError
            If the fitter has not been run yet (``self.out`` is not populated).
        """
        if not hasattr(self, 'out') or self.out is None:
            raise RuntimeError(
                'No results available. Run the fitter before calling to_dict().'
            )
        out = self.out
        ws = out.get('weighted_samples', {})

        # Determine number of draws from any free parameter
        n_draws = None
        for v in ws.values():
            if hasattr(v, '__len__') and len(v) > 1:
                n_draws = len(v)
                break
        if n_draws is None:
            n_draws = 100_000  # fallback

        def _to_chain(arr_or_scalar):
            """Reshape to (1, n_draws) for single-chain arviz convention."""
            if hasattr(arr_or_scalar, '__len__') and len(arr_or_scalar) > 1:
                return np.array(arr_or_scalar).reshape(1, -1)
            return np.full((1, n_draws), float(arr_or_scalar))

        # Map internal names → ecosystem spec names
        param_map = {
            'teff': 'Teff',
            'logg': 'logg',
            'z': 'feh',
            'rad': 'radius',
            'lum': 'luminosity',
            'f_bol': 'bolometric_flux',
            'dist': 'distance',
            'Av': 'Av',
        }

        posterior = {}
        for internal, spec in param_map.items():
            if internal in ws:
                posterior[spec] = _to_chain(ws[internal])

        # Observed photometry
        mask = self.star.filter_mask
        observed_data = {
            'wavelength': self.star.wave[mask],  # already in micron
            'flux': self.star.flux[mask],
            'flux_err': self.star.flux_er[mask],
        }

        # Model evidence and weights
        weights = out.get('weights', {})
        lnZ = out.get('lnZ', {})

        model_names = list(weights.keys())
        weight_vals = np.array([weights[m] for m in model_names])
        lnZ_vals = np.array([lnZ.get(m, 0.0) for m in model_names])
        bma_log_evidence = float(np.sum(weight_vals * lnZ_vals))

        sample_stats = {
            'log_evidence': bma_log_evidence,
            'model_names': model_names,
            'model_weights': weight_vals,
        }

        # Per-model posteriors from originals
        originals = out.get('originals', {})
        model_posteriors = {}
        for model_name, model_samples in originals.items():
            n_model = None
            for v in model_samples.values():
                if hasattr(v, '__len__') and len(v) > 1:
                    n_model = len(v)
                    break
            if n_model is None:
                continue

            def _to_model_chain(a, nd=n_model):
                if hasattr(a, '__len__') and len(a) > 1:
                    return np.array(a).reshape(1, -1)
                return np.full((1, nd), float(a))

            mp = {}
            for internal, spec in param_map.items():
                if internal in model_samples:
                    mp[spec] = _to_model_chain(model_samples[internal])
            if 'loglike' in model_samples:
                mp['log_likelihood'] = _to_model_chain(
                    model_samples['loglike'])
            model_posteriors[model_name] = mp

        # MIST isochrone samples
        mist = out.get('mist_samples', {})
        mist_posterior = {}
        for k in ('age', 'iso_mass', 'eep'):
            if k in mist and hasattr(mist[k], '__len__') and len(mist[k]) > 1:
                mist_posterior[k] = _to_chain(mist[k])

        # Filter names and bandwidths for SED reconstruction
        observed_data['filter_names'] = np.array(
            self.star.filter_names[mask].tolist()
            if hasattr(self.star.filter_names[mask], 'tolist')
            else list(self.star.filter_names[mask])
        )
        observed_data['bandwidths'] = self.star.bandpass[mask]

        # Model SED fluxes (injected by worker from SEDPlotter)
        model_sed = {}
        if 'model_sed' in out:
            ms = out['model_sed']
            if 'model_flux' in ms:
                model_sed['model_flux'] = np.array(ms['model_flux'])

        # Summary statistics for quick display
        summary = {}
        for src_key in ('best_fit_averaged', 'uncertainties_averaged',
                        'confidence_interval_averaged'):
            if src_key in out:
                summary[src_key] = {}
                for k, v in out[src_key].items():
                    if hasattr(v, '__len__'):
                        summary[src_key][k] = np.array(
                            [float(x) for x in v])
                    else:
                        summary[src_key][k] = float(v)

        return {
            'posterior': posterior,
            'observed_data': observed_data,
            'sample_stats': sample_stats,
            'model_posteriors': model_posteriors,
            'mist_posterior': mist_posterior,
            'model_sed': model_sed,
            'summary': summary,
        }

    def to_netcdf(self, path):
        """Export the full BMA result to a portable NetCDF (``.nc``) file.

        Written with ``scipy.io`` only -- no arviz/xarray/netCDF4 dependency.
        Numeric arrays (posteriors, weighted samples, SED fluxes, evidences)
        become NetCDF variables; the nested result structure, scalars, strings
        and the IR-excess classification ride in a single JSON ``ariadne_result``
        attribute. The file round-trips losslessly through
        :meth:`Fitter.read_netcdf` and is a drop-in, version-independent
        replacement for ``BMA.pkl``.

        Parameters
        ----------
        path : str
            Output file path (e.g. ``'ariadne_result.nc'``).
        """
        out = getattr(self, 'out', None)
        if out is None:
            raise RuntimeError('No result to export; run the fit first.')
        _result_dict_to_nc(out, path)
        logger.info(f'Wrote BMA result to {path}')

    @staticmethod
    def read_netcdf(path):
        """Read a result written by :meth:`to_netcdf` back into a dict.

        Inverse of :meth:`to_netcdf`; returns the same structure that was
        pickled to ``BMA.pkl``, with the numeric arrays restored from the
        NetCDF variables.
        """
        return _result_nc_to_dict(path)


#####################
# Dynesty wrappers


# Set by fit_bma before forking the grid-parallel Pool; read by the workers.
_BMA_FITTER = None


def _bma_grid_worker(index):
    """Fit one BMA model grid single-threaded and write its ``_out.pkl``.

    Runs in a forked worker process: the star photometry, priors, coordinator
    and other module globals are inherited from the parent, so only the
    per-grid interpolator is swapped in. The fit result is delivered via the
    on-disk pickle (the parent reads it back for averaging), so nothing needs
    to be pickled back to the parent. Returns ``(grid, None)`` on success or
    ``(grid, error)`` on failure.
    """
    global interpolator
    fitter = _BMA_FITTER
    intp = fitter._interpolators[index]
    grid = fitter._grids[index]
    out_file = f'{fitter.out_folder}/{grid}_out.pkl'
    # Forked processes inherit the parent's RNG state; reseed so each grid
    # draws independently.
    np.random.seed()
    interpolator = intp
    fitter._threads = 1   # grids are the unit of parallelism; no inner Pool
    fitter._grid = grid   # used by save() for out['model_grid']
    try:
        fitter.fit_dynesty(out_file=out_file)
    except ValueError as e:
        dump_out = f'{fitter.out_folder}/{grid}_DUMP.pkl'
        pickle.dump(fitter.sampler.results, open(dump_out, 'wb'))
        return grid, e
    return grid, None


def dynesty_loglike_bma(cube, interpolator):
    """Dynesty log likelihood wrapper with an explicit grid interpolator
    (``dynesty_log_like`` reads the module-global one)."""
    theta = build_params(
        cube, flux, flux_er, filts, coordinator, fixed, use_norm
    )
    return log_likelihood(theta, flux, flux_er, wave,
                          filts, interpolator, use_norm, av_law,
                          binary=binary, contrast=contrast)


def dynesty_log_like(cube):
    """Dynesty log likelihood wrapper."""
    theta = build_params(
        cube, flux, flux_er, filts, coordinator, fixed, use_norm
    )
    return log_likelihood(theta, flux, flux_er, wave,
                          filts, interpolator, use_norm, av_law,
                          binary=binary, contrast=contrast)


def pt_dynesty(cube):
    """Dynesty prior transform."""
    return prior_transform_dynesty(cube, flux, flux_er, filts, prior_dict,
                                   coordinator, use_norm, binary=binary,
                                   shared=jitter_shared)
