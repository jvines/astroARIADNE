"""Librarian — automated photometry and astrometry retrieval.

Gaia DR4 (default; DR3 selectable with ``release="DR3"``) supplies astrometry
and photometry from the ESA TAP. Catalogue crossmatching uses the Gaia DR3
best_neighbour tables (DR4 ids are mapped through ``dr3_neighbourhood``),
with VizieR XMatch fallback when Gaia TAP is unavailable.
Uses pyphot filter names internally (ARIADNE-compatible).

Ported from astroARIADNE with cleaner declarative structure.
"""

__all__ = ["Librarian"]

import logging
import os
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import numpy.ma as ma
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.gaia import Gaia
from astroquery.mast import Catalogs
from astroquery.xmatch import XMatch
from regions import CircleSkyRegion

from . import _cds
from . import _gaia_release as _rel
from ._contamination import (
    CONTAMINATION_EXCLUDE,
    CONTAMINATION_FLAG,
    ContaminationMixin,
    xmatch_select,
)

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning, append=True)

# Local Vizier instance — never mutate the module-level singleton, which is
# shared across the whole Python process and breaks any other consumer of
# astroquery in the same interpreter.
# PER-SERVICE network timeouts. A single global limit is wrong: these services
# differ by an order of magnitude in cost. A VizieR cone search is a small
# indexed lookup; a Gaia TAP async job is a queued server-side query; an XMatch
# is a bulk upload plus crossmatch; a GaiaXPy retrieval streams
# continuous-spectrum coefficients. Sizing them all at 60 s means the HEAVY
# queries are cut first -- and a cut Gaia query falls back to VizieR XMatch,
# which uses a different catalogue set and silently changes the resulting band
# list (observed 2026-07-31 with ESA TAP at ~15 s/query: n_fit scattered 3-35
# instead of ~22, on every machine at once). Each is separately overridable so a
# degraded archive can be waited out per service.
_TIMEOUT_DEFAULT = int(os.environ.get('ARIADNE_QUERY_TIMEOUT', '60'))
_TIMEOUTS = {
    'gaia':   int(os.environ.get('ARIADNE_TIMEOUT_GAIA', '180')),
    'xmatch': int(os.environ.get('ARIADNE_TIMEOUT_XMATCH', '120')),
    'xp':     int(os.environ.get('ARIADNE_TIMEOUT_XP', '300')),
    'vizier': int(os.environ.get('ARIADNE_TIMEOUT_VIZIER', str(_TIMEOUT_DEFAULT))),
    'mast':   int(os.environ.get('ARIADNE_TIMEOUT_MAST', str(_TIMEOUT_DEFAULT))),
}

# The astroquery client-side limits must not undercut the wrapper's per-call
# budget, or the client aborts before the wrapper's timeout is reached.
# VizieR moves to a mirror when CDS is down (see _cds); xMatch gets a short
# connect timeout so a dead CDS falls through to the local crossmatch quickly.
Vizier = _cds.MirroredVizier(row_limit=-1, columns=["all"],
                             timeout=_TIMEOUTS['vizier'])


def _vizier_columns(columns):
    """A mirrored VizieR client asking for ``columns`` (non-default columns
    must be named), limited to 50 rows."""
    viz = _cds.MirroredVizier(row_limit=50, columns=columns,
                              timeout=_TIMEOUTS['vizier'])
    return viz


Gaia.TIMEOUT = _TIMEOUTS['gaia']
XMatch.TIMEOUT = _cds.connect_read(_TIMEOUTS['xmatch'])
Catalogs.TIMEOUT = _TIMEOUTS['mast']


def _xmatch(**kwargs):
    """CDS xMatch, reproduced from VizieR cone queries when xMatch is down."""
    return _cds.xmatch(client=XMatch, timeout=_TIMEOUTS['vizier'], **kwargs)


_PRIMARY_VIZIER = Vizier.VIZIER_SERVER


def _mirror_empty(res):
    """True for an empty VizieR answer given while CDS itself is down.

    Such an answer came from a mirror and does not prove absence: the CfA
    mirror answers Source=<id> on I/355/paramp with an empty table even when
    it holds the row (HD 209458 on 2026-11-11: empty every time, while a cone
    on the same table finds Rad-Flame = 1.197). Callers confirm it with the
    ESA archive. With CDS up, an empty answer still means absent.
    """
    if res is None or (len(res) and len(res[0])):
        return False
    return _cds.breaker.is_down(_PRIMARY_VIZIER)


class GaiaQueryError(RuntimeError):
    """The core Gaia (DR3 or DR4) astrometry query failed (timeout/throttle), as distinct
    from a genuinely missing source. The librarian raises this instead of
    silently returning a distanceless star -- a throttled anonymous query drops
    the parallax, which downstream looks like (and corrupts the fit as) a
    no-distance source. Retry, lower the fetch concurrency, or authenticate by
    pointing ``GAIA_CREDS`` at a credentials file.
    """


# Optional Gaia-archive authentication. Off by default (anonymous). Set the
# GAIA_CREDS env var to a credentials file -- two lines: username, password --
# and the librarian logs in once per process on the first Gaia query. An
# authenticated session has a much higher concurrent async-job limit; it matters
# only for batch/parallel fetching (a single-star fit never hits the anonymous
# limit), so this stays opt-in.
_GAIA_LOGIN_ATTEMPTED = False


def _maybe_login_gaia():
    """Authenticate to the Gaia archive once if GAIA_CREDS is set. Idempotent;
    login failures are non-fatal (falls back to anonymous access)."""
    global _GAIA_LOGIN_ATTEMPTED
    if _GAIA_LOGIN_ATTEMPTED:
        return
    _GAIA_LOGIN_ATTEMPTED = True
    creds = os.environ.get("GAIA_CREDS")
    if creds and os.path.exists(creds):
        try:
            Gaia.login(credentials_file=creds)
            logger.info("Authenticated to the Gaia archive via GAIA_CREDS")
        except Exception as e:
            logger.warning("Gaia login failed (%s); continuing anonymously", e)

# Shared executor used by _with_timeout — avoids per-call pool spawn/teardown.
_TIMEOUT_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="librarian")

# Queries that timed out or raised, process-wide. A lookup that saw any of
# them is not written to the per-source cache: a degraded answer (ESA 429, a
# mirror outage) cached under the current package hash would replay on every
# rerun as if it were the archive's real answer.
_QUERY_FAILURES = 0
_QUERY_FAILURES_LOCK = threading.Lock()


def _note_query_failure():
    global _QUERY_FAILURES
    with _QUERY_FAILURES_LOCK:
        _QUERY_FAILURES += 1

# Module-level dustmap caches. Constructing SFDQuery loads ~600 MB of FITS;
# repeating per-Star creation makes catalogue-scale runs unusable.
_DUSTMAP_CACHE: dict = {}

# Schlafly+11 SFD V-band coefficient: A_V = 2.742 * E(B-V).
_AV_PER_EBV_SFD = 2.742


# ── Data structures ──────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MagSpec:
    """One photometric band within a catalog."""

    col: str
    err_col: str
    pyphot: str
    # None -> the column holds a Vega/AB magnitude (default). 'Jy'/'mJy'/'uJy'
    # -> a flux density, converted via Librarian._add_flux (far-IR catalogs).
    flux_unit: str | None = None


@dataclass(frozen=True, slots=True)
class FluxSpec:
    """One flux-density band (Jy/mJy/uJy) within a far-IR catalog.

    Converted to a magnitude on intake via Librarian._add_flux. Carries the
    far-IR quirks: a per-band quality predicate, the IRAS percent-error
    convention, and an optional VizieR sub-table (Herschel splits one catalog
    into one table per band).
    """

    col: str
    err_col: str
    pyphot: str
    flux_unit: str = "Jy"
    err_is_percent: bool = False          # IRAS: e_Fnu_* is % relative, not Jy
    qual: Callable | None = None          # (row) -> bool, per-band quality
    table: str | None = None              # VizieR sub-table (multi-table cats)


@dataclass(frozen=True, slots=True)
class CatalogDef:
    """Declarative catalog definition."""

    vizier_id: str | None
    bands: tuple[MagSpec, ...]
    xmatch_table: str | None = None
    xmatch_id_cols: tuple[str, ...] | None = None
    qc: Callable | None = None


# ── Helpers ──────────────────────────────────────────────────────

_QUERY_TIMEOUT = _TIMEOUT_DEFAULT  # generic default (ARIADNE_QUERY_TIMEOUT)


def _timeout_for(kind):
    """Per-service timeout (see ``_TIMEOUTS``), else the generic default."""
    return _TIMEOUTS.get(kind, _QUERY_TIMEOUT)


def _with_timeout(func, *args, timeout=None, kind=None, **kwargs):
    """Run any callable with a hard timeout. Returns None on timeout or error.

    ``kind`` selects the per-service budget; an explicit ``timeout`` still wins.
    """
    from concurrent.futures import TimeoutError as FuturesTimeout

    if timeout is None:
        timeout = _timeout_for(kind)
    future = _TIMEOUT_POOL.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeout:
        logger.warning("Query timed out after %ds (%s)", timeout, kind or 'default')
        _note_query_failure()
        return None
    except Exception as e:
        logger.warning("Query failed: %s", e)
        _note_query_failure()
        return None


def _run_timed(func, timeout, kind):
    """Like ``_with_timeout`` but tells the caller how it failed.

    Returns ``(result, failure)`` with ``failure`` None on success, "timeout" on
    a timeout, else the exception raised by ``func``.
    """
    from concurrent.futures import TimeoutError as FuturesTimeout

    if timeout is None:
        timeout = _timeout_for(kind)
    future = _TIMEOUT_POOL.submit(func)
    try:
        return future.result(timeout=timeout), None
    except FuturesTimeout:
        logger.warning("Query timed out after %ds (%s)", timeout, kind or 'default')
        _note_query_failure()
        return None, "timeout"
    except Exception as e:
        logger.warning("Query failed: %s", e)
        _note_query_failure()
        return None, e


def _unreachable(failure):
    """True when a failure means the host cannot be reached (timeout, refused,
    DNS, reset), as opposed to a query the server answered with an error."""
    import requests

    if failure == "timeout":
        return True
    if isinstance(failure, requests.HTTPError):
        return False
    return isinstance(failure, (OSError, requests.ConnectionError,
                                requests.Timeout))


def _tap_query(service, query, timeout=None, kind='gaia', prefer_sync=True,
               host=None):
    """Run a TAP query with a hard timeout. Returns astropy Table or None.

    SYNC FIRST. ESA queues async TAP jobs server-side, and that queue congests
    independently of the service being healthy: measured 2026-07-31, an async
    job took 92 s while the identical sync query took 10 s and every other
    archive (VizieR 0.7-1.2 s, Simbad 0.9 s, XMatch 3.2 s) was fine. The
    librarian's per-star queries return a handful of rows, well inside Gaia's
    synchronous row cap, so the async path buys nothing and cost ~9x. Async is
    still used as the fallback, since it is the one that survives a result set
    above the sync limit.

    ``host`` names the service on ``_cds.breaker``. While it is marked down the
    call returns None at once; a timeout or connection error trips it and
    skips the async retry (async exists for a full sync queue, not for an
    unreachable host); a success resets it.
    """
    if host is not None and _cds.breaker.is_down(host):
        logger.info("%s is marked down; skipping the TAP query", host)
        _note_query_failure()      # a skipped query is a degraded lookup: don't cache it
        return None

    def _sync():
        try:
            return service.launch_job(query).get_results()
        except Exception as exc:
            if _is_rate_limit(exc):
                return _RATE_LIMITED
            raise

    def _async():
        return service.launch_job_async(query).get_results()

    def _settle(res, failure):
        if host is not None:
            if res is not None:
                _cds.breaker.reset(host)
            elif _unreachable(failure):
                _cds.breaker.trip(host, "timeout" if failure == "timeout"
                                  else type(failure).__name__)
        return res

    if prefer_sync:
        for wait in _TAP_429_BACKOFF + (None,):
            res, failure = _run_timed(_sync, timeout, kind)
            if res is not _RATE_LIMITED:
                break
            if wait is None:
                # An async launch would hit the same full queue (or, worse,
                # park another job in it); give up and let the caller fall back.
                # A full queue is the server answering, not an unreachable
                # host, so the breaker is left alone.
                logger.warning("Query failed: TAP still rate-limited (429) after "
                               "%d s of backoff", sum(_TAP_429_BACKOFF))
                _note_query_failure()
                return None
            logger.warning("TAP rate limit (429: anonymous job queue full); "
                           "retrying in %d s", wait)
            time.sleep(wait)
        if res is not None:
            return _settle(res, None)
        if host is not None and _unreachable(failure):
            return _settle(None, failure)
        logger.warning("sync TAP failed; retrying async (row cap or transient)")
    res, failure = _run_timed(_async, timeout, kind)
    return _settle(res, failure)


# The ESA archive caps anonymous users at 50 queued jobs and then answers 429 to
# sync and async alike (2026-11-13: for minutes at a time, flapping). Falling
# back at once costs the Gaia best-neighbour cross-matches (PS1, SDSS, APASS,
# SkyMapper); the queue drains within a minute or two, so wait for it.
_TAP_429_BACKOFF = (15, 30, 60, 90, 120)
_RATE_LIMITED = object()


def _is_rate_limit(exc):
    text = str(exc)
    return "429" in text or "maximum number of jobs" in text


# ── ESA Gaia archive fallback ───────────────────────────────────
# The Gaia DR3 source row, FLAME parameters and Bailer-Jones distance come from
# VizieR (CDS). When a VizieR query fails the same rows are read from the ESA
# Gaia archive and renamed to the VizieR spellings the parsers expect.

# Gaia DR3 photometric zero-point uncertainties (Riello+21). VizieR's
# I/355/gaiadr3 e_Gmag/e_BPmag/e_RPmag add these in quadrature to the flux
# term, so the fallback does the same.
# The ESA Gaia archive host, tracked on the CDS breaker like the CDS hosts so a
# dead archive costs one timeout per CDS_DOWN_SECONDS, not one per query.
_ESA_HOST = "gea.esac.esa.int"

_GAIA_ZP_ERR = {"G": 0.0027553202, "BP": 0.0027901700, "RP": 0.0037793818}


def _esa_first_row(adql):
    """First row of an ESA Gaia archive query as a dict.

    Returns None when the query failed (``_tap_query`` already tried sync, then
    async, unless the archive is marked down on ``_cds.breaker``) and {} when
    it returned no rows. Masked cells become None, as
    ``_col`` returns for a masked VizieR cell.
    """
    _maybe_login_gaia()
    res = _tap_query(Gaia, adql, host=_ESA_HOST)
    if res is None:
        return None
    if len(res) == 0:
        return {}
    row = res[0]
    return {c.lower(): (None if ma.is_masked(row[c]) else row[c])
            for c in res.colnames}


def _gaia_mag_err(flux_over_error, zp_err):
    """VizieR-style Gaia magnitude error from a flux_over_error value."""
    if flux_over_error is None or not np.isfinite(flux_over_error) \
            or flux_over_error <= 0:
        return None
    return float(np.hypot(2.5 / np.log(10) / flux_over_error, zp_err))


def _vizier_gaia_main(g, release="DR3"):
    """gaia_source row -> I/355/gaiadr3 column names.

    DR4 rows get the v3.5 photometric offsets (``_gaia_release.DR4_PHOT_OFFSET``)
    and carry ``tentative_parallax_bias`` / ``astrometry_origin`` through. The
    zero-point uncertainty terms below are DR3's (Riello+21); DR4 publishes
    none, so they stay as the error floor. The DR3-only photometric
    corrections (G < 8 saturation, 2/6-parameter G) are not applied by the
    librarian for either release, and are not defined for DR4.
    """
    out = {
        "Source": g.get("source_id"),
        "RA_ICRS": g.get("ra"), "DE_ICRS": g.get("dec"),
        "pmRA": g.get("pmra"), "pmDE": g.get("pmdec"),
        "Plx": g.get("parallax"), "e_Plx": g.get("parallax_error"),
        "RUWE": g.get("ruwe"),
    }
    for band, col in (("G", "g"), ("BP", "bp"), ("RP", "rp")):
        mag = g.get(f"phot_{col}_mean_mag")
        if release == "DR4" and mag is not None:
            mag = _rel.dr4_mag(band, mag)
        out[f"{band}mag"] = mag
        out[f"e_{band}mag"] = _gaia_mag_err(
            g.get(f"phot_{col}_mean_flux_over_error"), _GAIA_ZP_ERR[band])
    if release == "DR4":
        out["tentative_parallax_bias"] = g.get("tentative_parallax_bias")
        out["astrometry_origin"] = g.get("astrometry_origin")
        out["ref_epoch"] = g.get("ref_epoch")
    return out


def _vizier_gaia_flame(ap):
    """astrophysical_parameters / ap_xp row -> I/355/paramp FLAME names."""
    out = {}
    for name, col in (("Rad", "radius_flame"), ("Lum", "lum_flame"),
                      ("Mass", "mass_flame"), ("Age", "age_flame")):
        out[f"{name}-Flame"] = ap.get(col)
        out[f"b_{name}-Flame"] = ap.get(f"{col}_lower")
        out[f"B_{name}-Flame"] = ap.get(f"{col}_upper")
    return out


def _vizier_bailer_jones(d):
    """external.gaiaedr3_distance row -> I/352/gedr3dis names."""
    return {"rgeo": d.get("r_med_geo"), "b_rgeo": d.get("r_lo_geo"),
            "B_rgeo": d.get("r_hi_geo")}


def _esa_gaia_main(source_id, release="DR3"):
    """Gaia source row from ESA, VizieR-named. None on failure, {} if absent."""
    if release == "DR4":
        g = _esa_first_row(_rel.dr4_main_adql(source_id))
    else:
        g = _esa_first_row(
            "SELECT source_id, ra, dec, pmra, pmdec, parallax, parallax_error, "
            "ruwe, phot_g_mean_mag, phot_g_mean_flux_over_error, "
            "phot_bp_mean_mag, phot_bp_mean_flux_over_error, "
            "phot_rp_mean_mag, phot_rp_mean_flux_over_error "
            f"FROM gaiadr3.gaia_source WHERE source_id = {int(source_id)}")
    return _vizier_gaia_main(g, release) if g else g


def _esa_gaia_flame(source_id, release="DR3"):
    """FLAME row from ESA, VizieR-named. None on failure, {} if absent."""
    if release == "DR4":
        ap = _esa_first_row(_rel.dr4_flame_adql(source_id))
    else:
        cols = ", ".join(f"{c}, {c}_lower, {c}_upper" for c in
                         ("radius_flame", "lum_flame", "mass_flame",
                          "age_flame"))
        ap = _esa_first_row(
            f"SELECT {cols} FROM gaiadr3.astrophysical_parameters "
            f"WHERE source_id = {int(source_id)}")
    return _vizier_gaia_flame(ap) if ap else ap


def _esa_dr3_neighbourhood(adql):
    """Rows of a ``gaiadr4.dr3_neighbourhood`` query as dicts (all rows).

    None when the archive failed, [] when no row matched.
    """
    _maybe_login_gaia()
    res = _tap_query(Gaia, adql, host=_ESA_HOST)
    if res is None:
        return None
    return [{c.lower(): (None if ma.is_masked(r[c]) else r[c])
             for c in res.colnames} for r in res]


def dr3_id_for_dr4(dr4_id):
    """DR3 source_id of a DR4 source (``_gaia_release.select_dr3_id`` rule).

    None when there is no DR3 counterpart (warns) or the archive failed.
    """
    rows = _esa_dr3_neighbourhood(_rel.dr3_of_dr4_adql(dr4_id))
    if rows is None:
        logger.warning("dr3_neighbourhood query for Gaia DR4 %s failed; "
                       "DR3-keyed lookups are skipped", dr4_id)
        _note_query_failure()
        return None
    sid = _rel.select_dr3_id(rows, dr4_id)
    if sid is None:
        logger.warning("Gaia DR4 %s has no DR3 counterpart in "
                       "dr3_neighbourhood; DR3-keyed lookups (cross-matches, "
                       "Bailer-Jones, spectroscopic catalogues) are skipped",
                       dr4_id)
    return sid


def dr4_id_for_dr3(dr3_id):
    """DR4 source_id of a DR3 source, by the same rule. None if unmapped."""
    rows = _esa_dr3_neighbourhood(_rel.dr4_of_dr3_adql(dr3_id))
    if rows is None:
        logger.warning("dr3_neighbourhood query for Gaia DR3 %s failed", dr3_id)
        _note_query_failure()
        return None
    sid = _rel.select_dr4_id(rows, dr3_id)
    if sid is None:
        logger.warning("Gaia DR3 %s has no DR4 counterpart in "
                       "dr3_neighbourhood", dr3_id)
    return sid


def _esa_bailer_jones(source_id):
    """Bailer-Jones EDR3 distance row from ESA, VizieR-named."""
    d = _esa_first_row(
        "SELECT r_med_geo, r_lo_geo, r_hi_geo FROM external.gaiaedr3_distance "
        f"WHERE source_id = {int(source_id)}")
    return _vizier_bailer_jones(d) if d else d


def _nearest_source_id(tbl, coord):
    """source_id of the row nearest ``coord``, None for an empty table.

    A VizieR cone is not ordered by separation (11 DR3 sources lie within 15
    arcsec of TOI-1047 and the target is the only bright one), so the nearest
    row is picked explicitly: by the ``_r`` column when present, else from the
    RA_ICRS/DE_ICRS positions.
    """
    if tbl is None or len(tbl) == 0:
        return None
    if "_r" in tbl.colnames:
        sep = np.ma.filled(ma.asarray(tbl["_r"], dtype=float), np.inf)
    else:
        pos = SkyCoord(np.asarray(tbl["RA_ICRS"], dtype=float) * u.deg,
                       np.asarray(tbl["DE_ICRS"], dtype=float) * u.deg)
        sep = coord.separation(pos).deg
    return int(tbl["Source"][int(np.argmin(sep))])


def _resolve_gaia_source(ra, dec, radius, release="DR3"):
    """Nearest Gaia source_id of ``release`` to (ra, dec) [deg] within ``radius``.

    The single resolver every caller shares. For DR3, VizieR
    (``I/355/gaiadr3``, which honours the CDS mirrors and breaker) is asked
    first, as every other Gaia read does; the ESA archive answers only when
    VizieR failed or gave an answer that cannot be trusted (an empty one from
    a mirror while CDS is down). DR4 has no VizieR catalogue yet: the ESA
    archive (``gaiadr4.gaia_source``) is the only route. Returns None when the
    position has no Gaia source. Raises ``GaiaQueryError`` when every service
    failed, so "service down" is never mistaken for "no source here".
    """
    if release == "DR4":
        radius_deg = float(radius.to(u.deg).value)
        row = _esa_first_row(_rel.cone_resolve_adql(ra, dec, radius_deg, "DR4"))
        if row is None:
            raise GaiaQueryError(
                f"Gaia DR4 source resolution at ({ra:.6f}, {dec:.6f}) failed "
                "on the ESA archive (service down or throttled), not an empty "
                "field. Retry later or set GAIA_CREDS.")
        if not row:
            logger.warning("No Gaia DR4 source within search radius")
            return None
        sid = int(row["source_id"])
        logger.info("Resolved Gaia DR4 ID: %d (ESA)", sid)
        return sid
    coord = SkyCoord(ra * u.deg, dec * u.deg)
    cats = _with_timeout(
        Vizier.query_region, coord, radius=radius, catalog="I/355/gaiadr3",
    )
    if cats is not None and not _mirror_empty(cats):
        if len(cats) and len(cats[0]):
            sid = _nearest_source_id(cats[0], coord)
            logger.info("Resolved Gaia DR3 ID: %s (VizieR)", sid)
            return sid
        logger.warning("No Gaia DR3 source within search radius")
        return None

    logger.warning("VizieR Gaia DR3 cone %s; trying the ESA archive",
                   "failed" if cats is None else "was empty on a mirror")
    radius_deg = float(radius.to(u.deg).value)
    row = _esa_first_row(
        "SELECT TOP 1 source_id, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) "
        "AS ang_sep FROM gaiadr3.gaia_source "
        "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) "
        "ORDER BY ang_sep ASC")
    if row is None:
        raise GaiaQueryError(
            f"Gaia DR3 source resolution at ({ra:.6f}, {dec:.6f}) failed on "
            "both VizieR and the ESA archive (service down or throttled), not "
            "an empty field. Retry later or set CDS_VIZIER_MIRRORS / "
            "GAIA_CREDS.")
    if not row:
        logger.warning("No Gaia DR3 source within search radius")
        return None
    sid = int(row["source_id"])
    logger.info("Resolved Gaia DR3 ID: %d (ESA)", sid)
    return sid


from ._qc import (
    _akari_qual,
    _col,
    _iras_qual,
    _qc_2mass_band,
    _qc_galex_band,
    _qc_hppsc,
    _qc_hspsc,
    _qc_mag,
    _qc_ps1,
    _qc_sdss,
    _qc_skymapper,
    _qc_wise_band,
    _qc_wise_blend,
    _qc_wise_extended,
)


# ── Band index maps ─────────────────────────────────────────────

_2MASS_BAND_IDX = {"2MASS_J": 0, "2MASS_H": 1, "2MASS_Ks": 2}
# W3/W4 index into the same AllWISE ph_qual string (qph) as W1/W2. They feed
# IR-excess (config.irx_bands), not the photosphere fit, so they are routed to
# the star's irx set downstream rather than constraining Teff/radius.
_WISE_BAND_IDX = {"WISE_RSR_W1": 0, "WISE_RSR_W2": 1,
                  "WISE_RSR_W3": 2, "WISE_RSR_W4": 3}

# Mean observation epochs (decimal year) for the positionally-fetched IR
# catalogs. Used to proper-motion-propagate the Gaia position before a cone-
# search fallback, so high-PM stars (whose catalog-epoch positions sit many
# arcsec from J2016) are still recovered. AllWISE: mission mean (MJD ~55400 =
# 2010.56). 2MASS: survey mean (~1999.3). Pan-STARRS1 3pi: 2009.5-2014.5
# (mean-epoch positions). SDSS imaging: 1998.5-2009.5.
_CATALOG_EPOCH = {"2MASS": 1999.3, "Wise": 2010.56, "CatWISE": 2015.4,
                  "AKARI_IRC": 2006.5, "AKARI_FIS": 2006.5, "IRAS": 1983.5,
                  "HPPSC": 2011.0, "HSPSC": 2011.0,
                  "Pan-STARRS": 2012.0, "SDSS": 2004.0}

# Half-width (yr) of each survey's observing window around _CATALOG_EPOCH.
# Every source was observed on its own date, so a star moving |PM| can sit up
# to |PM| x half-span from the mean-epoch position: 2MASS 02025226+0542205
# moves 2.43"/yr, was observed 2000.67, and lies 3.4" from its 1999.3
# position -- outside the 3" cone. When the Gaia crossmatch ID is known the
# cone fallback widens by this much and then accepts only the ID match.
_CATALOG_EPOCH_HALFSPAN = {"2MASS": 2.0, "Wise": 0.6, "Pan-STARRS": 2.5,
                           "SDSS": 5.5}
_MAX_PM_CONE = 60.0 * u.arcsec


# ── Catalog registry ────────────────────────────────────────────

_CATALOGS = {
    "Gaia": CatalogDef(
        vizier_id="I/355/gaiadr3",
        bands=(
            MagSpec("Gmag", "e_Gmag", "Gaia_G"),
            MagSpec("BPmag", "e_BPmag", "Gaia_BP"),
            MagSpec("RPmag", "e_RPmag", "Gaia_RP"),
        ),
    ),
    "2MASS": CatalogDef(
        vizier_id="II/246/out",
        bands=(
            MagSpec("Jmag", "e_Jmag", "2MASS_J"),
            MagSpec("Hmag", "e_Hmag", "2MASS_H"),
            MagSpec("Kmag", "e_Kmag", "2MASS_Ks"),
        ),
        xmatch_table="tmass_psc_xsc",
        xmatch_id_cols=("2MASS", "_2MASS", "_2M"),
    ),
    "Wise": CatalogDef(
        vizier_id="II/328/allwise",
        bands=(
            MagSpec("W1mag", "e_W1mag", "WISE_RSR_W1"),
            MagSpec("W2mag", "e_W2mag", "WISE_RSR_W2"),
            # W3 (12 um) / W4 (22 um): all-sky IR-excess bands. Vega mags like
            # W1/W2 (reuse the existing mag->flux path); QC via the same qph
            # string (W3=idx 2, W4=idx 3). Routed to the star's irx set.
            MagSpec("W3mag", "e_W3mag", "WISE_RSR_W3"),
            MagSpec("W4mag", "e_W4mag", "WISE_RSR_W4"),
        ),
        xmatch_table="allwise",
        xmatch_id_cols=("AllWISE",),
    ),
    "Pan-STARRS": CatalogDef(
        vizier_id="II/349/ps1",
        bands=(
            MagSpec("gmag", "e_gmag", "PS1_g"),
            MagSpec("rmag", "e_rmag", "PS1_r"),
            MagSpec("imag", "e_imag", "PS1_i"),
            MagSpec("zmag", "e_zmag", "PS1_z"),
            MagSpec("ymag", "e_ymag", "PS1_y"),
        ),
        xmatch_table="panstarrs1",
        xmatch_id_cols=("objID",),
        qc=_qc_ps1,
    ),
    "SDSS": CatalogDef(
        vizier_id="V/147/sdss12",
        bands=(
            MagSpec("umag", "e_umag", "SDSS_u"),
            MagSpec("gmag", "e_gmag", "SDSS_g"),
            MagSpec("rmag", "e_rmag", "SDSS_r"),
            MagSpec("imag", "e_imag", "SDSS_i"),
            MagSpec("zmag", "e_zmag", "SDSS_z"),
        ),
        xmatch_table="sdssdr13",
        xmatch_id_cols=("objID",),
        qc=_qc_sdss,
    ),
    "TYCHO2": CatalogDef(
        vizier_id="I/259/tyc2",
        bands=(
            MagSpec("BTmag", "e_BTmag", "TYCHO_B_MvB"),
            MagSpec("VTmag", "e_VTmag", "TYCHO_V_MvB"),
        ),
        xmatch_table="tycho2tdsc_merge",
    ),
    "APASS": CatalogDef(
        vizier_id=None,
        bands=(
            MagSpec("vmag", "e_vmag", "GROUND_JOHNSON_V"),
            MagSpec("bmag", "e_bmag", "GROUND_JOHNSON_B"),
            MagSpec("g_mag", "e_g_mag", "SDSS_g"),
            MagSpec("r_mag", "e_r_mag", "SDSS_r"),
            MagSpec("i_mag", "e_i_mag", "SDSS_i"),
        ),
        xmatch_table="apassdr9",
    ),
    "SkyMapper": CatalogDef(
        vizier_id=None,
        bands=(
            MagSpec("u_psf", "e_u_psf", "SkyMapper_u"),
            MagSpec("v_psf", "e_v_psf", "SkyMapper_v"),
            MagSpec("g_psf", "e_g_psf", "SkyMapper_g"),
            MagSpec("r_psf", "e_r_psf", "SkyMapper_r"),
            MagSpec("i_psf", "e_i_psf", "SkyMapper_i"),
            MagSpec("z_psf", "e_z_psf", "SkyMapper_z"),
        ),
        xmatch_table="skymapperdr2",
        xmatch_id_cols=("ObjectId", "object_id"),
        qc=_qc_skymapper,
    ),
    "TESS": CatalogDef(
        vizier_id=None,
        bands=(MagSpec("Tmag", "e_Tmag", "TESS"),),
    ),
    "GALEX": CatalogDef(
        vizier_id="II/312/ais",
        bands=(
            MagSpec("FUV", "e_FUV", "GALEX_FUV"),
            MagSpec("NUV", "e_NUV", "GALEX_NUV"),
        ),
    ),
    "GLIMPSE": CatalogDef(
        vizier_id="II/293/glimpse",
        bands=(
            MagSpec("_3.6mag", "e_3.6mag", "SPITZER_IRAC_36"),
            MagSpec("_4.5mag", "e_4.5mag", "SPITZER_IRAC_45"),
        ),
        xmatch_id_cols=("2MASS", "_2MASS", "_2M", "Designation"),
    ),
}

# Standard catalogs: VizieR cone search + crossmatched ID match
_STANDARD_CATALOGS = ("2MASS", "Wise", "Pan-STARRS", "SDSS", "TYCHO2", "GLIMPSE")

# VizieR XMatch fallback config: catalog_name -> (vizier_cat, id_cols)
_XMATCH_CONFIG = {
    "2MASS": ("vizier:II/246/out", ("2MASS", "_2MASS", "_2M")),
    "Wise": ("vizier:II/328/allwise", ("AllWISE",)),
    "Pan-STARRS": ("vizier:II/349/ps1", ("objID",)),
    "SDSS": ("vizier:V/147/sdss12", ("objID",)),
    "TYCHO2": ("vizier:I/259/tyc2", None),
    "APASS": ("vizier:II/336/apass9", None),
}

# Catalogs only available via VizieR cone search (not XMatch)
_CONE_ONLY_FALLBACK = {
    "RAVE": ("III/283/madera", ("ObsID",)),
    "SkyMapper": ("II/379", ("ObjectId", "object_id")),
}

# Far-IR Jy/mJy-native catalogs. Fetched positionally (no Gaia best_neighbour)
# via _fetch_flux_catalog, PM-propagated to each catalog's epoch (see
# _CATALOG_EPOCH -- IRAS is 1983.5, so the offset is large for high-PM stars).
# All bands are IR-excess bands (config.irx_bands): evaluated post-fit, never
# constraining Teff/radius. Value = (CatalogDef, cone radius arcsec, max
# accepted match separation arcsec). The radius tracks the beam: tiny for
# AKARI IRC, ~1.5' for IRAS' big far-IR beam. max_sep tracks the catalog's
# positional accuracy (+margin): a nearest-row match farther out is a field
# source, not the star -- accepting it injects a fake IR excess (a
# 48x-photosphere PACS 100 um "detection" of GJ 1214 motivated the cut).
# AKARI FIS bands ARE wired (config + grids); Spitzer SEIP has its own
# IRSA-TAP fetcher (_fetch_spitzer).
_FAR_IR_CATALOGS = {
    "AKARI_IRC": (CatalogDef(
        vizier_id="II/297/irc",
        bands=(
            FluxSpec("S09", "e_S09", "AKARI_IRC_S9W", "Jy",
                     qual=_akari_qual("q_S09")),
            FluxSpec("S18", "e_S18", "AKARI_IRC_L18W", "Jy",
                     qual=_akari_qual("q_S18")),
        )), 6.0, 3.0),
    "AKARI_FIS": (CatalogDef(
        vizier_id="II/298/fis",
        bands=(
            FluxSpec("S65", "e_S65", "AKARI_FIS_N60", "Jy",
                     qual=_akari_qual("q_S65")),
            FluxSpec("S90", "e_S90", "AKARI_FIS_WIDE_S", "Jy",
                     qual=_akari_qual("q_S90")),
            FluxSpec("S140", "e_S140", "AKARI_FIS_WIDE_L", "Jy",
                     qual=_akari_qual("q_S140")),
            FluxSpec("S160", "e_S160", "AKARI_FIS_N160", "Jy",
                     qual=_akari_qual("q_S160")),
        )), 40.0, 12.0),
    "IRAS": (CatalogDef(
        vizier_id="II/125/main",
        bands=(
            FluxSpec("Fnu_12", "e_Fnu_12", "IRAS_12", "Jy",
                     err_is_percent=True, qual=_iras_qual("q_Fnu_12")),
            FluxSpec("Fnu_25", "e_Fnu_25", "IRAS_25", "Jy",
                     err_is_percent=True, qual=_iras_qual("q_Fnu_25")),
            FluxSpec("Fnu_60", "e_Fnu_60", "IRAS_60", "Jy",
                     err_is_percent=True, qual=_iras_qual("q_Fnu_60")),
            FluxSpec("Fnu_100", "e_Fnu_100", "IRAS_100", "Jy",
                     err_is_percent=True, qual=_iras_qual("q_Fnu_100")),
        )), 90.0, 45.0),
    "HPPSC": (CatalogDef(
        vizier_id="VIII/106",
        bands=(
            FluxSpec("Flux", "snrnoise", "HERSCHEL_PACS_BLUE", "mJy",
                     qual=_qc_hppsc, table="VIII/106/hppsc070"),
            FluxSpec("Flux", "snrnoise", "HERSCHEL_PACS_GREEN", "mJy",
                     qual=_qc_hppsc, table="VIII/106/hppsc100"),
            FluxSpec("Flux", "snrnoise", "HERSCHEL_PACS_RED", "mJy",
                     qual=_qc_hppsc, table="VIII/106/hppsc160"),
        )), 12.0, 5.0),
    "HSPSC": (CatalogDef(
        vizier_id="VIII/112",
        bands=(
            FluxSpec("F250", "s_F250", "HERSCHEL_SPIRE_PSW", "mJy",
                     qual=_qc_hspsc, table="VIII/112/spsc250"),
            FluxSpec("F350", "s_F350", "HERSCHEL_SPIRE_PMW", "mJy",
                     qual=_qc_hspsc, table="VIII/112/spsc350"),
            FluxSpec("F500", "s_F500", "HERSCHEL_SPIRE_PLW", "mJy",
                     qual=_qc_hspsc, table="VIII/112/spsc500"),
        )), 25.0, 10.0),
}

# ── Constants ────────────────────────────────────────────────────

_PLX_ZEROPOINT = 0.037  # Lindegren+21 parallax zero-point (mas); DR3 only
# Systematic floor (mas), added in quadrature to both releases (DR4 publishes
# no systematic floor of its own).
_PLX_SYS_ERR = 0.02
# RUWE (Renormalised Unit Weight Error) above which the Gaia single-star
# astrometric solution is considered a poor fit -- the community-standard
# unresolved-binary / perturbed-astrometry flag (Lindegren 2018). Above it the
# parallax (and the SED distance/radius derived from it) is unreliable.
_RUWE_BINARITY_THRESH = 1.4


# ── Librarian ────────────────────────────────────────────────────


# LAMOST DR11 LRS stellar parameters for A, F, G and K stars.
_LAMOST_TABLE = "V/162/dr11sl"


class Librarian(ContaminationMixin):
    """Automated photometry and astrometry retrieval for isochrone fitting.

    Uses Gaia DR3 best_neighbour tables for catalog crossmatching,
    with VizieR XMatch fallback when Gaia TAP is unavailable.

    Parameters
    ----------
    ra, dec : float
        Right ascension and declination in degrees.
    gaia_id : int, optional
        Gaia source_id of ``release`` (skips cone search if provided).
    release : {"DR4", "DR3"}
        Gaia data release (default "DR4"). DR4 is read from the ESA TAP only
        (parallax corrected with the archive's ``tentative_parallax_bias``,
        photometry moved to the v3.5 system); DR3 keeps the VizieR/Lindegren+21
        path. Crossmatches, Bailer-Jones distances and spectroscopic
        catalogues are keyed on the DR3 id, which DR4 maps through
        ``gaiadr4.dr3_neighbourhood``.
    gaia_id_release : {"DR3", "DR4"}, optional
        Release ``gaia_id`` belongs to when it differs from ``release`` (a DR3
        id with ``release="DR4"`` is mapped through ``dr3_neighbourhood``).
    radius : float
        Search radius in arcseconds (default 3).
    ignore : sequence of str
        Catalog names to skip (e.g. ["SDSS", "APASS"]).
    verbose : bool
        Print retrieval summary.
    contamination_qc : bool
        Gaia-based blend QC (issue #55): drop the 2MASS/AllWISE bands when
        their Gaia best-neighbour match is shared with other Gaia sources
        (``number_of_mates > 0``), and estimate per band the flux leaked by
        unresolved Gaia neighbours inside the catalogue PSF (for SPHEREx,
        inside our own 3-px extraction aperture). ``False`` switches the
        checks off.
    contamination_flag, contamination_exclude : float
        Fractional contaminating flux c above which a band is flagged /
        removed from the fit (defaults 0.01 / 0.05; see ``_contamination``).
    """

    # Class-level defaults for instances built without __init__ (tests, cache
    # restores): the DR3 behaviour that predates the DR4 switch.
    _release = "DR3"
    _gaia_dr3_id = None
    _gaia_id_release = None

    def __init__(
        self,
        ra: float,
        dec: float,
        *,
        gaia_id: int | None = None,
        release: str = _rel.DEFAULT_RELEASE,
        gaia_id_release: str | None = None,
        radius: float = 3.0,
        ignore: Sequence[str] = (),
        verbose: bool = True,
        feh_source: str = "hypatia",
        hypatia_statistic: str = "median",
        hypatia_uncertainty: str = "std",
        hypatia_solarnorm: str = "asplund09",
        feh_floor: float = 0.10,
        contamination_qc: bool = True,
        contamination_flag: float = CONTAMINATION_FLAG,
        contamination_exclude: float = CONTAMINATION_EXCLUDE,
    ):
        self._release = _rel.check_release(release)
        self._gaia_id_release = (None if gaia_id_release is None
                                 else _rel.check_release(gaia_id_release))
        self._gaia_dr3_id: int | None = None
        self.ra = ra
        self.dec = dec
        self._search_radius = radius * u.arcsec
        self._coord = SkyCoord(ra=ra, dec=dec, unit="deg")
        self._ignore = set(ignore)
        # Spectro-photometry provenance lists -- always valid lists so a
        # skipped/failed fetch (or a cache snapshot taken before they were
        # set, which _save_cache stores as None) cannot poison the adapter.
        self._xp_filled = []
        self._spherex_added = []
        self._spherex_meta = {}
        self._cassis_added = []
        # [Fe/H] prior configuration.
        #   feh_source: "hypatia" → Hypatia for [Fe/H] (survey fallback on miss),
        #               surveys for Teff/logg; "survey" → surveys only.
        self._feh_source = feh_source
        self._hypatia_statistic = hypatia_statistic
        self._hypatia_uncertainty = hypatia_uncertainty
        self._hypatia_solarnorm = hypatia_solarnorm
        self._feh_floor = feh_floor
        self._init_contamination(contamination_qc, contamination_flag,
                                 contamination_exclude)

        self._magnitudes: dict[str, tuple[float, float]] = {}
        self._gaia_id: int | None = gaia_id
        self._ids: dict[str, str | int | None] = {}
        self._parallax: float | None = None
        self._parallax_e: float | None = None
        self._ruwe: float | None = None
        self._aen_sig: float | None = None
        self._nss: float | None = None
        # Gaia proper motion + reference epoch, for PM-propagating the search
        # position to a catalog's epoch (high-PM crossmatch recovery).
        self._pmra: float | None = None
        self._pmdec: float | None = None
        self._gaia_ra: float | None = None
        self._gaia_dec: float | None = None
        self._gaia_ref_epoch: float = _rel.REF_EPOCH[self._release]
        self._teff: float | None = None
        self._teff_e: float | None = None
        self._radius_flame: float | None = None
        self._radius_flame_e: float | None = None
        self._luminosity: float | None = None
        self._luminosity_e: float | None = None
        self._mass: float | None = None
        self._mass_e: float | None = None
        self._age: float | None = None
        self._age_e: float | None = None
        self._distance: float | None = None
        self._distance_e: float | None = None
        self._spectroscopic_params: dict | None = None
        self._tic_id: int | None = None
        self._kic_id: int | None = None
        self.Av: float | None = None

        # Per-source result cache: re-running the same star skips every
        # network call. The key folds in the inputs AND a hash of the
        # librarian package source, so any librarian code change invalidates
        # the cache automatically.
        self._cache_path = self._result_cache_path()
        if self._cache_path and os.path.exists(self._cache_path):
            try:
                self._restore_cache()
                from termcolor import colored
                print(colored(
                    '\t\t*** Librarian: per-source cache hit -- no catalogs '
                    'queried (delete ~/.astroARIADNE/librarian to force a '
                    'refetch). ***', 'cyan'))
                if verbose:
                    self._print_summary()
                return
            except Exception as e:
                logger.warning('librarian cache restore failed (%s); '
                               'refetching', e)

        failures_before = _QUERY_FAILURES
        self._resolve_gaia_id()
        self._query_gaia_params()
        self._query_crossmatches()
        self._query_bailer_jones()
        self._fetch_photometry()
        self._impute_zero_errors()
        self._query_spectroscopic_priors()
        self._query_extinction()
        failed = _QUERY_FAILURES - failures_before
        if self._cache_path and failed:
            logger.warning('librarian: %d catalog quer%s failed; result NOT '
                           'cached, so a rerun queries the archives again',
                           failed, 'y' if failed == 1 else 'ies')
        elif self._cache_path:
            try:
                self._save_cache()
            except Exception as e:
                logger.warning('librarian cache save failed: %s', e)

        if verbose:
            self._print_summary()

    # ── per-source result cache ──────────────────────────────────

    # Everything the query sequence mutates; symmetric save/restore.
    _CACHE_FIELDS = (
        '_magnitudes', '_gaia_id', '_gaia_dr3_id', '_release', '_ids', '_parallax', '_parallax_e',
        '_pmra', '_pmdec', '_gaia_ra', '_gaia_dec', '_gaia_ref_epoch',
        '_teff', '_teff_e', '_radius_flame', '_radius_flame_e',
        '_luminosity', '_luminosity_e', '_mass', '_mass_e', '_age', '_age_e',
        '_distance', '_distance_e', '_spectroscopic_params', '_tic_id',
        '_kic_id', 'Av', '_xp_filled', '_spherex_added', '_spherex_meta', '_cassis_added',
        '_contamination', '_xmatch_flags', '_mates_dropped', '_band_src',
    )

    @staticmethod
    def _package_hash():
        import hashlib
        d = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.md5()
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.py'):
                with open(os.path.join(d, fn), 'rb') as fh:
                    h.update(fh.read())
        # The cached result also depends on the band registry and filter
        # library (e.g. SPHEREx super-band windows): a new band silently
        # missing from every cached star is worse than a refetch.
        pkg = os.path.dirname(d)
        for extra in (os.path.join(pkg, 'config.py'),
                      os.path.join(pkg, 'Datafiles', 'custom_filters.h5')):
            try:
                with open(extra, 'rb') as fh:
                    h.update(fh.read())
            except OSError:
                pass
        return h.hexdigest()[:12]

    def _result_cache_path(self):
        import hashlib
        key = repr((round(self.ra, 6), round(self.dec, 6), self._gaia_id,
                    self._release, self._gaia_id_release,
                    tuple(sorted(self._ignore)), self._feh_source,
                    self._hypatia_statistic, self._hypatia_uncertainty,
                    self._hypatia_solarnorm, self._feh_floor,
                    float(self._search_radius.value),
                    self._contamination_qc, self._contamination_flag,
                    self._contamination_exclude,
                    self._package_hash()))
        name = hashlib.md5(key.encode()).hexdigest()[:16]
        d = os.path.join(os.path.expanduser('~'), '.astroARIADNE',
                         'librarian')
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            return None
        return os.path.join(d, f'{name}.pkl')

    def _save_cache(self):
        import pickle
        state = {f: getattr(self, f, None) for f in self._CACHE_FIELDS}
        tmp = self._cache_path + '.tmp'
        with open(tmp, 'wb') as fh:
            pickle.dump(state, fh)
        os.replace(tmp, self._cache_path)

    def _restore_cache(self):
        import pickle
        with open(self._cache_path, 'rb') as fh:
            state = pickle.load(fh)
        for f in self._CACHE_FIELDS:
            if f in state:
                setattr(self, f, state[f])

    # ── Gaia ID resolution ───────────────────────────────────────

    def _resolve_gaia_id(self):
        """Find the Gaia source_id of the nearest source if not provided.

        DR3 goes through ``_resolve_gaia_source`` (VizieR first, ESA as the
        fallback); DR4 asks the ESA archive. Raises ``GaiaQueryError`` when
        every service failed; a position with no Gaia source leaves
        ``_gaia_id`` as None. A given id of the other release is mapped
        through ``gaiadr4.dr3_neighbourhood`` (an unmapped one is dropped with
        a warning and the cone resolver takes over). Also fills the DR3 id
        that DR3-keyed lookups use.
        """
        rel = self._release
        if self._gaia_id is not None \
                and (self._gaia_id_release or rel) != rel:
            given = self._gaia_id
            if rel == "DR4":
                self._gaia_id = dr4_id_for_dr3(given)
                if self._gaia_id is not None:
                    self._gaia_dr3_id = int(given)
            else:
                self._gaia_id = dr3_id_for_dr4(given)
            if self._gaia_id is None:
                logger.warning("Gaia id %s of the other release could not be "
                               "mapped to %s; resolving by position",
                               given, rel)
        if self._gaia_id is None:
            self._gaia_id = _resolve_gaia_source(
                self._coord.ra.deg, self._coord.dec.deg, self._search_radius,
                release=rel)
        self._resolve_dr3_id()

    def _resolve_dr3_id(self):
        """Set ``_gaia_dr3_id``: the id itself for DR3, the
        ``dr3_neighbourhood`` mapping for DR4 (None when unmapped)."""
        if self._gaia_id is None:
            return
        if self._release == "DR3":
            self._gaia_dr3_id = self._gaia_id
        elif self._gaia_dr3_id is None:
            self._gaia_dr3_id = dr3_id_for_dr4(self._gaia_id)

    @property
    def _dr3_id(self):
        """DR3 source_id for the DR3-keyed lookups (best_neighbour tables,
        Bailer-Jones, XP, spectroscopic catalogues); None if unmapped."""
        return (self._gaia_id if self._release == "DR3"
                else self._gaia_dr3_id)

    # ── Gaia stellar parameters ──────────────────────────────────

    def _query_gaia_params(self):
        """Query Gaia for parallax, Teff, photometry, and FLAME params."""
        if self._gaia_id is None:
            return
        _maybe_login_gaia()                          # opt-in (GAIA_CREDS)
        dr4 = self._release == "DR4"

        if dr4:
            # DR4 has no VizieR catalogue: ESA only, and a failed query
            # raises (never a silent DR3 substitute).
            main = _esa_gaia_main(self._gaia_id, "DR4")
            if main is None:
                raise GaiaQueryError(
                    f"Gaia DR4 query for source {self._gaia_id} failed on the "
                    "ESA archive (timeout/throttle), not a missing source. "
                    "Retry, lower the fetch concurrency, or authenticate "
                    "(set GAIA_CREDS).")
            if not main:
                logger.warning("Gaia DR4 source %d not found", self._gaia_id)
                return
        else:
            main_cats = _with_timeout(
                Vizier.query_constraints,
                catalog="I/355/gaiadr3", Source=str(self._gaia_id),
            )
            # Distinguish a FAILED query (None from _with_timeout:
            # timeout/throttle) from a genuinely missing source (a valid,
            # empty result). A failed or empty VizieR answer falls back to the
            # ESA Gaia archive. If both fail the star must fail loudly --
            # silently continuing drops the parallax and yields a distanceless
            # star that corrupts the fit. A legitimate 2-parameter source (no
            # parallax) is NOT affected: its query succeeds, returns a row, and
            # Plx is simply null below -> handled by norm-mode downstream.
            if main_cats is not None and len(main_cats) and len(main_cats[0]):
                main = main_cats[0][0]
            else:
                logger.warning("VizieR Gaia DR3 query %s for %d; trying the "
                               "ESA archive", "failed" if main_cats is None
                               else "returned no row", self._gaia_id)
                main = _esa_gaia_main(self._gaia_id, "DR3")
                if main is None and main_cats is None:
                    raise GaiaQueryError(
                        f"Gaia DR3 query for source {self._gaia_id} failed on "
                        "both VizieR and the ESA archive (timeout/throttle), "
                        "not a missing source. Retry, lower the fetch "
                        "concurrency, or authenticate (set GAIA_CREDS).")
                if not main:
                    logger.warning("Gaia DR3 source %d not found",
                                   self._gaia_id)
                    return

        # Proper motion + Gaia position, for PM-propagated cone fallbacks.
        self._pmra = _col(main, "pmRA")     # mas/yr, already *cos(dec)
        self._pmdec = _col(main, "pmDE")
        self._gaia_ra = _col(main, "RA_ICRS")
        self._gaia_dec = _col(main, "DE_ICRS")
        if dr4:
            ep = _col(main, "ref_epoch")
            self._gaia_ref_epoch = (float(ep) if ep is not None
                                    else _rel.REF_EPOCH["DR4"])

        # FLAME astrophysical parameters table
        if dr4:
            ap = _esa_gaia_flame(self._gaia_id, "DR4") or None
        else:
            ap_cats = _with_timeout(
                Vizier.query_constraints,
                catalog="I/355/paramp", Source=str(self._gaia_id),
            )
            if ap_cats is None or _mirror_empty(ap_cats):
                ap = _esa_gaia_flame(self._gaia_id) or None
            else:
                ap = ap_cats[0][0] if len(ap_cats) and len(ap_cats[0]) else None

        # Parallax: DR3 gets the Lindegren+21 global offset; DR4 subtracts the
        # archive's per-source tentative_parallax_bias (Lindegren+2026).
        plx = _col(main, "Plx")
        plx_e = _col(main, "e_Plx")
        if plx is not None:
            if dr4:
                bias = _col(main, "tentative_parallax_bias")
                self._parallax, applied = _rel.dr4_corrected_parallax(
                    plx, bias)
                if not applied:
                    logger.warning(
                        "Gaia DR4 %s has no tentative_parallax_bias: the "
                        "parallax is NOT corrected for the zero point",
                        self._gaia_id)
            else:
                self._parallax = float(plx) + _PLX_ZEROPOINT
            if plx_e is not None:
                self._parallax_e = np.sqrt(float(plx_e) ** 2 + _PLX_SYS_ERR**2)

        if dr4:
            # ruwe is in the main row (COALESCEd from the NSS tables);
            # DR4 has no astrometric_excess_noise_sig, so it stays None. A
            # source whose astrometry comes from an NSS solution is the
            # DR4 analogue of DR3's non_single_star > 0.
            rv = _col(main, "RUWE")
            if rv is not None and np.isfinite(float(rv)):
                self._ruwe = float(rv)
            origin = _col(main, "astrometry_origin")
            self._nss = float(str(origin) in _rel.NSS_ORIGINS) \
                if origin is not None else None
        else:
            # RUWE -- the Gaia astrometric-fit quality flag. Not carried by the
            # VizieR I/355/gaiadr3 table, so read it straight from
            # gaiadr3.gaia_source via the Gaia TAP. A high value is surfaced to the
            # user in the parameter display (see _RUWE_BINARITY_THRESH): it almost
            # always means an unresolved companion / perturbed astrometry, so the
            # parallax (hence distance and radius) is unreliable. Sync then async,
            # so a full ESA sync queue does not drop the flag.
            # astrometric_excess_noise_sig and non_single_star come along: with
            # RUWE they set the IRX companion prior.
            ruwe_row = _esa_first_row(
                "SELECT ruwe, astrometric_excess_noise_sig, non_single_star "
                "FROM gaiadr3.gaia_source "
                f"WHERE source_id = {int(self._gaia_id)}")
            if ruwe_row:
                for col, attr in (("ruwe", "_ruwe"),
                                  ("astrometric_excess_noise_sig", "_aen_sig"),
                                  ("non_single_star", "_nss")):
                    rv = ruwe_row.get(col)
                    try:
                        if rv is not None and not np.ma.is_masked(rv) \
                                and np.isfinite(float(rv)):
                            setattr(self, attr, float(rv))
                    except (TypeError, ValueError):
                        pass

        # Gaia GSP-Phot Teff is intentionally NOT extracted as a likelihood
        # prior. The photometric SED already constrains Teff via BC tables;
        # injecting GSP-Phot as a separate observable double-counts the
        # information and pins to the sampler-percentile width (formal σ
        # ≈ 1–5 K) which is ~100x narrower than the actual systematic vs
        # spectroscopy (Andrae+23 quotes ±100–200 K). Spectroscopic priors
        # used by LACHESIS are [Fe/H] (and optionally logg) — Teff is
        # output, not input.

        # FLAME radius — 5x error inflation (ARIADNE convention to avoid
        # over-constraining from crude FLAME estimates)
        rad = _col(ap, "Rad-Flame") if ap is not None else None
        if rad is not None:
            self._radius_flame = float(rad)
            lo = _col(ap, "b_Rad-Flame")
            hi = _col(ap, "B_Rad-Flame")
            if lo is not None and hi is not None:
                self._radius_flame_e = 5 * max(
                    abs(float(rad) - float(lo)), abs(float(hi) - float(rad))
                )

        # FLAME luminosity
        lum = _col(ap, "Lum-Flame") if ap is not None else None
        if lum is not None:
            self._luminosity = float(lum)
            lo = _col(ap, "b_Lum-Flame")
            hi = _col(ap, "B_Lum-Flame")
            if lo is not None and hi is not None:
                self._luminosity_e = max(
                    abs(float(lum) - float(lo)), abs(float(hi) - float(lum))
                )

        # FLAME mass
        mass_v = _col(ap, "Mass-Flame") if ap is not None else None
        if mass_v is not None:
            self._mass = float(mass_v)
            lo = _col(ap, "b_Mass-Flame")
            hi = _col(ap, "B_Mass-Flame")
            if lo is not None and hi is not None:
                self._mass_e = max(
                    abs(float(mass_v) - float(lo)), abs(float(hi) - float(mass_v))
                )

        # FLAME age
        age_v = _col(ap, "Age-Flame") if ap is not None else None
        if age_v is not None:
            self._age = float(age_v)
            lo = _col(ap, "b_Age-Flame")
            hi = _col(ap, "B_Age-Flame")
            if lo is not None and hi is not None:
                self._age_e = max(
                    abs(float(age_v) - float(lo)), abs(float(hi) - float(age_v))
                )

        # Gaia photometry
        for band in _CATALOGS["Gaia"].bands:
            mag_v = _col(main, band.col)
            err_v = _col(main, band.err_col)
            if _qc_mag(mag_v, err_v):
                self._add_mag(
                    band.pyphot,
                    float(mag_v),
                    float(err_v) if err_v is not None else 0.01,
                )

    # ── Gaia TAP crossmatch ──────────────────────────────────────

    def _query_crossmatches(self):
        """Query Gaia DR3 best_neighbour tables for external catalog IDs.

        The best_neighbour tables exist for DR3 only and are keyed on the DR3
        id (``_dr3_id``; a DR4 source is mapped through dr3_neighbourhood).
        """
        if self._gaia_id is None:
            return

        self._ids["Gaia"] = self._gaia_id
        if self._dr3_id is None:
            logger.warning("No DR3 id for Gaia %s %s: external cross-matches "
                           "skipped", self._release, self._gaia_id)
            _note_query_failure()
            return
        # An archive already marked down goes straight to the XMatch/cone
        # fallback instead of paying one timeout per catalogue first.
        tap_down = _cds.breaker.is_down(_ESA_HOST)
        if tap_down:
            _note_query_failure()  # best-neighbour tables skipped: don't cache
        xmatch_needed = []

        for cat_name, cat_def in _CATALOGS.items():
            if cat_name == "Gaia":
                continue
            if cat_name in self._ignore:
                self._ids[cat_name] = None
                continue
            if cat_def.xmatch_table is None:
                continue

            if tap_down:
                xmatch_needed.append(cat_name)
                continue

            # number_of_mates / number_of_neighbours ride on the same query
            # (cross-match uniqueness, issue #55).
            query = (
                f"SELECT {xmatch_select(cat_name)} "
                f"FROM gaiadr3.{cat_def.xmatch_table}_best_neighbour AS xmatch "
                f"WHERE xmatch.source_id = {int(self._dr3_id)}"
            )

            result = _tap_query(Gaia, query, host=_ESA_HOST)
            if result is None:
                tap_down = True
                xmatch_needed.append(cat_name)
                self._ids[cat_name] = None
            elif len(result) > 0:
                self._ids[cat_name] = result[0][0]
                self._note_crossmatch(cat_name, result)
            else:
                self._ids[cat_name] = None
                logger.info("No %s crossmatch for Gaia %d", cat_name, self._dr3_id)

        if xmatch_needed:
            logger.warning(
                "Gaia TAP down, falling back to VizieR XMatch for: %s", xmatch_needed
            )
            if self._contamination_qc:
                logger.warning(
                    "Cross-match uniqueness (number_of_mates) NOT checked for "
                    "%s: the ESA best-neighbour tables are unreachable.",
                    xmatch_needed)
            self._xmatch_fallback(xmatch_needed)

    def _xmatch_fallback(self, catalogs_needed):
        """Recover catalog IDs via VizieR XMatch when Gaia TAP is down."""
        region = CircleSkyRegion(self._coord, radius=self._search_radius)

        for cat_name in catalogs_needed:
            if cat_name in self._ignore:
                continue

            # Cone-only fallback (RAVE, SkyMapper — not on XMatch server)
            if cat_name in _CONE_ONLY_FALLBACK:
                viz_cat, id_cols = _CONE_ONLY_FALLBACK[cat_name]
                result = _with_timeout(
                    Vizier.query_region,
                    self._coord, radius=self._search_radius, catalog=viz_cat,
                )
                if not result or len(result[0]) == 0:
                    self._ids[cat_name] = None
                    continue
                result[0].sort("_r")
                row = result[0][0]
                found = next(
                    (_col(row, c) for c in id_cols if c in result[0].colnames),
                    None,
                )
                self._ids[cat_name] = found
                continue

            if cat_name not in _XMATCH_CONFIG:
                continue

            vizier_cat, id_cols = _XMATCH_CONFIG[cat_name]

            xm = _with_timeout(
                _xmatch,
                kind='xmatch',
                cat1="vizier:I/355/gaiadr3",
                cat2=vizier_cat,
                max_distance=self._search_radius,
                area=region,
            )
            try:
                if xm is None or len(xm) == 0:
                    self._ids[cat_name] = None
                    continue

                xm.sort("angDist")
                row = xm[0]
                if "Source" in xm.colnames:
                    src_mask = xm["Source"] == self._dr3_id
                    if src_mask.sum() > 0:
                        row = xm[src_mask][0]

                # Pattern B: APASS — extract mags directly from XMatch row
                if cat_name == "APASS":
                    self._ids["APASS"] = "xmatch_done"
                    for band in _CATALOGS["APASS"].bands:
                        if band.pyphot in self._magnitudes:
                            continue
                        mag_v = _col(row, band.col)
                        err_v = _col(row, band.err_col)
                        if _qc_mag(mag_v, err_v):
                            err_f = float(err_v) if err_v is not None else 0.02
                            self._add_mag(band.pyphot, float(mag_v), err_f, src="APASS")
                    continue

                # Tycho-2: composite TYC1-TYC2-TYC3 ID
                if cat_name == "TYCHO2":
                    try:
                        tyc_id = (
                            f"{int(row['TYC1'])}-{int(row['TYC2'])}-{int(row['TYC3'])}"
                        )
                        self._ids["TYCHO2"] = tyc_id
                    except (KeyError, ValueError):
                        self._ids["TYCHO2"] = None
                    continue

                # Pattern A: extract ID from first matching column
                if id_cols is not None:
                    found = next(
                        (_col(row, c) for c in id_cols if c in xm.colnames),
                        None,
                    )
                    self._ids[cat_name] = found
                else:
                    self._ids[cat_name] = None

            except Exception as e:
                logger.warning("XMatch fallback failed for %s: %s", cat_name, e)
                self._ids[cat_name] = None

    # ── Bailer-Jones distance ────────────────────────────────────

    def _query_bailer_jones(self):
        """Query Bailer-Jones EDR3 geometric distance (ESA archive fallback)."""
        if self._dr3_id is None:
            return
        res = _with_timeout(
            Vizier.query_constraints,
            catalog="I/352/gedr3dis", Source=str(self._dr3_id),
        )
        if res is None or _mirror_empty(res):
            row = _esa_bailer_jones(self._dr3_id)
        else:
            row = res[0][0] if len(res) and len(res[0]) else None
        if not row:
            return
        try:
            dist = float(row["rgeo"])
            lo = dist - float(row["b_rgeo"])
            hi = float(row["B_rgeo"]) - dist
            self._distance = dist
            self._distance_e = max(lo, hi)
        except Exception as e:
            logger.warning("Bailer-Jones row parse failed: %s", e)

    # ── Photometry retrieval ─────────────────────────────────────

    def _fetch_photometry(self):
        """Dispatch photometry retrieval for all catalogs."""
        if self._gaia_id is None:
            return

        # Bulk VizieR cone search for standard catalogs
        viz_ids = [
            _CATALOGS[name].vizier_id
            for name in _STANDARD_CATALOGS
            if name not in self._ignore
            and _CATALOGS[name].vizier_id is not None
            and self._ids.get(name) is not None
        ]
        cats = {}
        # Catalogs whose crossmatched row the bulk cone found (QC may still
        # have rejected its bands); the PM cone fallback skips these.
        self._bulk_matched = set()
        if viz_ids:
            result = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog=viz_ids,
            )
            if result:
                cats = result

        for cat_name in _STANDARD_CATALOGS:
            if cat_name in self._ignore:
                continue
            ext_id = self._ids.get(cat_name)
            if ext_id is None:
                continue
            if cat_name in self._mates_dropped:
                continue
            self._fetch_standard(cat_name, _CATALOGS[cat_name], cats, ext_id)

        # Proper-motion-propagated cone fallback. The bulk cone above is
        # centred on the input coordinates; for high-PM stars the 2MASS (~1999),
        # SDSS (~2004), AllWISE (~2010) and PS1 (~2012) sources sit many arcsec
        # away and are missed, and AllWISE frequently has no Gaia
        # best_neighbour at all (Gaia's own crossmatch drops the displaced
        # source). Re-fetch any catalog the bulk cone did not match from a cone
        # at the position propagated to each catalog's epoch. The optical
        # catalogs are dense, so they are recovered only by their Gaia
        # crossmatch ID, never by nearest source.
        for cat_name in ("2MASS", "Wise", "Pan-STARRS", "SDSS"):
            if cat_name in self._ignore or cat_name in self._bulk_matched:
                continue
            if cat_name in self._mates_dropped:
                continue
            cat_def = _CATALOGS[cat_name]
            if all(b.pyphot in self._magnitudes for b in cat_def.bands):
                continue
            self._fetch_by_cone(
                cat_name, cat_def,
                require_id=cat_name in ("Pan-STARRS", "SDSS"))

        # CatWISE2020: fill W1/W2 ONLY where AllWISE (both shots above) found
        # nothing -- the faint, high-PM regime AllWISE never reached.
        # (not when AllWISE was dropped as a blend: CatWISE is the same
        # unresolved WISE source)
        if "CatWISE" not in self._ignore and "Wise" not in self._mates_dropped:
            self._fetch_catwise()

        # Jy-native far-IR catalogs (IRAS, AKARI, Herschel) -> IR-excess bands.
        if "far_ir" not in self._ignore:
            self._fetch_far_ir()
        if "Spitzer" not in self._ignore:
            try:
                self._fetch_spitzer()
            except Exception as e:
                logger.warning("Spitzer SEIP fetch failed: %s", e)

        if "TESS" not in self._ignore:
            self._fetch_tess()
        if "APASS" not in self._ignore:
            self._fetch_apass()
        if "SkyMapper" not in self._ignore:
            self._fetch_skymapper()
        if "GALEX" not in self._ignore:
            self._fetch_galex()
        if "MERMILLIOD" not in self._ignore:
            self._fetch_mermilliod()
        if "STROMGREN" not in self._ignore:
            self._fetch_stromgren()

        # Unresolved-neighbour flux contamination (issue #55), per band. Before
        # the XP fill so XP can still cover a band this removes.
        self._apply_contamination_qc()

        # Gaia XP synthetic gap-filling runs LAST: it needs the complete
        # observed band inventory to know which wavelengths are uncovered
        # (and first-write-wins means real photometry always beats it).
        if "XP" not in self._ignore:
            try:
                self._fetch_xp_synth()
            except Exception as e:
                logger.warning("XP synthetic gap-filling failed: %s", e)

        # DESI/BOSS optical spectro-photometry: the FAINT-end continuation
        # of the XP gap-filling ladder (G > 16, where XP stops firing).
        # DESI before BOSS: denser MWS sample, better-behaved fluxing.
        if "DESI" not in self._ignore:
            try:
                self._fetch_optspec("DESI")
            except Exception as e:
                logger.warning("DESI optspec fill skipped: %s", e)
        if "BOSS" not in self._ignore:
            try:
                self._fetch_optspec("BOSS")
            except Exception as e:
                logger.warning("BOSS optspec fill skipped: %s", e)

        # SPHEREx DR1 (QR3 fallback) super-band spectro-photometry (independent of XP;
        # results are cached per source, so only the first Star pays the
        # extraction cost).
        if "SPHEREX" not in self._ignore:
            try:
                self._fetch_spherex()
            except Exception as e:
                logger.warning("SPHEREx extraction failed: %s", e)

        # CASSIS / Spitzer-IRS low-res super-band spectro-photometry (5-38 um,
        # all IR-excess bands). One cone search, cached per position.
        if "CASSIS" not in self._ignore:
            try:
                self._fetch_cassis()
            except Exception as e:
                logger.warning("CASSIS/IRS extraction failed: %s", e)

        # IUE/INES UV spectro-photometry: the GALEX anchor for bright stars
        # (GALEX saturates at FUV/NUV ~ 14; IUE observed exactly those).
        if "IUE" not in self._ignore:
            try:
                self._fetch_iue()
            except Exception as e:
                logger.warning("IUE/INES synthesis failed: %s", e)

    def _run_adql(self, adql):
        """ESA archive query for the contamination cone (None on failure)."""
        _maybe_login_gaia()
        return _tap_query(Gaia, adql, host=_ESA_HOST)

    def _fetch_standard(self, cat_name, cat_def, cats, ext_id):
        """Fetch photometry from VizieR results, filtered by crossmatched ID."""
        if cat_def.vizier_id is None:
            return

        try:
            cat = cats[cat_def.vizier_id]
            cat.sort("_r")
        except (TypeError, KeyError):
            logger.info("No VizieR data for %s", cat_name)
            return

        # Filter by crossmatched ID
        if cat_name == "TYCHO2":
            try:
                tyc1, tyc2, tyc3 = str(ext_id).split("-")
                mask = (
                    (cat["TYC1"] == int(tyc1))
                    & (cat["TYC2"] == int(tyc2))
                    & (cat["TYC3"] == int(tyc3))
                )
            except (ValueError, KeyError):
                return
        elif cat_name == "GLIMPSE":
            tmass_id = self._ids.get("2MASS")
            if tmass_id is None:
                return
            id_cols = cat_def.xmatch_id_cols or ()
            col_name = next((c for c in id_cols if c in cat.colnames), None)
            if col_name is None:
                return
            mask = cat[col_name] == tmass_id
        else:
            id_cols = cat_def.xmatch_id_cols or ()
            col_name = next((c for c in id_cols if c in cat.colnames), None)
            if col_name is None:
                return
            mask = cat[col_name] == ext_id

        matched = cat[mask]
        if len(matched) == 0:
            return
        row = matched[0]
        if hasattr(self, "_bulk_matched"):
            self._bulk_matched.add(cat_name)

        # Catalog-level QC
        if cat_def.qc is not None and not cat_def.qc(row):
            logger.info("%s failed catalog QC", cat_name)
            return

        # WISE extended source check
        if cat_name == "Wise" and not _qc_wise_extended(row):
            logger.info("WISE source is extended, skipping")
            return
        if cat_name == "Wise" and not _qc_wise_blend(row):
            logger.info("WISE source is a blend (nb>=2), skipping")
            return

        for band in cat_def.bands:
            if band.pyphot in self._magnitudes:
                continue

            # Per-band QC
            if band.pyphot in _2MASS_BAND_IDX:
                if not _qc_2mass_band(row, _2MASS_BAND_IDX[band.pyphot]):
                    continue
            if band.pyphot in _WISE_BAND_IDX:
                if not _qc_wise_band(row, _WISE_BAND_IDX[band.pyphot]):
                    continue

            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if not _qc_mag(mag_v, err_v):
                continue

            err_f = float(err_v) if err_v is not None else 0.02
            self._add_mag(band.pyphot, float(mag_v), err_f)

    def _pm_available(self):
        """True when a finite Gaia proper motion is on hand (propagation to
        other catalog epochs is then trustworthy)."""
        try:
            return bool(self._pmra is not None and self._pmdec is not None
                        and np.isfinite(float(self._pmra))
                        and np.isfinite(float(self._pmdec)))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _match_sep_arcsec(cat, row):
        """Separation of a VizieR match row in arcsec from the ``_r`` column
        (unit taken from the table metadata; None when unavailable)."""
        try:
            unit = cat['_r'].unit or u.arcsec
            return float((float(row['_r']) * unit).to(u.arcsec).value)
        except (KeyError, TypeError, ValueError):
            return None

    def _propagated_coord(self, epoch_year):
        """Gaia position proper-motion-propagated to ``epoch_year`` (decimal
        year). Falls back to the input coordinate when PM is unavailable --
        callers that crossmatch epoch-distant catalogs must check
        :meth:`_pm_available` first (the far-IR fetcher skips loudly)."""
        if not self._pm_available():
            return self._coord
        ra = self._gaia_ra if self._gaia_ra is not None else self.ra
        dec = self._gaia_dec if self._gaia_dec is not None else self.dec
        kw = dict(
            ra=float(ra) * u.deg, dec=float(dec) * u.deg,
            pm_ra_cosdec=float(self._pmra) * u.mas / u.yr,
            pm_dec=float(self._pmdec) * u.mas / u.yr,
            obstime=Time(self._gaia_ref_epoch, format="decimalyear"),
        )
        if self._parallax is not None and float(self._parallax) > 0:
            kw["distance"] = (1000.0 / float(self._parallax)) * u.pc
        # No usable parallax -> no `distance`, and ERFA then flags "distance
        # overridden" (it floors the parallax at PXMIN) once per star per epoch.
        # That is exactly what we asked for -- a tangential-only propagation --
        # so the warning is expected, not actionable, and would otherwise print
        # for every parallax-less star in a bulk run.
        import warnings
        import erfa
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=erfa.ErfaWarning,
                                    message=".*distance overridden.*")
            return SkyCoord(**kw).apply_space_motion(
                Time(epoch_year, format="decimalyear"))

    def _fetch_by_cone(self, cat_name, cat_def, require_id=False):
        """Fetch a catalog from a cone at the PM-propagated position.

        Fallback for catalogs missed by the primary path -- either because the
        Gaia best_neighbour table is empty (e.g. AllWISE for a high-PM star) or
        because the source moved out of the input-position cone. Matches by
        crossmatched ID when one is available, otherwise the nearest source to
        the propagated position; the same per-band QC as the primary path
        guards against false matches. Idempotent: never overwrites a band the
        primary path already attached.

        With a crossmatched ID and a Gaia proper motion the cone is widened by
        |PM| x the survey's epoch half-span (_CATALOG_EPOCH_HALFSPAN), since a
        fast mover observed early or late in the survey sits far from its
        mean-epoch position. Inside a widened cone only the ID match is taken,
        or a nearest source no farther than the base radius. ``require_id``
        accepts the ID match only.
        """
        if cat_def.vizier_id is None:
            return
        ext_id = self._ids.get(cat_name)
        if require_id and ext_id is None:
            return
        epoch = _CATALOG_EPOCH.get(cat_name)
        coord = (self._propagated_coord(epoch) if epoch is not None
                 else self._coord)
        base = self._search_radius.to(u.arcsec)
        radius = base
        if (ext_id is not None and epoch is not None
                and self._pm_available()):
            pm = float(np.hypot(float(self._pmra), float(self._pmdec)))
            widen = pm * 1e-3 * _CATALOG_EPOCH_HALFSPAN.get(cat_name, 0.0)
            radius = min(base + widen * u.arcsec, max(base, _MAX_PM_CONE))
        result = _with_timeout(
            Vizier.query_region, coord,
            radius=radius, catalog=cat_def.vizier_id,
        )
        if not result:
            logger.info("No PM-propagated cone data for %s", cat_name)
            return
        try:
            cat = result[cat_def.vizier_id]
            cat.sort("_r")
        except (TypeError, KeyError):
            return
        if len(cat) == 0:
            return

        # Prefer the crossmatched ID if we have one and it lands in the cone,
        # else the nearest source to the propagated position -- but never a
        # source the widening alone brought in.
        row = None
        if ext_id is not None:
            id_cols = cat_def.xmatch_id_cols or ()
            col_name = next((c for c in id_cols if c in cat.colnames), None)
            if col_name is not None:
                matched = cat[cat[col_name] == ext_id]
                if len(matched):
                    row = matched[0]
        if row is None:
            if require_id:
                logger.info("%s ID %s not in the PM-propagated cone",
                            cat_name, ext_id)
                return
            sep = self._match_sep_arcsec(cat, cat[0])
            if radius > base and (sep is None or sep > base.value):
                logger.info("%s: no ID match and nothing within %.1f\" of the "
                            "PM-propagated position", cat_name, base.value)
                return
            row = cat[0]

        # Catalog-level QC (same predicates as the primary path).
        if cat_def.qc is not None and not cat_def.qc(row):
            logger.info("%s failed catalog QC (cone fallback)", cat_name)
            return
        if cat_name == "Wise" and not _qc_wise_extended(row):
            logger.info("WISE source is extended (cone fallback), skipping")
            return
        if cat_name == "Wise" and not _qc_wise_blend(row):
            logger.info("WISE source is a blend (nb>=2, cone fallback), skipping")
            return

        n_before = len(self._magnitudes)
        for band in cat_def.bands:
            if band.pyphot in self._magnitudes:
                continue
            if band.pyphot in _2MASS_BAND_IDX:
                if not _qc_2mass_band(row, _2MASS_BAND_IDX[band.pyphot]):
                    continue
            if band.pyphot in _WISE_BAND_IDX:
                if not _qc_wise_band(row, _WISE_BAND_IDX[band.pyphot]):
                    continue
            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if band.flux_unit is not None:
                self._add_flux(band.pyphot, mag_v, err_v, band.flux_unit)
                continue
            if not _qc_mag(mag_v, err_v):
                continue
            err_f = float(err_v) if err_v is not None else 0.02
            self._add_mag(band.pyphot, float(mag_v), err_f)
        n_new = len(self._magnitudes) - n_before
        if n_new:
            logger.info("Recovered %d %s band(s) via PM-propagated cone "
                        "fallback (r=%.1f\")", n_new, cat_name, radius.value)
        else:
            logger.info("%s matched in the PM-propagated cone but no band "
                        "passed QC", cat_name)

    def _fetch_catwise(self):
        """Fill WISE W1/W2 from CatWISE2020 where AllWISE is absent.

        CatWISE2020 (VizieR II/365) reaches ~1 mag deeper than AllWISE in W1/W2
        with motion-fit photometry -- the correct photometry for faint, high-PM
        sources AllWISE never detected (e.g. faint white dwarfs selected on a
        CatWISE W1-W2 excess). Cone search at the PM-propagated position
        (CatWISE reference epoch 2015.4), nearest match; magnitude errors are
        derived from the per-source SNR (sigma ~ 1.0857/SNR -- CatWISE has no
        mag-error column). AllWISE takes precedence: only bands still missing
        are filled (``_add_mag`` is idempotent). CatWISE is W1/W2 only -- no
        W3/W4. These land on the same WISE_RSR_W1/W2 pyphot bands and route to
        the IR-excess set downstream exactly like the AllWISE values.
        """
        bands = (("W1mproPM", "snrW1pm", "WISE_RSR_W1"),
                 ("W2mproPM", "snrW2pm", "WISE_RSR_W2"))
        if all(p in self._magnitudes for _, _, p in bands):
            return                              # AllWISE already supplied both
        coord = self._propagated_coord(_CATALOG_EPOCH["CatWISE"])
        result = _with_timeout(
            Vizier.query_region, coord,
            radius=self._search_radius, catalog="II/365/catwise",
        )
        if not result:
            logger.info("No CatWISE2020 cone data")
            return
        try:
            cat = result["II/365/catwise"]
            cat.sort("_r")
        except (TypeError, KeyError):
            return
        row = cat[0]
        # CatWISE artifact bit flag (abf): non-zero -> contaminated, skip.
        abf = _col(row, "abf")
        if abf is not None:
            try:
                if int(abf) != 0:
                    logger.info("CatWISE source flagged (abf=%s), skipping", abf)
                    return
            except (TypeError, ValueError):
                pass
        for mcol, scol, pyphot in bands:
            if pyphot in self._magnitudes:
                continue
            mag_v = _col(row, mcol)
            snr_v = _col(row, scol)
            if mag_v is None or snr_v is None:
                continue
            try:
                snr = float(snr_v)
            except (TypeError, ValueError):
                continue
            if snr < 3:                         # require a real detection
                continue
            err_f = 1.0857 / snr
            if not _qc_mag(mag_v, err_f):
                continue
            self._add_mag(pyphot, float(mag_v), float(err_f))
            logger.info("Filled %s from CatWISE2020 (AllWISE gap)", pyphot)

    def _fetch_far_ir(self):
        """Fetch the Jy-native far-IR catalogs (IRAS, AKARI, Herschel).

        These have no Gaia best_neighbour, report F_nu in Jy/mJy rather than
        magnitudes, and span epochs from 1983.5 (IRAS) to ~2011 (Herschel), so
        each is fetched positionally at its PM-propagated epoch. Their bands are
        IR-excess bands; missing/low-quality bands are simply skipped.
        """
        for cat_name, (cat_def, radius, max_sep) in _FAR_IR_CATALOGS.items():
            if cat_name in self._ignore:
                continue
            if all(b.pyphot in self._magnitudes for b in cat_def.bands):
                continue
            try:
                self._fetch_flux_catalog(cat_name, cat_def, radius, max_sep)
            except Exception as e:
                logger.warning("Far-IR fetch failed for %s: %s", cat_name, e)

    def _fetch_flux_catalog(self, cat_name, cat_def, radius, max_sep=None):
        """Fetch one Jy-native catalog at the PM-propagated catalog epoch.

        Handles per-band quality predicates, the IRAS percent-error convention,
        and multi-table catalogs (Herschel splits one VizieR catalog into one
        sub-table per band). Each accepted band is converted Jy->mag by
        :meth:`_add_flux`. ``max_sep`` (arcsec) rejects nearest-row matches
        beyond the catalog's positional accuracy -- field sources masquerading
        as the star inject fake IR excesses, the worst possible failure for
        the IRX endpoint.
        """
        epoch = _CATALOG_EPOCH.get(cat_name)
        if epoch is not None and not self._pm_available():
            # The star may sit arcmin from its catalog-epoch position
            # (IRAS is 33 yr before Gaia); nearest-row matching at the
            # unpropagated position would risk attaching a random field
            # source. Loud skip instead of a silent wrong answer.
            from termcolor import colored
            print(colored(
                '\t\t*** far-IR catalog %s SKIPPED: Gaia proper motion '
                'unavailable, cannot propagate to the %s catalog epoch. '
                'Re-run when the Gaia query succeeds, or pass the band '
                'manually via add_mag. ***' % (cat_name, epoch), 'yellow'))
            logger.warning("far-IR %s skipped: no proper motion", cat_name)
            return
        coord = (self._propagated_coord(epoch) if epoch is not None
                 else self._coord)
        result = _with_timeout(
            Vizier.query_region, coord,
            radius=radius * u.arcsec, catalog=cat_def.vizier_id,
        )
        if not result:
            logger.info("No far-IR data for %s", cat_name)
            return
        for band in cat_def.bands:
            if band.pyphot in self._magnitudes:
                continue
            tbl = band.table or cat_def.vizier_id
            try:
                cat = result[tbl]
            except (TypeError, KeyError):
                continue
            if len(cat) == 0:
                continue
            cat.sort("_r")
            row = cat[0]
            sep = self._match_sep_arcsec(cat, row)
            if max_sep is not None and sep is not None and sep > max_sep:
                from termcolor import colored
                print(colored(
                    '\t\t*** %s %s match REJECTED: nearest source is '
                    '%.1f" from the propagated position (> %.0f" catalog '
                    'accuracy) -- field source, not the star. ***'
                    % (cat_name, band.pyphot, sep, max_sep), 'yellow'))
                continue
            if band.qual is not None and not band.qual(row):
                continue
            flux = _col(row, band.col)
            err = _col(row, band.err_col)
            if band.err_is_percent and flux is not None and err is not None:
                try:
                    err = abs(float(flux)) * float(err) / 100.0
                except (TypeError, ValueError):
                    err = None
            self._add_flux(band.pyphot, flux, err, band.flux_unit)
        logger.info("Queried far-IR catalog %s", cat_name)

    def _fetch_spitzer(self):
        """Spitzer Enhanced Imaging Products (SEIP): IRAC 3.6-8.0 + MIPS 24.

        Not usable on VizieR (only a 1000-row excerpt); the full 42M-source
        list is IRSA catalog 'slphotdr4', queried via IRSA TAP. Fluxes are in
        uJy. Bright stars saturate IRAC, so per-band saturation (softsatflag)
        and detection (fluxtype==1) cuts are mandatory. PM-propagated to the
        cryo-mission epoch (~2007).
        """
        # (col prefix, pyphot, flux suffix, has soft-saturation flag)
        bands = [
            ("i1", "SPITZER_IRAC_36", "f_ap1", True),
            ("i2", "SPITZER_IRAC_45", "f_ap1", True),
            ("i3", "SPITZER_IRAC_58", "f_ap1", True),
            ("i4", "SPITZER_IRAC_80", "f_ap1", True),
            ("m1", "SPITZER_MIPS_24", "f_psf", False),
        ]
        if all(p in self._magnitudes for _, p, _, _ in bands):
            return
        try:
            from astroquery.ipac.irsa import Irsa
        except Exception:
            return
        coord = self._propagated_coord(2007.0)
        res = _with_timeout(
            Irsa.query_region, coord, catalog="slphotdr4",
            spatial="Cone", radius=self._search_radius,
        )
        if res is None or len(res) == 0:
            logger.info("No Spitzer SEIP data")
            return
        # Nearest source to the propagated position.
        if "ra" in res.colnames and "dec" in res.colnames:
            sep = coord.separation(
                SkyCoord(res["ra"], res["dec"], unit="deg"))
            row = res[int(np.argmin(sep))]
        else:
            row = res[0]
        for prefix, pyphot, fsfx, has_sat in bands:
            if pyphot in self._magnitudes:
                continue
            ftype = _col(row, f"{prefix}_fluxtype")
            if ftype is None or int(ftype) != 1:        # 1 = real >=3-sigma flux
                continue
            if has_sat:
                sat = _col(row, f"{prefix}_softsatflag")
                if sat is None or int(sat) != 0:        # saturated/nonlinear
                    continue
            flux = _col(row, f"{prefix}_{fsfx}")
            err = _col(row, f"{prefix}_d{fsfx}")
            self._add_flux(pyphot, flux, err, "uJy")
        logger.info("Queried Spitzer SEIP (IRSA slphotdr4)")

    def _fetch_tess(self):
        """Query TESS TIC via MAST, crossmatched on Gaia ID."""
        result = _with_timeout(
            Catalogs.query_region,
            self._coord, radius=self._search_radius, catalog="TIC",
        )
        if result is None or len(result) == 0:
            return

        result.sort("dstArcSec")
        gaia_mask = result["GAIA"] == str(self._dr3_id)
        matched = result[gaia_mask]
        if len(matched) == 0:
            return

        row = matched[0]
        if _col(row, "objType") != "STAR":
            return

        self._tic_id = int(row["ID"])
        kic = _col(row, "KIC")
        if kic is not None:
            self._kic_id = int(kic)

        band = _CATALOGS["TESS"].bands[0]
        if band.pyphot in self._magnitudes:
            return

        mag_v = _col(row, band.col)
        err_v = _col(row, band.err_col)
        if _qc_mag(mag_v, err_v):
            err_f = float(err_v) if err_v is not None else 0.01
            self._add_mag(band.pyphot, float(mag_v), err_f)

    def _fetch_apass(self):
        """Query APASS via Gaia TAP external.apassdr9 table."""
        apass_id = self._ids.get("APASS")
        if apass_id is None or apass_id == "xmatch_done":
            return

        query = (
            "SELECT apass.vmag, apass.e_vmag, "
            "apass.bmag, apass.e_bmag, "
            "apass.g_mag, apass.e_g_mag, "
            "apass.r_mag, apass.e_r_mag, "
            "apass.i_mag, apass.e_i_mag "
            "FROM external.apassdr9 AS apass "
            "INNER JOIN gaiadr3.apassdr9_best_neighbour AS xmatch "
            "ON apass.recno = xmatch.original_ext_source_id "
            f"WHERE xmatch.source_id = {int(self._dr3_id)}"
        )

        result = _tap_query(Gaia, query, host=_ESA_HOST)
        if result is None or len(result) == 0:
            return

        row = result[0]
        for band in _CATALOGS["APASS"].bands:
            if band.pyphot in self._magnitudes:
                continue
            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if _qc_mag(mag_v, err_v):
                err_f = float(err_v) if err_v is not None else 0.02
                self._add_mag(band.pyphot, float(mag_v), err_f, src="APASS")

    def _fetch_skymapper(self):
        """Query SkyMapper DR2 via SkyMapper TAP service."""
        sm_id = self._ids.get("SkyMapper")
        if sm_id is None:
            return

        from astroquery.utils.tap.core import TapPlus

        tap = TapPlus(url="https://api.skymapper.nci.org.au/public/tap/")
        query = (
            "SELECT object_id, u_psf, e_u_psf, v_psf, e_v_psf, "
            "g_psf, e_g_psf, r_psf, e_r_psf, i_psf, e_i_psf, "
            "z_psf, e_z_psf, flags "
            f"FROM dr2.master WHERE object_id = {int(sm_id)}"
        )
        result = _tap_query(tap, query)
        if result is None or len(result) == 0:
            return

        row = result[0]
        if not _qc_skymapper(row):
            return

        for band in _CATALOGS["SkyMapper"].bands:
            if band.pyphot in self._magnitudes:
                continue
            mag_v = _col(row, band.col)
            err_v = _col(row, band.err_col)
            if _qc_mag(mag_v, err_v):
                err_f = float(err_v) if err_v is not None else 0.02
                self._add_mag(band.pyphot, float(mag_v), err_f)

    def _fetch_galex(self):
        """Query GALEX via VizieR XMatch with Gaia DR3.

        Falls back to a proper-motion-propagated cone against the GUVcat
        (II/335) when the J2016-position XMatch misses: GALEX's mean epoch is
        ~2007, so a high-PM star (e.g. a nearby WD at ~1 arcsec/yr) sits many
        arcsec from its Gaia position and the 3 arcsec match fails.
        """
        region = CircleSkyRegion(self._coord, radius=self._search_radius)
        xm = _with_timeout(
            _xmatch,
            kind='xmatch',
            cat1="vizier:I/355/gaiadr3",
            cat2="vizier:II/312/ais",
            max_distance=self._search_radius,
            area=region,
        )
        try:
            if xm is not None and len(xm) > 0:
                xm.sort("angDist")
                src_mask = xm["Source"] == self._dr3_id
                if src_mask.sum() > 0:
                    row = xm[src_mask][0]
                    for band in _CATALOGS["GALEX"].bands:
                        if band.pyphot in self._magnitudes:
                            continue
                        if not _qc_galex_band(row, band.pyphot):
                            continue
                        mag_v = _col(row, band.col)
                        err_v = _col(row, band.err_col)
                        if _qc_mag(mag_v, err_v):
                            err_f = (float(err_v) if err_v is not None
                                     else 0.02)
                            self._add_mag(band.pyphot, float(mag_v), err_f)
            if ('GALEX_FUV' in self._magnitudes
                    and 'GALEX_NUV' in self._magnitudes):
                return
            # PM-propagated cone fallback (GUVcat II/335; FUVmag/NUVmag).
            coord = self._propagated_coord(2007.0)
            res = _with_timeout(
                Vizier.query_region, coord,
                radius=self._search_radius, catalog='II/335/galex_ais',
            )
            if not res:
                return
            cat = res['II/335/galex_ais']
            cat.sort('_r')
            row = cat[0]
            for pyphot, mc, ec in (("GALEX_FUV", "FUVmag", "e_FUVmag"),
                                   ("GALEX_NUV", "NUVmag", "e_NUVmag")):
                if pyphot in self._magnitudes:
                    continue
                if not _qc_galex_band(row, pyphot):
                    continue
                mag_v = _col(row, mc)
                err_v = _col(row, ec)
                if _qc_mag(mag_v, err_v):
                    err_f = float(err_v) if err_v is not None else 0.02
                    self._add_mag(pyphot, float(mag_v), err_f)
                    logger.info('GALEX %s recovered via PM-propagated cone',
                                pyphot)
        except Exception as e:
            logger.warning("GALEX XMatch query failed: %s", e)

    def _fetch_mermilliod(self):
        """Query Mermilliod Johnson UBV via VizieR XMatch.

        Color algebra: V direct, B = (B-V) + V, U = (U-B) + B.
        """
        region = CircleSkyRegion(self._coord, radius=5 * u.arcmin)
        xm = _with_timeout(
            _xmatch,
            kind='xmatch',
            cat1="vizier:I/355/gaiadr3",
            cat2="vizier:II/168/ubvmeans",
            max_distance=3 * u.arcmin,
            area=region,
        )
        try:
            if xm is None or len(xm) == 0:
                return

            xm.sort("angDist")
            src_mask = xm["Source"] == self._dr3_id
            if src_mask.sum() == 0:
                return
            row = xm[src_mask][0]

            v = _col(row, "Vmag")
            v_e = _col(row, "e_Vmag")
            if not _qc_mag(v, v_e):
                return

            v, v_e = float(v), float(v_e) if v_e is not None else 0.0

            if v_e > 0 and "GROUND_JOHNSON_V" not in self._magnitudes:
                self._add_mag("GROUND_JOHNSON_V", v, v_e)

            bv = _col(row, "B-V")
            bv_e = _col(row, "e_B-V")
            if _qc_mag(bv, bv_e):
                bv = float(bv)
                bv_e = float(bv_e) if bv_e is not None else 0.0
                b = bv + v
                b_e = np.sqrt(v_e**2 + bv_e**2)
                if b_e > 0 and "GROUND_JOHNSON_B" not in self._magnitudes:
                    self._add_mag("GROUND_JOHNSON_B", b, b_e)

                ub = _col(row, "U-B")
                ub_e = _col(row, "e_U-B")
                if _qc_mag(ub, ub_e):
                    ub = float(ub)
                    ub_e = float(ub_e) if ub_e is not None else 0.0
                    u_mag = ub + b
                    u_e = np.sqrt(b_e**2 + ub_e**2)
                    if u_e > 0 and "GROUND_JOHNSON_U" not in self._magnitudes:
                        self._add_mag("GROUND_JOHNSON_U", u_mag, u_e)

        except Exception as e:
            logger.warning("Mermilliod XMatch query failed: %s", e)

    def _fetch_stromgren(self):
        """Query Stromgren from Paunzen+15 and Hauck+98 via VizieR XMatch.

        Index algebra: b=(b-y)+y, v=m1+2(b-y)+y, u=c1+2m1+3(b-y)+y.
        """
        xm_configs = [
            ("vizier:J/A+A/580/A23/catalog", self._search_radius),
            ("vizier:II/215/catalog", self._search_radius),
        ]
        region = CircleSkyRegion(self._coord, radius=self._search_radius)

        for cat2, max_dist in xm_configs:
            xm = _with_timeout(
                _xmatch,
                kind='xmatch',
                cat1="vizier:I/355/gaiadr3",
                cat2=cat2,
                max_distance=max_dist,
                area=region,
            )
            try:
                if xm is None or len(xm) == 0:
                    continue

                xm.sort("angDist")
                src_mask = xm["Source"] == self._dr3_id
                if src_mask.sum() == 0:
                    continue
                row = xm[src_mask][0]

                y = _col(row, "Vmag")
                y_e = _col(row, "e_Vmag")
                if not _qc_mag(y, y_e):
                    continue

                y = float(y)
                y_e = float(y_e) if y_e is not None else 0.0

                by = _col(row, "b-y")
                by_e = _col(row, "e_b-y")
                m1 = _col(row, "m1")
                m1_e = _col(row, "e_m1")
                c1 = _col(row, "c1")
                c1_e = _col(row, "e_c1")

                if not all(
                    _qc_mag(x, xe) for x, xe in [(by, by_e), (m1, m1_e), (c1, c1_e)]
                ):
                    continue

                by, by_e = float(by), float(by_e) if by_e is not None else 0.0
                m1, m1_e = float(m1), float(m1_e) if m1_e is not None else 0.0
                c1, c1_e = float(c1), float(c1_e) if c1_e is not None else 0.0

                b_mag = by + y
                v_mag = m1 + 2 * by + y
                u_mag = c1 + 2 * m1 + 3 * by + y

                b_e = np.sqrt(by_e**2 + y_e**2)
                v_e = np.sqrt(m1_e**2 + 4 * by_e**2 + y_e**2)
                u_e = np.sqrt(c1_e**2 + 4 * m1_e**2 + 9 * by_e**2 + y_e**2)

                for name, m, e in [
                    ("STROMGREN_u", u_mag, u_e),
                    ("STROMGREN_v", v_mag, v_e),
                    ("STROMGREN_b", b_mag, b_e),
                    ("STROMGREN_y", y, y_e),
                ]:
                    if name not in self._magnitudes:
                        self._add_mag(name, m, e)

                break  # found in one catalog, skip the other

            except Exception as e:
                logger.warning("Stromgren XMatch failed for %s: %s", cat2, e)

    # ── Spectroscopic parameters ─────────────────────────────────

    # Gaia XP synthetic photometry, restricted to GaiaXPy's STANDARDIZED
    # systems (zero points tied to external references; the raw synthetic
    # systems carry ~1% un-corrected offsets). Every target band below is
    # already in ARIADNE's filter registry and already convolved in every
    # model grid, so this costs nothing downstream. Mag conventions match
    # mag_to_flux's per-band dispatch: SDSS_*/PS1_* are AB there and the
    # gaiaxpy SDSS/PS1 systems are AB-native; the rest are Vega on both
    # sides. u/U bands are deliberately absent: XP carries documented
    # systematics blueward of 400 nm.
    _XP_SYSTEMS = {
        # iteration order = fill priority (narrow/diagnostic systems first)
        'StromgrenStd': {'v': 'STROMGREN_v', 'b': 'STROMGREN_b',
                         'y': 'STROMGREN_y'},
        'JkcStd': {'B': 'GROUND_JOHNSON_B', 'V': 'GROUND_JOHNSON_V',
                   'R': 'GROUND_COUSINS_R', 'I': 'GROUND_COUSINS_I'},
        'SdssStd': {'g': 'SDSS_g', 'r': 'SDSS_r', 'i': 'SDSS_i',
                    'z': 'SDSS_z'},
        'Panstarrs1Std': {'gp': 'PS1_g', 'rp': 'PS1_r', 'ip': 'PS1_i',
                          'zp': 'PS1_z', 'yp': 'PS1_y'},
    }
    # QC-ONLY systems: never used to fill, only to validate observed catalog
    # bands against same-source XP synthetics (non-standardized accuracy is
    # ample at the >1 mag wrong-crossmatch threshold). SkyMapper's split
    # detections for high-PM stars were slipping through every other check
    # because it had no QC coverage (SCR 1845: i band 1 mag faint).
    _XP_QC_SYSTEMS = {
        'SkyMapper': {'u': 'SkyMapper_u', 'v': 'SkyMapper_v',
                      'g': 'SkyMapper_g', 'r': 'SkyMapper_r',
                      'i': 'SkyMapper_i', 'z': 'SkyMapper_z'},
    }
    _XP_GAP_LOGLAM = 0.05   # "covered": an observed band within 5% in log-lam
    _XP_MAX_G = 16.0        # XP hockey-stick regime begins around G ~ 16
    _XP_MIN_UM = 0.40       # documented BP systematics blueward of 400 nm
    _XP_MAX_ERR = 0.05      # mag; reject noisy synthetic bands
    _XP_SYS_FLOOR = 0.010   # mag; standardized-system absolute accuracy
    # For very red stars (mid-M and later) the blue-band synthetics are
    # outside the FGK calibration color range (Paunzen b-y <= 0.8) and in
    # XP's documented weak regime (sparse red-source standardization):
    # SCR 1845 (M8.5) got B/g/y fills 20-60% off, which tilted the whole
    # photosphere fit. Restrict fills to lam >= 0.6 um when BP-RP > 2.5.
    _XP_RED_BPRP = 2.5
    _XP_RED_MIN_UM = 0.60
    # The ultra-broad Gaia bands never count as wavelength coverage: G spans
    # 0.33-1.0 um, so its effective wavelength would spuriously "cover" the
    # V/r region (and BP/RP likewise g/i) for every Gaia star, defeating the
    # gap-filling entirely.
    _XP_COVERAGE_EXCLUDE = frozenset(
        ('Gaia_G', 'Gaia_BP', 'Gaia_RP',
         'GaiaDR2v2_G', 'GaiaDR2v2_BP', 'GaiaDR2v2_RP'))
    # Calibration onto ARIADNE's catalog conventions (synth - obs medians,
    # corrected additively; the measured robust scatter becomes the per-band
    # error floor where it exceeds _XP_SYS_FLOOR):
    # - Stromgren (135 Paunzen+15 stars, 2026-06): v -66 +/- 36 mmag,
    #   b -63 +/- 14, y -4 +/- 10 -- the GaiaXPy absolute Stromgren_Std
    #   calibration vs the index-reconstruction convention
    #   (v = m1 + 2(b-y) + y) ARIADNE's Stromgren catalogs use.
    # - JKC (98 Landolt-2013 standards, 2026-06): B +6 +/- 15, V +6 +/- 10
    #   mmag (near-circular: gaiaxpy JKC_Std is itself Landolt-standardized,
    #   so these measure the standardization residual). CAVEAT: B carries a
    #   +16 mmag/mag color trend redward -- the constant holds for the
    #   FGK-dominated calibration range only; the _XP_RED_BPRP / _XP_RED_MIN_UM
    #   gates already block B fills for very red stars.
    # - SDSS (Ivezic Stripe-82 standards, bright end r 14-15.5, 2026-06):
    #   z -10 +/- 12 mmag (a known GSPC red-band residual; the Stripe-82
    #   standards and ARIADNE's VizieR DR12 fetch are the same native-SDSS
    #   system, so the correction keeps fills and catalog rows mutually
    #   consistent); g/r/i offsets < 5 mmag (left at 0, floors only).
    # - PS1 (single NGP calibration field, DR1 MeanObject, 2026-06):
    #   g -6 +/- 9, i -5 +/- 6 mmag; other bands < 5 mmag. PS1 floors stay
    #   on _XP_SYS_FLOOR (their 6-9 mmag single-field scatter does not
    #   sample PS1's field-to-field zero-point variation).
    # None of these should be extrapolated past BP-RP ~ 2.4 (every system
    # drifts "synth fainter" redward; the red gates cover this).
    _XP_MAG_OFFSET = {'STROMGREN_v': +0.066, 'STROMGREN_b': +0.063,
                      'GROUND_JOHNSON_B': -0.006, 'GROUND_JOHNSON_V': -0.006,
                      'SDSS_z': +0.010, 'PS1_g': +0.006, 'PS1_i': +0.005}
    _XP_BAND_FLOOR = {'STROMGREN_v': 0.036, 'STROMGREN_b': 0.017,
                      'STROMGREN_y': 0.013,
                      'GROUND_JOHNSON_B': 0.016, 'GROUND_COUSINS_R': 0.013,
                      'GROUND_COUSINS_I': 0.013,
                      'SDSS_g': 0.014, 'SDSS_i': 0.012, 'SDSS_z': 0.013}

    def _fetch_xp_synth(self):
        """Fill optical coverage gaps with Gaia XP synthetic photometry.

        Generates standardized-system synthetic magnitudes from the XP
        continuous spectrum (GaiaXPy, full coefficient-covariance error
        propagation with the empirical error correction) and adds ONLY the
        registry bands whose wavelength is not already covered by observed
        photometry. Real measurements always win: this runs after every
        catalog fetcher and `_add_mag` is first-write-wins; the log-lambda
        gap rule additionally stops the synthetic bands from stacking up
        next to an observed band of a different system.
        """
        from termcolor import colored
        if self._dr3_id is None:
            return
        # Gaia photometry lives under the librarian-internal name (the
        # adapter renames to GaiaDR2v2_* later); check both defensively.
        g_entry = (self._magnitudes.get('Gaia_G')
                   or self._magnitudes.get('GaiaDR2v2_G'))
        if g_entry is None or g_entry[0] > self._XP_MAX_G:
            logger.info('XP gap-filling skipped: G magnitude missing or '
                        'fainter than %.1f', self._XP_MAX_G)
            return
        try:
            from gaiaxpy import generate, PhotometricSystem
        except ImportError:
            logger.warning('gaiaxpy not installed; XP gap-filling skipped '
                           '(pip install gaiaxpy)')
            return
        from ..phot_utils import get_effective_wavelength

        ps = [PhotometricSystem.Stromgren_Std, PhotometricSystem.JKC_Std,
              PhotometricSystem.SDSS_Std, PhotometricSystem.PanSTARRS1_Std,
              PhotometricSystem.Sky_Mapper]      # QC-only (never filled)
        df = _with_timeout(generate, [str(self._dr3_id)], kind='xp',
                           photometric_system=ps, error_correction=True,
                           save_file=False)
        if df is None or not len(df):
            logger.info('no XP continuous spectrum for %s; gap-filling '
                        'skipped', self._dr3_id)
            return
        row = df.iloc[0]

        # QC pass first: XP synthetics are epoch-2016 Gaia measurements of
        # the SAME source, so an observed catalog band that disagrees with
        # its own XP synthetic by > 1 mag is a wrong/split crossmatch (the
        # high-proper-motion disease: PS1/SDSS mean objects split fast
        # movers) or a blend -- no survey calibration or stellar variability
        # short of a Mira explains 1 mag. Drop it; the fill loop below then
        # treats the band as uncovered and the XP value takes its place.
        # Threshold is PM-aware: for ordinary stars 1.0 mag (nothing short
        # of a Mira explains more), but a star moving > 1"/yr smears across
        # the multi-epoch mean objects of ground surveys (SkyMapper/PS1/
        # SDSS split or trail its detections -- SCR 1845's SkyMapper riz
        # came out 0.45-0.97 mag faint and anchored the whole fit wrong),
        # while the XP synthetic is a single-epoch measurement of the same
        # source. 0.25 mag of disagreement is already damning there.
        _pm = np.hypot(float(getattr(self, '_pmra', None) or 0.0),
                       float(getattr(self, '_pmdec', None) or 0.0))
        qc_thr = 0.25 if _pm > 1000.0 else 1.0
        qc_maps = {**self._XP_SYSTEMS, **self._XP_QC_SYSTEMS}
        for sys_label, bands in qc_maps.items():
            for gband, target in bands.items():
                ent = self._magnitudes.get(target)
                synth = row.get(f'{sys_label}_mag_{gband}')
                if ent is None or synth is None or not np.isfinite(synth):
                    continue
                if abs(ent[0] - (float(synth)
                                 + self._XP_MAG_OFFSET.get(target, 0.0))) \
                        > qc_thr:
                    del self._magnitudes[target]
                    print(colored(
                        f'\t\t*** {target} catalog mag {ent[0]:.2f} is '
                        f'>{qc_thr:.2f} mag from its XP synthetic '
                        f'{float(synth):.2f} -- wrong/split crossmatch '
                        '(high-PM?); dropped. ***', 'yellow'))

        obs_loglam = []
        for b in self._magnitudes:
            if b in self._XP_COVERAGE_EXCLUDE:
                continue
            try:
                lam = get_effective_wavelength(b)
            except Exception:
                continue
            if np.isfinite(lam) and lam > 0:
                obs_loglam.append(np.log(lam))
        obs_loglam = np.asarray(obs_loglam)

        filled = []
        for sys_label, bands in self._XP_SYSTEMS.items():
            for gband, target in bands.items():
                if target in self._magnitudes:
                    continue
                mag = row.get(f'{sys_label}_mag_{gband}')
                if mag is None or not np.isfinite(mag):
                    continue
                err = row.get(f'{sys_label}_mag_error_{gband}')
                if err is None or not np.isfinite(err):
                    fl = row.get(f'{sys_label}_flux_{gband}')
                    fe = row.get(f'{sys_label}_flux_error_{gband}')
                    err = (1.0857 * fe / fl
                           if (fl is not None and fe is not None
                               and np.isfinite(fl) and np.isfinite(fe)
                               and fl > 0) else None)
                if err is None or not np.isfinite(err) \
                        or err > self._XP_MAX_ERR:
                    continue
                lam = get_effective_wavelength(target)
                min_um = self._XP_MIN_UM
                bp = self._magnitudes.get('Gaia_BP',
                                          self._magnitudes.get('GaiaDR2v2_BP'))
                rp = self._magnitudes.get('Gaia_RP',
                                          self._magnitudes.get('GaiaDR2v2_RP'))
                if bp is not None and rp is not None \
                        and (bp[0] - rp[0]) > self._XP_RED_BPRP:
                    min_um = self._XP_RED_MIN_UM
                if not np.isfinite(lam) or lam < min_um:
                    continue
                if obs_loglam.size and np.min(
                        np.abs(np.log(lam) - obs_loglam)) \
                        < self._XP_GAP_LOGLAM:
                    continue
                mag = float(mag) + self._XP_MAG_OFFSET.get(target, 0.0)
                floor = self._XP_BAND_FLOOR.get(target, self._XP_SYS_FLOOR)
                self._add_mag(target, mag, float(np.hypot(err, floor)))
                # A filled band covers its wavelength too -- stops a second
                # synthetic system from stacking a near-duplicate next to it.
                obs_loglam = np.append(obs_loglam, np.log(lam))
                filled.append(target)
        self._xp_filled = filled
        if filled:
            print(colored(
                '\t\t*** Gaia XP synthetic photometry filled '
                f'{len(filled)} uncovered band(s): {", ".join(filled)} '
                '(disable with ignore=["XP"]) ***', 'cyan'))

    # DESI/BOSS optical spectro-photometry fill: the faint-end continuation
    # of the XP ladder. Only fires for G > _OPTSPEC_MIN_G (XP owns the
    # bright end with calibrated standardized-system synthetics; fibre
    # spectro-photometry is not zero-point calibrated to the same level).
    _OPTSPEC_MIN_G = 16.0
    _OPTSPEC_MAX_ERR = 0.05
    # Per-(release, band) zero-points/floors: a calibration campaign per
    # data release (the XP-campaign template) populates these. Until then
    # offsets stay 0 and every fill carries the conservative system floor
    # measured live against PS1 (18 DESI-DR1 MWS stars, rms 0.070 mag,
    # per-band means within 0.06 -- a blue-to-red flux-cal tilt).
    _OPTSPEC_MAG_OFFSET = {}
    _OPTSPEC_BAND_FLOOR = {}
    _OPTSPEC_SYS_FLOOR = 0.07

    def _fetch_optspec(self, which):
        """Synthesize optical photometry from DESI/BOSS spectra (G > 16).

        Same gap rule and Gaia-band exclusion as the XP fill; only the
        synthetic-mag source differs (a real flux-calibrated spectrum
        convolved through the registry curves instead of GaiaXPy). Fills are
        recorded in ``_xp_filled`` -- they are spectrophotometry, so
        ``Fitter.spectra = False`` must drop them with the XP fills.
        """
        from termcolor import colored
        from . import _optspec
        from ..phot_utils import get_effective_wavelength
        g = (self._magnitudes.get('Gaia_G')
             or self._magnitudes.get('GaiaDR2v2_G'))
        if g is None or float(g[0]) <= self._OPTSPEC_MIN_G:
            return
        coord = self._propagated_coord(2017.0)   # DESI/BOSS epochs ~2015-21
        fetch = _optspec.fetch_desi if which == 'DESI' else _optspec.fetch_boss
        sid = f'{which.lower()}_{self._gaia_id}' if self._gaia_id else None
        spec = fetch(float(coord.ra.deg), float(coord.dec.deg),
                     source_id=sid)
        if spec is None:
            return
        wave, flux, ivar = spec
        # XP gap rule, verbatim: a band already observed/filled within
        # _XP_GAP_LOGLAM in log-lambda blocks a synthetic at that wavelength.
        obs_loglam = []
        for b in self._magnitudes:
            if b in self._XP_COVERAGE_EXCLUDE:
                continue
            try:
                lam = get_effective_wavelength(b)
            except Exception:
                continue
            if np.isfinite(lam) and lam > 0:
                obs_loglam.append(np.log(lam))
        obs_loglam = np.asarray(obs_loglam)
        syn = _optspec.synth_phot(wave, flux, ivar,
                                  _optspec.default_fill_bands())
        filled = []
        for band in sorted(syn, key=get_effective_wavelength):
            mag, err = syn[band]
            if band in self._magnitudes or err > self._OPTSPEC_MAX_ERR:
                continue
            lam = get_effective_wavelength(band)
            if obs_loglam.size and np.min(np.abs(np.log(lam) - obs_loglam)) \
                    < self._XP_GAP_LOGLAM:
                continue
            mag += self._OPTSPEC_MAG_OFFSET.get((which, band), 0.0)
            floor = self._OPTSPEC_BAND_FLOOR.get(
                (which, band), self._OPTSPEC_SYS_FLOOR)
            self._add_mag(band, float(mag), float(np.hypot(err, floor)))
            obs_loglam = np.append(obs_loglam, np.log(lam))
            filled.append(band)
        if filled:
            if not hasattr(self, '_xp_filled') or self._xp_filled is None:
                self._xp_filled = []
            self._xp_filled = list(self._xp_filled) + filled
            print(colored(
                f'\t\t*** {which} spectro-photometry filled '
                f'{len(filled)} band(s): {", ".join(filled)} '
                f'(disable with ignore=["{which}"]) ***', 'cyan'))

    _IRS_EPOCH = 2006.0          # mid Spitzer IRS cryo mission (2003-2009)

    def _fetch_cassis(self):
        """CASSIS/IRS low-res super-band photometry at the PM-propagated
        position. Extraction + binning live in ``_cassis``. All IRS bands are
        >= 5 um, so ``_add_mag`` routes them straight to the star's IR-excess
        set (config.irx_bands); none enter the fit."""
        from termcolor import colored
        from . import _cassis
        c = self._propagated_coord(self._IRS_EPOCH)
        res = _cassis.fetch_spectrum(float(c.ra.deg), float(c.dec.deg))
        if res is None:
            logger.info('CASSIS: no IRS low-res spectrum at this position')
            return
        lam, f, e = res
        added = []
        for band, (mag, mag_e, n) in _cassis.superband_mags(lam, f, e).items():
            if band not in self._magnitudes:
                self._add_mag(band, mag, mag_e)      # irx_bands -> excess set
                added.append(f'{band}({n})')
        self._cassis_added = added
        if added:
            print(colored(
                '\t\t*** CASSIS/IRS spectro-photometry added '
                f'{len(added)} IR super-band(s): {", ".join(added)} '
                '(disable with ignore=["CASSIS"]) ***', 'cyan'))

    # GALEX 10%-nonlinearity (saturation) limits, Morrissey et al. 2007:
    # FUV 13.73, NUV 13.85 -- rounded to 14 with margin. A catalog GALEX mag
    # BRIGHTER than this is unreliable; IUE replaces it.
    _IUE_SAT_FUV = 14.0
    _IUE_SAT_NUV = 14.0
    _IUE_EPOCH = 1987.0          # mid IUE mission (1978-1996)

    def _fetch_iue(self):
        """Synthesize GALEX FUV/NUV from IUE/INES spectra for bright stars.

        Fires only when a GALEX band is absent OR present but brighter than
        the saturation limit (then the catalog value is unreliable and the
        IUE synthesis REPLACES it, loudly). Unsaturated catalog GALEX is
        never touched."""
        from termcolor import colored
        from . import _iue
        fuv = self._magnitudes.get('GALEX_FUV')
        nuv = self._magnitudes.get('GALEX_NUV')
        need = {
            'GALEX_FUV': fuv is None or float(fuv[0]) < self._IUE_SAT_FUV,
            'GALEX_NUV': nuv is None or float(nuv[0]) < self._IUE_SAT_NUV,
        }
        if not any(need.values()):
            return
        c = self._propagated_coord(self._IUE_EPOCH)
        res = _iue.fetch_spectrum(float(c.ra.deg), float(c.dec.deg))
        if res is None:
            return
        syn = _iue.synth_galex(*res)
        for band, (mag, err) in syn.items():
            if not need.get(band):
                continue
            cur = self._magnitudes.get(band)
            if cur is not None:
                del self._magnitudes[band]
                print(colored(
                    f'\t\t*** {band} = {float(cur[0]):.2f} is brighter than '
                    'the GALEX saturation limit -- REPLACED by the IUE/INES '
                    f'synthesis ({mag:.2f} +/- {err:.2f}) ***', 'yellow'))
            else:
                print(colored(
                    f'\t\t*** {band} filled from IUE/INES: {mag:.2f} +/- '
                    f'{err:.2f} (disable with ignore=["IUE"]) ***', 'cyan'))
            self._add_mag(band, float(mag), float(err))

    # SPHEREx usable point-source window in Vega Ks (saturation flags begin
    # ~9; all-sky 5-sigma depth ~16.5 at 2 um).
    _SPX_KS_BRIGHT = 8.5
    _SPX_KS_FAINT = 16.5
    _SPX_EPOCH = 2025.83         # mid-DR1 (_spherex.RELEASES); PM offsets within +-0.52 yr << 1 px

    def _fetch_spherex(self):
        """SPHEREx DR1 super-band photometry at the PM-propagated position.

        Extraction + binning live in ``_spherex``; this guard-rails it: a
        Gaia id and a 2MASS Ks inside the usable brightness window are
        required (brighter saturates, fainter drowns). The four <= 2.4 um
        bands enter the fit; the red bands are routed to the IR-excess set
        by ``Star.add_mag``-equivalent logic downstream (irx_bands).
        """
        from termcolor import colored
        if self._gaia_id is None:
            return
        ks = self._magnitudes.get('2MASS_Ks')
        if ks is None:
            logger.info('SPHEREx skipped: no 2MASS Ks to check the '
                        'brightness window')
            return
        if not (self._SPX_KS_BRIGHT <= ks[0] <= self._SPX_KS_FAINT):
            logger.info('SPHEREx skipped: Ks=%.2f outside the usable window '
                        '(%.1f-%.1f)', ks[0], self._SPX_KS_BRIGHT,
                        self._SPX_KS_FAINT)
            return
        from . import _spherex
        c = self._propagated_coord(self._SPX_EPOCH)
        # The target's Ks lets the extraction predict, from catalogued
        # neighbours, whether its aperture is contaminated; crowded fields are
        # then measured by forced ePSF photometry. `meta` is the SPHEREx
        # quality record: method, predicted contamination, neighbours fitted.
        meta = {}
        lam, f, e = _spherex.extract_spectrum(
            float(c.ra.deg), float(c.dec.deg), int(self._dr3_id or self._gaia_id),
            ks=float(ks[0]), epoch=self._SPX_EPOCH, meta=meta,
            position=lambda ep: (self._propagated_coord(ep).ra.deg,
                                 self._propagated_coord(ep).dec.deg))
        self._spherex_meta = meta
        if not len(lam):
            logger.info('SPHEREx: no clean exposures for this position')
            return
        added = []
        for band, (mag, mag_e, n) in _spherex.superband_mags(lam, f, e).items():
            if band not in self._magnitudes:
                self._add_mag(band, mag, mag_e)
                added.append((band, n))
        # Gaia neighbours inside the extraction aperture (issue #55, check 3).
        removed = self._apply_spherex_contamination_qc(
            [b for b, _ in added], method=meta.get('method', 'aperture'))
        added = [f'{b}({n})' for b, n in added if b not in removed]
        self._spherex_added = added
        if added:
            rel = (meta.get('release') or 'cached').replace('spherex_', '').upper()
            print(colored(
                f'\t\t*** SPHEREx ({rel}) spectro-photometry added '
                f'{len(added)} super-band(s): {", ".join(added)} '
                '(disable with ignore=["SPHEREX"]) ***', 'cyan'))

    def _query_spectroscopic_priors(self):
        """Assemble spectroscopic priors (Teff, logg, [Fe/H]).

        With ``feh_source == "hypatia"`` (default) the Hypatia Catalog is the
        first link: if it gives Teff, logg AND [Fe/H] for the star it is the
        hit (source "Hypatia", Teff/logg errors 150 K / 0.3 dex, no later
        link is queried). Otherwise Teff/logg come from the survey priority
        chain (first match wins): PASTEL > APOGEE DR17 > GALAH DR3 > RAVE DR6
        > LAMOST DR11, and a Hypatia [Fe/H] still overrides the chain's.

        With ``feh_source == "survey"`` Hypatia is never queried and the
        chain's own [Fe/H] is used. The Hypatia composition is requested once
        per star.
        """
        hyp = None
        if self._feh_source == "hypatia":
            hyp = self._query_hypatia()

        base = None
        if hyp is not None:
            star = self._query_hypatia_star()
            if star is not None:
                base = {"teff": star["teff"], "teff_err": star["teff_err"],
                        "logg": star["logg"], "logg_err": star["logg_err"],
                        "source": "Hypatia"}
                logger.info("Spectroscopic params from Hypatia (%s)",
                            star["matched_name"])

        if base is None:
            for query_fn, source_name in [
                (self._query_pastel, "PASTEL"),
                (self._query_apogee, "APOGEE_DR17"),
                (self._query_galah, "GALAH_DR3"),
                (self._query_rave, "RAVE_DR6"),
                (self._query_lamost, "LAMOST_DR11"),
            ]:
                result = query_fn()
                if result is not None:
                    result["source"] = source_name
                    base = result
                    logger.info("Spectroscopic params from %s", source_name)
                    break

        if hyp is not None:
            if base is None:
                base = {"teff": None, "teff_err": None,
                        "logg": None, "logg_err": None,
                        "source": None}
            base["feh"] = hyp["feh"]
            base["feh_err"] = hyp["feh_err"]
            base["feh_source"] = "Hypatia"
            base["feh_n_meas"] = hyp["n_meas"]
            base["feh_solarnorm"] = hyp["solarnorm"]
            base["feh_statistic"] = hyp["statistic"]
            base["feh_uncertainty"] = hyp["uncertainty"]
            logger.info("[Fe/H] from Hypatia: %.3f ± %.3f (n=%d, %s)",
                        hyp["feh"], hyp["feh_err"], hyp["n_meas"],
                        hyp["matched_name"])

        self._spectroscopic_params = base

    def _hypatia_names(self) -> list:
        tmass = self._ids.get("2MASS") if self._ids else None
        return [f"2MASS J{tmass}"] if tmass else []

    def _query_hypatia(self) -> dict | None:
        """Query the Hypatia Catalog for [Fe/H] using the configured options."""
        from ._hypatia import query_hypatia_feh
        return query_hypatia_feh(
            self._dr3_id, self._hypatia_names(),
            statistic=self._hypatia_statistic,
            uncertainty=self._hypatia_uncertainty,
            solarnorm=self._hypatia_solarnorm,
            floor=self._feh_floor,
        )

    def _query_hypatia_star(self) -> dict | None:
        """Query the Hypatia star endpoint for Teff and logg."""
        from ._hypatia import query_hypatia_star
        return query_hypatia_star(self._dr3_id, self._hypatia_names())

    def _query_apogee(self) -> dict | None:
        """Query APOGEE DR17 via VizieR (III/286/catalog) on the Gaia DR3 id.

        Crossmatches on the ``GaiaEDR3`` column. ``III/286/allstars`` is not a
        VizieR table, and a ``2MASS=`` constraint on ``III/286/catalog`` is
        silently ignored (no such column), returning unfiltered rows. A star
        can have several ASPCAP entries; the highest SNR wins.
        """
        if self._dr3_id is None:
            return None

        try:
            viz = _vizier_columns(["*", "e_Teff", "e_logg", "[Fe/H]",
                                   "e_[Fe/H]", "f_[Fe/H]", "SNR"])
            cat = _with_timeout(
                viz.query_constraints,
                catalog="III/286/catalog", GaiaEDR3=str(self._dr3_id),
            )
            if not cat or len(cat[0]) == 0:
                return None
            tbl = cat[0]
            if "SNR" in tbl.colnames:
                tbl.sort("SNR")
                tbl.reverse()
            return self._parse_apogee(tbl[0])
        except Exception as e:
            logger.warning("APOGEE DR17 query failed: %s", e)
            return None

    @staticmethod
    def _parse_apogee(row) -> dict | None:
        """Parse one III/286/catalog row (no network).

        Returns the direct [Fe/H], gated on its own flag ``f_[Fe/H] == 0``.
        ASPCAPFLAG is not a gate: its info bits fire on otherwise fine stars.
        """
        fe_flag = _col(row, "f_[Fe/H]")
        if fe_flag is not None:
            try:
                if int(fe_flag) != 0:
                    return None
            except (TypeError, ValueError):
                pass
        return Librarian._spectro_row(row)

    @staticmethod
    def _spectro_row(row) -> dict | None:
        """Teff, logg and [Fe/H] with errors, from VizieR bracket names."""
        teff = _col(row, "Teff")
        teff_e = _col(row, "e_Teff")
        logg = _col(row, "logg")
        logg_e = _col(row, "e_logg")
        feh = _col(row, "[Fe/H]")
        feh_e = _col(row, "e_[Fe/H]")
        if any(v is None or not np.isfinite(float(v)) for v in (teff, logg, feh)):
            return None
        return {
            "teff": float(teff),
            "teff_err": float(teff_e) if teff_e is not None else 100.0,
            "logg": float(logg),
            "logg_err": float(logg_e) if logg_e is not None else 0.2,
            "feh": float(feh),
            "feh_err": float(feh_e) if feh_e is not None else 0.1,
        }

    def _query_galah(self) -> dict | None:
        """Query GALAH DR3 via VizieR (J/MNRAS/506/150/stars) on the Gaia id.

        The ``.../catalog`` subtable does not exist and ``Source=`` matches no
        column. Errors and flags are non-default columns and are requested.
        """
        if self._dr3_id is None:
            return None

        try:
            viz = _vizier_columns(["*", "e_Teff", "e_logg", "e_[Fe/H]",
                                   "Flagsp", "q_[Fe/H]"])
            cat = _with_timeout(
                viz.query_constraints,
                catalog="J/MNRAS/506/150/stars", GaiaEDR3=str(self._dr3_id),
            )
            if not cat or len(cat[0]) == 0:
                return None
            return self._parse_galah(cat[0][0])
        except Exception as e:
            logger.warning("GALAH DR3 query failed: %s", e)
            return None

    @staticmethod
    def _parse_galah(row) -> dict | None:
        """Parse one J/MNRAS/506/150/stars row (no network): reject a flagged
        solution (``Flagsp != 0``) or [Fe/H] (``q_[Fe/H] != 0``)."""
        for flag_col in ("Flagsp", "q_[Fe/H]"):
            flag = _col(row, flag_col)
            if flag is not None:
                try:
                    if int(flag) != 0:
                        return None
                except (TypeError, ValueError):
                    pass
        return Librarian._spectro_row(row)

    def _query_rave(self) -> dict | None:
        """Query RAVE DR6 for spectroscopic Teff, logg, [Fe/H]."""
        rave_id = self._ids.get("RAVE")
        if rave_id is None:
            return None

        try:
            cat = _with_timeout(
                Vizier.query_constraints,
                catalog="III/283/madera", ObsID=str(rave_id),
            )
            if not cat or len(cat[0]) == 0:
                return None

            row = cat[0][0]
            qual = _col(row, "Qual")
            if qual is not None and int(qual) == 1:
                return None

            return {
                "teff": float(row["TeffmC"]),
                "teff_err": float(row["e_Teffm"]),
                "logg": float(row["loggmC"]),
                "logg_err": float(row["e_loggm"]),
                "feh": float(row["[m/H]mC"]),
                "feh_err": float(row["e_[m/H]m"]),
            }
        except Exception as e:
            logger.warning("RAVE DR6 query failed: %s", e)
            return None

    def _query_lamost(self) -> dict | None:
        """Query LAMOST DR11 LRS AFGK parameters via VizieR (V/162/dr11sl).

        Crossmatches via positional cone search since LAMOST has no
        pre-matched Gaia source_id. Requires SNR_g > 30. Asks for the
        parameter table by name: a cone on all of V/162 answers with the
        general LRS table (dr11l, no Teff/logg/[Fe/H]) first.
        """
        try:
            cats = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog=_LAMOST_TABLE,
            )
            try:
                cat = cats[_LAMOST_TABLE]
            except (TypeError, KeyError):
                return None
            if len(cat) == 0:
                return None

            cat.sort("_r")
            row = cat[0]

            # SNR quality cut
            snrg = _col(row, "snrg")
            if snrg is not None and float(snrg) < 30:
                return None

            teff = _col(row, "Teff")
            teff_e = _col(row, "e_Teff")
            logg = _col(row, "logg")
            logg_e = _col(row, "e_logg")
            feh = _col(row, "[Fe/H]")
            feh_e = _col(row, "e_[Fe/H]")

            if any(v is None for v in (teff, logg, feh)):
                return None

            return {
                "teff": float(teff),
                "teff_err": float(teff_e) if teff_e is not None else 100.0,
                "logg": float(logg),
                "logg_err": float(logg_e) if logg_e is not None else 0.2,
                "feh": float(feh),
                "feh_err": float(feh_e) if feh_e is not None else 0.1,
            }
        except Exception as e:
            logger.warning("LAMOST DR11 query failed: %s", e)
            return None

    def _query_pastel(self) -> dict | None:
        """Query PASTEL catalog via VizieR (B/pastel).

        Literature compilation of spectroscopic parameters. Positional match.
        Uses conservative default errors since many entries lack formal errors.
        """
        try:
            cats = _with_timeout(
                Vizier.query_region,
                self._coord, radius=self._search_radius, catalog="B/pastel/pastel",
            )
            if not cats or len(cats[0]) == 0:
                return None

            cats[0].sort("_r")
            row = cats[0][0]

            teff = _col(row, "Teff")
            logg = _col(row, "logg")
            feh = _col(row, "[Fe/H]")

            if any(v is None or not np.isfinite(float(v)) for v in (teff, logg, feh)):
                return None

            teff_e = _col(row, "e_Teff")
            logg_e = _col(row, "e_logg")
            feh_e = _col(row, "e_[Fe/H]")

            return {
                "teff": float(teff),
                "teff_err": float(teff_e) if teff_e is not None else 150.0,
                "logg": float(logg),
                "logg_err": float(logg_e) if logg_e is not None else 0.3,
                "feh": float(feh),
                "feh_err": float(feh_e) if feh_e is not None else 0.15,
            }
        except Exception as e:
            logger.warning("PASTEL query failed: %s", e)
            return None

    def _query_extinction(self):
        """Query max line-of-sight Av from SFD dustmap.

        SFD is purely 2D (line-of-sight integrated), so the distance kwarg
        is intentionally not passed. The SFDQuery instance is cached at
        module scope to avoid reloading ~600 MB of FITS per Star.
        """
        try:
            sfd = _DUSTMAP_CACHE.get("sfd")
            if sfd is None:
                from astroARIADNE.dustdata import dustmap_query
                sfd = dustmap_query("SFD")
                _DUSTMAP_CACHE["sfd"] = sfd
            coords = SkyCoord(self.ra, self.dec, unit=(u.deg, u.deg), frame='icrs')
            ebv = sfd(coords)
            self.Av = float(ebv) * _AV_PER_EBV_SFD
        except Exception as e:
            logger.warning("SFD extinction query failed: %s", e)
            self.Av = None

    # ── Helpers ──────────────────────────────────────────────────

    def _impute_zero_errors(self):
        """Impute errors for zero-error bands (matching ARIADNE).

        Computes the maximum relative flux error from bands with valid
        errors, adds 0.1, and assigns that relative error to zero-error
        bands. This mirrors ARIADNE's Star.extract_info() logic where
        mx_rel_er = max(flux_er / flux) + 0.1.
        """
        _LN10x04 = 0.4 * np.log(10)  # ≈ 0.9210

        good_rel = []
        for _band, (_mag, err) in self._magnitudes.items():
            if err > 0:
                good_rel.append(_LN10x04 * err)

        if not good_rel:
            return

        mx_rel = max(good_rel) + 0.1
        imputed = mx_rel / _LN10x04

        for band, (mag, err) in list(self._magnitudes.items()):
            if err <= 0:
                self._magnitudes[band] = (mag, imputed)

    def _add_mag(self, pyphot_name, mag, err, src=None):
        """Add magnitude. First-write-wins (catalog priority by query order)."""
        # ``src`` names the catalogue where it matters for the contamination
        # PSF lookup (SDSS_g/r/i are also APASS bands); recorded only for the
        # write that wins.
        if pyphot_name not in self._magnitudes:
            self._magnitudes[pyphot_name] = (mag, err)
            if src:
                self._band_src = {**self._band_src, pyphot_name: src}

    def _add_flux(self, pyphot_name, flux, err, unit):
        """Add a flux-density measurement (Jy/mJy/uJy) by converting it to a
        magnitude via the band's effective wavelength and zero-flux, then
        deferring to :meth:`_add_mag`.

        The far-IR catalogs (IRAS, AKARI, Spitzer, Herschel) report F_nu in
        janskys rather than Vega/AB magnitudes; this is the single intake point
        that turns them into the librarian's internal (mag, err) form. The
        conversion round-trips exactly with the Star's mag->flux step
        (flux = zero_flux * 10**(-0.4 mag)).
        """
        from ..phot_utils import get_zero_flux, get_effective_wavelength
        if flux is None:
            return
        try:
            flux = float(flux)
        except (TypeError, ValueError):
            return
        if not np.isfinite(flux) or flux <= 0:
            return
        fac = {"Jy": 1.0, "mJy": 1e-3, "uJy": 1e-6,
               "µJy": 1e-6, "10-3Jy": 1e-3}.get(unit)
        if fac is None:
            logger.warning("Unknown flux unit %r for %s", unit, pyphot_name)
            return
        lam = get_effective_wavelength(pyphot_name)
        z0 = get_zero_flux(pyphot_name)
        if not (np.isfinite(lam) and np.isfinite(z0) and z0 > 0):
            return
        f_lambda = ((flux * fac) * u.Jy).to(
            u.erg / u.s / u.cm**2 / u.um,
            equivalencies=u.spectral_density(lam * u.um)).value
        mag = -2.5 * np.log10(f_lambda / z0)
        try:
            e = float(err)
        except (TypeError, ValueError):
            e = None
        # Flux error -> magnitude error: dm = 1.0857 * sigma_F / F.
        emag = (1.0857 * e / flux) if (e is not None and np.isfinite(e)
                                       and e > 0) else 0.05
        self._add_mag(pyphot_name, mag, emag)

    def _print_summary(self):
        import random
        from termcolor import colored
        from ..phot_utils import get_effective_wavelength
        c = random.choice(['red', 'green', 'blue', 'yellow', 'grey', 'magenta', 'cyan', 'white'])
        t2 = "\t\t"
        t3 = "\t\t\t"

        def _filter_wavelength(b):
            try:
                return get_effective_wavelength(b)
            except Exception:
                return 99.0

        # Photometry table sorted by wavelength (like ARIADNE)
        bands = sorted(
            self._magnitudes.keys(),
            key=_filter_wavelength,
        )
        print(colored(f"{t2}--- Retrieved photometry ---", c))
        print(colored(f"{t2}{' Filter':^20s}\t{'Magnitude':>9s}\t{'Uncertainty':>11s}", c))
        print(colored(f"{t2}{'':->20s}\t{'-':->9s}\t{'-':->11s}", c))
        for band in bands:
            mag, err = self._magnitudes[band]
            print(colored(f"{t2}{band:^20s}\t{mag: ^9.4f}\t{err: ^11.4f}", c))
        for line in self._contamination_summary_lines():
            print(colored(f"{t2}{line}", "red"))

        # Stellar params — new color (matching ARIADNE's display_star_fin)
        c = random.choice(['red', 'green', 'blue', 'yellow', 'grey', 'magenta', 'cyan', 'white'])
        if self._gaia_id:
            print(colored(f"{t3}Gaia {self._release} ID : {self._gaia_id}", c))
            if self._release == "DR4" and self._dr3_id != self._gaia_id:
                print(colored(f"{t3}Gaia DR3 ID : {self._dr3_id}", c))
        if self._tic_id:
            print(colored(f"{t3}TIC : {self._tic_id}", c))
        if self._kic_id:
            print(colored(f"{t3}KIC : {self._kic_id}", c))
        if self._teff is not None:
            print(colored(f"{t3}Gaia Effective temperature : ", c), end='')
            print(colored(f"{self._teff:.3f} +/- {self._teff_e:.3f}", c))
        if self._radius_flame is not None:
            print(colored(f"{t3}Gaia Stellar radius : ", c), end='')
            print(colored(f"{self._radius_flame:.3f} +/- {self._radius_flame_e:.3f}", c))
        if self._luminosity is not None:
            print(colored(f"{t3}Gaia Stellar Luminosity : ", c), end='')
            print(colored(f"{self._luminosity:.3f} +/- {self._luminosity_e:.3f}", c))
        if self._parallax is not None:
            print(colored(f"{t3}Gaia Parallax : ", c), end='')
            print(colored(f"{self._parallax:.3f} +/- {self._parallax_e:.3f}", c))
        if self._distance is not None:
            print(colored(f"{t3}Bailer-Jones distance : ", c), end='')
            print(colored(f"{self._distance:.3f} +/- {self._distance_e:.3f}", c))
        if self._ruwe is not None:
            print(colored(f"{t3}Gaia RUWE : ", c), end='')
            print(colored(f"{self._ruwe:.3f}", c))
            if self._ruwe > _RUWE_BINARITY_THRESH:
                print(colored(
                    f"{t3}*** WARNING: RUWE = {self._ruwe:.2f} > "
                    f"{_RUWE_BINARITY_THRESH}: the Gaia single-star astrometric "
                    f"solution fits poorly -- almost always an unresolved "
                    f"companion or perturbed astrometry. The parallax (and the "
                    f"SED distance and radius derived from it) is unreliable; "
                    f"this star may be an unresolved binary. ***", "yellow"))
        if hasattr(self, 'Av') and self.Av is not None:
            print(colored(f"{t3}Maximum Av : ", c), end='')
            print(colored(f"{self.Av:.3f}", c))
        print()
        print()

    # ── Properties ───────────────────────────────────────────────

    @property
    def parallax(self) -> tuple[float, float] | None:
        """(parallax_mas, error_mas), zero-point corrected: Lindegren+21 global
        offset for DR3, the archive's tentative_parallax_bias for DR4."""
        if self._parallax is None:
            return None
        return (self._parallax, self._parallax_e)

    @property
    def ruwe(self) -> float | None:
        """Gaia DR3 RUWE (Renormalised Unit Weight Error). Above
        ``_RUWE_BINARITY_THRESH`` (1.4) the single-star astrometric solution
        fits poorly -- typically an unresolved binary or perturbed astrometry."""
        return self._ruwe

    @property
    def astrometric_excess_noise_sig(self) -> float | None:
        """Gaia DR3 significance of the astrometric excess noise."""
        return self._aen_sig

    @property
    def non_single_star(self) -> float | None:
        """Gaia DR3 non_single_star flag (> 0: a DR3 NSS solution)."""
        return self._nss

    @property
    def teff(self) -> tuple[float, float] | None:
        """(Teff_K, error_K) from Gaia GSP-Phot."""
        if self._teff is None:
            return None
        return (self._teff, self._teff_e or 100.0)

    @property
    def radius(self) -> tuple[float, float] | None:
        """(R_Rsun, error_Rsun) from FLAME (5x inflated error)."""
        if self._radius_flame is None:
            return None
        return (self._radius_flame, self._radius_flame_e)

    @property
    def luminosity(self) -> tuple[float, float] | None:
        """(L_Lsun, error_Lsun) from FLAME."""
        if self._luminosity is None:
            return None
        return (self._luminosity, self._luminosity_e)

    @property
    def mass(self) -> tuple[float, float] | None:
        """(M_Msun, error_Msun) from FLAME."""
        if self._mass is None:
            return None
        return (self._mass, self._mass_e)

    @property
    def age(self) -> tuple[float, float] | None:
        """(age_Gyr, error_Gyr) from FLAME."""
        if self._age is None:
            return None
        return (self._age, self._age_e)

    @property
    def distance(self) -> tuple[float, float] | None:
        """(distance_pc, error_pc) from Bailer-Jones EDR3."""
        if self._distance is None:
            return None
        return (self._distance, self._distance_e)

    @property
    def magnitudes(self) -> dict[str, tuple[float, float]]:
        """{'pyphot_filter_name': (mag, error)}."""
        return dict(self._magnitudes)

    @property
    def contamination(self) -> dict:
        """{band: {c, status, fwhm | aperture, neighbours}} from the Gaia
        neighbour checks (SPHEREx records carry ``aperture``, the extraction
        radius in arcsec, and may have status 'deblended'); bands without a
        PSF entry (and Gaia's own) are absent."""
        return {b: dict(r) for b, r in self._contamination.items()}

    @property
    def xmatch_flags(self) -> dict:
        """{catalogue: {number_of_mates, number_of_neighbours, status}}."""
        return {c: dict(r) for c, r in self._xmatch_flags.items()}

    @property
    def gaia_id(self) -> int | None:
        return self._gaia_id

    @property
    def gaia_release(self) -> str:
        """Gaia release ("DR3" or "DR4") the astrometry and photometry came from."""
        return self._release

    @property
    def gaia_dr3_id(self) -> int | None:
        """DR3 source_id (the id itself for DR3; the dr3_neighbourhood
        mapping for DR4, None when unmapped)."""
        return self._dr3_id

    @property
    def tic_id(self) -> int | None:
        return self._tic_id

    @property
    def spectroscopic_params(self) -> dict | None:
        """Spectroscopic params dict with source tag, or None.

        Keys: teff, teff_err, logg, logg_err, feh, feh_err, source.
        """
        return dict(self._spectroscopic_params) if self._spectroscopic_params else None

    @property
    def rave_params(self) -> dict | None:
        """RAVE DR6 spectroscopic params, or None. Backward-compatible."""
        if (
            self._spectroscopic_params is not None
            and self._spectroscopic_params.get("source") == "RAVE_DR6"
        ):
            return dict(self._spectroscopic_params)
        return None

