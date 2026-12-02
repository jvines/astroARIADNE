"""Gaia data-release handling: DR4 (default) and DR3.

Gaia DR4 (public 2026-12-02) is reachable through the ESA TAP only (VizieR has
no DR4 catalogue yet), so the DR4 path builds ADQL for ``gaiadr4`` and feeds
the same VizieR-named rows the DR3 parsers already read. Pure helpers only: no
network access here, everything is unit-testable. The facts behind the
choices (verified against the DR4 documentation, 2026-12-02):

* ~3.5 M sources whose astrometry comes from an NSS solution have NULL
  parallax/pm/ruwe in ``gaia_source``; the values sit in
  ``nss_acceleration_astro`` / ``nss_two_body_orbit``. The main-row query
  COALESCEs them.
* DR4 does not use the Lindegren+2021 zero point. ``gaia_source`` carries a
  per-source ``tentative_parallax_bias`` that is *subtracted* from the parallax.
* The archive G/BP/RP were made with the provisional v3.4 passbands; adding
  G +0.0036, BP +0.0060, RP +0.0000 puts them on the v3.5 DR4 system (DR4
  docs, sec. 5.4.2.3, eqs 5.26-5.28).
* DR3 and DR4 source_ids are not guaranteed identical:
  ``gaiadr4.dr3_neighbourhood`` maps them.
"""

import numpy as np

RELEASES = ("DR3", "DR4")
DEFAULT_RELEASE = "DR4"

# Gaia DR4 reference epoch (DR3 was 2016.0).
REF_EPOCH = {"DR3": 2016.0, "DR4": 2017.5}

# Archive -> v3.5 DR4 photometric system, mag (added to the archive values).
DR4_PHOT_OFFSET = {"G": 0.0036, "BP": 0.0060, "RP": 0.0000}

# astrometry_origin values of DR4 sources whose gaia_source parallax is NULL.
NSS_ORIGINS = ("nss_acceleration_astro", "nss_two_body_orbit")


def check_release(release):
    """Normalise ``release`` to "DR3" or "DR4"; ValueError otherwise."""
    rel = str(release).upper().replace("GAIA", "").replace(" ", "")
    if rel not in RELEASES:
        raise ValueError(
            f"Gaia release must be one of {RELEASES}, got {release!r}")
    return rel


def source_table(release):
    return "gaiadr4.gaia_source" if release == "DR4" else "gaiadr3.gaia_source"


# ── DR4 ADQL ─────────────────────────────────────────────────────────────────

def dr4_main_adql(source_id):
    """DR4 single-source row, NSS-fallback COALESCEd for parallax/pm/ruwe.

    A source can have several ``nss_two_body_orbit`` rows; ``TOP 1`` keeps one
    (the most significant) so the result is never duplicated.
    """
    return (
        "SELECT TOP 1 g.source_id, g.ra, g.dec, "
        "COALESCE(g.pmra, a.pmra, o.pmra) AS pmra, "
        "COALESCE(g.pmdec, a.pmdec, o.pmdec) AS pmdec, "
        "COALESCE(g.parallax, a.parallax, o.parallax) AS parallax, "
        "COALESCE(g.parallax_error, a.parallax_error, o.parallax_error) "
        "AS parallax_error, "
        "COALESCE(g.ruwe, a.ruwe) AS ruwe, "
        "g.tentative_parallax_bias, g.astrometry_origin, g.ref_epoch, "
        "g.phot_g_mean_mag, g.phot_g_mean_flux_over_error, "
        "g.phot_bp_mean_mag, g.phot_bp_mean_flux_over_error, "
        "g.phot_rp_mean_mag, g.phot_rp_mean_flux_over_error "
        "FROM gaiadr4.gaia_source AS g "
        "LEFT JOIN gaiadr4.nss_acceleration_astro AS a "
        "ON a.source_id = g.source_id "
        "LEFT JOIN gaiadr4.nss_two_body_orbit AS o "
        "ON o.source_id = g.source_id "
        f"WHERE g.source_id = {int(source_id)} "
        "ORDER BY o.significance DESC")


def dr4_flame_adql(source_id):
    """FLAME (radius, luminosity, mass, age) from ``gaiadr4.ap_xp``."""
    cols = ", ".join(f"{c}, {c}_lower, {c}_upper" for c in
                     ("radius_flame", "lum_flame", "mass_flame", "age_flame"))
    return (f"SELECT {cols} FROM gaiadr4.ap_xp "
            f"WHERE source_id = {int(source_id)}")


def dr3_of_dr4_adql(dr4_id):
    """``dr3_neighbourhood`` rows of a DR4 source (DR4 -> DR3)."""
    return ("SELECT source_id, dr3_source_id, angular_distance, probable_match "
            f"FROM gaiadr4.dr3_neighbourhood WHERE source_id = {int(dr4_id)}")


def dr4_of_dr3_adql(dr3_id):
    """``dr3_neighbourhood`` rows of a DR3 source (DR3 -> DR4)."""
    return ("SELECT source_id, dr3_source_id, angular_distance, probable_match "
            f"FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id = {int(dr3_id)}")


def cone_resolve_adql(ra, dec, radius_deg, release):
    """Nearest source to (ra, dec) [deg] within ``radius_deg``."""
    return (
        "SELECT TOP 1 source_id, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) "
        f"AS ang_sep FROM {source_table(release)} "
        "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) "
        "ORDER BY ang_sep ASC")


# ── id mapping ───────────────────────────────────────────────────────────────

def _truthy(v):
    try:
        return bool(v) and not np.ma.is_masked(v)
    except (TypeError, ValueError):
        return False


def _num(v, default=np.inf):
    try:
        if v is None or np.ma.is_masked(v):
            return default
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _select(rows, pick_col, same_id):
    """The spec's rule: probable_match=True with the smallest angular_distance;
    else the row whose DR3 and DR4 ids are identical; else None."""
    rows = list(rows or [])
    prob = [r for r in rows if _truthy(r.get("probable_match"))]
    if prob:
        best = min(prob, key=lambda r: _num(r.get("angular_distance")))
        return int(best[pick_col])
    for r in rows:
        if int(r["source_id"]) == int(r["dr3_source_id"]) == int(same_id):
            return int(same_id)
    return None


def select_dr3_id(rows, dr4_id):
    """DR3 id of a DR4 source from its ``dr3_neighbourhood`` rows, or None."""
    return _select(rows, "dr3_source_id", dr4_id)


def select_dr4_id(rows, dr3_id):
    """DR4 id of a DR3 source from its ``dr3_neighbourhood`` rows, or None."""
    return _select(rows, "source_id", dr3_id)


# ── corrections ──────────────────────────────────────────────────────────────

def dr4_corrected_parallax(parallax, bias):
    """DR4 parallax minus ``tentative_parallax_bias`` (mas).

    ``bias`` NULL/NaN -> no correction (returns ``(parallax, False)``); the
    flag says whether a correction was applied.
    """
    b = _num(bias, default=None)
    if b is None:
        return float(parallax), False
    return float(parallax) - b, True


def dr4_mag(band, mag):
    """Archive DR4 magnitude -> v3.5 DR4 system (``band`` G, BP or RP)."""
    return float(mag) + DR4_PHOT_OFFSET[band]
