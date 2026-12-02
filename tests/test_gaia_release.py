"""Gaia DR4 / DR3 release handling: ADQL, parallax zero point, photometric
offsets, DR3<->DR4 id mapping, release plumbing. Offline except the single
live smoke test, which skips when the archive is unreachable or overloaded."""
import inspect
import time
from unittest.mock import MagicMock, patch

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

import astroARIADNE.librarian._api as api
import astroARIADNE.librarian._gaia_release as rel
from astroARIADNE.librarian._api import GaiaQueryError, Librarian

SMOKE_ID = 6837758363830179328
COORD = SkyCoord(ra=10.0, dec=-20.0, unit="deg")

DR4_ROW = {
    "source_id": 111, "ra": 10.0, "dec": -20.0, "pmra": 5.0, "pmdec": -3.0,
    "parallax": 10.0, "parallax_error": 0.1, "ruwe": 1.1,
    "tentative_parallax_bias": -0.05, "astrometry_origin": "astrometry_single",
    "ref_epoch": 2017.5,
    "phot_g_mean_mag": 8.5, "phot_g_mean_flux_over_error": 5000.0,
    "phot_bp_mean_mag": 8.9, "phot_bp_mean_flux_over_error": 2000.0,
    "phot_rp_mean_mag": 8.0, "phot_rp_mean_flux_over_error": 3000.0,
}
FLAME = {f"{n}_flame{s}": v for n, v in
         (("radius", 1.0), ("lum", 1.5), ("mass", 1.0), ("age", 4.6))
         for s in ("", "_lower", "_upper")}


# ── ADQL ────────────────────────────────────────────────────────────────────

def test_dr4_main_adql_uses_dr4_tables_and_nss_fallback():
    q = rel.dr4_main_adql(SMOKE_ID)
    assert "FROM gaiadr4.gaia_source AS g" in q
    assert "gaiadr3" not in q
    assert "tentative_parallax_bias" in q
    assert "LEFT JOIN gaiadr4.nss_acceleration_astro AS a" in q
    assert "LEFT JOIN gaiadr4.nss_two_body_orbit AS o" in q
    assert "COALESCE(g.parallax, a.parallax, o.parallax) AS parallax" in q
    assert "COALESCE(g.ruwe, a.ruwe) AS ruwe" in q
    assert f"WHERE g.source_id = {SMOKE_ID}" in q
    assert "TOP 1" in q                   # several orbit rows: never duplicated
    for gone in ("phot_bp_rp_excess_factor", "astrometric_params_solved",
                 "teff_gspphot"):
        assert gone not in q


def test_dr4_flame_and_neighbourhood_adql():
    assert "FROM gaiadr4.ap_xp" in rel.dr4_flame_adql(5)
    assert "radius_flame_lower" in rel.dr4_flame_adql(5)
    assert "astrophysical_parameters" not in rel.dr4_flame_adql(5)
    q = rel.dr3_of_dr4_adql(7)
    assert "gaiadr4.dr3_neighbourhood" in q and "WHERE source_id = 7" in q
    assert "probable_match" in q and "angular_distance" in q
    assert "WHERE dr3_source_id = 9" in rel.dr4_of_dr3_adql(9)


def test_cone_resolve_adql_follows_release():
    assert "FROM gaiadr4.gaia_source" in rel.cone_resolve_adql(1, 2, .001, "DR4")
    assert "FROM gaiadr3.gaia_source" in rel.cone_resolve_adql(1, 2, .001, "DR3")


def test_contamination_cone_follows_release():
    lib = Librarian.__new__(Librarian)
    lib._coord = COORD
    lib._gaia_ra, lib._gaia_dec = 10.0, -20.0
    lib._release = "DR4"
    assert "FROM gaiadr4.gaia_source" in lib._gaia_cone_adql()
    lib._release = "DR3"
    assert "FROM gaiadr3.gaia_source" in lib._gaia_cone_adql()


def test_release_validation():
    assert rel.check_release("dr4") == "DR4"
    assert rel.check_release("DR3") == "DR3"
    with pytest.raises(ValueError):
        rel.check_release("DR2")
    sig = inspect.signature(Librarian.__init__)
    assert sig.parameters["release"].default == "DR4"
    assert sig.parameters["gaia_id_release"].default is None


# ── parallax zero point and photometric offsets ─────────────────────────────

def test_dr4_parallax_subtracts_tentative_bias():
    assert rel.dr4_corrected_parallax(10.0, -0.05) == (pytest.approx(10.05), True)
    assert rel.dr4_corrected_parallax(10.0, 0.02) == (pytest.approx(9.98), True)
    assert rel.dr4_corrected_parallax(10.0, None) == (10.0, False)
    assert rel.dr4_corrected_parallax(10.0, np.nan) == (10.0, False)
    assert rel.dr4_corrected_parallax(10.0, np.ma.masked) == (10.0, False)


def test_dr4_photometric_offsets():
    assert rel.dr4_mag("G", 10.0) == pytest.approx(10.0036)
    assert rel.dr4_mag("BP", 10.0) == pytest.approx(10.0060)
    assert rel.dr4_mag("RP", 10.0) == pytest.approx(10.0)
    d4 = api._vizier_gaia_main(DR4_ROW, "DR4")
    assert d4["Gmag"] == pytest.approx(8.5036)
    assert d4["BPmag"] == pytest.approx(8.906)
    assert d4["RPmag"] == pytest.approx(8.0)
    assert d4["tentative_parallax_bias"] == -0.05
    # no photometric offsets (nor DR3-only corrections) on DR3
    d3 = api._vizier_gaia_main(DR4_ROW, "DR3")
    assert d3["Gmag"] == 8.5 and d3["BPmag"] == 8.9
    assert "tentative_parallax_bias" not in d3


def _shell(release):
    lib = Librarian.__new__(Librarian)
    lib._release = release
    lib._gaia_id = 111
    lib._gaia_dr3_id = 111 if release == "DR3" else None
    lib._gaia_id_release = None
    lib._magnitudes = {}
    lib._coord = COORD
    lib._search_radius = 3 * u.arcsec
    for a in ("parallax", "parallax_e", "gaia_ra", "gaia_dec", "teff",
              "teff_e", "radius_flame", "radius_flame_e", "luminosity",
              "luminosity_e", "mass", "mass_e", "age", "age_e"):
        setattr(lib, "_" + a, None)
    return lib


def _run_dr4(row, flame=FLAME):
    def esa(adql):
        if "ap_xp" in adql:
            return dict(flame)
        if "gaiadr4.gaia_source" in adql:
            return dict(row) if row is not None else None
        raise AssertionError(adql)
    vizier = MagicMock()
    vizier.query_constraints.side_effect = AssertionError("DR4 never uses VizieR")
    lib = _shell("DR4")
    with patch.object(api, "Vizier", vizier), \
            patch.object(api, "_esa_first_row", side_effect=esa) as m:
        lib._query_gaia_params()
    return lib, m


def test_librarian_dr4_parallax_photometry_and_flame():
    lib, m = _run_dr4(DR4_ROW)
    assert lib._parallax == pytest.approx(10.05)
    assert lib._parallax_e == pytest.approx(np.hypot(0.1, api._PLX_SYS_ERR))
    assert lib._magnitudes["Gaia_G"][0] == pytest.approx(8.5036)
    assert lib._magnitudes["Gaia_BP"][0] == pytest.approx(8.906)
    assert lib._magnitudes["Gaia_RP"][0] == pytest.approx(8.0)
    assert lib._radius_flame == 1.0 and lib._luminosity == 1.5
    assert lib._mass == 1.0 and lib._age == 4.6
    assert any("ap_xp" in c.args[0] for c in m.call_args_list)
    assert not any("astrophysical_parameters" in c.args[0]
                   for c in m.call_args_list)


def test_librarian_dr4_missing_bias_warns_and_leaves_parallax(caplog):
    row = dict(DR4_ROW, astrometry_origin="nss_acceleration_astro",
               tentative_parallax_bias=None)
    with caplog.at_level("WARNING"):
        lib, _ = _run_dr4(row)
    assert lib._parallax == pytest.approx(10.0)       # uncorrected
    assert "tentative_parallax_bias" in caplog.text


def test_librarian_dr4_failure_raises_not_dr3_fallback():
    with pytest.raises(GaiaQueryError, match="DR4"):
        _run_dr4(None)


def test_librarian_dr3_keeps_lindegren_global_offset():
    src = {k: v for k, v in DR4_ROW.items()
           if k not in ("tentative_parallax_bias", "astrometry_origin",
                        "ref_epoch")}
    lib = _shell("DR3")

    def esa(adql):
        assert "gaiadr4" not in adql
        if "astrophysical_parameters" in adql:
            return dict(FLAME)
        return dict(src)
    viz = MagicMock()
    viz.query_constraints.return_value = None       # force the ESA path
    with patch.object(api, "Vizier", viz), \
            patch.object(api, "_esa_first_row", side_effect=esa):
        lib._query_gaia_params()
    assert lib._parallax == pytest.approx(10.0 + api._PLX_ZEROPOINT)
    assert lib._magnitudes["Gaia_G"][0] == 8.5       # no DR4 offset
    assert lib._radius_flame == 1.0


# ── DR3 <-> DR4 id mapping ──────────────────────────────────────────────────

def _row(dr4, dr3, ang, prob):
    return {"source_id": dr4, "dr3_source_id": dr3, "angular_distance": ang,
            "probable_match": prob}


def test_dr3_id_selection_rule():
    # 1. probable_match=True, smallest angular distance
    rows = [_row(10, 21, 50.0, True), _row(10, 22, 5.0, True),
            _row(10, 10, 1.0, False)]
    assert rel.select_dr3_id(rows, 10) == 22
    # 2. else the identical id (the NSS known-issue case: probable_match false)
    rows = [_row(10, 30, 9.0, False), _row(10, 10, 354.0, False)]
    assert rel.select_dr3_id(rows, 10) == 10
    # 3. else none
    assert rel.select_dr3_id([_row(10, 30, 9.0, False)], 10) is None
    assert rel.select_dr3_id([], 10) is None


def test_dr4_id_selection_reverse_direction():
    rows = [_row(41, 9, 80.0, True), _row(42, 9, 2.0, True)]
    assert rel.select_dr4_id(rows, 9) == 42
    assert rel.select_dr4_id([_row(9, 9, 300.0, False)], 9) == 9
    assert rel.select_dr4_id([_row(41, 9, 80.0, False)], 9) is None


def test_dr3_id_for_dr4_queries_neighbourhood_and_warns(caplog):
    rows = [_row(10, 10, 354.0, False)]
    with patch.object(api, "_esa_dr3_neighbourhood", return_value=rows) as m:
        assert api.dr3_id_for_dr4(10) == 10
    assert "dr3_neighbourhood" in m.call_args.args[0]
    with patch.object(api, "_esa_dr3_neighbourhood", return_value=[]), \
            caplog.at_level("WARNING"):
        assert api.dr3_id_for_dr4(10) is None
    assert "no DR3 counterpart" in caplog.text
    with patch.object(api, "_esa_dr3_neighbourhood", return_value=None):
        assert api.dr3_id_for_dr4(10) is None       # archive failed


def test_dr3_keyed_lookups_use_dr3_id():
    lib = _shell("DR4")
    lib._gaia_dr3_id = 999
    assert lib._dr3_id == 999 and lib._gaia_id == 111
    assert lib.gaia_dr3_id == 999 and lib.gaia_release == "DR4"
    lib._gaia_dr3_id = None
    assert lib._dr3_id is None
    assert _shell("DR3")._dr3_id == 111


def test_best_neighbour_query_keyed_on_dr3_id():
    lib = _shell("DR4")
    lib._gaia_dr3_id = 999
    lib._ids = {}
    lib._ignore = set()
    lib._contamination_qc = False
    queries = []

    def esa_table(q, **kw):
        queries.append(q)
        return None                       # archive "down": stops after 1st
    with patch.object(api, "_esa_table", side_effect=esa_table), \
            patch.object(lib, "_xmatch_fallback"):
        lib._query_crossmatches()
    assert queries and all("gaiadr3." in q and "source_id = 999" in q
                           for q in queries)
    assert lib._ids["Gaia"] == 111


def test_unmapped_dr4_skips_dr3_crossmatches(caplog):
    lib = _shell("DR4")
    lib._ids = {}
    lib._ignore = set()
    with patch.object(api, "_esa_table") as tap, caplog.at_level("WARNING"):
        lib._query_crossmatches()
    tap.assert_not_called()
    assert "No DR3 id" in caplog.text


def test_unmapped_dr4_skips_bailer_jones_and_tess():
    lib = _shell("DR4")
    viz = MagicMock()
    with patch.object(api, "Vizier", viz), \
            patch.object(api, "Catalogs") as cats:
        lib._query_bailer_jones()
        lib._fetch_tess()
    viz.query_constraints.assert_not_called()
    cats.query_region.assert_not_called()


def test_resolve_gaia_id_maps_given_dr3_id_for_dr4():
    lib = _shell("DR4")
    lib._gaia_id = 555
    lib._gaia_id_release = "DR3"
    with patch.object(api, "dr4_id_for_dr3", return_value=777) as m, \
            patch.object(api, "dr3_id_for_dr4") as back:
        lib._resolve_gaia_id()
    m.assert_called_once_with(555)
    back.assert_not_called()
    assert lib._gaia_id == 777 and lib._gaia_dr3_id == 555


def test_resolve_gaia_id_dr4_maps_its_dr3_id():
    lib = _shell("DR4")
    lib._gaia_id = None
    with patch.object(api, "_resolve_gaia_source", return_value=4242) as r, \
            patch.object(api, "dr3_id_for_dr4", return_value=4141) as m:
        lib._resolve_gaia_id()
    assert r.call_args.kwargs["release"] == "DR4"
    m.assert_called_once_with(4242)
    assert lib._gaia_id == 4242 and lib._dr3_id == 4141


def test_dr4_cone_resolution_uses_dr4_table():
    with patch.object(api, "_esa_first_row",
                      return_value={"source_id": 42}) as m, \
            patch.object(api, "Vizier") as viz:
        sid = api._resolve_gaia_source(COORD, 3 * u.arcsec, "DR4")
    assert sid == 42
    assert "gaiadr4.gaia_source" in m.call_args.args[0]
    viz.query_region.assert_not_called()
    with patch.object(api, "_esa_first_row", return_value={}):
        assert api._resolve_gaia_source(COORD, 3 * u.arcsec, "DR4") is None
    with patch.object(api, "_esa_first_row", return_value=None):
        with pytest.raises(GaiaQueryError):
            api._resolve_gaia_source(COORD, 3 * u.arcsec, "DR4")


def test_adapter_and_star_carry_release():
    from astroARIADNE.librarian._adapter import adapt_librarian
    from astroARIADNE.star import Star
    params = inspect.signature(Star.__init__).parameters
    assert params["release"].default == "DR4"
    assert params["g_id_release"].default is None
    fake = MagicMock()
    fake.magnitudes = {}
    fake.gaia_release, fake.gaia_dr3_id = "DR4", 123
    for a in ("parallax", "distance", "radius", "teff", "luminosity"):
        setattr(fake, a, None)
    out = adapt_librarian(fake)
    assert out.gaia_release == "DR4" and out.g_id_dr3 == 123


# ── live smoke test ─────────────────────────────────────────────────────────

def test_live_dr4_smoke_nss_source():
    """6837758363830179328 has NULL parallax in gaia_source (NSS known issue):
    a finite parallax proves the NSS fallback; G proves the main row."""
    from astroquery.gaia import Gaia
    transient = ("429", "408", "503", "502", "504", "timed out", "timeout",
                 "Connection", "Max retries", "resolve", "maximum number of jobs")
    last = None
    res = None
    for attempt in range(3):
        try:
            res = Gaia.launch_job(rel.dr4_main_adql(SMOKE_ID)).get_results()
            break
        except Exception as exc:
            if not any(t in str(exc) for t in transient):
                raise                      # a real error (bad ADQL), not load
            last = exc
            time.sleep(5 * 2 ** attempt)
    if res is None:
        pytest.skip(f"Gaia DR4 archive unreachable or overloaded ({last})")
    assert len(res) == 1                   # the orbit join must not duplicate
    row = {c.lower(): (None if np.ma.is_masked(res[0][c]) else res[0][c])
           for c in res.colnames}
    main = api._vizier_gaia_main(row, "DR4")
    assert np.isfinite(float(main["Plx"]))
    assert np.isfinite(float(main["Gmag"]))
    bias = row.get("tentative_parallax_bias")
    assert bias is not None and np.isfinite(float(bias))
    corr, applied = rel.dr4_corrected_parallax(main["Plx"], bias)
    assert applied and corr == pytest.approx(float(main["Plx"]) - float(bias))
