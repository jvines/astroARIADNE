"""Star.py contains the Star class which contains the data regarding a star."""

__all__ = ['Star']

import json
import random
import warnings

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from dustmaps.sfd import SFDQuery
from dustmaps.planck import (PlanckQuery, PlanckGNILCQuery)
from dustmaps.lenz2017 import Lenz2017Query
from dustmaps.bayestar import BayestarQuery
from termcolor import colored

from .dustdata import ensure_dustmap

from scipy.constants import h as _h, c as _c, k as _k
from scipy.io import netcdf_file

from .config import (gridsdir, filter_names, colors, iso_mask, iso_bands,
                     irx_bands, GRID_BASENAMES)
# Optional: only needed for the isochrone logg estimate (estimate_logg=True).
try:
    from .isochrone import estimate
except Exception:
    estimate = None
from .librarian import Librarian
from .librarian._gaia_release import check_release as _check_release
from .librarian._adapter import adapt_librarian
from .error import StarWarning, InputError
from .phot_utils import *
from .utils import (display_star_fin, display_star_init)

_GAIA_PREFIXES = ('GaiaDR2', 'GaiaDR3', 'GAIA')


def extract_from_lib(lib):
    """Extract relevant parameters from lib.

    Returns
    -------
    [plx, plx_e, dist, dist_e, rad, rad_e, temp, temp_e, lum, lum_e]
    """
    if lib is None:
        return [-1] * 10
    return [
        lib.plx, lib.plx_e,
        lib.dist, lib.dist_e,
        lib.rad, lib.rad_e,
        lib.temp, lib.temp_e,
        lib.lum, lib.lum_e
    ]


def _ensured(name, query_cls):
    """``query_cls()`` once dust map ``name``'s files are in place."""
    ensure_dustmap(name)
    return query_cls()


class Star:
    """Object that holds stellar magnitudes and other relevant information.

    Parameters
    ----------
    starname: str
        The name of the object. If ra and dec aren't provided nor is a
        list of magnitudes with associated uncertainties provided, the search
        for stellar magnitudes will be done using the object's name instead.
    ra: float
        RA coordinate of the object in degrees.
    dec: float
        DEC coordinate of the object in degrees.
    g_id: int, optional
        The Gaia source_id (of ``release``; of ``g_id_release`` when that is
        given, in which case it is mapped through ``dr3_neighbourhood``).
    plx: float, optional
        The parallax of the star in case no internet connection is available
        or if no parallax can be found on Gaia DR2.
    plx_e: float, optional
        The error on the parallax.
    rad: float, optional
        The radius of the star in case no internet connection is available
        or if no radius can be found on Gaia DR2.
    rad_e: float, optional
        The error on the stellar radius.
    temp: float, optional
        The effective temperature of the star in case no internet connection
        is available or if no effective temperature can be found on Gaia DR2.
    temp_e: float, optional
        The error on the effective temperature.
    lum: float, optional
        The stellar luminosity in case no internet connection
        is available or if no luminosity can be found on Gaia DR2.
    lum_e: float, optional
        The error on the stellar luminosity.
    dist: float, optional
        The distance in parsec.
    dist_e: float, optional
        The error on the distance.
    mag_dict: dictionary, optional
        A dictionary with the filter names as keys (names must correspond to
        those in the filter_names attribute) and with a tuple containing the
        magnitude and error for that filter as the value. Provide in case no
        internet connection is available.
    release: {"DR4", "DR3"}, optional
        Gaia data release the archival astrometry and photometry are read
        from (default "DR4"; "DR3" keeps the VizieR/Lindegren+21 path).
    g_id_release: {"DR3", "DR4"}, optional
        Release of ``g_id`` when it differs from ``release``.
    mag_system: dictionary, optional
        Magnitude system of bands that are not in their default system, as
        {filter_name: 'Vega' | 'AB' | 'ST'}. By default PanSTARRS, SDSS, GALEX
        and SkyMapper are AB and every other band, HST included, is Vega. HST
        photometry is published in VEGAMAG, ABMAG or STMAG depending on the
        source (the Hubble Source Catalog is ABMAG), so set it for HST bands
        whenever they are not VEGAMAG, e.g.
        ``mag_system={'HST_WFC3_F275W': 'AB'}``.
    offline: bool
        If False it overrides the coordinate search entirely.
    verbose: bool, optional
        Set to False to suppress printed outputs.
    ignore: list, optional
        A list with the catalogs to ignore for whatever reason.
    contamination_qc: bool, optional
        Gaia blend QC (default True): drop 2MASS/AllWISE bands whose Gaia
        match is shared with other Gaia sources, and flag or exclude bands
        whose flux is contaminated by unresolved Gaia neighbours. Results
        are in `contamination` and `xmatch_flags`.
    contamination_flag, contamination_exclude: float, optional
        Fractional contaminating flux above which a band is flagged /
        excluded (defaults 0.01 / 0.05).

    Attributes
    ----------
    full_grid: ndarray
        The full grid of fluxes.
    teff: ndarray
        The effective temperature axis of the flux grid.
    logg: ndarray
        The gravity axis of the flux grid
    z: ndarray, float
        If fixed_z is False, then z is the metallicity axis of the flux grid.
        Otherwise z has the same value as fixed_z
    starname: str
        The name of the object.
    ra: float
        RA coordinate of the object.
    dec: float
        DEC coordinate of the object.
    wave: ndarray
        An array containing the wavelengths associated to the different
        filters retrieved.
    flux: ndarray
        An array containing the fluxes of the different retrieved magnitudes.

    """
    filter_names = filter_names

    colors = colors

    # Each entry builds its dustmaps query after making the map's files
    # present and MD5-verified (astroARIADNE.dustdata; $ARIADNE_DUSTMAPS_DIR).
    dustmaps = {
        'SFD': lambda: _ensured('SFD', SFDQuery),
        'Lenz': lambda: _ensured('Lenz', Lenz2017Query),
        'Planck13': lambda: _ensured('Planck13', PlanckQuery),
        'Planck16': lambda: _ensured('Planck16', PlanckGNILCQuery),
        'Bayestar': lambda: _ensured('Bayestar', BayestarQuery),
    }

    def __init__(self, starname, ra, dec, g_id=None,
                 plx=None, plx_e=None, rad=None, rad_e=None,
                 temp=None, temp_e=None, lum=None, lum_e=None,
                 dist=None, dist_e=None, Av=None, Av_e=None,
                 offline=False, mag_dict=None, verbose=True, ignore=None,
                 dustmap='SFD',
                 contamination_qc=True, contamination_flag=None,
                 contamination_exclude=None, mag_system=None,
                 release="DR4", g_id_release=None):
        """See class docstring."""
        self.gaia_release = _check_release(release)
        # MISC
        self.verbose = verbose
        self.offline = offline
        self.mag_system = self._check_mag_system(mag_system)

        # Star stuff
        self.starname = starname
        self.ra_dec_to_deg(ra, dec)

        c = random.choice(self.colors)

        display_star_init(self, c)

        if verbose:
            if plx is not None:
                StarWarning('Parallax', 0).warn()
            if rad is not None:
                StarWarning('Radius', 0).warn()
            if temp is not None:
                StarWarning('Temperature', 0).warn()
            if lum is not None:
                StarWarning('Luminosity', 0).warn()
            if mag_dict is not None:
                StarWarning('Magnitudes', 0).warn()

        self.get_plx = True if plx is None else False
        self.get_dist = True if dist is None and plx is None else False
        self.get_rad = True if rad is None else False
        self.get_temp = True if temp is None else False
        self.get_lum = True if lum is None else False
        self.get_mags = True if mag_dict is None else False
        self.get_logg = False  # This is set to True after self.estimate_logg

        self.g_id = g_id
        self.g_id_dr3 = g_id if self.gaia_release == "DR3" else None

        # Lookup archival magnitudes, radius, temperature, luminosity
        # and parallax
        lookup = self.get_rad + self.get_temp + self.get_plx \
            + self.get_mags + self.get_dist

        # Gaia DR3 RUWE (astrometric-fit quality flag): set by the librarian
        # lookup below or restored by from_nc; None otherwise.
        # Gaia blend QC results (issue #55); filled by the librarian lookup.
        self.contamination = {}
        self.xmatch_flags = {}
        self.ruwe = None
        # Gaia DR3 astrometric_excess_noise_sig and non_single_star (the IRX
        # companion prior reads them with RUWE); None when unknown.
        self.astrometric_excess_noise_sig = None
        self.non_single_star = None
        if lookup:
            if not offline:
                if verbose:
                    print(
                        colored('\t\t*** LOOKING UP ARCHIVAL INFORMATION ***',
                                c)
                    )
                ignore_arg = ignore if ignore is not None else ()
                contam_kw = {"contamination_qc": contamination_qc}
                if contamination_flag is not None:
                    contam_kw["contamination_flag"] = contamination_flag
                if contamination_exclude is not None:
                    contam_kw["contamination_exclude"] = contamination_exclude
                lib = Librarian(self.ra, self.dec, gaia_id=self.g_id,
                                release=self.gaia_release,
                                gaia_id_release=g_id_release,
                                ignore=ignore_arg, verbose=self.verbose,
                                **contam_kw)
                adapted = adapt_librarian(lib)
                self.g_id = adapted.g_id
                self.g_id_dr3 = adapted.g_id_dr3
                self.tic = adapted.tic
                self.kic = adapted.kic
                # Store spectroscopic parameters for use in priors
                self.rave_params = adapted.rave_params
                self.spectroscopic_params = adapted.spectroscopic_params
                # Spectro-photometric provenance (XP fills; later SPHEREx) --
                # consumed by Fitter.spectra = False to drop these bands.
                self.xp_filled = list(adapted.xp_filled)
                self.ruwe = adapted.ruwe
                self.astrometric_excess_noise_sig = adapted.astrometric_excess_noise_sig
                self.non_single_star = adapted.non_single_star
                self.contamination = adapted.contamination
                self.xmatch_flags = adapted.xmatch_flags
            else:
                print(
                    colored('\t\t*** ARCHIVAL LOOKUP OVERRIDDEN ***', c)
                )
                if self.get_mags:
                    StarWarning('', 1).__raise__()
                adapted = None
                self.tic = False
                self.kic = False
                self.rave_params = None
                self.spectroscopic_params = None
                self.xp_filled = []

            # [plx, plx_e, dist, dist_e, rad, rad_e, temp, temp_e, lum, lum_e]
            libouts = extract_from_lib(adapted)

            if self.get_plx:
                self.plx = libouts[0]
                self.plx_e = libouts[1]
            else:
                self.plx = plx
                self.plx_e = plx_e

            if self.get_dist:
                self.dist = libouts[2]
                self.dist_e = libouts[3]
            elif dist is not None:
                self.dist = dist
                self.dist_e = dist_e
            else:
                self.calculate_distance()
            # In case self.dist == -999 (no BJ EDR3 distance found)
            if self.dist == -999:
                self.calculate_distance()

            if self.get_rad:
                self.rad = libouts[4]
                self.rad_e = libouts[5]
            else:
                self.rad = rad
                self.rad_e = rad_e

            if self.get_temp:
                self.temp = libouts[6]
                self.temp_e = libouts[7]
            else:
                self.temp = temp
                self.temp_e = temp_e

            if self.get_lum:
                self.lum = libouts[8]
                self.lum_e = libouts[9]
            else:
                self.lum = lum
                self.lum_e = lum_e

        if self.get_mags:
            # The adapter preserves the old _add_mags 1/2 distinction (2 ==
            # band present but no error). The OLD Librarian.__init__ collapsed
            # 2 -> 1 (`used_filters[used_filters >= 1] = 1`) before Star ever
            # saw it, and all downstream code keys off `== 1`. Replicate that
            # collapse here so the contract is byte-for-byte unchanged.
            used_filters = adapted.used_filters.copy()
            used_filters[used_filters >= 1] = 1
            self.used_filters = used_filters
            self.mags = adapted.mags
            self.mag_errs = adapted.mag_errs
        else:
            filters = []
            self.used_filters = np.zeros(self.filter_names.shape[0])
            self.mags = np.zeros(self.filter_names.shape[0])
            self.mag_errs = np.zeros(self.filter_names.shape[0])
            for k in mag_dict.keys():
                filt_idx = np.where(k == self.filter_names)[0]
                self.used_filters[filt_idx] = 1
                self.mags[filt_idx] = mag_dict[k][0]
                self.mag_errs[filt_idx] = mag_dict[k][1]

                filters.append(k)
        # IRX filters: bands redward of ~5 um (config.irx_bands) are treated as
        # excess, never fit. Reclassify any the librarian/adapter marked as used
        # so they leave the photosphere fit and route to the irx set (mirrors
        # add_mag). They are quantified post-fit, reach-gated to the in-play
        # grid(s). No-op when no IR-excess band was fetched.
        self.irx_used_filters = np.zeros(self.filter_names.shape[0])
        for i, f in enumerate(self.filter_names):
            if f in irx_bands and self.used_filters[i] == 1:
                self.used_filters[i] = 0
                self.irx_used_filters[i] = 1
        self.filter_mask = np.where(self.used_filters == 1)[0]
        self.irx_filter_mask = np.where(self.irx_used_filters == 1)[0]

        # Get max Av
        if Av is None:
            self.Av_e = None
            self.Av_source = 'dustmap'
            # A 2-parameter Gaia source has no distance (self.dist == -1). A
            # negative distance breaks the SkyCoord, and a 3D map (Bayestar)
            # cannot be sampled without one, so fall back to the 2D SFD map --
            # the full line-of-sight E(B-V), which is distance-independent.
            if self.dist is None or self.dist <= 0:
                coords = SkyCoord(self.ra, self.dec, unit=(u.deg, u.deg),
                                  frame='icrs')
                self.Av = self.dustmaps['SFD']()(coords) * 2.742
            else:
                dmap = self.dustmaps[dustmap]()
                coords = SkyCoord(self.ra, self.dec, distance=self.dist,
                                  unit=(u.deg, u.deg, u.pc), frame='icrs')
                if dustmap in ['SFD', 'Lenz']:
                    ebv = dmap(coords)
                    self.Av = ebv * 2.742
                elif dustmap == 'Bayestar':
                    ebvs = dmap(coords, mode='percentile', pct=[15, 50, 84])
                    if np.any(np.isnan(ebvs)):
                        StarWarning(None, 2).warn()
                        ebv = self.dustmaps['SFD']()(coords)
                        self.Av = ebv * 2.742
                    else:
                        mags = ebvs * 2.742 * 0.884
                        self.Av = mags[1]
                        self.Av_e = max([mags[1] - mags[0], mags[2] - mags[1]])
                elif dustmap in ['Planck13', 'Planck16']:
                    ebv = dmap(coords)
                    self.Av = ebv * 3.1
        else:
            # Av_e = 0 means Av is known exactly: the fitter pins it.
            if Av_e is not None and not Av_e >= 0:
                InputError(f'Av_e must be >= 0 (got {Av_e}). Use Av_e=0 '
                           'to fix Av at the given value.').__raise__()
            self.Av = Av
            self.Av_e = Av_e
            self.Av_source = 'user'
        # Get the wavelength and fluxes of the retrieved magnitudes.
        wave, flux, flux_er, bandpass = extract_info(
            self.mags, self.mag_errs, self.filter_names,
            getattr(self, 'mag_system', None))

        self.wave = np.zeros(self.filter_names.shape[0])
        self.flux = np.zeros(self.filter_names.shape[0])
        self.flux_er = np.zeros(self.filter_names.shape[0])
        self.bandpass = np.zeros(self.filter_names.shape[0])

        for k in wave.keys():
            filt_idx = np.where(k == self.filter_names)[0]
            self.wave[filt_idx] = wave[k]
            self.bandpass[filt_idx] = bandpass[k]
            self.flux[filt_idx] = flux[k]
            self.flux_er[filt_idx] = flux_er[k]

        rel_er = self.flux_er[self.filter_mask] / self.flux[self.filter_mask]
        mx_rel_er = rel_er.max() + 0.1
        upper = self.flux_er[self.filter_mask] == 0
        flx = self.flux[self.filter_mask][upper]
        for i, f in zip(self.filter_mask[upper], flx):
            self.flux_er[i] = mx_rel_er * f

        # --- All retrieved photometry ---
        c = random.choice(self.colors)
        print(colored('\t\t--- Retrieved photometry ---', c))
        self.print_mags(c)

        # --- Photometry QC (warn only — no filters are removed) ---
        self.clip_outlier_magnitudes(sigma=5.0, err_floor=0.05, warn_only=True)

        # self.calculate_distance()
        c = random.choice(self.colors)
        display_star_fin(self, c)

    @classmethod
    def from_gaia(cls, source_id, release="DR4", g_id_release=None, **kwargs):
        """Create a Star from a Gaia ``source_id``.

        Resolves RA/Dec by querying Gaia (the release the id belongs to),
        then delegates to the normal
        constructor (which runs the librarian crossmatch as usual). Any other
        keyword (``mag_dict``, ``offline``, ``ignore``, ``dustmap``, ``plx``,
        ...) is forwarded to ``__init__``. ``starname`` defaults to
        ``'Gaia <release> <source_id>'`` when not given.

        Parameters
        ----------
        source_id : int
            Gaia source identifier, of ``release`` (or of ``g_id_release``).
        release : {"DR4", "DR3"}
            Release the archival data are read from (default "DR4").
        g_id_release : {"DR3", "DR4"}, optional
            Release of ``source_id`` when it differs from ``release``; the id
            is then mapped through ``gaiadr4.dr3_neighbourhood``.

        Raises
        ------
        InputError
            If the source_id cannot be resolved (not found, or query failed).
        """
        # Shared ESA helper: timeout, circuit breaker and login handling.
        from .librarian._api import _esa_first_row
        release = _check_release(release)
        id_rel = _check_release(g_id_release) if g_id_release else release
        table = "gaiadr4.gaia_source" if id_rel == "DR4" else "gaiadr3.gaia_source"
        row = _esa_first_row(f"SELECT ra, dec FROM {table} "
                             f"WHERE source_id = {int(source_id)}")
        if row is None:
            InputError(
                f'Failed to resolve Gaia source_id {source_id}: the ESA Gaia '
                'archive is unreachable or timed out.'
            ).__raise__()
        if not row:
            InputError(
                f'Gaia {id_rel} source_id {source_id} not found.'
            ).__raise__()
        ra = float(row['ra'])
        dec = float(row['dec'])
        starname = kwargs.pop('starname', f'Gaia {id_rel} {source_id}')
        return cls(starname, ra, dec, g_id=int(source_id), release=release,
                   g_id_release=None if id_rel == release else id_rel,
                   **kwargs)

    @classmethod
    def from_name(cls, name, **kwargs):
        """Create a Star from a resolvable name (e.g. 'HD 209458', 'TOI-1234').

        Resolves RA/Dec via ``astropy.coordinates.SkyCoord.from_name`` (Simbad),
        then delegates to the normal constructor. Any other keyword is forwarded
        to ``__init__``. ``starname`` defaults to ``name`` when not given.

        Parameters
        ----------
        name : str
            Any identifier resolvable by Simbad.

        Raises
        ------
        InputError
            If the name cannot be resolved.
        """
        from astropy.coordinates import SkyCoord
        try:
            coord = SkyCoord.from_name(name)
        except Exception as e:
            InputError(
                f"Could not resolve name '{name}': {e}"
            ).__raise__()
        ra = float(coord.ra.deg)
        dec = float(coord.dec.deg)
        starname = kwargs.pop('starname', name)
        return cls(starname, ra, dec, **kwargs)

    def __repr__(self):
        """Repr overload."""
        return self.starname

    def ra_dec_to_deg(self, ra, dec):
        """Transform ra, dec from selected unit to degrees."""
        if isinstance(ra, float) and isinstance(dec, float):
            self.ra = ra
            self.dec = dec
            return
        c = SkyCoord(ra, dec, frame='icrs')

        self.ra = c.ra.deg
        self.dec = c.dec.deg
        pass

    def load_grid(self, model):
        """Load the model grid's parameter nodes (Teff/log g/[Fe/H]).

        Used by the plotter for plot-time node selection (it only ever takes
        ``np.unique`` of these). Reads the HDF5 grid directly -- the legacy
        ``model_grid_*.dat`` tables are gone; the .h5 carries the same axes,
        with NaN-padded missing corners excluded via the finite-node mask.
        """
        from .sed_library import GridInterpolator
        gi = GridInterpolator(f'{gridsdir}/{GRID_BASENAMES[model.lower()]}.h5')
        lg, tf, fe = gi.index_columns                # (logg, teff, feh) axes
        finite = np.isfinite(gi.grid).any(axis=-1)   # real (non-padded) nodes
        LG, TF, FE = np.meshgrid(lg, tf, fe, indexing='ij')
        self.teff = TF[finite]
        self.logg = LG[finite]
        self.z = FE[finite]
        self.full_grid = np.column_stack([self.teff, self.logg, self.z])
        if self.verbose:
            print('Grid ' + model + ' loaded.')

    def calculate_distance(self):
        """Calculate distance using parallax in solar radii."""
        if self.plx == -1:
            self.dist = -1
            self.dist_e = -1
            return
        dist = 1 / (0.001 * self.plx)
        dist_e = dist * self.plx_e / self.plx
        self.dist = dist
        self.dist_e = dist_e

    def print_mags(self, c=None):
        """Pretty print of magnitudes and errors."""
        master, headers = self.__prepare_mags()
        if c is not None:
            print(
                colored('\t\t{:^20s}\t{:^9s}\t{:^11s}'.format(*headers), c)
            )
            print(colored(
                '\t\t--------------------\t---------\t-----------', c)
            )
            for i in range(master.shape[0]):
                printer = '\t\t{:^20s}\t{: ^9.4f}\t{: ^11.4f}'
                print(colored(printer.format(*master[i]), c))
        else:
            print('\t\t{:^20s}\t{:^9s}\t{:^11s}'.format(*headers))
            print('\t\t--------------------\t---------\t-----------')
            for i in range(master.shape[0]):
                printer = '\t\t{:^20s}\t{: ^9.4f}\t{: ^11.4f}'
                print(printer.format(*master[i]))
        print('')

    def save_mags(self, out):
        """Save the photometry.

        Writes the legacy ``<out>mags.dat`` table AND a complete, portable
        ``<out>photometry.nc`` NetCDF that freezes EVERYTHING needed to refit
        the star offline: every used band (photosphere-fit and IR-excess,
        including the XP-synthetic gap-fills and SPHEREx bands), the band
        routing, distance/parallax/Av, radius/Teff/luminosity, and the
        spectroscopic priors. Reload it with ``Star.from_nc(<out>photometry.nc)``
        to refit with no archival lookup -- reproducible and librarian-free.
        """
        master, headers = self.__prepare_mags()
        fmt = '%s %2.4f %2.4f'
        np.savetxt(out + 'mags.dat', master, header=' '.join(headers),
                   delimiter=' ', fmt=fmt)
        self.to_nc(out + 'photometry.nc')

    def to_nc(self, path):
        """Freeze the full photometric state to a NetCDF (``.nc``) file.

        Self-describing and dependency-light (written via ``scipy.io`` -- no
        xarray/netCDF4 needed). Stores the used + IR-excess bands as proper
        NetCDF variables (``filter_name``, ``mag``, ``mag_err``, ``used``,
        ``irx_used``) plus the XP-filled band list, with scalar metadata
        (distance, parallax, Av, radius/Teff/lum) as typed attributes and the
        spectroscopic/RAVE provenance as JSON attributes. Round-trips through
        ``Star.from_nc``.
        """
        idx = np.append(self.filter_mask, self.irx_filter_mask).astype(int)
        names = np.asarray(self.filter_names)[idx]
        mags = np.asarray(self.mags, float)[idx]
        errs = np.asarray(self.mag_errs, float)[idx]
        used = np.asarray(self.used_filters)[idx].astype('i4')
        irx = np.asarray(self.irx_used_filters)[idx].astype('i4')

        def _charmat(strs):
            strs = [str(s) for s in strs]
            nrow = max(len(strs), 1)
            ncol = max((len(s) for s in strs), default=1)
            m = np.zeros((nrow, ncol), 'S1')
            for i, s in enumerate(strs):
                m[i, :len(s)] = [ch.encode() for ch in s]
            return m

        char = _charmat(names)
        xp = [str(b) for b in (getattr(self, 'xp_filled', None) or [])]
        xpchar = _charmat(xp)

        def _f(x):
            try:
                return float(x) if x is not None else float('nan')
            except (TypeError, ValueError):
                return float('nan')

        f = netcdf_file(path, 'w')
        f.format_version = '1'
        f.starname = str(self.starname)
        for a in ('ra', 'dec', 'plx', 'plx_e', 'dist', 'dist_e', 'rad', 'rad_e',
                  'temp', 'temp_e', 'lum', 'lum_e', 'Av', 'Av_e', 'ruwe',
                  'astrometric_excess_noise_sig', 'non_single_star'):
            setattr(f, a, _f(getattr(self, a, None)))
        f.ids = json.dumps({'g_id': self.g_id, 'g_id_dr3': getattr(self, 'g_id_dr3', None),
                            'gaia_release': self.gaia_release, 'tic': getattr(self, 'tic', None),
                            'kic': getattr(self, 'kic', None)})
        f.spectroscopic_params = json.dumps(
            getattr(self, 'spectroscopic_params', None), default=str)
        f.mag_system = json.dumps(getattr(self, 'mag_system', {}) or {})
        f.rave_params = json.dumps(getattr(self, 'rave_params', None),
                                   default=str)
        f.contamination = json.dumps(getattr(self, "contamination", {}),
                                     default=str)
        f.xmatch_flags = json.dumps(getattr(self, "xmatch_flags", {}),
                                    default=str)
        f.Av_source = str(getattr(self, 'Av_source', 'dustmap'))
        f.n_xp_filled = int(len(xp))
        f.createDimension('filter', len(names))
        f.createDimension('nchar', char.shape[1])
        f.createDimension('n_xp', xpchar.shape[0])
        f.createDimension('nchar_xp', xpchar.shape[1])
        f.createVariable('filter_name', 'S1', ('filter', 'nchar'))[:] = char
        for nm, arr, tp in (('mag', mags, 'f8'), ('mag_err', errs, 'f8'),
                            ('used', used, 'i4'), ('irx_used', irx, 'i4')):
            f.createVariable(nm, tp, ('filter',))[:] = arr
        f.createVariable('xp_filled_name', 'S1', ('n_xp', 'nchar_xp'))[:] = xpchar
        f.close()

    @classmethod
    def from_nc(cls, path, verbose=False):
        """Reconstruct a fit-ready Star from a ``.nc`` saved by ``save_mags``/
        ``to_nc`` -- NO archival lookup.

        The frozen photometry, band routing (incl. XP + SPHEREx), distance,
        Av and spectroscopic priors are restored exactly; the returned Star can
        be handed straight to a :class:`~astroARIADNE.fitter.Fitter`.
        """
        g = netcdf_file(path, 'r', mmap=False)

        def _rows(var, n=None):
            data = g.variables[var][:].astype('S1')
            if n is not None:
                data = data[:n]
            return [b''.join(r).decode().strip('\x00') for r in data]

        def _attr(a, default=None):
            v = getattr(g, a, default)
            return v.decode() if isinstance(v, bytes) else v

        def _fa(a):
            try:
                v = float(_attr(a))
            except (TypeError, ValueError):
                return None
            return None if np.isnan(v) else v

        names = _rows('filter_name')
        mags = np.asarray(g.variables['mag'][:], float)
        errs = np.asarray(g.variables['mag_err'][:], float)
        meta = {a: _fa(a) for a in
                ('ra', 'dec', 'plx', 'plx_e', 'dist', 'dist_e', 'rad', 'rad_e',
                 'temp', 'temp_e', 'lum', 'lum_e', 'Av', 'Av_e', 'ruwe',
                 'astrometric_excess_noise_sig', 'non_single_star')}
        starname = _attr('starname')
        # Files written before Av_source existed: the old label, 'dustmap'.
        av_source = _attr('Av_source', 'dustmap')
        ids = json.loads(_attr('ids', '{}'))
        spec = json.loads(_attr('spectroscopic_params', 'null'))
        rave = json.loads(_attr('rave_params', 'null'))
        contam = json.loads(_attr("contamination", "{}"))
        xmflags = json.loads(_attr("xmatch_flags", "{}"))
        mag_system = json.loads(_attr('mag_system', '{}') or '{}')
        nxp = int(getattr(g, 'n_xp_filled', 0))
        xp = _rows('xp_filled_name', nxp) if nxp > 0 else []
        g.close()

        mag_dict = {n: [float(m), float(e)]
                    for n, m, e in zip(names, mags, errs)}
        # Offline construction: leave plx/dist None so the existing offline
        # branch runs (placeholder scalars, None provenance); pass Av so the
        # dustmap is never queried. The exact scalars + provenance are restored
        # immediately below. The mag_dict reproduces the photosphere/IRX band
        # split deterministically (config.irx_bands membership).
        star = cls(starname, meta['ra'], meta['dec'], g_id=ids.get('g_id'),
                   release=ids.get('gaia_release') or 'DR3',  # pre-DR4 files
                   mag_dict=mag_dict, offline=True,
                   rad=meta['rad'], rad_e=meta['rad_e'],
                   temp=meta['temp'], temp_e=meta['temp_e'],
                   lum=meta['lum'], lum_e=meta['lum_e'],
                   Av=meta['Av'], Av_e=meta['Av_e'], verbose=verbose,
                   mag_system=mag_system)
        star.plx, star.plx_e = meta['plx'], meta['plx_e']
        star.dist, star.dist_e = meta['dist'], meta['dist_e']
        star.ruwe = meta['ruwe']
        star.astrometric_excess_noise_sig = meta['astrometric_excess_noise_sig']
        star.non_single_star = meta['non_single_star']
        star.Av_e = meta['Av_e']
        star.Av_source = av_source
        star.tic = ids.get('tic')
        star.kic = ids.get('kic')
        star.spectroscopic_params = spec
        star.rave_params = rave
        star.xp_filled = xp
        star.contamination = contam
        star.xmatch_flags = xmflags
        return star

    def __prepare_mags(self):
        """Prepare mags for either printing or saving in a file."""
        mags = self.mags[np.append(self.filter_mask,
                                   self.irx_filter_mask).astype(int)]
        ers = self.mag_errs[np.append(self.filter_mask,
                                      self.irx_filter_mask).astype(int)]
        filt = self.filter_names[np.append(self.filter_mask,
                                           self.irx_filter_mask).astype(int)]
        master = np.zeros(
            mags.size,
            dtype=[
                ('var1', 'U16'),
                ('var2', float),
                ('var3', float)
            ])
        master['var1'] = filt
        master['var2'] = mags
        master['var3'] = ers
        headers = ['Filter', 'Magnitude', 'Uncertainty']
        return master, headers

    def estimate_logg(self, out='.'):
        """Estimate logg values from MIST isochrones."""
        self.get_logg = True
        c = random.choice(self.colors)
        params = dict()  # params for isochrones.
        if self.temp is not None and self.temp_e != 0:
            params['Teff'] = (self.temp, self.temp_e)
        if self.lum is not None and self.lum != 0:
            params['LogL'] = (np.log10(self.lum),
                              np.log10(self.lum_e))
        if self.get_rad and self.rad is not None and self.rad != 0:
            params['radius'] = (self.rad, self.rad_e)
        params['parallax'] = (self.plx, self.plx_e)
        mags = self.mags[iso_mask == 1]
        mags_e = self.mag_errs[iso_mask == 1]
        used_bands = []
        for m, e, b in zip(mags, mags_e, iso_bands):
            if m != 0:
                params[b] = (m, e)
                used_bands.append(b)

        if self.verbose:
            print(
                colored(
                    '\t\t*** ESTIMATING LOGG USING MIST ISOCHRONES ***', c
                )
            )
        if estimate is None:
            raise ImportError(
                'estimate_logg=True needs the optional `isochrones` '
                'dependency, which is not installed.')
        logg_est = estimate(used_bands, params, logg=True, out_folder=out)
        if logg_est is not None:
            self.logg = logg_est[0]
            self.logg_e = logg_est[1]
            print(colored('\t\t\tEstimated log g : ', c), end='')
            print(
                colored(
                    f'{self.logg:.3f} +/- {self.logg_e:.3f}', c)
            )

    @staticmethod
    def _check_mag_system(mag_system):
        """Validate {band: system}; returns a normalized copy."""
        out = {}
        for band, system in (mag_system or {}).items():
            if band not in filter_names:
                InputError(f'mag_system: unknown filter {band!r}; names must '
                           'match Star.filter_names.').__raise__()
            try:
                out[band] = normalize_mag_system(system)
            except ValueError as e:
                InputError(f'mag_system[{band!r}]: {e}').__raise__()
        return out

    def add_mag(self, mag, err, filt, system=None):
        """Add an individual photometry point to the SED.

        ``system`` ('Vega', 'AB' or 'ST') is the magnitude system of ``mag``
        when it is not the band's default (see ``mag_system``).
        """
        if system is not None:
            if getattr(self, 'mag_system', None) is None:
                self.mag_system = {}
            self.mag_system.update(self._check_mag_system({filt: system}))
        mask = self.filter_names == filt
        self.mags[mask] = mag
        self.mag_errs[mask] = err
        if filt not in irx_bands:
            self.used_filters[mask] = 1
            self.filter_mask = np.where(self.used_filters == 1)[0]
        else:
            self.irx_used_filters[mask] = 1
        self.irx_filter_mask = np.where(self.irx_used_filters == 1)[0]

        self.__reload_fluxes()
        print(colored(f'\t\t\tAdded {filt} {mag} +/- {err}!!', 'yellow'))
        pass

    def remove_mag(self, filt):
        """Remove an individual photometry point."""
        mask = self.filter_names == filt
        self.mags[mask] = 0
        self.mag_errs[mask] = 0
        self.used_filters[mask] = 0
        self.filter_mask = np.where(self.used_filters == 1)[0]

        self.__reload_fluxes()
        print(colored(f'\t\t\tRemoved {filt}!!', 'yellow'))
        pass

    def clip_outlier_magnitudes(self, sigma=5.0, err_floor=0.05, warn_only=False):
        """Iterative SED outlier rejection using synthetic photometry.

        Uses per-filter zero-point fluxes (Vega or AB as appropriate)
        so that magnitudes across different photometric systems are
        compared on a consistent scale.

        Seeds the trusted set from Gaia anchors (BP/G/RP), then iteratively
        promotes the best-fitting untrusted filter if its blackbody residual
        is within *sigma*. Filters never promoted are removed from the SED.

        Falls back to iterative worst-outlier removal when no Gaia filters
        are present.

        Parameters
        ----------
        sigma : float
            Rejection threshold in units of max(photometric_error, err_floor).
        err_floor : float
            Minimum assumed error (mag) to avoid over-rejecting precise points.

        Returns
        -------
        list[str]
            Names of removed filters.
        """
        # Persisted for the blackbody diagnostic overlay in
        # SEDPlotter.plot_SED_no_model. ``_qc_bb_teff`` is the best-fit
        # blackbody temperature on the trusted set; ``_qc_bb_flagged_bands``
        # lists the bands flagged as outliers (whether or not removed).
        self._qc_bb_teff = None
        self._qc_bb_flagged_bands = []

        mask = self.filter_mask
        if len(mask) < 4:
            return []

        filt_names = self.filter_names[mask]
        mags = self.mags[mask].copy()
        errs = self.mag_errs[mask].copy()

        try:
            lam_m = np.array([get_effective_wavelength(f) for f in filt_names]) * 1e-6
        except Exception:
            return []

        # Pre-compute per-filter zero-point fluxes (Vega or AB)
        f0_arr = np.empty(len(filt_names))
        for i, band in enumerate(filt_names):
            f0_arr[i] = zero_flux(
                band, (getattr(self, 'mag_system', None) or {}).get(band))

        def _synth_mags(T):
            x = _h * _c / (lam_m * _k * np.maximum(T, 1.0))
            B = 1.0 / (lam_m ** 5 * (np.exp(np.clip(x, 0, 500)) - 1.0))
            return -2.5 * np.log10(np.maximum(B / f0_arr, 1e-300))

        def _residuals(fit_idx):
            if len(fit_idx) < 2:
                return np.full(len(mags), np.inf), np.nan
            best_resid = np.full(len(mags), np.inf)
            best_rss = np.inf
            best_T = np.nan
            for T in np.linspace(2000, 60000, 300):
                model_mag = _synth_mags(T)
                offset = np.mean(mags[fit_idx] - model_mag[fit_idx])
                resid = np.abs(mags - (model_mag + offset))
                rss = np.sum(resid[fit_idx] ** 2)
                if rss < best_rss:
                    best_rss = rss
                    best_resid = resid
                    best_T = T
            return best_resid, best_T

        scale = np.maximum(errs, err_floor)
        gaia_mask = np.array([any(f.startswith(p) for p in _GAIA_PREFIXES)
                               for f in filt_names])

        # A blackbody with a free offset needs two anchors. A lone Gaia band
        # (G without BP/RP, common for faint red sources) cannot seed the
        # trusted set: the fit never ran, every other band was flagged and no
        # temperature was recorded. Use the anchor-free path instead.
        if gaia_mask.sum() >= 2:
            trusted = gaia_mask.copy()
            while True:
                untrusted_idx = np.where(~trusted)[0]
                if len(untrusted_idx) == 0:
                    break
                resid, _ = _residuals(np.where(trusted)[0])
                z = resid / scale
                best = untrusted_idx[np.argmin(z[untrusted_idx])]
                if z[best] < sigma:
                    trusted[best] = True
                else:
                    break
            outlier_idx = np.where(~trusted)[0]
        else:
            active = np.ones(len(filt_names), dtype=bool)
            while True:
                active_idx = np.where(active)[0]
                if len(active_idx) < 4:
                    break
                resid, _ = _residuals(active_idx)
                z = resid / scale
                worst = active_idx[np.argmax(z[active_idx])]
                if z[worst] >= sigma:
                    active[worst] = False
                else:
                    break
            outlier_idx = np.where(~active)[0]

        # Final fit on the trusted set, captured for the diagnostic overlay.
        trusted_idx = np.setdiff1d(np.arange(len(filt_names)), outlier_idx)
        _, best_T = _residuals(trusted_idx)
        self._qc_bb_teff = float(best_T) if np.isfinite(best_T) else None
        self._qc_bb_flagged_bands = [str(filt_names[i]) for i in outlier_idx]

        removed = []
        for i in outlier_idx:
            filt = filt_names[i]
            if warn_only:
                warnings.warn(
                    f"Filter '{filt}' looks like a poor-quality measurement "
                    f"(blackbody residual > {sigma}σ). It has NOT been removed "
                    f"because you supplied it directly.",
                    UserWarning, stacklevel=3
                )
                print(colored(f'\t\t\tWARNING: {filt} is potentially problematic '
                              f'(>{sigma}σ from blackbody fit) — not removed', 'yellow'))
            else:
                self.remove_mag(filt)
            removed.append(filt)
        return removed

    def __reload_fluxes(self):
        # Get the wavelength and fluxes of the retrieved magnitudes.
        wave, flux, flux_er, bandpass = extract_info(
            self.mags, self.mag_errs, self.filter_names,
            getattr(self, 'mag_system', None))

        self.wave = np.zeros(self.filter_names.shape[0])
        self.flux = np.zeros(self.filter_names.shape[0])
        self.flux_er = np.zeros(self.filter_names.shape[0])
        self.bandpass = np.zeros(self.filter_names.shape[0])

        for k in wave.keys():
            filt_idx = np.where(k == self.filter_names)[0]
            self.wave[filt_idx] = wave[k]
            self.bandpass[filt_idx] = bandpass[k]
            self.flux[filt_idx] = flux[k]
            self.flux_er[filt_idx] = flux_er[k]

        rel_er = self.flux_er[self.filter_mask] / self.flux[self.filter_mask]
        mx_rel_er = rel_er.max() + 0.1
        upper = self.flux_er[self.filter_mask] == 0
        flx = self.flux[self.filter_mask][upper]
        for i, f in zip(self.filter_mask[upper], flx):
            self.flux_er[i] = mx_rel_er * f
