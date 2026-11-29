"""Provenance of a fit: the ARIADNE code version and the sampler settings.

Every per-grid output (``<grid>_out.pkl``) carries ``out['provenance']`` and the
BMA result (``BMA.pkl`` and ``ariadne_result.nc``) a ``provenance`` record with
the shared code version and each grid's record, so a stored evidence can always
be traced to the code and the sampler set-up that produced it. Port of
``moirai.provenance`` (moirai 118f3bd) and ``lachesis.provenance``.

The commit comes from ``git`` in the source tree ARIADNE was imported from (with
a ``-dirty`` suffix when tracked files have uncommitted changes). A copy that is
not a git checkout (an installed wheel, a copied package directory) reads
``ARIADNE_COMMIT`` from the environment -- set it when deploying such a copy --
and otherwise records ``"unknown"``.
"""
import functools
import json
import os
import subprocess

_UNKNOWN = 'unknown'


@functools.lru_cache(maxsize=1)
def git_commit():
    """The ARIADNE commit this process runs (see module docstring)."""
    env = os.environ.get('ARIADNE_COMMIT', '').strip()
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        top = subprocess.run(
            ['git', '-C', here, 'rev-parse', '--show-toplevel'],
            capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        # Only trust git when this package sits in its own checkout (not a
        # copy inside some other repository).
        if top and os.path.isfile(os.path.join(top, 'astroARIADNE',
                                               'provenance.py')) \
                and os.path.samefile(os.path.join(top, 'astroARIADNE'), here):
            sha = subprocess.run(
                ['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True,
                text=True, timeout=10, check=True).stdout.strip()
            dirty = subprocess.run(
                ['git', '-C', here, 'status', '--porcelain',
                 '--untracked-files=no', '--', '.'], capture_output=True,
                text=True, timeout=10, check=True).stdout.strip()
            if sha:
                return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.SubprocessError):
        pass
    return env or _UNKNOWN


def code_provenance():
    """``{ariadne_version, ariadne_commit}``."""
    from . import __version__
    return {'ariadne_version': str(__version__),
            'ariadne_commit': git_commit()}


def _plain(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return [_plain(x) for x in v.tolist()]
    except ImportError:                                    # pragma: no cover
        pass
    return repr(v)


def fit_provenance(sampler_settings):
    """Code provenance plus the resolved sampler settings of one fit."""
    out = code_provenance()
    out['sampler'] = {k: _plain(v) for k, v in sampler_settings.items()}
    return out


def to_attr(prov):
    """A provenance dict as a JSON string (netCDF attributes are scalars)."""
    return json.dumps(_plain(prov), sort_keys=True)
