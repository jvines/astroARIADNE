"""Dust-map data files: locate, download and verify them.

``dustmaps``' own ``fetch()`` goes through the Harvard Dataverse API, which
answers python-requests and urllib clients with HTTP 403, so on a new
machine every Av lookup failed. Here each map file has an MD5 sum and a list
of sources, tried in order: Kyle Barbary's sfddata mirror first for SFD'98,
then the Dataverse file-access URL (with a plain client name, which
Dataverse serves) or the map's own archive. A file is kept only when its MD5
matches.

The data directory is, in order: ``$ARIADNE_DUSTMAPS_DIR``; the directory in the user's
dustmaps configuration file, when there is one; ``~/.cache/ariadne/dustmaps``.
Call :func:`ensure_dustmap` before constructing a ``dustmaps`` query; it
also points ``dustmaps.config['data_dir']`` at that directory.

    python -m astroARIADNE.dustdata SFD [data_dir]     # e.g. to bake into an image
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ENV_VAR = "ARIADNE_DUSTMAPS_DIR"
USER_AGENT = "ariadne-dustdata"
_MIRROR = "https://raw.githubusercontent.com/kbarbary/sfddata/master/"
_DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
_PLA = "http://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID="

# map name -> [(path under the data directory, MD5, sources in order)]
DUSTMAP_FILES = {
    "SFD": [
        ("sfd/SFD_dust_4096_ngp.fits", "6f3a89528bba7d1b7bd55838da86b639",
         (_MIRROR + "SFD_dust_4096_ngp.fits", _DATAVERSE + "2902687")),
        ("sfd/SFD_dust_4096_sgp.fits", "60f7c43d51bccaff82961de3e9f9e789",
         (_MIRROR + "SFD_dust_4096_sgp.fits", _DATAVERSE + "2902695")),
    ],
    "Lenz": [
        ("lenz2017/ebv_lhd.hpx.fits", "34a38593178aee7e98df348162695caf",
         (_DATAVERSE + "3036047",)),
    ],
    "Planck13": [
        ("planck/HFI_CompMap_ThermalDustModel_2048_R1.20.fits",
         "8d804f4e64e709f476a63f0dfed1fd11",
         (_PLA + "HFI_CompMap_ThermalDustModel_2048_R1.20.fits",)),
    ],
    "Planck16": [
        ("planck/COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits",
         "fc385c2ee5e82edf039cbca6e82d6872",
         (_PLA + "COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits",)),
    ],
    "Bayestar": [
        ("bayestar/bayestar2019.h5", "ab815d2fd3068d1b81a1bd61fb18a722",
         (_DATAVERSE + "3424724",)),
    ],
}


class DustmapUnavailable(RuntimeError):
    """A dust-map file is missing and could not be downloaded."""


_verified: set = set()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dustmaps_dir() -> Path:
    """The directory the dust maps live in (see the module docstring)."""
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser()
    try:
        from dustmaps import config as _cfg
        if os.path.isfile(getattr(_cfg, "config_fname", "")):
            return Path(_cfg.config["data_dir"]).expanduser()
    except Exception:
        pass
    return Path.home() / ".cache" / "ariadne" / "dustmaps"


def _download(url: str, dest: Path, timeout: float = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, \
                open(tmp, "wb") as out:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                out.write(chunk)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def ensure_dustmap(name: str = "SFD", data_dir=None) -> Path:
    """Make every file of dust map ``name`` present and MD5-verified under
    ``data_dir`` (default :func:`dustmaps_dir`), downloading what is missing
    or corrupt, and point ``dustmaps`` at that directory. Raises
    :class:`DustmapUnavailable`, naming ``$ARIADNE_DUSTMAPS_DIR``, when a file cannot
    be obtained from any source."""
    if name not in DUSTMAP_FILES:
        raise ValueError(f"unknown dust map {name!r}; known: "
                         f"{sorted(DUSTMAP_FILES)}")
    root = Path(data_dir).expanduser() if data_dir else dustmaps_dir()
    for rel, md5, sources in DUSTMAP_FILES[name]:
        dest = root / rel
        if dest in _verified:
            continue
        if dest.exists() and _md5(dest) == md5:
            _verified.add(dest)
            continue
        errors = []
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            errors.append(f"{dest.parent}: {e}")
            sources = ()
        for url in sources:
            try:
                _download(url, dest)
            except Exception as e:
                errors.append(f"{url}: {type(e).__name__}: {e}")
                continue
            got = _md5(dest)
            if got == md5:
                break
            dest.unlink()
            errors.append(f"{url}: MD5 {got}, expected {md5}")
        else:
            raise DustmapUnavailable(
                f"The {name} dust map file {rel} is not in {root} and could "
                f"not be downloaded:\n  " + "\n  ".join(errors) +
                f"\nPut the file (MD5 {md5}) at {dest}, or set {ENV_VAR} to "
                f"a directory that holds {rel}, or pass Av explicitly.")
        _verified.add(dest)
    try:
        from dustmaps.config import config
        config["data_dir"] = str(root)
    except ImportError:
        pass
    return root


def dustmap_query(name: str = "SFD"):
    """A ``dustmaps`` query object for map ``name``, its files ensured."""
    from importlib import import_module
    mod, cls = {"SFD": ("dustmaps.sfd", "SFDQuery"),
                "Lenz": ("dustmaps.lenz2017", "Lenz2017Query"),
                "Planck13": ("dustmaps.planck", "PlanckQuery"),
                "Planck16": ("dustmaps.planck", "PlanckGNILCQuery"),
                "Bayestar": ("dustmaps.bayestar", "BayestarQuery")}[name]
    ensure_dustmap(name)
    return getattr(import_module(mod), cls)()


if __name__ == "__main__":
    print(ensure_dustmap(sys.argv[1] if len(sys.argv) > 1 else "SFD",
                         sys.argv[2] if len(sys.argv) > 2 else None))
