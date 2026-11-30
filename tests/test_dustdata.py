"""astroARIADNE: dust-map files are downloaded from working sources and
MD5-verified, and a clear error names ARIADNE_DUSTMAPS_DIR when none works."""

import hashlib
import urllib.error

import pytest

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from astroARIADNE import dustdata as dd

GOOD = b"good dust"
MD5 = hashlib.md5(GOOD).hexdigest()


@pytest.fixture
def fake_map(monkeypatch):
    monkeypatch.setattr(dd, "DUSTMAP_FILES", {"Toy": [
        ("toy/map.fits", MD5, ("https://mirror/map.fits",
                               "https://dataverse/123"))]})
    monkeypatch.setattr(dd, "_verified", set())
    from dustmaps.config import config
    old = config["data_dir"]
    yield
    config["data_dir"] = old


def _serve(monkeypatch, answers, seen):
    def fake(url, dest, timeout=120):
        seen.append(url)
        a = answers[url]
        if isinstance(a, Exception):
            raise a
        dest.write_bytes(a)
    monkeypatch.setattr(dd, "_download", fake)


def test_mirror_first_and_config_pointed(tmp_path, monkeypatch, fake_map):
    seen = []
    _serve(monkeypatch, {"https://mirror/map.fits": GOOD}, seen)
    assert dd.ensure_dustmap("Toy", tmp_path) == tmp_path
    assert (tmp_path / "toy/map.fits").read_bytes() == GOOD
    assert seen == ["https://mirror/map.fits"]
    from dustmaps.config import config
    assert config["data_dir"] == str(tmp_path)
    dd.ensure_dustmap("Toy", tmp_path)            # verified: no refetch
    assert seen == ["https://mirror/map.fits"]


def test_falls_back_past_a_dead_or_corrupt_source(tmp_path, monkeypatch,
                                                   fake_map):
    for first in (urllib.error.HTTPError("u", 403, "Forbidden", {}, None),
                  b"corrupt"):
        dd._verified.clear()
        (tmp_path / "toy").mkdir(exist_ok=True)
        for f in (tmp_path / "toy").iterdir():
            f.unlink()
        seen = []
        _serve(monkeypatch, {"https://mirror/map.fits": first,
                             "https://dataverse/123": GOOD}, seen)
        dd.ensure_dustmap("Toy", tmp_path)
        assert seen == ["https://mirror/map.fits", "https://dataverse/123"]
        assert (tmp_path / "toy/map.fits").read_bytes() == GOOD


def test_existing_corrupt_file_is_replaced(tmp_path, monkeypatch, fake_map):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy/map.fits").write_bytes(b"truncated")
    _serve(monkeypatch, {"https://mirror/map.fits": GOOD}, [])
    dd.ensure_dustmap("Toy", tmp_path)
    assert (tmp_path / "toy/map.fits").read_bytes() == GOOD


def test_clear_error_when_every_source_fails(tmp_path, monkeypatch, fake_map):
    _serve(monkeypatch, {"https://mirror/map.fits": OSError("offline"),
                         "https://dataverse/123": b"html error page"}, [])
    with pytest.raises(dd.DustmapUnavailable) as e:
        dd.ensure_dustmap("Toy", tmp_path)
    msg = str(e.value)
    assert "ARIADNE_DUSTMAPS_DIR" in msg and MD5 in msg and "toy/map.fits" in msg
    assert "offline" in msg and "https://dataverse/123" in msg
    assert not (tmp_path / "toy/map.fits").exists()


def test_data_dir_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("ARIADNE_DUSTMAPS_DIR", str(tmp_path))
    assert dd.dustmaps_dir() == tmp_path


def test_unknown_map():
    with pytest.raises(ValueError):
        dd.ensure_dustmap("NoSuchMap")


def test_download_sends_a_client_name_dataverse_serves(tmp_path, monkeypatch):
    """Dataverse answers python-requests and urllib's default with 403."""
    got = {}

    class R:
        def __init__(self):
            self.left = [GOOD]

        def read(self, n):
            return self.left.pop() if self.left else b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        got["ua"] = req.get_header("User-agent")
        return R()

    monkeypatch.setattr(dd.urllib.request, "urlopen", fake_urlopen)
    dd._download("https://x/y", tmp_path / "f")
    assert (tmp_path / "f").read_bytes() == GOOD
    assert got["ua"] == dd.USER_AGENT
    assert "python" not in got["ua"].lower()


def test_sfd_sources_are_the_mirror_then_dataverse():
    srcs = [s for _, _, s in dd.DUSTMAP_FILES["SFD"]]
    assert all("sfddata" in s[0] and "dataverse" in s[1] for s in srcs)
    assert {m for _, m, _ in dd.DUSTMAP_FILES["SFD"]} == {
        "6f3a89528bba7d1b7bd55838da86b639", "60f7c43d51bccaff82961de3e9f9e789"}


def test_star_dustmaps_ensure_the_files_first(monkeypatch):
    import astroARIADNE.star as star_mod
    seen = []

    def fake_ensure(name="SFD", data_dir=None):
        seen.append(name)
        raise dd.DustmapUnavailable("set ARIADNE_DUSTMAPS_DIR")
    monkeypatch.setattr(star_mod, "ensure_dustmap", fake_ensure)
    for name, factory in star_mod.Star.dustmaps.items():
        with pytest.raises(dd.DustmapUnavailable, match="ARIADNE_DUSTMAPS_DIR"):
            factory()
    assert seen == list(star_mod.Star.dustmaps)
