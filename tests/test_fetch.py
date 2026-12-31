"""Exercise the public-input cache with local files and a fake HTTP session."""
from contextlib import nullcontext
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from examples import fetch


KEY = "PHerc0841/volumes/test.zarr/0/1/2/3"
DATA = b"fixture"
DIGEST = hashlib.sha256(DATA).hexdigest()


def test_manifest_subsets():
    demo, viewer, all_files = map(fetch.manifest, ("demo", "viewer", "all"))
    assert len(demo) == 19 and len(viewer) == 205
    assert demo.items() < viewer.items() < all_files.items()
    assert all_files == fetch.manifest("surface") | fetch.manifest("ct")


def test_fits_selects_only_three_verified_surface_registrations():
    fits = fetch.manifest("fits")
    assert len(fits) == 3
    assert {key.split("/")[0] for key in fits} == {"PHerc0841", "PHerc0814", "PHerc0500P2"}
    assert all(key.endswith("-r2/fit/transform.json") for key in fits)
    assert fits.items() < fetch.manifest("surface").items()


@pytest.mark.parametrize("key", ["../chunk", "/tmp/file", "PHerc1/../outside",
                                 "PHerc1/x/%2e%2e", "PHerc1/x/https://host/a"])
def test_reject_unsafe_keys(tmp_path, monkeypatch, key):
    monkeypatch.setattr(fetch, "RESULTS", tmp_path)
    (tmp_path / "demo_inputs.json").write_text(json.dumps({key: DIGEST}))
    with pytest.raises(ValueError, match="object key"):
        fetch.manifest("demo")


def test_verify_only_never_writes_and_bad_file_survives(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "manifest", lambda _: {KEY: DIGEST})
    root = tmp_path / "cache"
    with pytest.raises(FileNotFoundError, match="missing"):
        fetch.prepare(root, "demo", 1, True)
    assert not root.exists()
    dest = root / KEY
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"earlier version")
    with pytest.raises(ValueError, match="untouched"):
        fetch.prepare(root, "demo", 1, False)
    assert dest.read_bytes() == b"earlier version"


def test_cache_blocks_linked_directories(tmp_path):
    root = tmp_path.resolve()
    (root / "elsewhere").mkdir()
    (root / "cache").mkdir()
    try:
        (root / "cache/PHerc0841").symlink_to(root / "elsewhere", target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks not permitted on this system")
    with pytest.raises(ValueError, match="symlink"):
        fetch.checked_path(root / "cache", KEY)


def test_verified_download_and_corrupt_response(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(fetch, "manifest", lambda _: {KEY: DIGEST})
    response = SimpleNamespace(content=b"truncated", status_code=200)

    def get(url, **kwargs):
        assert url == "https://example.invalid/" + KEY and not kwargs["allow_redirects"]
        return response

    client = SimpleNamespace(session=nullcontext(SimpleNamespace(get=get)))
    fake = SimpleNamespace(ROOT="https://example.invalid/", PublicCache=lambda *a, **kw: client)
    monkeypatch.setitem(sys.modules, "paired", fake)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch.prepare(root, "demo", 2, False)
    assert not (root / KEY).exists()
    response.content = DATA
    fetch.prepare(root, "demo", 2, False)
    assert (root / KEY).read_bytes() == DATA
    fetch.prepare(root, "demo", 2, True)
