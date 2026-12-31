"""Fetch the pinned public inputs in parallel, or verify a cache offline.

    python examples/fetch.py --set demo
    python examples/demo.py
    python examples/fetch.py --set all --verify-only
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

RESULTS = Path(__file__).resolve().parents[1] / "results"
SETS = dict(demo="demo_inputs.json", viewer="viewer_inputs.json",
            surface="surface/surface_inputs.json", ct="ct36/ct_inputs.json",
            repeat="repeat/inputs.json",
            **{"adjust-demo": "adjust/demo.json", "adjust-pilot": "adjust/pilot.json",
               "adjust": "adjust/inputs.json"})


def manifest(name):
    if name == "fits":
        return {key: digest for key, digest in manifest("surface").items()
                if key.endswith("/fit/transform.json")}
    entries = {}
    for group in ("surface", "ct") if name == "all" else (name,):
        source = json.loads((RESULTS / SETS[group]).read_text())
        for key, digest in source.items():
            parts = key.split("/")
            if (len(parts) < 3 or not re.fullmatch(r"PHerc[A-Za-z0-9]+", parts[0])
                    or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*|\.zarray", p)
                           for p in parts[1:])):
                raise ValueError(f"Invalid public object key: {key}")
            if not re.fullmatch("[a-f0-9]{64}", digest) or entries.setdefault(key, digest) != digest:
                raise ValueError(f"Invalid or conflicting checksum for {key}")
    return entries


def checked_path(root, key):
    path = root / key
    if not path.is_relative_to(root) or path.resolve() != path or path.is_symlink():
        raise ValueError(f"Unsafe path or symlink in cache: {key}")
    return path


def present(path, digest):
    if not path.exists():
        return False
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch at {path}. File untouched. Use a fresh --cache.")
    return True


def download(root, keys, entries):
    # Reuse the public bucket and connection retry settings from paired.py.
    from paired import PublicCache, ROOT

    with PublicCache(root, fetch=False).session as session:
        for key in keys:
            path = checked_path(root, key)
            response = session.get(ROOT + key, timeout=(15, 90), allow_redirects=False)
            if response.status_code != 200:
                raise OSError(f"HTTP {response.status_code} for {key}")
            if hashlib.sha256(response.content).hexdigest() != entries[key]:
                raise ValueError(f"Published object differs from the recorded SHA-256: {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            checked_path(root, key)
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".fetch-") as tmp:
                staged = Path(tmp) / "verified"
                staged.write_bytes(response.content)
                try:
                    # Atomic publication with no overwrite, even for concurrent fetches.
                    os.link(staged, path)
                except FileExistsError:
                    if not present(checked_path(root, key), entries[key]):
                        raise


def prepare(root, name, workers, verify_only):
    entries = manifest(name)
    root = root.resolve()
    keys = list(entries)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Check every existing object before making any request.
        checks = pool.map(lambda key: present(checked_path(root, key), entries[key]), keys)
        missing = [key for key, ok in zip(keys, checks) if not ok]
        if missing and verify_only:
            raise FileNotFoundError(f"{len(missing)} missing. First: {missing[0]}")
        if missing:
            print(f"Fetching {len(missing)} missing objects from the public bucket", flush=True)
            batches = [missing[i::workers] for i in range(min(workers, len(missing)))]
            list(pool.map(lambda batch: download(root, batch, entries), batches))
    print(f"{name}: {len(entries)} objects verified, {len(missing)} fetched")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", choices=[*SETS, "fits", "all"], default="demo")
    p.add_argument("--cache", type=Path, default=Path("local/data"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    p.add_argument("--verify-only", action="store_true", help="never download or write")
    args = p.parse_args()
    try:
        prepare(args.cache, args.set, args.workers, args.verify_only)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
