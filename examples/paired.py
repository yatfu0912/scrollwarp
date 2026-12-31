"""Paired, same-window comparison using official r2 registrations and m7 masks.

Fetch only the Zarr chunks needed for a window. A missing HTTP object aborts the
measurement rather than silently turning a failed download into background.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrollwarp import Transform, sample_labels

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PAIRS = {
    "PHerc0841": ("20260319124803", "20250821151531", "2.403um-0.2m-77keV", "9.366um-1.2m-113keV"),
    "PHerc0814": ("20260309142202", "20250804134230", "2.399um-0.2m-78keV", "9.362um-1.2m-113keV"),
    "PHerc0500P2": ("20250526151718", "20250820143440", "2.215um-0.4m-111keV", "9.362um-1.2m-113keV"),
}
STEP = (4, 4, 4)
SIDE = 48


class PublicCache:
    def __init__(self, path, fetch):
        self.path = path
        self.fetch = fetch
        self.files = set()
        self.session = requests.Session()
        retry = Retry(total=4, backoff_factor=.7, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def file(self, key):
        dest = self.path / key
        if not dest.is_file():
            if not self.fetch:
                raise FileNotFoundError(f"Missing {key}. Use --fetch to acquire missing public inputs.")
            r = self.session.get(ROOT + key, timeout=(15, 90))
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                tmp.write(r.content)
            Path(tmp.name).replace(dest)
        self.files.add(key)
        return dest

    def manifest(self):
        return {key: hashlib.sha256((self.path / key).read_bytes()).hexdigest()
                for key in sorted(self.files)}


class PublicArray:
    """A read-through cache specifically for the six published m7 Zarr v2 arrays and their CTs."""

    def __init__(self, cache, key):
        self.cache, self.key = cache, key
        meta = cache.file(key + "/.zarray")
        spec = json.loads(meta.read_bytes())
        if spec["zarr_format"] != 2 or spec["dimension_separator"] != "/" or spec["dtype"] != "|u1":
            raise ValueError(f"Unexpected public data layout: {key}")
        self.z = zarr.open_array(str(meta.parent), mode="r")
        self.shape, self.dtype, self.chunks = self.z.shape, self.z.dtype, self.z.chunks

    def __getitem__(self, box):
        if len(box) != 3 or any(not 0 <= s.start < s.stop <= n or s.step not in (None, 1)
                                for s, n in zip(box, self.shape)):
            raise IndexError(f"Invalid crop {box} of {self.shape}")
        ranges = [range(s.start//c, (s.stop-1)//c+1) for s, c in zip(box, self.chunks)]
        for ijk in product(*ranges):
            self.cache.file(self.key + "/" + "/".join(map(str, ijk)))
        return self.z[box]


@dataclass
class Pair:
    name: str
    cache: PublicCache

    def __post_init__(self):
        m, f, m_desc, f_desc = PAIRS[self.name]
        prefix = f"{self.name}/transforms/{m}-to-{f}-r2/"
        self.transform_path = self.cache.file(prefix + "fit/transform.json")
        doc = json.loads(self.transform_path.read_bytes())
        if not doc["fixed_volume"].startswith(f+"-") or "deformation" not in doc:
            raise ValueError("Unexpected fixed volume or missing deformation")
        self.t = Transform.from_dict(doc)
        self.patches = json.loads(self.cache.file(prefix + "holdout.json").read_bytes())["patches"]
        self.ct_keys = (f"{self.name}/volumes/{m}-{m_desc}-masked.zarr/2",
                        f"{self.name}/volumes/{f}-{f_desc}-masked.zarr/0")
        self.moving, self.fixed = [
            PublicArray(self.cache, f"{self.name}/representations/predictions/surfaces/"
                        f"{vid}-surface-20260413222639-surface-m7-L{level}-th0.2.zarr/0")
            for vid, level in ((m, 2), (f, 0))
        ]

    def compare(self, item, *, verify=False):
        origin = np.floor((np.asarray(item["fine_zyx"]) - 1.5)/4 + .5).astype(int) - SIDE//2
        shape = (SIDE,) * 3
        target = self.moving[tuple(slice(i, i+SIDE) for i in origin)]
        affine, warped = [sample_labels(self.fixed, transform, origin, shape, step_zyx=STEP)
                          for transform in (self.t.affine_only(), self.t)]
        if verify:
            dense = sample_labels(self.fixed, self.t, origin, shape, step_zyx=STEP, method="dense")
            np.testing.assert_array_equal(warped.labels, dense.labels)
            np.testing.assert_array_equal(warped.valid, dense.valid)
        if not (affine.valid.all() and warped.valid.all()):
            raise ValueError("Test window leaves the source volume")
        out = dict(scroll=self.name, patch=item["id"], lines_up=reviewed(item),
                   z=int(origin[0]), y=int(origin[1]), x=int(origin[2]),
                   voxels=int(target.size), fallback=warped.n_full,
                   changed_labels=int((affine.labels != warped.labels).sum()))
        for label, arr in (("target", target), ("affine", affine.labels), ("spline", warped.labels)):
            if not np.all((arr == 0) | (arr == 255)):
                raise ValueError("Expected binary m7 masks")
            out[label + "_count"] = int(np.count_nonzero(arr))
        # Undefined if all three masks are empty. Do not reward empty background.
        for label, arr in (("affine", affine.labels), ("spline", warped.labels)):
            out[label + "_intersection"] = int(np.count_nonzero(arr & target))
            denom = out["target_count"] + out[label + "_count"]
            out[label + "_dice"] = 2*out[label + "_intersection"]/denom if denom else None
        return out, (target, affine.labels, warped.labels)


def reviewed(item):
    """Use only the top-level holdout status, never reviewer identities."""
    return (item.get("answer") or {}).get("answer") == "lines-up"


def summarize(rows):
    usable = [r for r in rows if r["affine_dice"] is not None and r["spline_dice"] is not None]
    result = dict(windows=len(rows), paired=len(usable))
    if not usable:
        return result
    a, b = [np.array([r[k+"_dice"] for r in usable]) for k in ("affine", "spline")]
    result.update(mean_affine=float(a.mean()), mean_spline=float(b.mean()),
                  median_change=float(np.median(b-a)), improved=int((b>a).sum()),
                  tied=int((b==a).sum()), worse=int((b<a).sum()),
                  changed_labels=sum(i["changed_labels"] for i in rows),
                  voxels=sum(i["voxels"] for i in rows))
    return result


def write_results(out, rows, cache):
    out.mkdir(parents=True, exist_ok=True)
    with (out/"surface.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {k:summarize([r for r in rows if r["scroll"]==k]) for k in PAIRS}
    summary["all"] = summarize(rows)
    summary["lines_up"] = summarize([row for row in rows if row["lines_up"]])
    (out/"surface.json").write_text(json.dumps(summary, indent=2)+"\n")
    (out/"surface_inputs.json").write_text(json.dumps(cache.manifest(), indent=2)+"\n")
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("local/data"))
    ap.add_argument("--out", type=Path, default=Path("local/paired"))
    ap.add_argument("--fetch", action="store_true", help="download missing public chunks")
    ap.add_argument("--verify", action="store_true", help="check every label against a dense pull")
    ap.add_argument("--limit", type=int, help="first N holdout windows from each scan pair")
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error("limit must be positive")
    cache = PublicCache(args.cache, args.fetch)
    rows = []
    for name in PAIRS:
        pair = Pair(name, cache)
        part = [pair.compare(item, verify=args.verify)[0] for item in pair.patches[:args.limit]]
        print(name, summarize(part), flush=True)
        rows.extend(part)
    write_results(args.out, rows, cache)


if __name__ == "__main__":
    main()
