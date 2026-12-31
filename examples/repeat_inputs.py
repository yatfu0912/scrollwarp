"""Replay the verified PHerc0841 windows described in CP26's public archive.

Read two JSON members only. Never extract or import the peer implementation.
The input manifest pins the data available to CP26. Missing chunks are fatal.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fetch import RESULTS, manifest, prepare
from scrollwarp import Transform, sample_labels
from scrollwarp.strict import StrictZarr
from scrollwarp.training import RegisteredDataset

PEER_SHA256 = "ea356a45d17d82cec83f62c8d637bc852bc99a69efbf180134f2cc9aafb6dd5f"
# Pin this one acquisition pair without importing the HTTP client for offline runs.
MOVING, FIXED = "20260319124803", "20250821151531"
SCAN, REF = "2.403um-0.2m-77keV", "9.366um-1.2m-113keV"
ARRAYS = {
    "moving": f"PHerc0841/volumes/{MOVING}-{SCAN}-masked.zarr/0",
    "fixed": f"PHerc0841/representations/predictions/surfaces/{FIXED}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
}
FIT = f"PHerc0841/transforms/{MOVING}-to-{FIXED}-r2/fit/transform.json"
SHAPE = (64,) * 3


def plan(archive):
    """Read the externally pinned receipt and window list without unpacking files."""
    data = Path(archive).read_bytes()
    if sha256(data).hexdigest() != PEER_SHA256:
        raise ValueError("Unexpected CP26 archive. Use the exact revision in TRAINING.md.")
    with ZipFile(BytesIO(data)) as z:
        receipt = json.loads(z.read("vesuvius-cp26/path22/real_sources22.json"))
        records = json.loads(z.read("vesuvius-cp26/path24/zarr_torch314.json"))["data_rows"]
    entries = {FIT: json.loads((RESULTS / "adjust/demo.json").read_bytes())[FIT]}
    for kind, path in ARRAYS.items():
        entries[path + "/.zarray"] = receipt[kind + "_metadata_sha256"]
    for obj in receipt["records"]:
        if "sha256" in obj:
            entries[ARRAYS[obj["kind"]] + "/" + obj["key"]] = obj["sha256"]
    needed = manifest("repeat")
    if not needed.items() <= entries.items():
        raise ValueError("Inputs differ from the CP26 receipt or the pinned registration")
    return needed, [r for r in records if r["status"] == "verified"]


def _float_digest(values):
    return sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()


def verified_inputs(archive: Path, cache: Path, fetch: bool):
    """Check the full native windows before excluding zero-valued CT in training."""
    root = cache.resolve()
    entries, rows = plan(archive)
    prepare(root, "repeat", workers=6, verify_only=not fetch)
    size = sum((root / key).stat().st_size for key in entries)
    mapping = Transform.from_dict(json.loads((root / FIT).read_bytes()))
    image = StrictZarr(root / ARRAYS["moving"])
    labels = StrictZarr(root / ARRAYS["fixed"])
    starts = {"train": [], "holdout": []}
    counts = []
    addresses = {"train": [], "holdout": []}
    for row in rows:
        pos = tuple(row["native_position"])
        ct = image[tuple(slice(i, i + n) for i, n in zip(pos, SHAPE))]
        patch = sample_labels(labels, mapping, pos, SHAPE, tile=64)
        dense = sample_labels(labels, mapping, pos, SHAPE, method="dense", tile=64)
        np.testing.assert_array_equal(patch.labels, dense.labels)
        np.testing.assert_array_equal(patch.valid, dense.valid)
        y = patch.labels
        n = int(np.count_nonzero(y))
        if not (ct.shape == SHAPE and patch.valid.all() and np.isin(y, (0, 255)).all()
                and n == row["foreground"] and _float_digest(ct) == row["image_sha256"]
                and _float_digest(y) == row["label_sha256"]):
            raise ValueError(f"CP26 mismatch at window {row['sample_id']}")
        coords, _ = mapping.indices(pos, SHAPE)
        ids = np.ravel_multi_index(coords.reshape(-1, 3).T, labels.shape)
        addresses[row["split"]].append(np.unique(ids))
        starts[row["split"]].append(pos)
        counts.append(dict(
            id=row["sample_id"], split=row["split"], foreground=n,
            zero_ct=int((ct == 0).sum()), zero_ct_foreground=int(((ct == 0) & (y != 0)).sum()),
        ))

    unique = {k: np.unique(np.concatenate(v)) for k, v in addresses.items()}
    shared = np.intersect1d(unique["train"], unique["holdout"]).size
    if shared:
        raise ValueError("Train and check windows use overlapping source addresses")

    def dataset(split):
        return RegisteredDataset(
            image, labels, mapping, starts[split], SHAPE,
            fixed_volume=f"{FIXED}-{REF}-masked.zarr", classes=(0, 255), exclude_zero_image=True, tile=64,
        )

    report = dict(
        archive_sha256=PEER_SHA256, transform_sha256=entries[FIT],
        objects=len(entries), bytes=size, shape_zyx=SHAPE, voxels=len(rows)*64**3,
        check="Matched all CP26 float32 CT and 0/255 mask digests before excluding zero CT. "
              "All labels and bounds also agree with direct evaluation of the r2 map.",
        unique_source_addresses={k: v.size for k, v in unique.items()},
        shared_source_addresses=shared, tile=64, windows=counts,
    )
    return dataset("train"), dataset("holdout"), report
