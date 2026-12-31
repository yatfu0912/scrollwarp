"""Pull integer labels into a target patch without loading the full volume."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .transform import Transform


@dataclass(frozen=True)
class Patch:
    labels: np.ndarray
    valid: np.ndarray  # Source index in bounds. Does not indicate annotation quality.
    n_full: int  # Full per-voxel spline evaluations


def _triple(values, name, *, positive=False):
    values = np.asarray(values)
    if values.shape != (3,) or values.dtype.kind not in "iu":
        raise ValueError(f"{name} requires three integers in ZYX order")
    if positive and np.any(values <= 0):
        raise ValueError(f"{name} must be positive")
    if any(abs(int(x)) > 2**52 for x in values):
        raise ValueError(f"{name} values are too large")
    return tuple(map(int, values))


def tiles(shape, edge):
    """Disjoint output boxes. Truncate each edge at the actual patch boundary."""
    if not isinstance(edge, int) or not 1 <= edge <= 128:
        raise ValueError("tile edge must be between 1 and 128")
    for start in product(*(range(0, n, edge) for n in shape)):
        yield tuple(slice(i, min(i + edge, n)) for i, n in zip(start, shape))


def _gather(source, coords, out, valid, offset, limit):
    # Compute a box from the actual addresses. A nonlinear image of a box need
    # not be contained in the box formed by its eight transformed corners.
    bounds = np.asarray(source.shape, dtype=np.int64)
    flat = coords.reshape(-1, 3)
    mins = np.array([flat[:, a].min() for a in range(3)])
    maxs = np.array([flat[:, a].max() for a in range(3)])
    complete = np.all(mins >= offset) and np.all(maxs < offset + bounds)
    if complete:
        valid.fill(True)
        requested = flat
    else:
        valid[...] = np.all((coords >= offset) & (coords < offset + bounds), axis=-1)
        if not valid.any():
            return
        requested = coords[valid]
        mins, maxs = requested.min(axis=0), requested.max(axis=0)
    lo, hi = mins - offset, maxs - offset + 1
    volume = int(hi[0]-lo[0]) * int(hi[1]-lo[1]) * int(hi[2]-lo[2])
    if volume > limit:
        axis = int(np.argmax(out.shape))
        mid = out.shape[axis] // 2
        for half in [slice(None, mid), slice(mid, None)]:
            box = (slice(None),) * axis + (half,)
            _gather(source, coords[box], out[box], valid[box], offset, limit)
        return
    slab = np.asarray(source[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))])
    if slab.shape != tuple(hi - lo) or slab.dtype != out.dtype:
        raise ValueError("Source returned an unexpected shape or dtype")
    labels = slab[tuple(requested[:, a] - mins[a] for a in range(3))]
    if complete:
        out[...] = labels.reshape(out.shape)
    else:
        out[valid] = labels


def sample_labels(source, transform: Transform, origin_zyx, shape_zyx, *,
                  step_zyx=(1, 1, 1), source_step_zyx=(1, 1, 1),
                  source_origin_zyx=(0, 0, 0), fill=0, method="fast",
                  tile=48, max_read_voxels=4_194_304) -> Patch:
    """Sample a target box from a ZYX array with NumPy-style box reads.

    The transform maps output points to input points. Label classes (including
    ignored classes) are copied, never averaged. Both origins are in indices
    of the selected levels. The source origin places a cropped input on its
    full grid. Step factors refer to block-reduced pyramids. The returned
    Boolean mask distinguishes the fill from an in-bounds background label.
    """
    shape = _triple(shape_zyx, "shape", positive=True)
    origin = _triple(origin_zyx, "origin")
    _triple(source.shape, "source shape", positive=True)
    offset = np.asarray(_triple(source_origin_zyx, "source origin"), np.int64)
    dtype = np.dtype(source.dtype)
    if dtype.kind not in "bui":
        raise TypeError("Expected a 3-D integer or Boolean label array")
    low, high = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    if not isinstance(fill, (int, np.integer)) or not low <= int(fill) <= high:
        raise ValueError(f"fill is outside {dtype} range")
    if not isinstance(max_read_voxels, int) or max_read_voxels < 1:
        raise ValueError("max_read_voxels must be positive")
    boxes = tiles(shape, tile)
    out = np.full(shape, fill, dtype=dtype)
    valid = np.empty(shape, dtype=bool)
    n_full = 0
    for box in boxes:
        begin = tuple(i + s.start for i, s in zip(origin, box))
        size = tuple(s.stop - s.start for s in box)
        coords, count = transform.indices(begin, size, step_zyx=step_zyx,
                                         source_step_zyx=source_step_zyx, method=method)
        n_full += count
        _gather(source, coords, out[box], valid[box], offset, max_read_voxels)
    return Patch(out, valid, n_full)
