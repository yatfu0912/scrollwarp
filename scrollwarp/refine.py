"""Opt-in, CT-only residual translation for one label patch.

Estimate on alternate spatial blocks and require an improvement on the rest.
The default transfer path does not run this procedure or modify the input fit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter

from .sample import _triple
from .transform import Transform


@dataclass(frozen=True)
class LocalFit:
    """Result for this window only. Displacements are in source CT grid cells."""

    mapping: Transform
    status: str
    proposal_zyx: tuple[float, float, float]
    fit_count: int
    check_count: int
    fit_before: float | None = None
    fit_after: float | None = None
    check_before: float | None = None
    check_after: float | None = None

    @property
    def accepted(self):
        return self.status == "accepted"

    @property
    def shift_zyx(self):
        """The displacement actually used, zero on an abstention."""
        return self.proposal_zyx if self.accepted else (0., 0., 0.)


def _crop(image, points, halo):
    # Reject full-volume array proxies. A caller must choose the local CT read.
    if (not isinstance(image, np.ndarray) or np.ma.isMaskedArray(image) or image.ndim != 3
            or image.dtype.kind not in "iuf" or min(image.shape) < 1 or max(image.shape) > 256):
        raise ValueError("Expected a numeric 3-D CT crop of at most 256 per axis")
    extent = np.array(image.shape)
    clipped = np.clip(points, 0, extent - 1)
    lo = np.maximum(0, np.floor(clipped.min(axis=0)).astype(int) - halo)
    hi = np.minimum(extent, np.ceil(clipped.max(axis=0)).astype(int) + halo + 1)
    data = np.array(image[tuple(slice(a, b) for a, b in zip(lo, hi))], dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite CT intensities")
    local = points - lo
    use = ((local >= 0) & (local < data.shape)).all(axis=1)
    anchor = np.floor(local[use] + .5).astype(int)
    # A candidate just below the last cell edge can round to the array size.
    anchor = np.minimum(anchor, np.array(data.shape) - 1)
    support = minimum_filter(data > 0, size=2*halo+1, mode="constant", cval=False)
    use[use] = support[tuple(anchor.T)]
    return data, local, use


def _band(data):
    return gaussian_filter(data, .7, radius=3) - gaussian_filter(data, 1.8, radius=3)


def _unit(values):
    centred = values - values.mean()
    scale = np.linalg.norm(centred)
    if not np.isfinite(scale) or scale <= 1.e-10:
        return None
    return centred / scale


def _scorer(values, field, coords):
    target = _unit(values)

    def vector(delta):
        samples = map_coordinates(field, coords.T + delta[:, None], order=1,
                                  prefilter=False, mode="constant", cval=np.nan)
        return _unit(samples)

    def score(delta):
        if target is None:
            return None
        source = vector(delta)
        return None if source is None else float(np.clip(target @ source, -1., 1.))

    return score, vector


def _ambiguous(vector, score, delta, peak):
    # In a locally flat stack of layers, score may determine the normal
    # offset but leave motion along the sheet unconstrained. Check all three
    # directions of the normalized intensity response, including diagonals.
    jac = []
    for e in np.eye(3):
        a, b = vector(delta - .125*e), vector(delta + .125*e)
        if a is None or b is None:
            return True
        jac.append((b - a) / .25)
    singular = np.linalg.svd(np.stack(jac), compute_uv=False)
    if singular[-1] < max(.001, .01 * singular[0]):
        return True
    # Reject competing peaks at integer offsets within the search region.
    # This is a finite check. Periodic structures can still be ambiguous.
    for offset in product(range(-3, 4), repeat=3):
        if offset == (0, 0, 0):
            continue
        other = delta + offset
        if np.max(np.abs(other)) <= 2:
            value = score(other)
            if value is not None and value >= peak - .001:
                return True
    return False


def _search(score, baseline):
    delta = np.zeros(3)
    best = baseline
    for start in product((-1., 0., 1.), repeat=3):
        trial = np.array(start)
        value = score(trial)
        if value is not None and value > best:
            delta, best = trial, value
    for scale in (1., .5, .25, .125):
        for _ in range(2):
            for axis in range(3):
                centre = delta
                for sign in (-1, 1):
                    trial = centre.copy()
                    trial[axis] += scale * sign
                    if abs(trial[axis]) > 2:
                        continue
                    value = score(trial)
                    if value is not None and value > best:
                        delta, best = trial, value
    return delta, best


def refine_ct(mapping: Transform, origin_zyx, shape_zyx, target_ct, source_ct, *,
              target_origin_zyx=(0, 0, 0), source_origin_zyx=(0, 0, 0),
              step_zyx=(1, 1, 1), source_step_zyx=(1, 1, 1)) -> LocalFit:
    """Propose a patch-local correction using only positive CT intensities.

    Supply NumPy CT crops (ZYX, up to 256 per axis) at comparable physical
    sampling. The target and source crops can have different shapes and offsets.
    Their origins, like the patch origin, are absolute indices at their selected
    levels. The two steps are block-reduction factors relative to level zero.
    The fitted translation is added to the output of the forward map. Never
    reuse this adjustment as a global registration or across a mosaic of tiles.
    No labels or review decisions enter the estimator.
    """
    origin = np.array(_triple(origin_zyx, "origin"))
    shape = _triple(shape_zyx, "shape", positive=True)
    if max(shape) > 128:
        raise ValueError("Use a local patch of at most 128 per axis")
    target0 = np.array(_triple(target_origin_zyx, "target CT origin"))
    source0 = np.array(_triple(source_origin_zyx, "source CT origin"))
    step = np.array(_triple(step_zyx, "step", positive=True), dtype=float)
    src = np.array(_triple(source_step_zyx, "source step", positive=True), dtype=float)
    # Keep approximately 16 probes per dimension, centred inside each step.
    axes = []
    for side in shape:
        stride = (side + 15) // 16
        axes.append(np.arange(stride // 2, side, stride))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    moving = grid + origin
    points = (moving + .5) * step - .5
    fixed = (mapping.apply(points[:, ::-1])[:, ::-1] + .5) / src - .5
    # One common support for every trial. Radius three for both filters,
    # plus two cells of motion and one for interpolation on the source.
    a, ai, use_a = _crop(target_ct, moving - target0, 3)
    b, bi, use_b = _crop(source_ct, fixed - source0, 6)
    even = ((grid // 12).sum(axis=1) % 2) == 0
    fit = use_a & use_b & even
    check = use_a & use_b & ~even
    held = LocalFit(mapping, "insufficient-support", (0., 0., 0.),
                    int(fit.sum()), int(check.sum()))
    if min(held.fit_count, held.check_count) < 128:
        return held
    left, right = _band(a), _band(b)
    score, first = _scorer(left[tuple(ai[fit].T)], right, bi[fit])
    validate, second = _scorer(left[tuple(ai[check].T)], right, bi[check])
    start = score(np.zeros(3))
    before = validate(np.zeros(3))
    if start is None or before is None:
        return replace(held, status="flat-ct")
    delta, best = _search(score, start)
    after = validate(delta)
    candidate = replace(held, proposal_zyx=tuple(map(float, delta)),
                        fit_before=start, fit_after=best, check_before=before, check_after=after)
    if after is None:
        return replace(candidate, status="flat-ct")
    if np.max(np.abs(delta)) >= 2:
        return replace(candidate, status="search-limit")
    if min(best, after) < .55:
        return replace(candidate, status="weak-match")
    if min(best - start, after - before) < .035:
        return replace(candidate, status="small-or-inconsistent-gain")
    if _ambiguous(first, score, delta, best) or _ambiguous(second, validate, delta, after):
        return replace(candidate, status="ambiguous")
    matrix = np.array(mapping.matrix, dtype=np.float64, copy=True)
    matrix[:, 3] += (delta * src)[::-1]
    matrix.flags.writeable = False
    # A stored reverse spline refers to the old map. It is no longer valid.
    adjusted = replace(mapping, matrix=matrix, _reverse=None)
    return replace(candidate, mapping=adjusted, status="accepted")


def _chunk_at(volume, index):
    if len(volume.shape) != 3 or len(volume.chunks) != 3 or max(volume.chunks) > 256:
        raise ValueError("CT arrays require 3-D chunks of at most 256 per axis")
    if any(not 0 <= i < n for i, n in zip(index, volume.shape)):
        raise ValueError("Patch centre falls outside the CT volume")
    starts = tuple(int(i // c * c) for i, c in zip(index, volume.chunks))
    box = tuple(slice(i, min(i + c, n)) for i, c, n in zip(starts, volume.chunks, volume.shape))
    return volume[box], starts


def ct_crops(mapping, origin_zyx, shape_zyx, target, source, *,
             step_zyx=(1, 1, 1), source_step_zyx=(1, 1, 1)):
    """Read one centre chunk from each global CT level, using the input map only.

    Pass readers which raise for missing chunks. Returned pairs contain a crop
    and its ZYX origin. Use the same steps for refine_ct and sample_labels.
    """
    origin = _triple(origin_zyx, "origin")
    shape = _triple(shape_zyx, "shape", positive=True)
    mid = tuple(i + n // 2 for i, n in zip(origin, shape))
    address, _ = mapping.indices(mid, (1, 1, 1), step_zyx=step_zyx,
                                 source_step_zyx=source_step_zyx, method="dense")
    return _chunk_at(target, mid), _chunk_at(source, address[0, 0, 0])
