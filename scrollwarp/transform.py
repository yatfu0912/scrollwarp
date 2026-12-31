"""Evaluate a Vesuvius registration and pull discrete labels onto a target grid.

Points and transform coefficients are XYZ. Grid arguments and returned addresses
are ZYX. See METHOD.md for the quadratic remainder and rounding rule.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

_native_grid = None
if os.environ.get("SCROLLWARP_NUMPY") != "1":
    try:
        from ._grid import grid as _native_grid
    except ImportError:
        pass


def _array(value, name, shape):
    a = np.asarray(value)
    if a.dtype.kind not in "uif" or a.ndim != len(shape) or any(
        n is not None and n != m for n, m in zip(shape, a.shape)
    ):
        raise ValueError(f"{name} must be a numeric array with shape {shape}")
    a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class _Spline:
    centre: np.ndarray
    scale: float
    control: np.ndarray  # Normalized XYZ.
    weights: np.ndarray
    affine: np.ndarray

    @classmethod
    def read(cls, record):
        if not isinstance(record, dict):
            raise ValueError("Expected a deformation object")
        if record.get("model", "thin-plate-spline") != "thin-plate-spline":
            raise ValueError("Unsupported deformation model")
        if record.get("kernel", "-r") != "-r":
            raise ValueError("Only the 3D -r spline kernel is supported")
        scale = float(_array(record.get("scale"), "scale", ()))
        if scale <= 0:
            raise ValueError("Spline scale must be positive")
        centre = _array(record.get("centre"), "centre", (3,))
        controls = _array(record.get("control_points"), "control_points", (None, 3))
        if not len(controls):
            raise ValueError("A spline needs control points")
        normalized = (controls - centre) / scale
        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized controls")
        normalized.flags.writeable = False
        weights = _array(record.get("weights"), "weights", controls.shape)
        poly = _array(record.get("affine"), "affine", (4, 3))
        return cls(centre, scale, normalized, weights, poly)


def _grid_vector(values, name, *, integer=False, positive=False):
    a = np.asarray(values)
    if a.shape != (3,) or a.dtype.kind not in ("iu" if integer else "iuf"):
        raise ValueError(f"Expected three {'integer' if integer else 'numeric'} {name} values")
    if not np.isfinite(a).all() or (positive and (a <= 0).any()):
        raise ValueError(f"Invalid {name}")
    if integer and any(abs(int(v)) > 2**52 for v in a):
        raise ValueError(f"{name} values are too large")
    return a.astype(np.float64)


def _nearest(points, step):
    # Half up, including negative native coordinates. Do not clip the field of view.
    # Add before dividing to retain a coordinate just below the lower edge.
    return _as_address(np.floor((points + 0.5) / step))


def _as_address(a):
    if not np.isfinite(a).all() or np.any(a >= 2.0**63) or np.any(a < -(2.0**63)):
        raise ValueError("Source address lies outside the int64 range")
    return a.astype(np.int64)


@dataclass(frozen=True, eq=False)
class Transform:
    """Point map from the output frame to the source of the labels.

    From JSON this is moving to fixed. The original fixed volume name stays
    available after reversing the map. Never infer the inverse of a spline.
    """

    matrix: np.ndarray
    fixed_volume: str
    _spline: _Spline | None = None
    _reverse: _Spline | None = None

    @classmethod
    def from_dict(cls, doc):
        """Read geometry from a volreg transform.json. Fit metadata is unused."""
        if not isinstance(doc, dict) or doc.get("schema_version") not in (
            "1.0.0", "1.1.0", "1.2.0", "1.3.0"
        ):
            raise ValueError("Unsupported or missing transform schema_version")
        if not isinstance(doc.get("fixed_volume"), str) or not doc["fixed_volume"].strip():
            raise ValueError("Expected a fixed_volume name")
        for key in ("fixed_landmarks", "moving_landmarks"):
            if not isinstance(doc.get(key), list):
                raise ValueError(f"Expected a {key} array")
            if doc[key]:
                _array(doc[key], key, (None, 3))
        if len(doc["fixed_landmarks"]) != len(doc["moving_landmarks"]):
            raise ValueError("Mismatched landmark counts")
        matrix = _array(doc.get("transformation_matrix"), "transformation_matrix", (3, 4))
        if np.linalg.matrix_rank(matrix[:, :3]) < 3:
            raise ValueError("Singular affine transformation")
        forward = reverse = None
        if "deformation" in doc:
            d = doc["deformation"]
            if not isinstance(d, dict) or d.get("model") != "thin-plate-spline":
                raise ValueError("Unsupported or missing deformation model")
            if float(_array(d.get("regularisation"), "regularisation", ())) < 0:
                raise ValueError("Spline regularisation cannot be negative")
            forward = _Spline.read(d)
            if "inverse" in d:
                reverse = _Spline.read(d["inverse"])
        return cls(matrix, doc["fixed_volume"], forward, reverse)

    @property
    def deformed(self):
        return self._spline is not None

    @property
    def has_inverse(self):
        return not self.deformed or self._reverse is not None

    def affine_only(self):
        """Explicit comparison baseline, dropping both correction fields."""
        return Transform(self.matrix, self.fixed_volume)

    def inverted(self):
        """Reverse the affine and attach the independently fitted reverse correction."""
        if not self.has_inverse:
            raise ValueError("This deformation has no stored inverse")
        linear = np.linalg.inv(self.matrix[:, :3])
        inverse = np.column_stack((linear, -linear @ self.matrix[:, 3]))
        inverse.flags.writeable = False
        return Transform(inverse, self.fixed_volume, self._reverse, self._spline)

    def apply(self, xyz):
        """Evaluate the complete map at N level-zero XYZ points in float64."""
        points = np.asarray(xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite XYZ points of shape (N, 3)")
        mapped = points @ self.matrix[:, :3].T + self.matrix[:, 3]
        s = self._spline
        if s is not None and len(points):
            # Reuse one 16 MiB distance buffer (or a single row for a larger fit).
            block = min(len(points), max(1, (16 << 20) // (8 * len(s.control))))
            buffer = np.empty((block, len(s.control)))
            for start in range(0, len(points), block):
                region = slice(start, start + block)
                u = (points[region] - s.centre) / s.scale
                radii = cdist(u, s.control, out=buffer[:len(u)])
                polynomial = np.column_stack((np.ones(len(u)), u)) @ s.affine
                mapped[region] += polynomial - radii @ s.weights
        if not np.isfinite(mapped).all():
            raise ValueError("Non-finite mapped coordinates")
        return mapped

    def indices(self, origin_zyx, shape_zyx, *, step_zyx=(1, 1, 1),
                source_step_zyx=(1, 1, 1), method="fast"):
        """Return (source addresses of shape Z,Y,X,3, full spline evaluations).

        Each index i at a given pyramid step s represents the level-zero voxel
        centre (i + 0.5)*s - 0.5. The result may extend outside the source.
        Use bounded tiles. Exact point evaluation is available with method='dense'.
        """
        if method not in ("fast", "dense"):
            raise ValueError("method must be 'fast' or 'dense'")
        origin = _grid_vector(origin_zyx, "origin", integer=True)
        shape = tuple(map(int, _grid_vector(shape_zyx, "shape", integer=True, positive=True)))
        if max(shape) > 4096 or math.prod(shape) > 1 << 26:
            raise ValueError("Use smaller output tiles")
        step = _grid_vector(step_zyx, "step", positive=True)
        src = _grid_vector(source_step_zyx, "source_step", positive=True)[::-1].copy()
        axes = tuple((start + np.arange(n) + 0.5) * spacing - 0.5
                     for start, n, spacing in zip(origin, shape, step))
        if method == "dense" or not self.deformed:
            return self._dense_grid(axes, src)
        return self._quadratic_grid(axes, src)

    def _dense_grid(self, axes, src):
        shape = tuple(map(len, axes))
        points = np.stack(np.meshgrid(*axes, indexing="ij")[::-1], axis=-1).reshape(-1, 3)
        indices = _nearest(self.apply(points), src)
        return indices[:, ::-1].reshape(*shape, 3), len(points) if self.deformed else 0

    def _quadratic_grid(self, axes, src):
        terms = _quadratic_terms(self.matrix, self._spline, axes, src)
        total = math.prod(map(len, axes))
        count = total
        if terms is not None:
            evaluate = _native_grid if _native_grid is not None else _numpy_grid
            idx, ambiguous = evaluate(*terms, src)
            flat = np.flatnonzero(ambiguous)
            count = int(flat.size)
        # A coarse tile on a large fit can require billions of kernel terms.
        # Bisect its longest physical side until either bound is manageable.
        controls = len(self._spline.control)
        if controls > 2048 and total > 4096 and count * controls > 1 << 24:
            axis = max((i for i in range(3) if len(axes[i]) > 1),
                       key=lambda i: axes[i][-1] - axes[i][0])
            parts = [self._quadratic_grid(axes[:axis] + (half,) + axes[axis+1:], src)
                     for half in np.array_split(axes[axis], 2)]
            return np.concatenate([p[0] for p in parts], axis=axis), sum(p[1] for p in parts)
        if terms is None:
            return self._dense_grid(axes, src)
        if flat.size:
            zyxi = np.unravel_index(flat, ambiguous.shape)
            points = np.column_stack([a[i] for a, i in zip(axes, zyxi)][::-1])
            idx[zyxi] = _nearest(self.apply(points), src)[:, ::-1]
        return idx, count


def _quadratic_terms(matrix, s, axes, src):
    """Collect the smooth terms in a tile. Keep nearby controls separate."""
    centre = np.array([(a[0] + a[-1]) * 0.5 for a in axes[::-1]])
    u0 = (centre - s.centre) / s.scale
    delta = tuple((a - c) / s.scale for a, c in zip(axes[::-1], centre))
    radius = np.sqrt(sum(max(abs(a[0]), abs(a[-1]))**2 for a in delta))
    offset = u0 - s.control
    distance = np.linalg.norm(offset, axis=1)
    # Never expand through the cusp of -r. Sum nearby kernels directly.
    far = distance > 2.0 * radius
    if not far.any() or np.count_nonzero(~far) > 16:
        return None
    d, w = distance[far], s.weights[far]
    unit = offset[far] / d[:, None]

    # Constant, gradient and half-Hessian in normalized XYZ.
    base = matrix[:, :3] @ centre + matrix[:, 3] + np.r_[1., u0] @ s.affine - d @ w
    grad = matrix[:, :3] * s.scale + s.affine[1:].T - w.T @ unit
    weights = 0.5 * w.T / d
    quad = np.einsum("ai,ij,ik->ajk", weights, unit, unit)
    quad -= weights.sum(axis=1)[:, None, None] * np.eye(3)
    # Componentwise error in source level-zero voxels, per unit of rho cubed.
    cubic = (np.abs(w).T @ ((d - radius) ** -2)) / (3 * np.sqrt(3.))

    # Additional floating-point margin in source grid cells. Large cancelling
    # coefficients must increase the guard even when the result is near zero.
    size = np.abs(matrix) @ np.r_[np.abs(centre) + radius * s.scale, 1.]
    size += np.r_[1., np.abs(u0) + radius] @ np.abs(s.affine)
    size += (distance + radius + np.linalg.norm(u0)) @ np.abs(s.weights)
    guard = 1.e-7 + 32 * (len(distance) + 16) * np.finfo(float).eps * size / src
    if not np.all(size / src < 2.0**52):
        return None
    return (delta, base, np.ascontiguousarray(grad), np.ascontiguousarray(quad),
            cubic, guard, offset[~far], s.weights[~far])


def _numpy_grid(delta, base, grad, quad, cubic, guard, near, near_weights, src):
    """Keep 3-D scratch arrays within one Z slab, sharing the tile expansion."""
    x, y, z = delta
    shape = (len(z), len(y), len(x))
    depth = max(1, (160 * 1024) // (len(x) * len(y)))
    x, y = x[None, None, :], y[None, :, None]
    idx = np.empty((*shape, 3), dtype=np.int64)
    ambiguous = np.zeros(shape, dtype=bool)

    # XY terms do not depend on the slab. Preserve the order of the cross terms.
    xy2 = x*x + y*y
    xy = []
    for b, g, q in zip(base, grad, quad):
        xy.append(b + x*(g[0] + q[0, 0]*x) + y*(g[1] + q[1, 1]*y) + 2*q[0, 1]*x*y)
    # Four float64 arrays cost at most 5 MiB, or one plane each when larger.
    buffers = np.empty((4, min(depth, len(z)), *shape[1:]))
    for start in range(0, len(z), depth):
        slab = slice(start, start + depth)
        zz = z[slab, None, None]
        estimate, nearest, error, rho3 = buffers[:, :len(zz)]
        np.add(xy2, zz*zz, out=error)
        np.sqrt(error, out=rho3)
        rho3 *= error
        for axis in range(3):
            g, q = grad[axis], quad[axis]
            xz = zz*(g[2] + q[2, 2]*zz + 2*q[0, 2]*x)
            yz = 2*q[1, 2]*y*zz
            np.add(xy[axis], xz, out=estimate)
            estimate += yz
            for (dx, dy, dz), weight in zip(near, near_weights[:, axis]):
                np.add((x+dx)**2 + (y+dy)**2, (zz+dz)**2, out=error)
                np.sqrt(error, out=error)
                error *= weight
                estimate -= error
            if src[axis] != 1:
                estimate -= (src[axis] - 1) * 0.5
                estimate /= src[axis]
            np.add(estimate, 0.5, out=nearest)
            np.floor(nearest, out=nearest)
            np.multiply(cubic[axis] / src[axis], rho3, out=error)
            error += guard[axis]
            estimate -= nearest
            np.abs(estimate, out=estimate)
            estimate += error
            ambiguous[slab] |= ~(estimate < 0.5)
            idx[slab, ..., 2-axis] = nearest
    return idx, ambiguous
