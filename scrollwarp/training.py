"""Explicit image-grid windows for supervised training. PyTorch is optional."""
from __future__ import annotations

import operator

import numpy as np

from .sample import _triple, sample_labels


class RegisteredDataset:
    """Map-style dataset of native CT patches and categorical training targets.

    Arrays support contiguous ZYX slices. Origins are in the selected image
    level. The transform maps image to labels in level-zero XYZ. Declare the
    fixed frame of the labels and the ordered list of original class IDs:
    classes=(0, 255) maps 0 to target 0 and 255 to target 1. All other IDs
    are ignored. Optional nonzero supervision is on the exact labels grid.
    tile sets the output edge for each label read, up to 128 voxels.
    Do not augment labels without applying the same geometry to known.
    """

    def __init__(self, image, labels, transform, origins_zyx, shape_zyx, *,
                 fixed_volume, classes, supervision=None, exclude_zero_image=False,
                 step_zyx=(1, 1, 1), source_step_zyx=(1, 1, 1),
                 source_origin_zyx=(0, 0, 0), method="fast", ignore_index=-100,
                 tile=48):
        if fixed_volume != transform.fixed_volume:
            raise ValueError("Declared fixed volume differs from the registration")
        self.image, self.labels, self.transform = image, labels, transform
        image_shape = _triple(image.shape, "image shape", positive=True)
        source_shape = _triple(labels.shape, "labels shape", positive=True)
        if np.dtype(image.dtype).kind not in "iuf" or np.dtype(labels.dtype).kind not in "biu":
            raise TypeError("Expected numeric CT and integer or Boolean labels")
        self.shape = _triple(shape_zyx, "shape", positive=True)
        self.origins = tuple(_triple(row, "origin") for row in origins_zyx)
        if not self.origins or len(set(self.origins)) != len(self.origins):
            raise ValueError("Expected a nonempty sequence of unique image origins")
        for pos in self.origins:
            if any(i < 0 or i + n > m for i, n, m in zip(pos, self.shape, image_shape)):
                raise ValueError(f"Window outside image: {pos}")
        self.classes = tuple(operator.index(value) for value in classes)
        self.ignore_index = operator.index(ignore_index)
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("Expected distinct source class IDs")
        dtype = np.dtype(labels.dtype)
        lo, hi = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        if any(not lo <= v <= hi for v in self.classes):
            raise ValueError("A class ID is outside the source dtype")
        if not -(1 << 63) <= self.ignore_index < 0:
            raise ValueError("ignore_index must be a negative int64")
        if supervision is not None and (tuple(supervision.shape) != source_shape or
                                        np.dtype(supervision.dtype).kind not in "biu"):
            raise ValueError("Supervision must be an integer or Boolean mask on the labels grid")
        self.supervision = supervision
        self.exclude_zero_image = exclude_zero_image
        if method not in ("fast", "dense"):
            raise ValueError("method must be 'fast' or 'dense'")
        if isinstance(tile, bool) or not isinstance(tile, int) or not 1 <= tile <= 128:
            raise ValueError("tile edge must be an integer between 1 and 128")
        self.options = dict(
            step_zyx=_triple(step_zyx, "step", positive=True),
            source_step_zyx=_triple(source_step_zyx, "source step", positive=True),
            source_origin_zyx=_triple(source_origin_zyx, "source origin"),
            method=method, tile=tile,
        )

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = self.origins[operator.index(index)]
        image = self._read_image(origin)
        return self._example(origin, image, *self._read_targets(origin))

    def _read_image(self, origin):
        box = tuple(slice(i, i + n) for i, n in zip(origin, self.shape))
        image = np.array(self.image[box], dtype=np.float32, order="C", copy=True)
        if image.shape != self.shape or not np.isfinite(image).all():
            raise ValueError(f"Invalid CT window: {origin}")
        return image

    def _read_targets(self, origin):
        """Create supervision independently of the current CT intensities."""
        patch = sample_labels(self.labels, self.transform, origin, self.shape, **self.options)
        allowed = patch.valid.copy()
        if self.supervision is not None:
            mask = sample_labels(self.supervision, self.transform, origin, self.shape, **self.options)
            allowed &= mask.valid & (mask.labels != 0)
        target = np.full(self.shape, self.ignore_index, dtype=np.int64)
        for channel, label in enumerate(self.classes):
            target[allowed & (patch.labels == label)] = channel
        return target, target != self.ignore_index, patch.valid

    def _example(self, origin, image, target, known, valid):
        if self.exclude_zero_image:
            known &= image != 0
            target[~known] = self.ignore_index
        if not known.any():
            raise ValueError(f"No supervised voxels in window: {origin}")
        return dict(image=image[None], target=target, known=known, valid=valid,
                    origin_zyx=np.asarray(origin, dtype=np.int64))
