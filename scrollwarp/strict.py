"""Read 3-D slices from an immutable local Zarr v2 mirror without implicit fill."""
from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path

import zarr


class StrictZarr:
    """Require a nonempty file for every chunk touched by a ZYX box read.

    For read-only local v2 arrays. Intentional fill-only holes are rejected
    too: a sparse mirror cannot distinguish them from incomplete downloads.
    This checks presence, not content hashes. Do not modify a mirror in use.
    Open handles are local to a process, including in DataLoader workers.
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        meta = self.path / ".zarray"
        if not meta.is_file() or (self.path / "zarr.json").exists():
            raise ValueError(f"Expected a local Zarr v2 array directory: {self.path}")
        self._metadata = meta.read_bytes()
        spec = json.loads(self._metadata)
        if not isinstance(spec, dict) or spec.get("zarr_format") != 2:
            raise ValueError("Expected Zarr v2 metadata")
        self._sep = spec.get("dimension_separator", ".")
        if self._sep not in (".", "/"):
            raise ValueError("Unsupported Zarr v2 chunk separator")
        self._array = self._open()
        self._pid = os.getpid()
        self.shape = self._array.shape
        self.dtype = self._array.dtype
        self.chunks = self._array.chunks
        if len(self.shape) != 3:
            raise ValueError("Expected a 3-D Zarr array")

    def _open(self):
        if (self.path / ".zarray").read_bytes() != self._metadata:
            raise ValueError(f"Array metadata changed: {self.path}")
        return zarr.open_array(str(self.path), mode="r", zarr_format=2)

    def __getstate__(self):
        return dict(self.__dict__, _array=None, _pid=None)

    def __getitem__(self, box):
        if not isinstance(box, tuple) or len(box) != 3:
            raise IndexError("Expected three contiguous ZYX slices")
        ranges = []
        for item, length, edge in zip(box, self.shape, self.chunks):
            if not isinstance(item, slice) or item.step not in (1, None):
                raise IndexError("Expected three contiguous ZYX slices")
            first, stop, _ = item.indices(length)
            ranges.append(range(first // edge, (stop - 1) // edge + 1)
                          if stop > first else range(0))
        for coord in product(*ranges):
            chunk = self.path / self._sep.join(map(str, coord))
            if not chunk.is_file() or chunk.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty Zarr chunk: {chunk}")
        if self._pid != os.getpid():
            self._array = self._open()
            self._pid = os.getpid()
        return self._array[box]
