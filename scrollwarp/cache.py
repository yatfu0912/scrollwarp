"""Optional per-worker cache for repeated registered training windows."""
from __future__ import annotations

from collections import OrderedDict
from math import prod
import operator
import os
from typing import NamedTuple

import numpy as np

from .training import RegisteredDataset


class CacheInfo(NamedTuple):
    hits: int
    misses: int
    evictions: int
    payload_bytes: int
    max_bytes: int
    entries: int


class CachedTargets:
    """Bounded, least-recently-used target cache for a RegisteredDataset.

    Keep the source labels, supervision, registration and dataset configuration
    immutable. A hit skips source reads, including chunk checks. After changing
    sources, recreate workers and datasets. CT is read and filtered every time.

    max_bytes counts retained payload only, excluding Python bookkeeping,
    temporary arrays and returned samples. Each worker has its own budget.
    Wrap an unmodified RegisteredDataset before applying augmentation.
    Use one reader per instance. Zero disables storage. Both modes omit
    all-true masks and store compact ordered class indices. Packed mode uses
    one bit per binary index and per nonconstant mask, rounded up separately.
    """

    def __init__(self, dataset: RegisteredDataset, *, max_bytes, packed=True):
        # Calling private stages on a subclass could bypass its indexing or augmentation.
        if type(dataset) is not RegisteredDataset:
            raise TypeError("Wrap a plain RegisteredDataset before applying other transforms")
        if isinstance(max_bytes, (bool, np.bool_)) or not isinstance(packed, bool):
            raise TypeError("Expected an integer byte budget and a Boolean packed flag")
        self._limit = operator.index(max_bytes)
        if self._limit < 0:
            raise ValueError("max_bytes must be nonnegative")
        self.dataset = dataset
        self._packed = packed
        self._binary = packed and len(dataset.classes) <= 2
        self._dtype = np.min_scalar_type(len(dataset.classes) - 1)
        self._size = prod(dataset.shape)
        self.clear_cache()

    def __len__(self):
        return len(self.dataset)

    def clear_cache(self):
        """Drop all entries and reset this worker's counters."""
        self._pid = os.getpid()
        self._items = OrderedDict()
        self._bytes = self._hits = self._misses = self._evictions = 0

    def __getstate__(self):
        # Spawned workers receive no cache contents.
        return self.dataset, self._limit, self._packed

    def __setstate__(self, state):
        dataset, limit, packed = state
        self.__init__(dataset, max_bytes=limit, packed=packed)

    def _check_worker(self):
        if self._pid != os.getpid():  # fork
            self.clear_cache()

    def cache_info(self):
        self._check_worker()
        return CacheInfo(self._hits, self._misses, self._evictions,
                         self._bytes, self._limit, len(self._items))

    def _encode(self, target, known, valid):
        def mask(a):
            if a.all():
                return b""
            return np.packbits(a).tobytes() if self._packed else a.tobytes()

        # Unknown class slots carry zero. Only the known mask authorizes them.
        if self._binary:
            classes = np.packbits(target > 0).tobytes()
        else:
            classes = np.maximum(target, 0).astype(self._dtype).tobytes()
        return classes, mask(known), mask(valid)

    def _decode(self, classes, known, valid):
        shape = self.dataset.shape

        def bits(data):
            return np.unpackbits(np.frombuffer(data, np.uint8), count=self._size)

        def mask(data):
            if not data:
                return np.ones(shape, dtype=bool)
            a = bits(data).view(bool) if self._packed else np.frombuffer(data, bool).copy()
            return a.reshape(shape)

        channels = bits(classes) if self._binary else np.frombuffer(classes, self._dtype)
        target = channels.astype(np.int64).reshape(shape)
        allowed = mask(known)
        if known:
            target[~allowed] = self.dataset.ignore_index
        return target, allowed, mask(valid)

    def __getitem__(self, index):
        self._check_worker()
        ds = self.dataset
        origin = ds.origins[operator.index(index)]
        image = ds._read_image(origin)
        if origin in self._items:
            self._hits += 1
            self._items.move_to_end(origin)
            return ds._example(origin, image, *self._decode(*self._items[origin]))

        self._misses += 1
        targets = ds._read_targets(origin)
        # Encode before applying CT exclusions. Cache only successful samples.
        payload = self._encode(*targets) if self._limit else None
        result = ds._example(origin, image, *targets)
        if payload is not None and (size := sum(map(len, payload))) <= self._limit:
            while self._bytes + size > self._limit:
                _, evicted = self._items.popitem(last=False)
                self._bytes -= sum(map(len, evicted))
                self._evictions += 1
            self._items[origin] = payload
            self._bytes += size
        return result
