"""Synthetic checks of cached supervision, fresh CT and bounded storage."""
import pickle

import numpy as np
import pytest

from scrollwarp import Transform
from scrollwarp.cache import CacheInfo, CachedTargets
from scrollwarp.training import RegisteredDataset


def dataset(width=9, windows=1, **kw):
    shape = (1, 1, width)
    image = np.ones((1, 1, windows*width))
    defaults = dict(image=image, labels=np.arange(image.size, dtype="u1").reshape(image.shape) % 2,
                    transform=Transform(np.eye(3, 4), "fixed"), fixed_volume="fixed",
                    origins_zyx=[(0, 0, i*width) for i in range(windows)], shape_zyx=shape,
                    classes=(1, 0))
    return RegisteredDataset(**{**defaults, **kw})


def same(a, b):
    assert a.keys() == b.keys()
    for k, value in a.items():
        np.testing.assert_array_equal(value, b[k], strict=True)
        assert value.flags.writeable and value.flags.c_contiguous


@pytest.mark.parametrize("packed,cost", [(True, 6), (False, 27)])
def test_partial_support_and_fresh_output(packed, cost):
    ds = dataset(labels=np.array([[[1, 0, 1, 8, 1, 1, 0]]], np.uint8),
                 supervision=np.array([[[1, 1, 0, 1, 1, 1, 1]]]),
                 source_origin_zyx=(0, 0, 1), ignore_index=-(2**63))
    cache = CachedTargets(ds, max_bytes=cost, packed=packed)
    original = ds[0]
    assert original["valid"].ravel().tolist() == [False] + [True]*7 + [False]
    assert original["known"].ravel().tolist() == [False, True, True, False, False, True, True, True, False]
    assert original["target"][0, 0, 1:3].tolist() == [0, 1]
    for index in [0, -1, np.int64(0)]:
        example = cache[index]
        same(example, original)
        for a in example.values():
            a.fill(0)
    assert cache.cache_info() == CacheInfo(2, 1, 0, cost, cost, 1)


class Tracked:
    def __init__(self, a):
        self.data, self.shape, self.dtype = a, a.shape, a.dtype
        self.reads = 0

    def __getitem__(self, box):
        self.reads += 1
        return self.data[box]


@pytest.mark.parametrize("packed,cost", [(True, 2), (False, 9)])
def test_hit_rechecks_ct_without_label_reads_or_grid_calls(monkeypatch, packed, cost):
    t = Transform.from_dict(dict(
        schema_version="1.3.0", fixed_volume="fixed", fixed_landmarks=[], moving_landmarks=[],
        transformation_matrix=np.eye(3, 4), deformation=dict(
            model="thin-plate-spline", centre=[0, 0, 0], regularisation=.1, scale=1.,
            control_points=[[1, 0, 0], [25, 0, 0]], weights=[[.08, 0, 0], [.01, 0, 0]],
            affine=np.zeros((4, 3)))))
    image = Tracked(np.ones((1, 1, 9)))
    labels = Tracked(np.arange(10, dtype=np.uint64).reshape(1, 1, 10) % 2)
    mask = Tracked(np.ones((1, 1, 10), bool))
    image.data[..., 0] = 0
    ds = dataset(image=image, labels=labels, supervision=mask, transform=t, exclude_zero_image=True)
    cache = CachedTargets(ds, max_bytes=cost, packed=packed)
    first = cache[0]
    assert not first["known"][0, 0, 0] and first["target"][0, 0, 0] == -100

    def unexpected(*args, **kw):
        pytest.fail("Hit recomputed a grid")

    monkeypatch.setattr(Transform, "indices", unexpected)
    image.data[...] = 17
    image.data[..., 2] = 0
    second = cache[0]
    assert second["target"][0, 0, 0] == 1 and second["image"][0, 0, 0, 0] == 17
    assert not second["known"][0, 0, 2] and second["valid"].all()
    assert cache.cache_info() == CacheInfo(1, 1, 0, cost, cost, 1)
    image.data.fill(0)
    with pytest.raises(ValueError, match="No supervised"):
        cache[0]
    image.data.fill(np.nan)
    with pytest.raises(ValueError, match="Invalid CT"):
        cache[0]
    assert (image.reads, labels.reads, mask.reads) == (4, 1, 1)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("count,unit", [(1, 1), (2, 1), (3, 1), (256, 1), (257, 2)])
def test_channel_width_order_and_uint64_labels(count, unit, packed):
    classes = tuple((1 << 64) - 1 - k for k in range(count))
    labels = np.array([[list(classes[::-1]) + [42]]], np.uint64)
    ds = dataset(count+1, labels=labels, classes=classes, ignore_index=-7)
    cache = CachedTargets(ds, max_bytes=2000, packed=packed)
    same(cache[0], ds[0])
    expected = list(range(count-1, -1, -1)) + [-7]
    assert cache[0]["target"].ravel().tolist() == expected
    mask_size = (count+8)//8 if packed else count+1
    index_size = mask_size if packed and count <= 2 else (count+1)*unit
    assert cache.cache_info() == CacheInfo(1, 1, 0, index_size+mask_size, 2000, 1)


def test_lru_refresh_and_reset():
    ds = dataset(windows=3)
    cache = CachedTargets(ds, max_bytes=4)
    assert len(cache) == len(ds)
    for i in [0, 1, 0, 2, 0, 1]:
        same(cache[i], ds[i])
    assert cache.cache_info() == CacheInfo(2, 4, 2, 4, 4, 2)
    cache.clear_cache()
    assert cache.cache_info() == CacheInfo(0, 0, 0, 0, 4, 0)


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_too_large_entries_never_displace_smaller_ones(budget):
    mask = np.ones((1, 1, 18), bool)
    mask[..., -1] = False
    ds = dataset(windows=2, supervision=mask)
    cache = CachedTargets(ds, max_bytes=budget)
    for i in [0, 1, 0]:
        same(cache[i], ds[i])
    n = int(budget == 2)
    assert cache.cache_info() == CacheInfo(n, 3-n, 0, 2*n, budget, n)


def test_independent_instances_spawn_and_fork_reset(monkeypatch):
    ds = dataset()
    cache = CachedTargets(ds, max_bytes=9, packed=False)
    empty = CacheInfo(0, 0, 0, 0, 9, 0)
    cache[0]
    for other in (CachedTargets(ds, max_bytes=9, packed=False), pickle.loads(pickle.dumps(cache))):
        assert other.cache_info() == empty
        same(other[0], ds[0])
        assert other.cache_info() == CacheInfo(0, 1, 0, 9, 9, 1)
    assert cache.cache_info() == CacheInfo(0, 1, 0, 9, 9, 1)
    monkeypatch.setattr(cache, "_pid", -1)
    same(cache[0], ds[0])
    assert cache.cache_info() == CacheInfo(0, 1, 0, 9, 9, 1)
    monkeypatch.setattr(cache, "_pid", -1)
    assert cache.cache_info() == empty


def test_invalid_settings_and_failed_samples():
    ds = dataset(exclude_zero_image=True)
    ds.image.fill(0)
    for kwargs in [dict(max_bytes=-1), dict(max_bytes=True), dict(max_bytes=1.0),
                   dict(max_bytes=5, packed="false")]:
        with pytest.raises((ValueError, TypeError)):
            CachedTargets(ds, **kwargs)
    with pytest.raises(TypeError):
        CachedTargets([ds], max_bytes=5)
    cache = CachedTargets(ds, max_bytes=5)
    with pytest.raises(IndexError):
        cache[1]
    with pytest.raises(ValueError, match="No supervised"):
        cache[0]
    assert cache.cache_info().entries == 0


def test_subclass_must_wrap_cache_instead_of_being_bypassed():
    class Augmented(RegisteredDataset):
        def __getitem__(self, i):
            raise RuntimeError("Custom access policy")
    with pytest.raises(TypeError, match="plain"):
        CachedTargets(Augmented.__new__(Augmented), max_bytes=12)


def test_tile_groups_ct_grid_reads_without_changing_targets():
    data = np.arange(64, dtype=np.uint8).reshape(1, 1, 64) % 2
    labels = Tracked(data)
    supervision = Tracked(np.ones_like(data))
    ds = dataset(64, labels=labels, supervision=supervision)
    expected = ds[0]
    assert (labels.reads, supervision.reads) == (2, 2)
    wide = dataset(64, labels=labels, supervision=supervision, tile=64)
    cache = CachedTargets(wide, max_bytes=8)
    same(cache[0], expected)
    same(cache[0], expected)
    assert (labels.reads, supervision.reads) == (3, 3)
    for edge in (True, 0, 129, 2.5):
        with pytest.raises(ValueError, match="tile"):
            dataset(tile=edge)
