"""Synthetic checks, including independent held blocks and nonzero level offsets."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scrollwarp.refine import ct_crops, refine_ct
from scrollwarp import Transform, sample_labels


SIDE = (48, 48, 48)
ORIGIN = (8, 8, 8)


def identity():
    matrix = np.eye(3, 4)
    matrix.flags.writeable = False
    return Transform(matrix, "source")


def texture(seed=11):
    rng = np.random.default_rng(seed)
    return (120 + 35 * gaussian_filter(rng.normal(size=(64,)*3), .7)).astype(np.float32)


@pytest.mark.parametrize("d", [(1, 0, 0), (0, -1, 0), (0, 0, 1), (-1, 1, 0)])
def test_planted_shift(d):
    t = identity()
    a = texture()
    b = 11 + 2 * np.roll(a, d, axis=(0, 1, 2))
    result = refine_ct(t, ORIGIN, SIDE, a, b)
    assert result.accepted and result.shift_zyx == d and result.check_after > .99999
    assert result.mapping is not t and not result.mapping.matrix.flags.writeable
    np.testing.assert_array_equal(t.matrix, np.eye(3, 4))
    y = np.roll(a.astype(np.uint16), d, axis=(0, 1, 2))
    labels = sample_labels(y, result.mapping, ORIGIN, SIDE)
    np.testing.assert_array_equal(labels.labels, a[8:56, 8:56, 8:56].astype(np.uint16))


def test_reverse_is_invalidated_and_coarse_shift_respects_steps():
    # Same CT pattern on two level grids with distinct absolute origins and steps.
    step = np.array([4, 4, 2])
    source_step = np.array([2, 1, 3])
    a0 = np.array([21, 30, 32])
    b0 = np.array([13, 17, 23])
    scale = source_step / step
    trans = source_step * (b0 - a0) + .5 * (scale - 1)
    matrix = np.column_stack((np.diag(scale[::-1]), trans[::-1]))
    fit = dict(model="thin-plate-spline", regularisation=.1, centre=[0]*3,
               scale=1, control_points=[[0]*3], weights=[[0]*3], affine=[[0]*3]*4)
    t = Transform.from_dict(dict(schema_version="1.3.0", fixed_volume="source",
        fixed_landmarks=[], moving_landmarks=[], transformation_matrix=matrix.tolist(),
        deformation=dict(fit, inverse=fit)))
    a = texture()
    d = np.array([0, 1, -1])
    result = refine_ct(t, a0 + ORIGIN, SIDE, a, np.roll(a, d, (0, 1, 2)),
                       target_origin_zyx=a0, source_origin_zyx=b0,
                       step_zyx=step, source_step_zyx=source_step)
    assert result.accepted and result.shift_zyx == tuple(d)
    assert t.has_inverse and not result.mapping.has_inverse
    np.testing.assert_array_equal(result.mapping.matrix[:, 3] - t.matrix[:, 3],
                                  (d * source_step)[::-1])
    with pytest.raises(ValueError, match="inverse"):
        result.mapping.inverted()


@pytest.mark.parametrize("case,reason", [
    ("same", "small-or-inconsistent-gain"), ("disjoint", "insufficient-support"),
    ("masked", "insufficient-support"), ("constant", "flat-ct"),
    ("limit", "search-limit"), ("other", "weak-match"),
])
def test_refuse_unsafe_shifts(case, reason):
    t, a = identity(), texture()
    b = a.copy()
    source0 = (0, 0, 0)
    if case == "disjoint":
        source0 = (0, 0, 90000)
    if case == "masked":
        b[::6] = 0
    if case == "constant":
        b.fill(21)
    if case == "limit":
        b = np.roll(a, 2, axis=2)
    if case == "other":
        b = .2 * a + .8 * texture(33)
    result = refine_ct(t, ORIGIN, SIDE, a, b, source_origin_zyx=source0)
    assert result.status == reason and not result.accepted
    assert result.mapping is t and result.shift_zyx == (0., 0., 0.)


def test_spatial_disagreement_rejects_fit_only_gain():
    a = texture()
    # Contradictory displacements in opposite sets of 12-cubed blocks.
    blocks = ((np.indices(a.shape) - 8) // 12).sum(axis=0) % 2
    b = np.where(blocks, np.roll(a, -1, axis=2), np.roll(a, 1, axis=2))
    r = refine_ct(identity(), ORIGIN, SIDE, a, b)
    assert r.fit_after > r.fit_before and r.check_after < r.check_before
    assert not r.accepted and r.shift_zyx == (0., 0., 0.)


def test_shapes_and_bad_inputs():
    a = texture()
    for crop in [a[:, 0], np.empty((1, 1, 257)), np.array([[["bad"]]]), "huge.zarr"]:
        with pytest.raises(ValueError, match="CT crop"):
            refine_ct(identity(), ORIGIN, SIDE, a, crop)
    a[20, 20, 20] = np.nan
    with pytest.raises(ValueError, match="finite"):
        refine_ct(identity(), ORIGIN, SIDE, a, a)
    with pytest.raises(ValueError, match="128"):
        refine_ct(identity(), ORIGIN, (129, 1, 1), a, a)


def test_one_chunk_selection_with_partial_edges_and_no_inverse():
    class Volume:
        shape = (97, 98, 99)
        chunks = (32, 32, 32)

        def __getitem__(self, region):
            assert len(region) == 3
            return np.zeros(tuple(s.stop - s.start for s in region), np.uint8)
    source = Volume()
    (a, p), (b, q) = ct_crops(identity(), (0, 8, 16), (32,)*3, source, source,
                              step_zyx=(3, 3, 3))
    assert p == (0, 0, 32) and q == (32, 64, 96)
    assert a.shape == (32, 32, 32) and b.shape == (32, 32, 3)
    with pytest.raises(ValueError, match="outside"):
        ct_crops(identity(), (199, 0, 0), SIDE, source, source)


@pytest.mark.parametrize("plane", [True, False])
def test_refuse_unobservable_and_periodic_motion(plane):
    z, y, x = np.indices((64,)*3)
    if plane:
        a = 120 + 40*np.sin(.8*x)
    else:
        a = 120 + 20*(np.cos(2*np.pi*x/3) + np.sin(.8*y) + np.cos(.7*z))
    b = np.roll(a, 1, axis=2)
    result = refine_ct(identity(), ORIGIN, SIDE if plane else (32,)*3, a, b)
    assert result.status in ("ambiguous", "search-limit")
    assert not result.accepted and result.shift_zyx == (0., 0., 0.)


def test_masked_array_cannot_silently_lose_its_mask():
    a = texture()
    masked = np.ma.array(np.roll(a, 1, axis=2), mask=True)
    with pytest.raises(ValueError, match="CT crop"):
        refine_ct(identity(), ORIGIN, SIDE, a, masked)


def test_integer_matrix_keeps_fractional_output_dtype():
    t = Transform(np.eye(3, 4, dtype=int), "source")
    a = texture()
    result = refine_ct(t, ORIGIN, SIDE, a, np.roll(a, 1, axis=0))
    assert result.accepted and result.mapping.matrix.dtype == np.float64
    assert result.shift_zyx == (1., 0., 0.)
