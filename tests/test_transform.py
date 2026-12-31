"""Offline geometry and adversarial rounding checks. See examples for real CT."""
import numpy as np
import pytest

from scrollwarp.transform import Transform


def registration():
    return {
        "schema_version": "1.3.0",
        "fixed_volume": "fixed.zarr",
        "fixed_landmarks": [],
        "moving_landmarks": [],
        "transformation_matrix": np.eye(3, 4).tolist(),
    }


def bent():
    doc = registration()
    doc["deformation"] = {
        "model": "thin-plate-spline", "kernel": "-r", "regularisation": 0.1,
        "centre": [0, 0, 0], "scale": 1, "control_points": [[-8, 2, 2]],
        "weights": [[1, 0, 0]], "affine": [[12.68, 0, 0], [0, 0, 0],
                                            [0, 0, 0], [0, 0, 0]],
    }
    return doc


@pytest.mark.parametrize("minor", range(4))
def test_grid_order_and_half_voxel_placement(minor):
    doc = registration()
    doc["schema_version"] = f"1.{minor}.0"
    doc["transformation_matrix"] = [[0, 1, 0, 0.5], [0, 0, 1, -0.5], [1, 0, 0, 1.5]]
    t = Transform.from_dict(doc)
    assert not t.deformed and t.has_inverse
    points = [[1, 2, 3], [-2, -1, 0]]
    np.testing.assert_array_equal(t.inverted().apply(t.apply(points)), points)
    for method in ("dense", "fast"):
        idx, n = t.indices((-3, -2, -1), (4, 5, 6), step_zyx=(2, 3, 4),
                           source_step_zyx=(1, 2, 3), method=method)
        assert idx.dtype == np.int64 and idx.shape == (4, 5, 6, 3) and n == 0
        for k, j, i in np.ndindex(4, 5, 6):
            z, y, x = 2*(k-3) + .5, 3*(j-2) + 1, 4*(i-1) + 1.5
            zyx = [x + 1.5, (z - .5 - .5) / 2, (y + .5 - 1) / 3]
            np.testing.assert_array_equal(idx[k, j, i], np.floor(np.array(zyx) + .5))


def test_stored_reverse_is_a_separate_fit():
    doc = bent()
    doc["transformation_matrix"] = [[2, 0, 0, 1], [0, 1, 0, -1], [0, 0, 3, 6]]
    doc["deformation"]["inverse"] = {
        "centre": [1, 2, 3], "scale": 2, "control_points": [[1, 2, 5]],
        "weights": [[2, 3, 4]], "affine": [[-2, 0, 0], [1, 0, 0],
                                            [0, 2, 0], [0, 0, 3]],
    }
    t = Transform.from_dict(doc)
    assert t.deformed and t.has_inverse and t.fixed_volume == "fixed.zarr"
    point = [[7, 10, 5]]  # normalized (3,4,1), radius 5 from control
    np.testing.assert_array_equal(t.inverted().apply(point),
                                  [[3 + 1 - 10, 11 + 8 - 15, -1/3 + 3 - 20]])
    np.testing.assert_allclose(t.inverted().inverted().apply(point), t.apply(point))
    np.testing.assert_allclose(t.inverted().affine_only().apply(point), [[3, 11, -1/3]])
    assert t.apply(np.empty((0, 3))).shape == (0, 3)


def test_12_does_not_silently_drop_the_bend():
    doc = bent()
    doc["schema_version"] = "1.2.0"
    t = Transform.from_dict(doc)
    assert t.deformed and not t.has_inverse
    with pytest.raises(ValueError, match="inverse"):
        t.inverted()
    assert t.affine_only().has_inverse


def test_near_half_boundary_quadratic_alone_picks_wrong_voxel():
    t = Transform.from_dict(bent())
    # At XYZ=(4,4,2) the quadratic would give 4+12.68-12.2 = 4.48.
    # Full evaluation gives 4+12.68-sqrt(148) = 4.514..., rounding to 5.
    idx, n = t.indices((0, 0, 0), (5, 5, 5))
    dense, total = t.indices((0, 0, 0), (5, 5, 5), method="dense")
    assert 0 < n < total == 125 and idx[2, 4, 4, 2] == 5
    np.testing.assert_array_equal(idx, dense)


def test_control_at_centre_and_ties():
    doc = bent()
    d = doc["deformation"]
    d.update(centre=[2, 2, 2], control_points=[[2, 2, 2], [42, 2, 2]],
             weights=[[.1, .2, 0], [0, 0, 1]])
    d["affine"][0] = [-.5, .5, 40.5]
    t = Transform.from_dict(doc)
    indices, n = t.indices((0, 0, 0), (5, 5, 5))
    np.testing.assert_array_equal(indices[2, 2, 2], [3, 3, 2])
    np.testing.assert_array_equal(indices, t.indices((0, 0, 0), (5, 5, 5), method="dense")[0])
    assert 0 < n < 125
    # Every control near the centre. The radial cusp precludes a Taylor expansion.
    d["control_points"].pop()
    d["weights"].pop()
    assert Transform.from_dict(doc).indices((0, 0, 0), (5, 5, 5))[1] == 125


@pytest.mark.parametrize("seed", range(10))
def test_rotated_anisotropic_blocks_match_dense_and_tiling(seed):
    rng = np.random.default_rng(seed)
    doc = bent()
    doc["transformation_matrix"] = np.column_stack(
        (np.linalg.qr(rng.normal(size=(3, 3)))[0], rng.normal(size=3)))
    d = doc["deformation"]
    controls = rng.normal(size=(37, 3)) * 300
    controls[0] = [0, 0, 0]
    d.update(centre=rng.normal(size=3), scale=rng.uniform(10, 100),
             control_points=controls, weights=rng.normal(size=controls.shape),
             affine=rng.normal(size=(4, 3)))
    t = Transform.from_dict(doc)
    options = dict(step_zyx=(1, 3, 2), source_step_zyx=(4, 1, 3))
    origin, shape = (-6, -4, -5), (13, 8, 11)
    whole = t.indices(origin, shape, **options)[0]
    dense = t.indices(origin, shape, method="dense", **options)[0]
    left = t.indices(origin, (13, 8, 5), **options)[0]
    right = t.indices((-6, -4, 0), (13, 8, 6), **options)[0]
    np.testing.assert_array_equal(whole, dense)
    np.testing.assert_array_equal(np.concatenate([left, right], axis=2), dense)
    np.testing.assert_array_equal(t.indices(origin, (1, 1, 1), **options)[0][0, 0, 0],
                                  dense[0, 0, 0])


@pytest.mark.parametrize(("key", "value"), [
    ("schema_version", "1.4.0"), ("fixed_volume", ""), ("moving_landmarks", [[1, 2, 3]]),
    ("transformation_matrix", np.eye(4)), ("transformation_matrix", np.zeros((3, 4))),
    ("transformation_matrix", np.full((3, 4), np.nan)), ("deformation", None),
])
def test_bad_headers(key, value):
    doc = bent()
    doc[key] = value
    with pytest.raises(ValueError):
        Transform.from_dict(doc)


@pytest.mark.parametrize(("key", "value"), [
    ("kernel", "+r"), ("model", "unknown"), ("scale", 0), ("scale", np.inf),
    ("centre", [0, np.nan, 1]), ("control_points", []), ("weights", [[0, 1]]),
    ("weights", [[0, 1, 2], [0, 1, 2]]), ("affine", np.eye(3, 4)),
    ("regularisation", -1), ("inverse", {}),
])
def test_bad_deformations(key, value):
    doc = bent()
    doc["deformation"][key] = value
    with pytest.raises(ValueError):
        Transform.from_dict(doc)


@pytest.mark.parametrize("change", [
    {"shape_zyx": (0, 2, 3)}, {"step_zyx": (1, 1, -1)}, {"origin_zyx": (0.2, 1, 2)},
    {"source_step_zyx": (0, 1, 1)}, {"step_zyx": (1, 2)}, {"method": "linear"},
])
def test_bad_grids(change):
    args = dict(origin_zyx=(0, 0, 0), shape_zyx=(3, 4, 5))
    args.update(change)
    with pytest.raises(ValueError):
        Transform.from_dict(bent()).indices(**args)


def test_dense_batches_use_one_bounded_buffer(monkeypatch):
    import scrollwarp.transform as mod

    doc = bent()
    d = doc["deformation"]
    d["control_points"] = np.repeat(d["control_points"], 1024, axis=0)
    d["weights"] = np.repeat(d["weights"], 1024, axis=0) / 1024
    t = Transform.from_dict(doc)
    cache = []
    original = mod.cdist

    def record(a, b, *, out):
        cache.append(out)
        return original(a, b, out=out)

    monkeypatch.setattr(mod, "cdist", record)
    points = np.repeat([[4, 4, 2]], 2050, axis=0)
    result = t.apply(points)
    assert len(cache) == 2 and np.shares_memory(*cache)
    assert max(a.nbytes for a in cache) <= 16 << 20
    np.testing.assert_allclose(result[:, 0], 4 + 12.68 - np.sqrt(148))


def test_large_fit_bisects_across_odd_extent():
    doc = bent()
    d = doc["deformation"]
    # All controls sit inside the parent tile's safety radius. After the split,
    # both child tiles can use the fast expansion. Use an exact comparison here,
    # independent of how many subtiles are needed.
    n = 2100
    d["control_points"] = np.repeat([[10, 41, 9.5]], n, axis=0)
    d["weights"] = np.repeat([[0.01, 0, 0]], n, axis=0) / n
    t = Transform.from_dict(doc)
    idx, count = t.indices((0, 0, 0), (20, 20, 21))
    dense, total = t.indices((0, 0, 0), (20, 20, 21), method="dense")
    assert count < total
    np.testing.assert_array_equal(idx, dense)


def test_invalid_grid_extent_and_address_fail_before_wrapping():
    doc = registration()
    doc["transformation_matrix"][0][3] = 2.**63
    t = Transform.from_dict(doc)
    with pytest.raises(ValueError, match="int64"):
        t.indices((0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="smaller"):
        t.indices((0, 0, 0), (4097, 1, 1))
    with pytest.raises(ValueError, match="large"):
        t.indices((0, 0, 2**53), (1, 1, 1))
