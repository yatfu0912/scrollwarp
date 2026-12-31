"""An uneven final slab must retain the original tile's guard and near terms."""
import numpy as np

from scrollwarp import transform


def test_multislab_numpy_near_control_with_unequal_steps(monkeypatch):
    monkeypatch.setattr(transform, "_native_grid", None)
    doc = dict(
        schema_version="1.3.0", fixed_volume="fixed",
        fixed_landmarks=[], moving_landmarks=[],
        transformation_matrix=[[1, .1, 0, 3], [0, 1, -.03, 0], [.05, .1, 1, -.5]],
        deformation=dict(
            model="thin-plate-spline", regularisation=.1, centre=[0, 0, 0], scale=100,
            control_points=[[1, .5, 0], [19, -35, 7], [507, 0, -312], [-306, 431, 280]],
            weights=[[1, -.4, -.1], [1.7, .5, 3], [-.5, 2, .1], [3, -1, .1]],
            affine=np.zeros((4, 3)),
        ),
    )
    mapping = transform.Transform.from_dict(doc)
    shape, origin = (79, 59, 43), (-39, -29, -21)
    step, src = (1, 2, 3), (2, 3, 4)
    axes = tuple((o + np.arange(n) + .5) * s - .5 for o, n, s in zip(origin, shape, step))
    source_xyz = np.array(src[::-1], float)
    delta, *coeff = transform._quadratic_terms(mapping.matrix, mapping._spline, axes, source_xyz)
    assert len(coeff[-1]) == 2
    raw, uncertain = transform._numpy_grid(delta, *coeff, source_xyz)
    # Re-evaluate the very same polynomial on short slices. Do not re-centre it.
    x, y, z = delta
    for start in range(0, shape[0], 11):
        region = slice(start, start + 11)
        sub, mask = transform._numpy_grid((x, y, z[region]), *coeff, source_xyz)
        np.testing.assert_array_equal(sub, raw[region])
        np.testing.assert_array_equal(mask, uncertain[region])
    options = dict(step_zyx=step, source_step_zyx=src)
    fast, count = mapping.indices(origin, shape, **options)
    dense, total = mapping.indices(origin, shape, method="dense", **options)
    assert 0 < count == int(uncertain.sum()) < total
    np.testing.assert_array_equal(fast, dense)
