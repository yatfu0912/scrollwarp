"""Box sampling, failure modes, and end-to-end local Zarr exports."""
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from scrollwarp import Transform, sample_labels
from scrollwarp.__main__ import parser, transfer


def document():
    return {
        "schema_version": "1.0.0", "fixed_volume": "coarse.zarr",
        "fixed_landmarks": [], "moving_landmarks": [],
        "transformation_matrix": np.eye(3, 4).tolist(),
    }


def test_cropped_offset_validity_and_real_zeros():
    source = np.array([[[0, 2, 255], [1, 2, 1]]], dtype=np.uint8)
    t = Transform.from_dict(document())
    p = sample_labels(source, t, (12, 8, 0), (1, 2, 5), source_origin_zyx=(12, 8, 1), tile=2)
    assert p.labels.tolist() == [[[0, 0, 2, 255, 0], [0, 1, 2, 1, 0]]]
    assert p.valid[0, 0].tolist() == [False, True, True, True, False]
    assert p.n_full == 0 and p.labels.dtype == np.uint8


def test_bounded_box_reads_for_large_shear():
    class BoxSource:
        shape = (9000, 9000, 9000)
        dtype = np.dtype('uint16')
        reads = 0
        def __getitem__(self, box):
            self.reads += 1
            assert all(0 <= b.start < b.stop <= n for b, n in zip(box, self.shape))
            assert np.prod([b.stop - b.start for b in box]) <= 300
            z, y, x = np.ogrid[box]
            return (z + 2*y + 3*x).astype(self.dtype)
    doc = document()
    doc["transformation_matrix"][0][1] = 15
    src = BoxSource()
    patch = sample_labels(src, Transform.from_dict(doc), (1, 0, 0), (8, 7, 5),
                          max_read_voxels=300)
    z, y, x = np.ogrid[1:9, 0:7, 0:5]
    np.testing.assert_array_equal(patch.labels, z+2*y+3*(x+15*y))
    assert src.reads > 1 and patch.valid.all()
    reads = src.reads
    p = sample_labels(src, Transform.from_dict(doc), (-40, -40, -40), (3, 3, 3), fill=65535)
    assert src.reads == reads and not p.valid.any() and (p.labels == 65535).all()


@pytest.mark.parametrize("bad", [
    dict(fill=256), dict(fill=-1), dict(fill=1.5), dict(tile=0), dict(tile=130),
    dict(step_zyx=(0, 1, 1)), dict(source_origin_zyx=(0.25, 1, 1)),
    dict(max_read_voxels=0), dict(method="approximate"),
])
def test_bad_args(bad):
    with pytest.raises(ValueError):
        sample_labels(np.zeros((2, 2, 2), np.uint8), Transform.from_dict(document()),
                      (0, 0, 0), (2, 2, 2), **bad)


def test_disallow_continuous_images():
    with pytest.raises(TypeError):
        sample_labels(np.ones((2, 2, 2)), Transform.from_dict(document()), (0, 0, 0), (2, 2, 2))


@pytest.mark.parametrize("kind", ["npy", "zarr2", "zarr3"])
def test_cli(tmp_path, kind):
    src = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    inp = tmp_path / "source.npy"
    if kind == "npy":
        np.save(inp, src)
    else:
        inp = tmp_path / "source.zarr" / "0"
        a = zarr.open_array(str(inp), mode="w", shape=src.shape, dtype="uint16",
                            chunks=(2, 3, 3), zarr_format=int(kind[-1]))
        a[:] = src
    path = tmp_path / "transform.json"
    doc = document()
    doc["transformation_matrix"][0][3] = 1
    path.write_text(json.dumps(doc))
    dest = tmp_path / "out.zarr"
    args = parser().parse_args([str(path), str(inp), str(dest), "--reverse", "--origin",
                                "0", "0", "0", "--shape", "3", "4", "6", "--tile", "2",
                                "--fill", "65535"])
    info = transfer(args)
    result = zarr.open_group(str(dest), mode="r")
    np.testing.assert_array_equal(result["labels"][:, :, 1:], src)
    assert np.all(result["labels"][:, :, 0] == 65535)
    assert not result["valid"][:, :, 0].any() and result["valid"][:, :, 1:].all()
    assert info["in_bounds"] == src.size and result.attrs["labels_to"] == "fixed"
    with pytest.raises(FileExistsError):
        transfer(args)
    args.output = tmp_path / "bad.zarr"
    args.fill = -4
    with pytest.raises(ValueError):
        transfer(args)
    assert not args.output.exists() and not list(tmp_path.glob(".scrollwarp-*"))


@pytest.mark.parametrize("dx,inside", [(np.nextafter(-.5, -1), False), (-.5, True)])
def test_reduced_grid_lower_edge(dx, inside):
    doc = document()
    doc["transformation_matrix"][0][3] = dx
    t = Transform.from_dict(doc)
    p = sample_labels(np.array([[[42]]], np.uint8), t, (0,0,0), (1,1,1),
                      source_step_zyx=(1,1,4))
    assert p.valid.item() == inside
    assert p.labels.item() == (42 if inside else 0)
