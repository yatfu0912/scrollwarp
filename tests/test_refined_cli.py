"""The optional CT step must leave the ordinary export contract unchanged."""
import json

import numpy as np
import pytest
import zarr

from scrollwarp.__main__ import parser, transfer


def case(tmp_path):
    meta = dict(schema_version="1.0.0", fixed_volume="source", fixed_landmarks=[],
                moving_landmarks=[], transformation_matrix=np.eye(3, 4).tolist())
    path = tmp_path / "transform.json"
    path.write_text(json.dumps(meta))
    shape = (64,)*3
    a = np.random.default_rng(3).integers(50, 200, shape, np.uint8)
    b = np.roll(a, -1, axis=1)
    labels = np.where(b > 120, 7, 1).astype(np.int16)
    for name, data in [("a", a), ("b", b), ("labels", labels)]:
        volume = zarr.open_array(str(tmp_path/name), mode="w", shape=shape,
                                 dtype=data.dtype, chunks=shape, zarr_format=2)
        volume[:] = data
    opts = [str(path), str(tmp_path/"labels"), str(tmp_path/"out"),
            "--origin", "8", "8", "8", "--shape", "48", "48", "48", "--strict",
            "--refine-ct", str(tmp_path/"a"), str(tmp_path/"b"), "--tile", "21"]
    return parser().parse_args(opts), labels


def test_adjusted_cli_roundtrip(tmp_path):
    args, labels = case(tmp_path)
    report = transfer(args)
    result = zarr.open_group(str(args.output), mode="r")
    assert dict(result.attrs) == report and report["strict_source_chunks"] is True
    check = report["ct_refinement"]
    assert check["applied"] and check["shift_source_cells_zyx"] == [0., -1., 0.]
    assert check["target"]["origin_zyx"] == [0, 0, 0]
    assert len(check["source"]["sha256"]) == 64
    np.testing.assert_array_equal(result["labels"][:], labels[8:56, 7:55, 8:56])
    assert result["valid"][:].all()
    args.refine_ct = None
    args.output = tmp_path / "base"
    assert "ct_refinement" not in transfer(args)
    original = zarr.open_group(str(args.output), mode="r")
    np.testing.assert_array_equal(original["labels"][:], labels[8:56, 8:56, 8:56])


@pytest.mark.parametrize("key", ["a", "b", "labels"])
def test_incomplete_v2_read_fails_without_publishing(tmp_path, key):
    args, _ = case(tmp_path)
    (tmp_path / key / "0.0.0").unlink()
    with pytest.raises(FileNotFoundError):
        transfer(args)
    assert not args.output.exists() and not list(tmp_path.glob(".scrollwarp-*"))


def test_reject_nested_or_oversized_adjusted_output(tmp_path):
    args, _ = case(tmp_path)
    args.output = tmp_path / "b" / "nested"
    with pytest.raises(ValueError, match="outside"):
        transfer(args)
    args.output = tmp_path / "large"
    args.shape = (128, 128, 129)
    with pytest.raises(ValueError, match="128"):
        transfer(args)
    assert not args.output.exists()
