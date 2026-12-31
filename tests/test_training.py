"""Offline checks on support, class IDs, process state and incomplete mirrors."""
import json
import pickle

import numpy as np
import pytest
import zarr

from scrollwarp import Transform
from scrollwarp.strict import StrictZarr
from scrollwarp.training import RegisteredDataset


def identity():
    return Transform.from_dict(dict(
        schema_version="1.3.0", fixed_volume="fixed", transformation_matrix=np.eye(3, 4),
        fixed_landmarks=[], moving_landmarks=[],
    ))


def source(path, data, *, version=2):
    arr = zarr.open_array(str(path), mode="w", shape=data.shape, chunks=(1, 2, 2),
                          dtype=data.dtype, zarr_format=version)
    arr[:] = data


@pytest.mark.parametrize("sep", [".", "/"])
def test_strict_partial_last_chunk_and_hole(tmp_path, sep):
    data = np.arange(1, 31, dtype=np.uint8).reshape(2, 3, 5)
    source(tmp_path, data)
    metadata = tmp_path / ".zarray"
    doc = json.loads(metadata.read_text())
    old = doc.get("dimension_separator", ".")
    if old != sep:
        for f in list(tmp_path.rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                new = tmp_path / sep.join(str(f.relative_to(tmp_path)).split(old))
                new.parent.mkdir(parents=True, exist_ok=True)
                f.rename(new)
    doc["dimension_separator"] = sep
    metadata.write_text(json.dumps(doc))
    reader = StrictZarr(tmp_path)
    np.testing.assert_array_equal(reader[:, :, :], data)
    reloaded = pickle.loads(pickle.dumps(reader))
    np.testing.assert_array_equal(reloaded[1:2, -1:, 4:5], data[1:2, -1:, 4:5])
    (tmp_path / sep.join(("1", "1", "2"))).unlink()
    np.testing.assert_array_equal(reader[:1, :, :], data[:1])
    with pytest.raises(FileNotFoundError, match="chunk"):
        reader[:, :, :]
    with pytest.raises(IndexError):
        reader[:, :, ::2]


def test_strict_v3_rejected(tmp_path):
    source(tmp_path, np.ones((2, 2, 2), np.uint8), version=3)
    with pytest.raises(ValueError, match="v2"):
        StrictZarr(tmp_path)


def dataset(**kwargs):
    args = dict(image=np.ones((1, 1, 6)), labels=np.array([[[0, 255, 7, 2]]], np.uint8),
                transform=identity(), origins_zyx=[(0, 0, 0)], shape_zyx=(1, 1, 6),
                fixed_volume="fixed", classes=(0, 2, 255), source_origin_zyx=(0, 0, 1))
    return RegisteredDataset(**{**args, **kwargs})


def test_distinguish_known_background_unknown_ids_oob_and_mask():
    patch = dataset(supervision=np.array([[[1, 1, 1, 0]]], np.uint8))[0]
    assert patch["valid"].ravel().tolist() == [False, True, True, True, True, False]
    assert patch["known"].ravel().tolist() == [False, True, True, False, False, False]
    assert patch["target"].ravel().tolist() == [-100, 0, 2, -100, -100, -100]
    assert patch["image"].shape == (1, 1, 1, 6)
    assert patch["image"].dtype == np.float32 and patch["target"].dtype == np.int64
    assert dataset()[0]["target"][0, 0, 4] == 1


def test_step_four_ct_exclusion_and_repeated_access():
    image = np.array([[[0, 12]]])
    labels = np.full((1, 1, 7), 7, np.uint8)
    labels[0, 0, [2, 6]] = [255, 0]
    ds = dataset(image=image, labels=labels, shape_zyx=(1, 1, 2), step_zyx=(1, 1, 4),
                 source_origin_zyx=(0, 0, 0), exclude_zero_image=True, ignore_index=-1)
    p = ds[0]
    assert p["target"].tolist() == [[[-1, 0]]]
    p["image"].fill(0)
    assert ds[0]["image"][0, 0, 0, 1] == 12


@pytest.mark.parametrize("kw", [
    dict(fixed_volume="other"), dict(classes=()), dict(classes=(0, 0)),
    dict(classes=(0, 256)), dict(ignore_index=0), dict(step_zyx=(1, 1, -1)),
    dict(origins_zyx=[]), dict(origins_zyx=[(0, 0, 1)]), dict(method="affine"),
    dict(supervision=np.ones((1, 1, 3), bool)), dict(supervision=np.ones((1, 1, 4))),
])
def test_bad_training_geometry_or_classes(kw):
    with pytest.raises(ValueError):
        dataset(**kw)


def test_empty_loss_rejected():
    with pytest.raises(ValueError, match="No supervised"):
        dataset(supervision=np.zeros((1, 1, 4), bool))[0]


def test_incomplete_label_cache_never_teaches_background(tmp_path):
    source(tmp_path, np.ones((1, 1, 4), np.uint8))
    ds = dataset(labels=StrictZarr(tmp_path), classes=(0, 1))
    assert ds[0]["known"].sum() == 4
    for f in tmp_path.rglob("*"):
        if f.is_file() and not f.name.startswith("."):
            f.unlink()
            break
    with pytest.raises(FileNotFoundError):
        ds[0]
