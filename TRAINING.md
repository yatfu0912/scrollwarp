# Multiscale training example

[Quick start](README.md#try-two-real-windows) · [Replay with PyTorch](#cpu-replay) · [Results](results/train_smoke.json)

Use a moving CT window with a fixed label source. A label can be in bounds but unannotated. Keep three different decisions visible.

| Quantity | Meaning |
| --- | --- |
| `valid` | The mapped address falls within the supplied source array. |
| `known` | The address is valid, is inside an optional supervision mask and has a listed class. If requested, masked CT zeros are excluded too. |
| `target` | Index into the ordered `classes` list for a known label. Otherwise a negative `ignore_index`, by default −100. |

### Load one patch without PyTorch

The public two-window example includes the following native image chunk and source labels. Run the quick start first. The scan name is declared separately from the registration and checked against its fixed-volume field. Check the actual path, orientation, levels and mapping yourself before training. There is no automatic scan identity check on an arbitrary NumPy array.

```python
import json
from pathlib import Path
from scrollwarp import Transform
from scrollwarp.strict import StrictZarr
from scrollwarp.training import RegisteredDataset

root = Path("local/data/PHerc0841")
fit = root / "transforms/20260319124803-to-20250821151531-r2/fit/transform.json"
mapping = Transform.from_dict(json.loads(fit.read_bytes()))
image = StrictZarr(root / "volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/2")
source = StrictZarr(root / "representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0")
dataset = RegisteredDataset(
    image, source, mapping, [(182, 2722, 2863), (56, 3233, 3484)], (32, 32, 32),
    fixed_volume="20250821151531-9.366um-1.2m-113keV-masked.zarr",
    step_zyx=(4, 4, 4), classes=(0, 255), exclude_zero_image=True,
)
sample = dataset[0]
assert sample["image"].shape == (1, 32, 32, 32)
assert sample["known"].any()
```

For partial annotations, pass `supervision=known_mask`, an integer or Boolean array matching the labels' shape, grid and origin. Nonzero entries permit supervision. The same transform and nearest-neighbour rule sample both arrays. If unknown and true background share a value, the known mask is essential. Use separate transforms, origins and classes per volume. Keep validation regions spatially disjoint from training regions.

The image is a copied float32 array on the original CT grid with no implicit scaling. Targets are int64. Empty supervision raises an exception. A worker can reopen `StrictZarr` by path after spawn. It requires an immutable local Zarr v2 mirror with a nonempty file for every chunk touched by a box read. It will also reject intentionally omitted fill-only chunks. Use a complete or verified source. Presence does not establish integrity. The [fetch utility](examples/fetch.py) verifies the example objects by digest.

### CPU replay

Use an environment with [PyTorch](https://pytorch.org/get-started/locally/) installed. The optional demo was tested with PyTorch 2.16.0 on Python 3.12. Skip `--require-native` for NumPy-only use.

```sh
python -m pip install torch
python examples/fetch.py --set demo
python examples/train_smoke.py
python examples/fetch.py --set viewer
python examples/train_smoke.py --all --require-native --repeats 5
python examples/train_smoke.py --all --workers 2 --out local/spawn.json
SCROLLWARP_NUMPY=1 python examples/train_smoke.py --all --out local/numpy_train.json
```

The 13-step replay uses all windows with positive top-level registration review and a complete centred 32³ crop inside one cached moving CT chunk among the first 12 entries per scan pair. The smaller two-step run uses p0020 and p0026. Both use the unchanged published r2 map. The optional CT adjustment is deliberately separate.

A small CPU network with two 3-D convolutions uses the same initialization, batch order, cross-entropy loss and SGD momentum for the dense and accelerated paths. It checks every batch, loss and optimizer update for agreement. Five of 425,984 voxels have masked CT intensity zero. Their loss gradients at the logits were zero. The other 425,979 were supervised with m7 predictions, including 127,759 positives. No weights are saved.

For timing, each local DataLoader reads all 13 windows once per pass with batch size one and zero worker processes. After the training check and one warm-up, five passes alternate which method goes first. The median paired speedup is **2.73×** (214.45 ms dense and 78.08 ms fast median pass times). This includes CT and m7 reads, mapping, mask creation and tensor collation. It excludes initialization, verification, model execution and the optimizer. [Recorded steps and timings](results/train_smoke.json)

This is a small loader and optimizer check. It cannot tell whether a new model will identify surfaces more accurately. None of the m7 labels in this example are manual ground truth. No Villa installation or upstream trainer is used.
