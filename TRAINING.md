# Multiscale training example

[Quick start](README.md#try-two-real-windows) · [Replay with PyTorch](#cpu-replay) · [Cache targets](#reuse-targets-across-epochs) · [Native 64³ replay](#native-pherc0841-replay) · [13-step log](results/train_smoke.json)

Use a moving CT window with a fixed label source. A label can be in bounds but unannotated. Keep three different decisions visible.

| Quantity | Meaning |
| --- | --- |
| `valid` | The mapped address falls within the supplied source array. |
| `known` | The address is valid, is inside an optional supervision mask and has a listed class. If requested, masked CT zeros are excluded too. |
| `target` | Index into the ordered `classes` list for a known label. Otherwise a negative `ignore_index`, by default −100. |

### Load one patch without PyTorch

The public two-window example includes level-2 moving CT (9.612 µm spacing) and level-0 fixed labels (9.366 µm spacing). Run the quick start first. The scan name is declared separately from the registration and checked against its fixed-volume field. Check the actual path, orientation, levels and mapping yourself before training. There is no automatic scan identity check on an arbitrary NumPy array.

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

## Reuse targets across epochs

If the same fixed windows recur, a worker can retain mapped targets and read fresh CT on each visit. The example below continues from the two-window dataset above. No extra dependency is required.

```python
from scrollwarp.cache import CachedTargets

cached = CachedTargets(dataset, max_bytes=256 * 1024)
first = cached[0]
again = cached[0]
assert cached.cache_info().hits == 1
assert (first["target"] == again["target"]).all()
assert (first["known"] == again["known"]).all()
print(cached.cache_info())
```

Wrap a plain `RegisteredDataset` before applying any augmentation. Use a single reader per instance. Keep the registration, source labels, supervision and configuration immutable. A hit skips the label read, including its missing-chunk check. Create new datasets and workers when the inputs change. `clear_cache()` clears one instance and its counters. Each worker has a separate budget and starts empty. Restarting workers every epoch discards their caches. With multiple persistent workers, a repeated index can still land on a different worker.

The cache stores class indices before the optional exclusion of zero CT. Binary indices take one bit each. For more than two classes, the indices use the smallest unsigned NumPy integer width that fits the class list. The `valid` and pre-CT `known` masks are independent. Each all-true mask is implicit. Otherwise the packed mode uses one bit per voxel per mask. Each bit array rounds up to a whole byte. `packed=False` uses one byte per binary index or mask element. Both modes restore fresh arrays, including signed ignore values. The least recently used entry leaves first. An oversized entry stays out. A zero budget disables storage.

**What the budget covers.** Only retained target payloads count. The CT, Python objects, temporary arrays, tensors and model parameters are outside this budget. Full 64³ binary support costs 32 KiB per window in packed mode, 256 KiB unpacked. Partial annotations or out-of-bounds windows can require one or two extra masks. With little reuse, storing targets can waste time.

### Native PHerc0841 replay

[Gabriele Nassar's CP26](https://github.com/GabrieleNassar/Vesuvius-Scroll-Label-Transfer/tree/4c127315049a6aaca0661099c387c4dd5bcbcf1e) motivated the binary packing experiment and supplies the window order, reference hashes and data receipt. ScrollWarp uses an independent implementation. Only two JSON files are read from the hash-checked archive. No peer code runs. All CT and label objects come from the [Vesuvius public data](REPRODUCE.md#data-credits).

The [input check](examples/repeat_inputs.py) uses the 18 windows marked verified in the 24-record inventory. Eight are used for training and ten for a numerical check at the end. Both arrays are sampled at level 0, with 2.403 µm moving CT and 9.366 µm fixed m7 labels. All **36 CT and mask digests** matched the peer records on full 64³ patches, using little-endian float32 in ZYX order with 0/255 masks. The fast path also matched the full spline for every label and validity flag.

| Split | Moving-grid queries | Distinct fixed addresses | Zero CT | Foreground on zero CT | Supervised after exclusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 train | 2,097,152 | 40,052 | 3,238 | 841 | 2,093,914 |
| 10 check | 2,621,440 | 50,535 | 1,042 | 241 | 2,620,398 |

Many fine-grid queries share a coarse label. No fixed address occurs in both splits. The splits still cover the same scroll. All positions are in bounds. We exclude CT zeros **after** checking the full input hashes, including the 1,082 locations carrying foreground labels. This is an explicit masking policy for these masked scans. Check its suitability for other data.

Use `tile=64` for this workload. A complete 64³ output window fits inside one tile, so the mapped labels use one source box here. The dataset default of 48 would divide the same window into eight tiles. Larger tiles increase temporary memory and can touch additional chunks. Every timing below uses 64 for all methods.

### Four epochs on a CPU

The [training script](examples/repeat_training.py) visits each of the eight windows once per epoch with batch size one. It tests fixed order and a fresh seeded permutation each epoch. Every run starts with an empty target cache, a fresh two-convolution model and a fresh SGD optimizer with momentum. One CPU thread runs PyTorch and the loader uses zero worker processes. CT is always reread from a warm local mirror.

During verification, every configuration reproduced the uncached inputs, loss, weights and momentum at all 32 updates per schedule. Gradients of the ignored output voxels were zero. All ten final check losses agreed within each schedule. The check uses m7 predictions. It tests numerical equivalence and makes no claim about better segmentation.

| Retained target payload | Hits / 32, fixed · shuffled | Fixed order | Shuffled | Paired speedup vs uncached, fixed · shuffled |
| --- | ---: | ---: | ---: | ---: |
| None | — | 0.643 s | 0.650 s | 1.000× · 1.000× |
| Unpacked, 256 KiB | 0 · 1 | 0.644 s | 0.655 s | 0.998× · 0.993× |
| Packed, 256 KiB | 24 · 24 | 0.463 s | 0.462 s | 1.392× · 1.404× |
| Unpacked, 2 MiB | 24 · 24 | 0.467 s | 0.476 s | 1.379× · 1.361× |

The packed cache held all eight windows in one eighth of the target space of the full unpacked cache. The first visit to each window still required mapping the labels. Subsequent visits avoided that work. The 256 KiB unpacked cache could only hold one window, so it rarely helped. With enough space for all eight windows, unpacked and packed timings were close.

The timer starts immediately before requesting each batch and stops after the optimizer update. It includes CT and label loading, target preparation, tensor collation and model computation. Setup, hashing, final checks and download time are excluded. Each configuration occupies each run position once across four rounds. The reported time is the median of four sums over 32 steps. Paired speedups use the median of the four ratios within rounds. The timed runs also check losses, parameter and momentum hashes, and cache counters outside the timed intervals.

This is a comparison of cache policies within ScrollWarp. The network, optimizer, masking policy, ordering and budgets differ from CP26. Results do not rank the projects' training speeds. Different hardware, sampling patterns and networks change the balance between label processing and model cost. [Complete records](results/repeat/training.json) · [44 public objects](results/repeat/inputs.json)

### Repeat the experiment

Use the quick start environment with PyTorch installed. The archive is about 2.4 MB. Its SHA-256 is `ea356a45d17d82cec83f62c8d637bc852bc99a69efbf180134f2cc9aafb6dd5f`. The first run verifies this archive and downloads about 48 MB of public inputs. Omit `--fetch` to stay offline after that. Add `--require-native` after [building the C++ extension](REPRODUCE.md#1-run-the-tests) to reproduce the implementation used for the timings.

```sh
mkdir -p local
peer=https://raw.githubusercontent.com/GabrieleNassar/Vesuvius-Scroll-Label-Transfer/4c127315049a6aaca0661099c387c4dd5bcbcf1e
curl -fsSL "$peer/Vesuvius_Candidato_26.zip" -o local/CP26.zip
python examples/repeat_training.py --archive local/CP26.zip --fetch --verify-only --out local/check.json
python examples/repeat_training.py --archive local/CP26.zip --out local/repeat.json
```
