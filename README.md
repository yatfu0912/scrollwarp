# ScrollWarp

**Reuse papyrus labels from one CT scan on another.** ScrollWarp samples discrete class IDs through an existing nonlinear registration, keeps the target scan on its original grid and marks out-of-bounds voxels. It works on a CPU with NumPy or an optional C++ loop.

**[Open the demo in Colab](https://colab.research.google.com/github/yatfu0912/scrollwarp/blob/main/examples/Quickstart.ipynb)** · [View the notebook](examples/Quickstart.ipynb) · [Run locally](#try-two-real-windows) · [Export Zarr](#export-a-patch) · [Train with masks](TRAINING.md) · [Local CT adjustment](ADJUSTMENT.md) · [GitHub comparisons](COMMUNITY.md) · [Reproduce](REPRODUCE.md)

![CPU address timings across twelve public grids and the distribution of overlap changes in 143 evaluation windows](results/figures/comparison.png)

**What changed in 0.2**

- **Memory.** On 12 public grids the NumPy path used 32.65% less peak process memory in a paired replay of the old and new kernels. Savings depend on grid shape. [Method and raw runs](COMMUNITY.md#memory-of-the-numpy-path)
- **Training.** The [standalone DataLoader example](TRAINING.md) distinguishes unknown voxels from known background. Dense and fast paths agreed on each of 13 CPU optimizer steps. Loading the 13 batches was 2.73× faster on the native path, excluding training.
- **Repeated training.** On [CP26’s native PHerc0841 windows](TRAINING.md#native-pherc0841-replay) all 36 CT and mask hashes matched. A 256 KiB packed target cache held eight windows. Four epochs of our small CPU model took 0.463 s with caching and 0.643 s without it in fixed order. All 32 optimizer updates matched.
- **Alignment.** An [optional CT-only adjustment](ADJUSTMENT.md) raised mean m7 mask agreement from 0.6393 to 0.6471 on 143 evaluation windows. It improved 25, left 108 unchanged and worsened 10. The default keeps the original fit.
- **Comparison.** On [FÉNIX VII’s 12 regular grids](COMMUNITY.md), all three implementations matched the official evaluator at 5,013,504 locations. Median paired address-generation speedups vs its certified point routine were 13.53× with NumPy and 21.64× with the extension. This comparison excludes data loading. The FÉNIX implementation also handles arbitrary point lists and integrates with Villa.

[Original implementation and measurement tables](https://github.com/yatfu0912/scrollwarp/tree/3211fa7fcfbc952ecc177d176f06f9ea98b645d4) · [Current method](METHOD.md)

## The problem on PHerc0841

[Villa issue 3213](https://github.com/ScrollPrize/villa/issues/3213) asks how to sample labels with the r2 registration from scan `20260319124803` to `20250821151531`. The [affine reader at the tested revision](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/vesuvius/src/vesuvius/data/affine.py#L51-L69) rejects schema 1.3.0. Reading only the matrix would discard part of the map.

ScrollWarp provides a separate preprocessing route. It reads the original file and pulls fixed-scan labels onto the moving image grid. It leaves the CT on its native grid and never averages class IDs. This can supply aligned targets for tracing sheets before flattening and ink detection.

| Same r2 file, PHerc0841 | Observed result |
| --- | --- |
| Pinned Villa local affine parser | `Unsupported transform.json schema_version '1.3.0'` |
| ScrollWarp CLI, window p0026 | 110,592 in-bounds labels written to Zarr, 35,859 marked |
| Reopened output vs full point-by-point evaluation | 0 differing labels and 0 differing validity flags |

[Reproduction log](results/issue3213.json) · [Script](examples/reproduce_3213.py). This tests the local parser in isolation and the independent export path. No Villa files are changed.

## Try two real windows

**Notebook.** Open the [English notebook](examples/Quickstart.ipynb) in Jupyter or [Colab](https://colab.research.google.com/github/yatfu0912/scrollwarp/blob/main/examples/Quickstart.ipynb) and choose **Run all**. It verifies the pinned 0.2 source files, installs CPU packages in a temporary environment and downloads the two examples. You need internet access. Colab may ask you to sign in. The notebook was tested locally with Jupyter and Python 3.12. It pins the [0.2 demonstration code](https://github.com/yatfu0912/scrollwarp/tree/5f4604a8fc6d5a4816ac6b8fdd8421e46bf86f0d). If your notebook blocks the embedded viewer, use the download link in its last cell.

**Terminal.** Start in a clean Python environment. The examples were tested on Python 3.12.

```sh
git clone https://github.com/yatfu0912/scrollwarp.git
cd scrollwarp
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[examples,test]"
python examples/fetch.py --set adjust-demo
python examples/demo.py --refine
```

Open **`local/viewer.html`** in a browser. The first run fetches about 13.4 MB of public inputs and checks their hashes. Rerun the fetch command after an interrupted transfer. It reuses completed files. After that the page works offline. The page opens in English, with Traditional Chinese available from the top-right button. Compare XY, XZ and YZ slices. Switch between mask differences and overlays on the target CT. Hatching marks CT outside the preview chunk. The masks cover the entire window. These comparisons use the finer acquisition at level 2 (9.612 µm spacing after 4× reduction) and the other scan at level 0 (9.366 µm).

- **p0020** — mask Dice falls from 0.797 with the affine component to 0.790 with r2. The CT check accepts a local shift and Dice reaches 0.860.
- **p0026** — Dice rises from 0.642 to 0.774 with r2. The local check keeps the r2 result.

These are development examples. For 36 windows, including a loss after adjustment, use `python examples/demo.py --fetch --all --refine` (219 MB total). For [all 179 windows](ADJUSTMENT.md#reproduce-the-full-comparison) use `--fetch --study` (1.05 GB total). The smaller original three-panel demo still works with `python examples/demo.py --fetch` (9.2 MB total).

## Export a patch

After the two-window demo, export the PHerc0841 p0026 target with the same cached inputs.

```sh
base=local/data/PHerc0841
python -m scrollwarp \
  "$base/transforms/20260319124803-to-20250821151531-r2/fit/transform.json" \
  "$base/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0" \
  local/p0026.zarr --origin 48 3225 3476 --shape 48 48 48 --step 4 4 4 --strict
```

The new Zarr v2 group has `labels`, `valid` and attributes for geometry, direction, fill and the transform hash. The command refuses an existing destination. Omit `--strict` for a local 3-D integer or Boolean `.npy` array or Zarr v3 source. Use `--dense` to evaluate every spline term at every point.

**Use a complete source for your region.** The demo downloads only the chunks it needs. Outside these windows a plain Zarr reader can silently substitute the Zarr fill value for absent chunks. The `--strict` switch checks local Zarr v2 chunk files before each box read. It also rejects intentionally absent fill-only chunks. Omit it to use ordinary Zarr semantics. The [CT adjustment example](ADJUSTMENT.md#export-an-adjusted-patch) shows the optional `--refine-ct` arguments.

## Use in a data loader

For the [moving-image, fixed-label convention](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/vesuvius/src/vesuvius/models/datasets/cross_frame_dataset.py#L638-L692), keep your image read and request the corresponding label patch from the forward transform. This example runs after the quick start.

```python
import json
from pathlib import Path
from scrollwarp import Transform, sample_labels
from scrollwarp.strict import StrictZarr

base = Path("local/data/PHerc0841")
fit = base / "transforms/20260319124803-to-20250821151531-r2/fit/transform.json"
path = base / "representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
mapping = Transform.from_dict(json.loads(fit.read_bytes()))
source = StrictZarr(path)
patch = sample_labels(source, mapping, (48, 3225, 3476), (48, 48, 48),
                      step_zyx=(4, 4, 4))
assert patch.valid.all() and (patch.labels > 0).sum() == 35859
```

- Use **ZYX** for array origins, shapes and level steps. The point API `mapping.apply(xyz)` takes an N × 3 array of level-zero **XYZ** points.
- Set `step_zyx` for the output and `source_step_zyx` for the input. Both default to one. For a block-reduced level the centre is `(index + 0.5) * step - 0.5`. Place a cropped source with `source_origin_zyx`, in indices of its own level.
- To pull moving labels onto a fixed image, swap the input and output grids and call `mapping.inverted()` or pass `--reverse`. A deformed map requires a stored reverse fit. The two fitted directions need not round-trip exactly.
- `patch.valid` measures source bounds only. Use [RegisteredDataset](TRAINING.md) to apply a separate supervision mask. Keep class IDs and ignore values in their original integer type. Verify the scan IDs, levels and origins before training.

## What changes on real scans?

Two choices matter. Keeping the published deformation changes the geometry. Accelerating the same deformation should preserve the discrete results.

**Geometry.** The comparison removes the nonlinear term from the same r2 file to isolate its effect. The pinned loader itself rejects the file. The m7 masks are predictions from the same model on two acquisitions. Higher overlap means more agreement between those predictions. The CT check separately compares gradient magnitudes on common support.

| Scan pair | Windows | Mean mask Dice, affine → full | Higher / lower | Median CT edge correlation, affine → full (first 12) |
| --- | ---: | ---: | ---: | ---: |
| PHerc0841 | 67 | 0.6294 → 0.6447 | 35 / 32 | 0.6879 → 0.7539 |
| PHerc0814 | 54 | 0.5705 → 0.5769 | 27 / 27 | 0.7493 → 0.7970 |
| PHerc0500P2 | 58 | 0.6700 → 0.6848 | 35 / 23 | 0.7820 → 0.8448 |
| **All** | **179** | **0.6248 → 0.6373** | **97 / 82** | **0.7461 → 0.8022** |

![Per-window changes in mask Dice and CT edge correlation, including losses on all three scrolls](results/figures/changes.png)

The median paired Dice change is small (+0.0016). PHerc0814 has as many losses as gains. CT edge correlation increases in 29 of 36 windows. In the subset with a positive top-level alignment review, it increases in 27 of 30. No manual segmentation truth, training gain, sheet identity or recovered text is established here.

![Spatial comparison of disagreement rates on paired m7 predictions for gains and losses](results/figures/spatial.png)

**Speed and fidelity in 0.2.** A tile uses a quadratic expansion of distant spline terms. Nearby terms are evaluated directly. When a remainder bound plus a numerical margin reaches a rounding boundary, the point is evaluated in full. [Derivation and limits](METHOD.md).

| CPU measurement | Scope | Median paired speedup |
| --- | --- | ---: |
| Native vs upstream dense volreg | 115 PHerc0841 address grids, 32 × 64 × 64 | 63.75× |
| NumPy vs upstream dense volreg | Same grids, no compiled extension | 41.04× |
| Native vs guarded tangent implementation | Same grids | 1.33× |
| NumPy vs guarded tangent implementation | Same grids | 0.87× |
| Native vs ScrollWarp dense, including local Zarr reads | 36 warm 48³ label pulls across three scrolls | **6.72×** |

Both implementations matched all **18,355,130** discrete addresses in the upstream comparison across 13 r2 fits. The native path also matched direct evaluation on all **19,795,968** labels and validity flags in the 179-window experiment. These are empirical checks on the tested inputs. The floating-point margin is heuristic. The table above excludes network transfer and model training. The [four-epoch test](TRAINING.md#four-epochs-on-a-cpu) includes model updates.

[Run the tests and benchmarks](REPRODUCE.md) · [Per-window labels](results/surface/surface.csv) · [CT comparisons](results/ct36/ct.csv) · [Read timings](results/read/patches.csv) · [Native grids](results/native/blocks.csv) · [NumPy grids](results/numpy/blocks.csv)

## Credits and scope

An independent, AI-assisted project. OpenAI Codex helped develop the implementation, experiments, tests and documentation. The problem, test centres and guarded tangent idea come from [vivogf’s report](https://github.com/ScrollPrize/villa/issues/3213). [milkem223](https://github.com/ScrollPrize/villa/issues/3213#issuecomment-8188664951) clarified the forward sampling direction. The Vesuvius team produced the registrations, predictions and reference evaluator. ScrollWarp contributes the sampling implementation, guarded second-order method, multiscale training example and local CT adjustment. Gabriele Nassar’s CP26 motivated target packing and supplied the native test plan. See [community work and credits](COMMUNITY.md) for the pinned projects and benchmark designs.

[MIT](LICENSE) covers the original software. The data providers retain their rights in the inputs. No scan chunks, model weights, private metadata or filled-in viewers are distributed here. See [data credits and terms](REPRODUCE.md#data-credits).
