# ScrollWarp

Transfer a patch of discrete papyrus labels between registered CT scans while keeping the published nonlinear correction. Use a NumPy or Zarr array in a data loader, or write a Zarr patch with its in-bounds mask from the command line. A CPU is sufficient.

[Try two real windows](#try-two-real-windows) · [Export a patch](#export-a-patch) · [Results](#what-changes-on-real-scans) · [Reproduce the measurements](REPRODUCE.md) · [Method](METHOD.md)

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

Use a clean Python environment. The examples were tested on Python 3.12.

```sh
git clone https://github.com/yatfu0912/scrollwarp.git
cd scrollwarp
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[examples,test]"
python examples/fetch.py --set demo
python examples/demo.py
```

Open **`local/viewer.html`** in a browser. The first run fetches about 9.2 MB of public inputs and checks their hashes. Rerun the fetch command after an interrupted transfer. It reuses completed files. After that the page works offline. Select the example with a loss as well as the example with a gain. Switch between paired mask differences and an overlay on the moving CT. The preview hatches pixels outside its single CT chunk. The masks cover the entire window.

- **p0026** — the 48³ mask Dice score rises from 0.642 to 0.774. CT edge correlation rises from 0.608 to 0.877.
- **p0020** — Dice falls from 0.797 to 0.790. CT edge correlation falls from 0.753 to 0.724.

For a 36-window viewer on three scrolls, run `python examples/fetch.py --set viewer` followed by `python examples/demo.py --all`. Each window is checked against dense evaluation before the page is made. The viewer offers English and Traditional Chinese.

## Export a patch

After the two-window demo, export the PHerc0841 p0026 target with the same cached inputs.

```sh
base=local/data/PHerc0841
python -m scrollwarp \
  "$base/transforms/20260319124803-to-20250821151531-r2/fit/transform.json" \
  "$base/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0" \
  local/p0026.zarr --origin 48 3225 3476 --shape 48 48 48 --step 4 4 4
```

The new Zarr v2 group has `labels`, `valid` and attributes for geometry, direction, fill and the transform hash. The command refuses an existing destination. It also accepts a local 3-D integer or Boolean `.npy` array. Use `--dense` to evaluate every spline term at every point.

**Use a complete source for your region.** The demo downloads only the chunks it needs. Outside these windows a plain Zarr reader can silently substitute the Zarr fill value for absent chunks. The examples check for each required chunk. The general CLI follows ordinary Zarr semantics.

## Use in a data loader

For the [moving-image, fixed-label convention](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/vesuvius/src/vesuvius/models/datasets/cross_frame_dataset.py#L638-L692), keep your image read and request the corresponding label patch from the forward transform. This example runs after the quick start.

```python
import json
from pathlib import Path
import zarr
from scrollwarp import Transform, sample_labels

base = Path("local/data/PHerc0841")
fit = base / "transforms/20260319124803-to-20250821151531-r2/fit/transform.json"
path = base / "representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
mapping = Transform.from_dict(json.loads(fit.read_bytes()))
source = zarr.open_array(str(path), mode="r")
patch = sample_labels(source, mapping, (48, 3225, 3476), (48, 48, 48),
                      step_zyx=(4, 4, 4))
assert patch.valid.all() and (patch.labels > 0).sum() == 35859
```

- Use **ZYX** for array origins, shapes and level steps. The point API `mapping.apply(xyz)` takes an N × 3 array of level-zero **XYZ** points.
- Set `step_zyx` for the output and `source_step_zyx` for the input. Both default to one. For a block-reduced level the centre is `(index + 0.5) * step - 0.5`. Place a cropped source with `source_origin_zyx`, in indices of its own level.
- To pull moving labels onto a fixed image, swap the input and output grids and call `mapping.inverted()` or pass `--reverse`. A deformed map requires a stored reverse fit. The two fitted directions need not round-trip exactly.
- `patch.valid` measures source bounds only. Apply any supervision mask separately. Keep class IDs and ignore values in their original integer type. Verify the scan IDs, levels and origins before training.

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

**Speed and fidelity.** A tile uses a quadratic expansion of distant spline terms. Nearby terms are evaluated directly. When a remainder bound plus a numerical margin reaches a rounding boundary, the point is evaluated in full. [Derivation and limits](METHOD.md).

| CPU measurement | Scope | Median paired speedup |
| --- | --- | ---: |
| Native vs upstream dense volreg | 115 PHerc0841 address grids, 32 × 64 × 64 | 67.54× |
| NumPy vs upstream dense volreg | Same grids, no compiled extension | 42.20× |
| Native vs guarded tangent implementation | Same grids | 1.36× |
| NumPy vs guarded tangent implementation | Same grids | 0.86× |
| Native vs ScrollWarp dense, including local Zarr reads | 36 warm 48³ label pulls across three scrolls | **6.58×** |

Both implementations matched all **18,355,130** discrete addresses in the upstream comparison across 13 r2 fits. The native path also matched direct evaluation on all **19,795,968** labels and validity flags in the 179-window experiment. These are empirical checks on the tested inputs. The floating-point margin is heuristic. Timings cover neither network transfer nor model training.

[Run the tests and benchmarks](REPRODUCE.md) · [Per-window labels](results/surface/surface.csv) · [CT comparisons](results/ct36/ct.csv) · [Read timings](results/read/patches.csv) · [Native grids](results/native/blocks.csv) · [NumPy grids](results/numpy/blocks.csv)

## Credits and scope

An independent, AI-assisted project. OpenAI Codex helped develop the implementation, experiments, tests and documentation. The problem, test centres and guarded tangent idea come from [vivogf’s report](https://github.com/ScrollPrize/villa/issues/3213). [milkem223](https://github.com/ScrollPrize/villa/issues/3213#issuecomment-8188664951) clarified the forward sampling direction. The Vesuvius team produced the registrations, predictions and reference evaluator. ScrollWarp contributes the sampling implementation, guarded second-order method and comparisons.

[MIT](LICENSE) covers the original software. The data providers retain their rights in the inputs. No scan chunks, model weights, private metadata or filled-in viewers are distributed here. See [data credits and terms](REPRODUCE.md#data-credits).
