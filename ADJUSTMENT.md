# Optional CT-guided local adjustment

A registration that works well over a roll may still be slightly off at a particular surface patch. This experiment asks whether two CT crops alone can identify a small local offset. It uses no ground-truth labels. The original map remains the default.

[Real examples](#try-the-two-scan-example) · [All measurements](results/adjust/windows.csv) · [Evaluation script](examples/refinement.py) · [Estimator](scrollwarp/refine.py)

## What changed?

The first 12 entries per pair informed development. We fixed the estimator and decision thresholds before testing the adjustment on all remaining 143 entries. The original affine and r2 mask scores were already known on all 179. This is a retrospective comparison on three scan pairs. The evaluation windows do not come from entirely new scans.

| Evaluation pair | Windows | Adjusted | Mean m7 Dice, r2 → checked | Higher / tied / lower |
| --- | ---: | ---: | ---: | ---: |
| PHerc0841 | 55 | 18 | 0.6357 → 0.6508 | 13 / 37 / 5 |
| PHerc0814 | 42 | 13 | 0.5723 → 0.5787 | 9 / 29 / 4 |
| PHerc0500P2 | 46 | 4 | 0.7048 → 0.7053 | 3 / 42 / 1 |
| **Evaluation** | **143** | **35** | **0.6393 → 0.6471** | **25 / 108 / 10** |

The mean paired change is +0.00785. The median is zero. The biggest gain, +0.19374 on PHerc0841 p0077, has no positive top-level alignment review. The biggest loss, −0.01665 on PHerc0814 p0134, does have one. Restricting the comparison to the 95 positively reviewed evaluation entries gives 0.6640 → 0.6709, with 17 improvements, 71 ties and 7 declines. A positive review refers to the original registration. It says nothing about the proposed shift.

| Evaluation rule | Mean Dice | Higher / tied / lower vs r2 | Worst change |
| --- | ---: | ---: | ---: |
| Published r2 | 0.6393 | 0 / 143 / 0 | 0 |
| Use every proposed shift | **0.6484** | 74 / 6 / 63 | −0.02217 |
| Apply only checked shifts | 0.6471 | 25 / 108 / 10 | −0.01665 |

Applying every proposal produces the highest mean here. The checked rule limits how often labels move and reduces the number of declines, at the cost of skipping many real gains in mask agreement. Each unchanged window is included in the denominator. A window without enough CT support keeps the original map under both rules. The unchecked variant is for diagnosis only.

**Pilot.** On the first 36 entries, the checked rule changed six windows. Five improved and one declined, with mean Dice 0.6293 → 0.6347. All 179 together give 0.6373 → 0.6446. Keep the pilot separate when judging the method. [Split summaries, source hashes and scan IDs](results/adjust/summary.json)

**Limits.** The same m7 model predicted both masks. Dice measures their agreement. These results cannot establish true sheet correspondence, ink recovery or model accuracy. The CT criterion is an internal consistency check. The small blocks share context, shifts along weakly textured sheets may be ambiguous and improvements can be concentrated in a few windows. Always inspect the underlying CT.

## Try the two-scan example

From the [quick start environment](README.md#try-two-real-windows), fetch a total of 22 objects (13.4 MB), including the two additional fixed CT chunks and their metadata.

```sh
python examples/fetch.py --set adjust-demo
python examples/demo.py --refine
python examples/refinement.py --subset demo --out local/adjust-demo
```

Open `local/viewer.html`. Compare PHerc0841 p0020, where the CT test accepts a shift, with p0026, where it keeps r2. The page starts in English. The language button switches to Traditional Chinese. Choose XY, XZ or YZ to see different cross-sections. Each Dice score covers the whole patch. Hatching marks CT outside the one preview chunk.

### Export an adjusted patch

```sh
base=local/data/PHerc0841
python -m scrollwarp \
  "$base/transforms/20260319124803-to-20250821151531-r2/fit/transform.json" \
  "$base/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0" \
  local/p0020.zarr --origin 174 2714 2855 --shape 48 48 48 --step 4 4 4 --strict \
  --refine-ct "$base/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/2" \
              "$base/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0"
```

The first CT level is the target grid, the second is the source label grid. Both are global Zarr v2 arrays. The command reads one chunk per scan, centred on the target midpoint and its mapped position. Missing CT chunks fail the export. Use `--strict` to require files for the source label boxes too. A missing annotation is different from a missing chunk. Use the [dataset interface](TRAINING.md) for separate supervision masks.

The output includes the original transform hash and a `ct_refinement` record. Look at `applied`, `status`, the two correlation pairs, CT crop origins and digests, and `shift_source_cells_zyx`. The reported candidate can be nonzero when the applied shift is zero. On p0020 the applied shift is (0.375, 0.125, 0.750), in fixed L0 grid cells.

### Use with your own arrays

```python
from scrollwarp import ct_crops, refine_ct, sample_labels

def local_patch(mapping, origin, shape, image, label_frame_ct, labels, **levels):
    (a, a0), (b, b0) = ct_crops(mapping, origin, shape, image, label_frame_ct, **levels)
    fit = refine_ct(mapping, origin, shape, a, b, target_origin_zyx=a0,
                    source_origin_zyx=b0, **levels)
    patch = sample_labels(labels, fit.mapping, origin, shape, **levels)
    return fit, patch
```

For global grid-aligned arrays, use `levels` for `step_zyx` and `source_step_zyx`. Alternatively supply two NumPy CT crops and their global level origins directly to `refine_ct`. Use positive CT intensities with comparable physical sampling. Masked voxels must be zero. The estimator only sees CT. The original spline is unchanged. The optional correction adds a translation in the source frame. An accepted nonlinear update drops the stale reverse fit.

**Use one fit for one patch.** This does not impose continuity across adjacent patches. Do not stitch independently corrected patches into a full volume. Patches larger than 128 per axis and CT crops larger than 256 per axis are refused.

## Decision rule

1. Sample up to 16 points per dimension on the target grid and evaluate the complete published transform. Both levels use the block-centre convention. Split sample centres into alternating 12³ blocks by parity of the sum of their local block indices.
2. Require strictly positive CT on a shared neighbourhood for all candidate shifts. Use radius 3 on target and 6 on source, allowing two cells of motion, interpolation and filter support. Require at least 128 probes in each subset.
3. Compare the difference of two Gaussian filters with standard deviations 0.7 and 1.8 and radius 3. Maximize normalized correlation on the first subset with trilinear sampling of source CT. Try the 27 integer seeds in [−1,1]³, followed by two coordinate sweeps at each step of 1, ½, ¼ and ⅛ within [−2,2]³. The step size is a search increment, not a precision guarantee. Labels are always sampled by nearest neighbour.
4. Require an interior solution. On **both** subsets require correlation ≥0.55 and a gain ≥0.035. Reject flat images, weak directions in the locally normalized intensity response, and integer-offset alternatives within 0.001 of the peak. These tests are heuristic. Spatially distinct probe centres can still have overlapping filtering footprints.
5. Evaluate the original, unchecked and checked transfers on the **entire** 48³ mask. Every newly sampled mask and bounds array must match a dense evaluation of its own map. Do not use a predicted mask, a review decision or the fixed holdout centre to select the shift.

## Reproduce the full comparison

```sh
python examples/fetch.py --set adjust
python examples/refinement.py --out local/adjust
python examples/demo.py --study --out local/all-windows.html
python examples/compare_figure.py --out local/comparison.png
```

The self-contained [manifest](results/adjust/inputs.json) covers 1,109 public objects (about 1.05 GB including the two CT levels and surface masks). No entire scan is needed. For a 36-window run use `--set adjust-pilot`, `--subset pilot` and `--all --refine` respectively. The figure script reads the checked-in aggregate tables only. [Data credits and license conditions](REPRODUCE.md#data-credits)
