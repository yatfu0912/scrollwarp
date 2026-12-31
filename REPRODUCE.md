# Reproducing the evidence

All commands run from a checkout of ScrollWarp in the environment created in the [quick start](README.md#try-two-real-windows). Shell examples use POSIX syntax. All working files go into `local/` by default. The numerical tests and checks on the included measurements work offline.

**Version 0.2.** This page covers the published transform without local adjustment. The timing tables were rerun after the NumPy memory change. For the first measurement run, see [version 0.1 at its original commit](https://github.com/yatfu0912/scrollwarp/tree/3211fa7fcfbc952ecc177d176f06f9ea98b645d4). Timing fluctuations across runs are expected.

| Additional replay | Instructions |
| --- | --- |
| Strict reads and optimizer checks on real data | [Training](TRAINING.md) |
| Native input checks and a four-epoch CPU comparison | [Target reuse](TRAINING.md#repeat-the-experiment) |
| Patch-local CT shifts and complete evaluation | [Adjustment](ADJUSTMENT.md) |
| NumPy peak memory on 179 windows | [Memory replay](#numpy-peak-memory) |

## 1. Run the tests

```sh
python -m pytest -q
SCROLLWARP_NUMPY=1 python -m pytest -q
```

By default only the NumPy/SciPy path is installed. To also test and time the optional C++17 loop, install a C++17 compiler and Python development headers, then run the following from the same checkout.

```sh
python -m pip install "setuptools>=77" wheel "pybind11>=2.11"
SCROLLWARP_NATIVE=1 python setup.py build_ext --inplace
python -c 'from scrollwarp import transform as t; assert t._native_grid is not None'
python -m pytest -q
```

The optional module only evaluates the inner loop. The pure implementation remains selectable with `SCROLLWARP_NUMPY=1`. The `--require-native` options below prevent silent fallback in timing runs. Skip native-only commands if you are testing the pure version.

## 2. Reproduce the reported parser problem

Only a small subset of the reference repository is required. The pinned commit contains both the older affine reader and the dense spline evaluator. These commands assume a new `local/villa` directory. You can instead point `--villa` at an existing checkout of that revision.

```sh
git init -q local/villa
git -C local/villa remote add origin https://github.com/ScrollPrize/villa.git
git -C local/villa sparse-checkout set --no-cone \
  '/vesuvius/src/vesuvius/data/affine.py' \
  '/foundation/volume-registration/pipeline/volreg/__init__.py' \
  '/foundation/volume-registration/pipeline/volreg/cores/*.py'
git -C local/villa fetch -q --depth=1 --filter=blob:none origin 9ee16ebed686ee367225fb700c64758f603a9459
git -C local/villa checkout -q --detach FETCH_HEAD
python examples/fetch.py --set demo
python examples/demo.py
python examples/reproduce_3213.py --villa local/villa
```

[Recorded result](results/issue3213.json). The probe hashes the source and input and invokes only the local-file parser in a child process. If `vc_reader` is unavailable, an unused remote-storage import is replaced with a stub that fails if called. The second half uses the independent ScrollWarp CLI implementation, reopens the saved Zarr output, checks the transform hash, compares every value with a dense read and checks the hash of the label bytes. No upstream training stack or networked reader is exercised by this step.

## 3. Check discrete addresses against volreg

```sh
SCROLLWARP_NUMPY=1 python examples/check_volreg.py --villa local/villa \
  --source local/registrations --out local/numpy --fetch --extra --repeats 5
python examples/check_volreg.py --villa local/villa \
  --source local/registrations --out local/native --extra --repeats 5 --require-native
```

For a small first check replace `--extra --repeats 5` with `--limit 2`. The first command retrieves public transform and holdout JSON for the selected pairs. The [script](examples/check_volreg.py) lists the volume IDs and verifies the hash of [volreg's evaluator](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline/volreg/cores/deformable.py). The [native](results/native/summary.json) and [NumPy](results/numpy/summary.json) reports contain the input digests.

- The primary set follows the 48 fixed centres and 67 holdout centres in [Villa 3213](https://github.com/ScrollPrize/villa/issues/3213). Use the stored reverse fit to place a 32 × 64 × 64 window on the moving grid, then map the grid forward. This gives 15,073,280 addresses. Each comparison counts an address once if any component differs.
- Evaluating just the affine part changes 12,509,870 addresses. Distinct source cells may carry the same label. The first-order tangent without a guard changes 680 addresses. With its guard, 49,948 full per-voxel evaluations reduce that count to zero. The second-order method needs 108 full per-voxel evaluations for the same observed agreement. These counts exclude setup such as the tangent method’s one evaluation at each tile centre.
- The tangent comparison is a local NumPy implementation of the method described by vivogf. It reproduces the reported counts. Comparing its timing with a compiled loop reflects implementation as well as algorithm. In NumPy alone the guarded tangent is faster on these windows.
- The extra set uses the first, middle and last holdout centres for 13 fits across 10 sample IDs. Both directions and three pairs of level steps, including unequal axis steps, give 234 grids of 17 × 25 × 33 and 3,281,850 addresses. The additional grids exercise placement and direction. They do not measure anatomical accuracy.

## 4. Recreate the real-data comparisons

```sh
python examples/fetch.py --set all
python examples/paired.py --verify --out local/surface
python examples/ct_check.py --out local/ct36
python examples/figures.py --results local --out local/figures
python examples/overview.py --out local/figures/overview.png
python examples/demo.py --all --out local/viewer.html
python examples/time_read.py --out local/read --require-native \
  --verify-inputs results/surface/surface_inputs.json
```

The full paired comparison needs about 302 MB of compressed mask inputs. The CT check needs about 152 MB, with some shared files. The manifests under [surface](results/surface/surface_inputs.json) and [ct36](results/ct36/ct_inputs.json) identify every requested object by relative key and SHA-256. The base is the [public Vesuvius S3 bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/). Use `python examples/fetch.py --set all --verify-only` to check the local files without downloading. A smaller pilot can use `python examples/paired.py --fetch --verify --limit 2`. It scores the first two centres of each pair.

| Sample | Moving volume (CT level 2) | Fixed volume (CT level 0) | Top-level holdout entries |
| --- | --- | --- | ---: |
| PHerc0841 | 20260319124803 | 20250821151531 | 67 |
| PHerc0814 | 20260309142202 | 20250804134230 | 54 |
| PHerc0500P2 | 20250526151718 | 20250820143440 | 58 |

**Windows.** Use the corresponding `moving-to-fixed-r2/fit/transform.json` and all top-level entries in the sibling `holdout.json`. In moving level 2, the 48³ box starts at `floor((fine_zyx + 0.5) / 4) - 24`. This follows the [volreg level convention](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline/volreg/cores/dense_correlation.py#L166-L172). The `lines_up` column indicates a top-level positive alignment review. The all-window summaries also include uncertain, negative, unreviewed and non-scroll entries. The separate sensitivity summary uses only positive top-level entries. Unlike the [official registration score](https://github.com/ScrollPrize/villa/blob/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline/volreg/scoring.py#L37-L48), these comparisons use no octants and measure agreement on sampled patches.

**Surface masks.** Each scan has a published m7 prediction (model ID `20260413222639`, threshold 0.2). Open array `/0` of the L2 prediction on the finer acquisition and array `/0` of the L0 prediction on the coarser acquisition. The former is the comparison target. Pull the latter twice, using the matrix alone and the same matrix plus the stored spline. Dice equals twice the foreground intersection divided by the sum of foreground counts. Pairs with a zero denominator are excluded. All 179 were defined. Each window has equal weight. The two transfers differ at 917,262 of 19,795,968 labels. In the 125 positively reviewed patches, mean Dice is 0.6491 → 0.6630, with 69 gains and 56 losses. [Counts and intersections](results/surface/surface.csv)

**CT edge check.** Use the first 12 entries in each file, one 128³ chunk around each scan centre per entry. Compute Gaussian gradient magnitude on each native chunk (σ = 0.9 voxel, radius 4) and compare by Pearson correlation at the same nearest addresses used for labels. Retain only positions for which all three 9³ neighbourhoods are inside the chunks and strictly positive. Require at least 1,000 common positions and nonconstant vectors. All 36 qualify. This covers 63.83% of the nominal voxel positions, with variable support per window. Median paired change is +0.0382. Gradient agreement is sensitive to sampling, masks and scan conditions. The two statistics are descriptive and share the same registrations. [Common support and correlations](results/ct36/ct.csv)

**Spatial figure.** Within each scroll's CT subset, select the largest and smallest Dice changes among the positively reviewed patches. Each plotted cell is the fraction of differing labels in a 3 × 3 × 48 column. These six illustrations are selected extremes. The bar chart includes every measured window.

**README overview.** The [figure script](examples/overview.py) reads the checked-in [local timings](results/read/patches.csv) and [evaluation summary](results/adjust/summary.json). These are two separate measurements. The speed comparison uses ScrollWarp’s native and dense modes on the same 36 windows. The alignment comparison covers 143 different windows and measures predicted-mask agreement relative to the published r2 fit.

## Timing protocol

The recorded host used an Apple M4 Pro, macOS on arm64, Python 3.12.12, NumPy 2.6.0, SciPy 1.18.1, Zarr 3.5.0, numcodecs 0.18.0, pybind11 3.1.0 and Apple Clang 21. Timing scripts request one BLAS thread. The Zarr and codec settings are [recorded separately](results/read/summary.json). Measurements depend on hardware, libraries and cache state.

Take the median of five rotating-order measurements for each block, then the median of the paired baseline/fast ratios. This can differ from dividing the two aggregate median times.

| Timed unit | Baseline median | Native median | Median paired ratio |
| --- | ---: | ---: | ---: |
| Address grid only, upstream dense volreg | 52.626 ms | 0.822 ms | 63.75× |
| Address grid only, guarded tangent | 1.094 ms | 0.822 ms | 1.33× |
| Warm local label read, ScrollWarp dense | 43.771 ms | 6.041 ms | 6.72× |

Address measurements include grid generation and rounding. The separate 36-window read test uses the same Zarr source and gather code for each method. It includes file checks, local chunk reads, decompression and copying the labels. It excludes opening arrays, parsing transforms, verification, network and output writes. Each window has one untimed read per method before five timed reads. Fast labels and bounds must equal dense results on every repetition. The matrix-only read has different geometry and serves only as timing context. [All repeats](results/read/patches.csv)

## NumPy peak memory

The [memory replay](examples/memory.py) compares the first ScrollWarp release with version 0.2 on the [179 surface windows](results/surface/surface.csv). The current implementation reuses temporary arrays during sampling. The replay needs three [registration files](results/surface/surface_inputs.json) totaling 448,220 bytes. It reads no scan voxels or mask arrays.

Run this on macOS or Linux from a Git checkout that includes the initial commit. The three registrations are also part of the surface cache.

```sh
mkdir -p local
python examples/fetch.py --set fits
git show 3211fa7fcfbc952ecc177d176f06f9ea98b645d4:scrollwarp/transform.py > local/before.py
python examples/memory.py --before local/before.py --cache local/data --out local/memory.json
```

The script launches three pairs of fresh Python processes, alternating which version starts each pair. Each process loads one transform module with native dispatch disabled and requests one BLAS thread. It verifies the original source, window list, input manifest and fits by SHA-256. Each process evaluates every 48³ window in file order, with target step 4 and source step 1. Only one address grid is retained at a time.

All six runs produced the same digest over 19,795,968 little-endian int64 ZYX triples. The per-window counts of points sent to full evaluation matched the CSV and totaled 9,080. On the recorded Apple silicon Mac, median peak resident memory fell from **90,928 to 79,712 KiB (12.34%)**. The percentage uses the ratio of medians. [All six measurements](results/memory.json) include the interpreter, libraries, fitted maps, working arrays and output. Startup peaks are recorded separately and never subtracted.

A 48³ window fits in one slab. Peak memory depends on hardware, allocator behavior, grid shape and fallback rate. These measurements cover this sampling workload only. A [separate test](tests/test_numpy_slabs.py) checks full-evaluation agreement across slab boundaries.

## Data credits

The CT, registration and prediction experiments use [Vesuvius Challenge, CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. The PHerc0332 and PHerc1667 comparisons involving 2023 scans use only r2 registration metadata. The benchmark does not fetch those legacy CT voxels. Credit [EduceLab-Scrolls, Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084), EduceLab / University of Kentucky, for the legacy scans.

The [provider's terms](https://scrollprize.org/data#licenses) apply to the inputs, generally [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless an asset specifies otherwise. The local viewer crops and contrast-stretches CT and overlays resampled predictions. The public figures summarize numerical differences. Use the same attribution and applicable data terms for those derivatives. The software license does not relicense any input.
