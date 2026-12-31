# What the public implementations do

Start with the format and task you have. All repository links below identify the specific versions read for this comparison. These projects have different purposes. We compare address timings with FÉNIX VII and check the native CT and label hashes published with CP26. All cache timings compare settings within ScrollWarp.

| Project | Useful for | Relationship to this implementation |
| --- | --- | --- |
| [Villa / volreg](https://github.com/ScrollPrize/villa/tree/9ee16ebed686ee367225fb700c64758f603a9459/foundation/volume-registration/pipeline) | Building and evaluating registrations | Source of the reference evaluator. We apply a published fit and compare addresses against it. |
| [Proyecto Alejandría, FÉNIX VII](https://github.com/josecasti091/alejandria-cross-frame/tree/41d47ae8cba33ab87b7f0a4c467b007b53c3da32) | Integrating a nonlinear path into Villa, including supervision and historical fiber examples | A general point routine and a native-level loader patch. Its explicit supervision and optimizer checks motivated our standalone training example. We replay its regular-grid plans below. |
| [Gabriele Nassar, Vesuvius Scroll Label Transfer](https://github.com/GabrieleNassar/Vesuvius-Scroll-Label-Transfer/tree/4c127315049a6aaca0661099c387c4dd5bcbcf1e) | Reusing binary 0/255 patches across epochs under a cache limit | CP26 inspired the [optional per-worker cache](TRAINING.md#reuse-targets-across-epochs). We verify its native windows and separately store class indices, supervision and bounds. This is independent of the NumPy scratch reduction below. |
| [ericnyt, volreg 1.3 atlas](https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d) | Finding transform packages and inspecting pair-specific registration checks | A source of additional candidate fits. The results below use the public Vesuvius bucket, with no atlas-specific data or scores. |
| [scan-bridge](https://github.com/Tyleresch/scan-bridge/tree/905cedad15d5da4b8fe1e33d23d266efceb9abbb) | Moving work between older and updated volume releases | Identifying the right scan pair comes before sampling. A matching array size alone does not establish a common coordinate frame. |

[HerculeX](https://github.com/adambetka2/herculex/tree/c1fe85f73371fb6f9c4eab254bbe1e91dc6d7f5b), a [November Progress Prize recipient](https://scrollprize.org/winners), connects surface tracing to flattening and ink viewing. Its trace stage can use m7 probabilities. ScrollWarp addresses a different step, the transfer of discrete targets between CT scans. No direct interoperability or speed comparison with that pipeline is claimed.

The [original question by vivogf](https://github.com/ScrollPrize/villa/issues/3213) includes a first-order bound and an explicit reference workload. [milkem223](https://github.com/ScrollPrize/villa/issues/3213#issuecomment-8188664951) discusses direction and label validity. ScrollWarp uses a second-order expansion, an independent label reader and optional CT-only local adjustment. It does not bundle these other projects or patch Villa. The [training example](TRAINING.md) uses explicit starts, level steps, class IDs and an optional known mask.

## Compare with the published FÉNIX VII address benchmark

This optional offline replay uses [Proyecto Alejandría’s 12 frozen grids](https://github.com/josecasti091/alejandria-cross-frame/blob/41d47ae8cba33ab87b7f0a4c467b007b53c3da32/sparse-plan.json) and [certified batching protocol](https://github.com/josecasti091/alejandria-cross-frame/blob/41d47ae8cba33ab87b7f0a4c467b007b53c3da32/bench_sparse.py). Use the unmodified Villa checkout and registrations from [Reproduce, sections 2 and 3](REPRODUCE.md#2-reproduce-the-reported-parser-problem). Keep the patched copy separate. The following setup only retrieves the required source files and two JSON reports. It does not execute the peer benchmark driver.

```sh
mkdir -p local/peer
peer=https://raw.githubusercontent.com/josecasti091/alejandria-cross-frame/41d47ae8cba33ab87b7f0a4c467b007b53c3da32
for file in bench_sparse.py cross-frame-v2.patch sparse-plan.json sparse-benchmark.json LICENSE NOTICE
do
    curl -fsSL "$peer/$file" -o "local/peer/$file" || exit 1
done
base=https://raw.githubusercontent.com/ScrollPrize/villa/521da2e0150349d3cbff46c549b5cec9ed479a37
data=vesuvius/src/vesuvius/data
git init -q local/peer-villa
mkdir -p "local/peer-villa/$data"
curl -fsSL "$base/$data/affine.py" -o "local/peer-villa/$data/affine.py"
git -C local/peer-villa apply --include="$data/affine.py" --include="$data/nonlinear_labels.py" ../peer/cross-frame-v2.patch
```

Run the benchmark offline. Omit `--require-native` and skip the native RSS run on a NumPy-only installation.

```sh
compare_scrollwarp_grids() {
    python examples/compare_grids.py --peer local/peer --patched local/peer-villa \
        --villa local/villa --source local/registrations "$@"
}
compare_scrollwarp_grids --require-native --out local/benchmark.json
for method in fenix numpy native
do
    compare_scrollwarp_grids --rss-only "$method" --out "local/rss-$method.json"
done
```

Each of PHerc0841, PHerc0814 and PHerc0139 contributes three 64³ windows and one 96³ window. The script checks pinned source and data hashes before use. Only the two patched data modules are loaded from the peer implementation. Its unused remote storage import is stubbed. The independent reference uses unmodified Villa `volreg` on every moving-grid location, mapping XYZ forward, rounding via floor(value + 0.5) and comparing all three ZYX components.

FÉNIX receives prebuilt contiguous int64 point lists. Timing includes its 8,192-point calls, counters and concatenation. ScrollWarp receives the same origin and shape and builds its axes inside the timed call. FÉNIX returns integer-valued float64 addresses and ScrollWarp returns int64. Outputs are checked without a timed conversion. Every method runs one warm-up and five timed trials per grid with rotating order, requesting one BLAS thread. A mismatch on any call aborts the run. For each grid divide median FÉNIX time by median ScrollWarp time, then report the median and range across the 12 ratios.

| Address computation | Median grid time | Paired speedup vs FÉNIX | Full-spline fallback positions |
| --- | ---: | ---: | ---: |
| FÉNIX VII certified | 28.23 ms | 1× | 13,326 |
| ScrollWarp NumPy | 2.103 ms | 13.53× (12.86–14.73×) | 91 |
| ScrollWarp native | 1.321 ms | 21.64× (20.19–23.30×) | 91 |

All three agreed with the dense reference at all 5,013,504 query positions. FÉNIX reproduced its published fallback count on every grid. Counts exclude setup work such as evaluating the tangent at batch centres. These comparisons measure address generation only. They do not measure label or CT reads, training throughput, or registration quality. A fast path for regular grids does not replace a general point evaluator.

Separate fresh processes each made one pass over all 12 grids without evaluating the dense reference. Total peak RSS was 175,024 KiB for FÉNIX, 153,440 KiB for NumPy and 147,840 KiB for native. All include interpreter, imported modules and prebuilt points, even when the method does not require them. These process peaks vary by allocator and host.

[All repeats](results/peer/benchmark.json) · [FÉNIX peak](results/peer/rss-fenix.json) · [NumPy peak](results/peer/rss-numpy.json) · [Native peak](results/peer/rss-native.json)

## Memory of the NumPy path

The original implementation allocated several full-volume temporary arrays. Version 0.2 evaluates one Z slab at a time with the **same** tile polynomial and rounding guard. Four float64 working arrays occupy 5 MiB in total at 163,840 cells, or one plane per array if an XY plane is larger. Plane terms, the output, input, guards, BLAS and Python still use additional memory. No packed-label cache is involved.

On the same 12-grid workload, three more fresh processes per version yielded median whole-process peaks of **229,568 KiB before and 154,608 KiB after** (32.65% reduction). These are [a separate paired experiment](results/peer/memory), independent of the single-pass peaks above. To isolate the change, the baseline uses the same environment and imports with only `transform.py` taken from [the original version](https://github.com/yatfu0912/scrollwarp/blob/3211fa7fcfbc952ecc177d176f06f9ea98b645d4/scrollwarp/transform.py).

From a checkout with that commit in its history, use the earlier peer setup, build the optional extension in place for the same import environment, and use a fresh directory. The `--rss-only numpy` switch selects NumPy for both runs.

```sh
mkdir -p local/before/examples
cp -R scrollwarp local/before/
cp examples/compare_grids.py local/before/examples/
git show 3211fa7fcfbc952ecc177d176f06f9ea98b645d4:scrollwarp/transform.py > local/before/scrollwarp/transform.py
for run in 1 2 3
do
    python -B local/before/examples/compare_grids.py --rss-only numpy \
        --peer local/peer --patched local/peer-villa --villa local/villa \
        --source local/registrations --out "local/old-$run.json"
    compare_scrollwarp_grids --rss-only numpy --out "local/new-$run.json"
done
```

The records include source digests for the earlier and current kernels. Memory savings depend on shape and fallback rate. A very wide single plane can require more memory, and a grid dominated by dense fallback may see little benefit. The [slab test](tests/test_numpy_slabs.py) checks near-control terms, unequal steps, an uneven tail, rounding flags and dense agreement.
