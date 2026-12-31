"""Time a complete label pull from local compressed m7 Zarr chunks.

Run paired.py --fetch --limit 12 first, then use the same --cache here.
Each patch gets one untimed read per method before the measured rotations.
The OS page cache is warm. Zarr still reads, decompresses and slices chunks.
Transform parsing, array opening, comparison and output writes are excluded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

# Set before NumPy/SciPy imports. The Zarr worker configuration is independent.
for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numcodecs
import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits
import zarr

from paired import PAIRS, SIDE, STEP, Pair, PublicCache
from scrollwarp import __version__, sample, sample_labels, transform

METHODS = ("affine", "dense", "fast")


def measure(pair, item, index, repeats):
    origin = np.floor((np.asarray(item["fine_zyx"]) - 1.5)/4 + .5).astype(int) - SIDE//2
    shape = (SIDE,) * 3
    maps = {"affine": pair.t.affine_only(), "dense": pair.t, "fast": pair.t}
    times = {name: [] for name in METHODS}
    # Rotate both across repeats and across windows. With 12 windows per
    # scroll, each method has exactly 20 timed turns in each position.
    for run in range(-1, repeats):
        offset = (index + run) % len(METHODS)
        outputs = {}
        for name in METHODS[offset:] + METHODS[:offset]:
            mapping = maps[name]
            mode = "dense" if name == "dense" else "fast"
            start = perf_counter_ns()
            patch = sample_labels(pair.fixed, mapping, origin, shape, step_zyx=STEP, method=mode)
            elapsed = perf_counter_ns() - start
            outputs[name] = patch
            if run >= 0:
                times[name].append(elapsed / 1e6)

        affine, dense, fast = (outputs[k] for k in METHODS)
        if not affine.valid.all() or not dense.valid.all():
            raise ValueError(f"{pair.name} {item['id']}: window outside source volume")
        if not np.array_equal(fast.labels, dense.labels) or not np.array_equal(fast.valid, dense.valid):
            raise AssertionError(f"{pair.name} {item['id']}: disagreement in run {run}")
    row = dict(scroll=pair.name, patch=item["id"], z=int(origin[0]), y=int(origin[1]),
               x=int(origin[2]), voxels=int(fast.labels.size), fallback=fast.n_full,
               changed_vs_affine=int(np.count_nonzero(fast.labels != affine.labels)),
               first_method=METHODS[index % len(METHODS)])
    row.update({k + "_ms": float(np.median(v)) for k, v in times.items()})
    row["dense_over_fast"] = row["dense_ms"] / row["fast_ms"]
    for name, measurements in times.items():
        row.update({f"{name}_ms_{i}": ms for i, ms in enumerate(measurements, 1)})
    return row


def summarize(rows):
    stats = dict(windows=len(rows), voxels=sum(r["voxels"] for r in rows),
                 fallback=sum(r["fallback"] for r in rows),
                 changed_vs_affine=sum(r["changed_vs_affine"] for r in rows))
    for key in ("affine_ms", "dense_ms", "fast_ms", "dense_over_fast"):
        values = np.array([r[key] for r in rows])
        stats[key] = dict(min=float(values.min()), p50=float(np.median(values)),
                          p95=float(np.percentile(values, 95)), max=float(values.max()),
                          mean=float(values.mean()))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("local/data"))
    p.add_argument("--out", type=Path, default=Path("local/read"))
    p.add_argument("--limit", type=int, default=12, help="first N holdouts per pair")
    p.add_argument("--repeats", type=int, default=5, help="timed reads per method per patch")
    p.add_argument("--verify-inputs", type=Path, help="check all inputs against surface_inputs.json")
    p.add_argument("--require-native", action="store_true")
    args = p.parse_args()
    if args.limit < 1 or args.repeats < 1:
        p.error("--limit and --repeats must be positive")
    native = transform._native_grid is not None
    if args.require_native and not native:
        p.error("--require-native needs the native extension")
    cache = PublicCache(args.cache, fetch=False)
    rows, results = [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        pools = [dict(library=i["internal_api"], threads=i["num_threads"])
                 for i in threadpool_info() if i["user_api"] == "blas"]
        for name in PAIRS:
            pair = Pair(name, cache)
            if len(pair.patches) < args.limit:
                p.error(f"{name}: requested more holdouts than available")
            part = [measure(pair, item, i, args.repeats)
                    for i, item in enumerate(pair.patches[:args.limit], len(rows))]
            rows.extend(part)
            results[name] = summarize(part)
            print(name, len(part), "windows passed", flush=True)

    manifest = cache.manifest()
    if args.verify_inputs:
        expected = json.loads(args.verify_inputs.read_text())
        for key, digest in manifest.items():
            if expected.get(key) != digest:
                raise ValueError(f"Input is missing from the manifest or has changed: {key}")
    results["all"] = summarize(rows)
    source_files = [Path(f) for f in (__file__, sample.__file__, transform.__file__)]
    source_files.append(Path(__file__).with_name("paired.py"))
    if native:
        source_files.append(Path(transform.__file__).with_name("grid.cpp"))
    report = dict(
        python=platform.python_version(), system=platform.system(), arch=platform.machine(),
        scrollwarp=__version__, numpy=np.__version__, scipy=scipy.__version__,
        zarr=zarr.__version__, numcodecs=numcodecs.__version__, native_loaded=native,
        requested_blas_threads=1, detected_blas_pools=pools,
        zarr_async_concurrency=zarr.config.get("async.concurrency"),
        zarr_threading_max_workers=zarr.config.get("threading.max_workers"),
        blosc_configured_threads=numcodecs.blosc.get_nthreads(),
        blosc_use_threads=getattr(numcodecs.blosc, "use_threads", None),
        warmups_per_method=1, repeats=args.repeats, first_per_pair=args.limit,
        shape_zyx=[SIDE]*3, step_zyx=STEP, source_step_zyx=[1]*3,
        scope="sample_labels including local PublicArray checks, warm Zarr reads, decompression and gather",
        excludes="network, array open, parsing, verification, output writes",
        order="affine, dense, fast rotated left by (window + repeat) modulo 3, both zero-based",
        statistic="per-patch medians, then distribution over patches. Ratios paired per patch.",
        affine="Timing only. Omits the nonlinear correction, so the result differs.",
        agreement="All fast labels and validity masks matched dense on every run.",
        input_files=len(manifest), verified_manifest=args.verify_inputs is not None,
        source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files},
        **results,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "patches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, data in (("summary", report), ("inputs", manifest)):
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    main()
