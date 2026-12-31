"""Offline address benchmark against FÉNIX VII (Proyecto Alejandría).

Use --peer for josecasti091/alejandria-cross-frame at PEER, --patched for a
separate Villa checkout at BASE with only the two data modules patched, and
--villa for unmodified volreg at VILLA. --source uses check_volreg.py's input
names. No peer driver, package initializer or network operation is needed.
Run --rss-only once per method in a fresh process to measure process peaks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import ModuleType
from unittest.mock import patch

for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy
from scrollwarp import transform

PEER = "41d47ae8cba33ab87b7f0a4c467b007b53c3da32"
BASE = "521da2e0150349d3cbff46c549b5cec9ed479a37"
VILLA = "9ee16ebed686ee367225fb700c64758f603a9459"
BATCH = 8192
REPEATS = 5
PINS = {
    "sparse-plan.json": "2888394e9def496060ea5b3a93b700418c60fd2729552f769312e9a5184d40e3",
    "sparse-benchmark.json": "70136480f6f3a21a04619285660b5c2a778b3af2b476609f4b88767c2b067a19",
    "bench_sparse.py": "c5ef31d5457a3236fc33450c4740800cd265bfac8f953be0852ad15cf5ef1f9b",
    "cross-frame-v2.patch": "e5154c9c9597359f1d33f5645534843809bc13d65ad5881ba6ba6b32dabc5942",
    "affine.py": "ae1e4d4192e43e353631ee09fdab90911881d03d1b2618518c24a83eb98e660c",
    "nonlinear_labels.py": "51bf316ba8ee9b48f60e5f64f810a62856e91f867f99ce36d5eca05c14e87627",
    "point_fits.py": "533be7832f1c9c1fafca10816ce2ca96f7c0c1bfc8a5e97c0c9ca1c90aeb95a0",
    "transform_fit.py": "f6f386e2e73187c9d54d6630966ebe808bf6fb4108e334bee3053722435cae57",
    "deformable.py": "3c6360bd97f85e4ccf3504fc0880ceee9613056a32b4469ed85b880a4bc87b4b",
    "PHerc0841_20260319124803.json": "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323",
    "PHerc0814_20260309142202.json": "e7fdd041bd1c10ea325f0219d0d3474bbb20314380b3c241856c9a48e768d532",
    "PHerc0139_20260102150214.json": "07879b588bd883d45722d11a1d7fabd291938eef9e7a96da45adba8e6d749db2",
}


def checked(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def load(path, name):
    """Use only checked source bytes, ignoring stale bytecode and package hooks."""
    source = checked(path)
    mod = ModuleType(name)
    mod.__file__ = str(path)
    mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec", dont_inherit=True), mod.__dict__)
    return mod


def implementations(args):
    directory = args.patched / "vesuvius/src/vesuvius/data"
    reader = ModuleType("vc_reader.reader")
    reader.ObjectStore = None  # unused for local JSON, no network reader available
    with patch.dict(sys.modules, {"vc_reader.reader": reader}):
        affine = load(directory / "affine.py", "_peer_affine")
    peer = load(directory / "nonlinear_labels.py", "_peer_labels")
    cores = args.villa / "foundation/volume-registration/pipeline/volreg/cores"
    for module in ("point_fits", "transform_fit", "deformable"):
        reference = load(cores / (module + ".py"), "_official." + module)

    # A second import of our own file isolates dispatch without hot-loop patching.
    grids = {"numpy": transform}
    here = Path(transform.__file__)
    PINS[here.name] = hashlib.sha256(here.read_bytes()).hexdigest()
    if transform._native_grid is not None:
        grids["native"] = transform
        with patch.dict(os.environ, SCROLLWARP_NUMPY="1"):
            grids["numpy"] = load(here, "scrollwarp._benchmark_numpy")
        cpp = here.with_name("grid.cpp")
        if cpp.exists():
            PINS[cpp.name] = hashlib.sha256(cpp.read_bytes()).hexdigest()
    if grids["numpy"]._native_grid is not None:
        raise RuntimeError("NumPy path unexpectedly loaded native code")
    return affine, peer, reference, grids


def certified(peer, doc, points):
    stats = {}
    chunks = []
    for start in range(0, len(points), BATCH):
        chunk = points[start:start + BATCH]
        chunks.append(peer.nearest_label_addresses(doc, chunk, method="certified", stats=stats))
    return np.concatenate(chunks), stats


def run_grid(plan, published, index, fit, affine, peer, reference, grids, rss_only):
    origin, shape = plan["origin"], plan["shape"]
    raw = json.loads(checked(fit))
    doc = affine.read_transform_json(fit, allow_deformation=True)
    if doc.checksum != PINS[fit.name]:
        raise ValueError("peer loaded a different transform")
    # C-contiguous int64 points, x varying fastest. Construction is never timed.
    points = np.indices(shape, dtype=np.int64).reshape(3, -1).T.copy()
    points += origin
    methods = {"fenix": partial(certified, peer, doc, points)}
    for key, engine in grids.items():
        methods[key] = partial(engine.Transform.from_dict(raw).indices, origin, shape)
    if rss_only:
        methods[rss_only]()
        return

    ref = reference.correction_from_json(raw["transformation_matrix"], raw["deformation"])
    truth = np.floor(ref.apply(points[:, ::-1])[:, ::-1] + 0.5)
    expected_stats = dict(points=len(points), dense_points=published["dense_fallback"],
                          certified_points=published["certified_points"])
    keys = list(methods)
    times = {k: [] for k in keys}
    fallback = {}
    for rep in range(-1, REPEATS):  # one whole-grid warmup per method
        first = (index + rep) % len(keys)
        for key in keys[first:] + keys[:first]:
            start = perf_counter_ns()
            result, info = methods[key]()
            elapsed = perf_counter_ns() - start
            if key == "fenix":
                if info != expected_stats or result.shape != truth.shape:
                    raise AssertionError((plan, info, expected_stats, result.shape))
                count = info["dense_points"]
            else:
                if result.dtype != np.int64 or result.shape != (*shape, 3):
                    raise AssertionError((plan, key, result.dtype, result.shape))
                count = int(info)
            if count != fallback.setdefault(key, count):
                raise AssertionError((plan, key, "inconsistent fallback count"))
            errors = int(np.any(result.reshape(-1, 3) != truth, axis=1).sum())
            if errors:
                raise AssertionError((plan, key, rep, errors))
            del result
            if rep >= 0:
                times[key].append(elapsed / 1e6)
    ms = {k: median(v) for k, v in times.items()}
    speedup = {k: ms["fenix"] / ms[k] for k in grids}
    return dict(paper=plan["paper"], id=plan["id"], shape_zyx=shape, points=len(points),
                fallback=fallback, mismatches={k: 0 for k in keys}, raw_ms=times,
                median_ms=ms, speedup_over_fenix=speedup)


def summary(rows):
    def stats(vals):
        return dict(min=min(vals), median=median(vals), max=max(vals))
    methods = rows[0]["fallback"]
    return dict(grids=len(rows), points=sum(r["points"] for r in rows),
                fallbacks={k: sum(r["fallback"][k] for r in rows) for k in methods},
                mismatches={k: sum(r["mismatches"][k] for r in rows) for k in methods},
                median_ms_per_grid={k: stats([r["median_ms"][k] for r in rows]) for k in methods},
                paired_speedup_over_fenix={k: stats([r["speedup_over_fenix"][k] for r in rows])
                                           for k in rows[0]["speedup_over_fenix"]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("peer", "patched", "villa", "source", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--require-native", action="store_true")
    p.add_argument("--rss-only", choices=["fenix", "numpy", "native"])
    args = p.parse_args()
    checked(args.peer / "bench_sparse.py")
    checked(args.peer / "cross-frame-v2.patch")
    plans = json.loads(checked(args.peer / "sparse-plan.json"))
    published = json.loads(checked(args.peer / "sparse-benchmark.json"))["rows"]
    engines = implementations(args)
    if (args.require_native or args.rss_only == "native") and "native" not in engines[-1]:
        p.error("native extension unavailable or disabled")
    if args.rss_only:
        import resource
        def peak_kib():
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return peak // 1024 if sys.platform == "darwin" else peak
        before = peak_kib()
    rows = []
    for i, (plan, record) in enumerate(zip(plans, published, strict=True)):
        if any(record[k] != v for k, v in plan.items()):
            raise ValueError("published geometry differs from plan")
        fit = next(f for f in PINS if f.startswith(plan["paper"] + "_"))
        row = run_grid(plan, record, i, args.source / fit, *engines, args.rss_only)
        if row:
            rows.append(row)
            print(row["paper"], row["id"], row["median_ms"], flush=True)
    report = dict(python=platform.python_version(), system=platform.system(), arch=platform.machine(),
                  numpy=np.__version__, scipy=scipy.__version__, requested_threads=1,
                  peer=PEER, base=BASE, volreg=VILLA, sha256=PINS, batch=BATCH)
    if args.rss_only:
        report.update(method=args.rss_only, initial_peak_kib=before, peak_kib=peak_kib(),
                      grids=len(plans), passes=1, prebuilt_points=True, reference_evaluated=False)
        print(args.rss_only, report["peak_kib"], "KiB")
    else:
        report.update(repeats=REPEATS, warmups=1, order=list(rows[0]["raw_ms"]),
                      rotation="first=(grid_index+repeat_index)%len(order), zero-based",
                      summary=summary(rows), rows=rows)
        print(json.dumps(report["summary"], indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
