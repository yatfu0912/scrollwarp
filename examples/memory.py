"""Offline whole-process NumPy peak RSS for ScrollWarp's 179 surface windows.

git show 3211fa7:scrollwarp/transform.py > local/before.py
python examples/memory.py --before local/before.py --cache local/data --out local/memory.json

Use the three r2 fit JSONs under the surface cache. No CT or masks are read.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import struct
import subprocess
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SURFACE = ROOT / "results/surface"
BEFORE = "c3f9811a0573b28c6618ebf49c408d8ec731d71dc139722dad4c982821d4f407"
PLAN = "38d11966ac1a11b84e8337929ebd62caa76a1a1140628b577abd49ae2360271d"
MANIFEST = "4106dcdaa9cef8c7d835639639b4ea522c7680e14887a7a899fe8566943a91dd"
SHAPE = (48, 48, 48)
STEP = (4, 4, 4)


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def peak_kib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak


def measure(args):
    import numpy as np
    import scipy

    # Use the same module name and loader in both processes. No local extension.
    path = args.before if args.worker == "before" else ROOT / "scrollwarp/transform.py"
    src = checked(path, BEFORE) if args.worker == "before" else path.read_bytes()
    mod = ModuleType("_measured")
    sys.modules[mod.__name__] = mod
    exec(compile(src, "transform.py", "exec", dont_inherit=True), mod.__dict__)
    if mod._native_grid is not None:
        raise RuntimeError("Expected the NumPy kernel")

    plan = checked(SURFACE / "surface.csv", PLAN)
    rows = list(csv.DictReader(plan.decode().splitlines()))
    manifest = json.loads(checked(SURFACE / "surface_inputs.json", MANIFEST))
    fits = {}
    for key, digest in manifest.items():
        if key.endswith("/fit/transform.json"):
            fits[key.split("/")[0]] = mod.Transform.from_dict(json.loads(checked(args.cache/key, digest)))
    if len(rows) != 179 or len(fits) != 3:
        raise ValueError("Incomplete surface workload")

    addresses, counts = sha256(), sha256()
    total = 0
    initial = peak_kib()
    for row in rows:
        origin = tuple(int(row[k]) for k in "zyx")
        idx, count = fits[row["scroll"]].indices(origin, SHAPE, step_zyx=STEP)
        if idx.shape != (*SHAPE, 3) or idx.dtype != np.int64 or count != int(row["fallback"]):
            raise ValueError(f"Unexpected grid or fallback count in {row['patch']}")
        # No prebuilt point lists. Hash the contiguous output without serializing a copy.
        addresses.update(memoryview(idx.astype("<i8", copy=False)).cast("B"))
        counts.update(struct.pack("<Q", count))
        total += count
        del idx
    return dict(initial_peak_kib=initial, peak_kib=peak_kib(),
                transform_sha256=sha256(src).hexdigest(),
                check=dict(zyx_int64_sha256=addresses.hexdigest(), fallback_sha256=counts.hexdigest(),
                           fallbacks=total, numpy=np.__version__, scipy=scipy.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("local/data"))
    parser.add_argument("--out", type=Path, default=Path("local/memory.json"))
    parser.add_argument("--worker", choices=("before", "after"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("Peak units are supported on Linux and macOS")
    if args.worker:
        print(json.dumps(measure(args)))
        return

    env = dict(os.environ, SCROLLWARP_NUMPY="1", PYTHONHASHSEED="0", PYTHONPATH="")
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    runs, versions = [], {}
    for pair in range(1, 4):
        for version in (("before", "after") if pair % 2 else ("after", "before")):
            cmd = [sys.executable, "-B", __file__, "--worker", version,
                   "--before", args.before, "--cache", args.cache]
            run = json.loads(subprocess.check_output(cmd, env=env))
            digest = run["transform_sha256"]
            if versions.setdefault(version, digest) != digest:
                raise ValueError("Source changed during replay")
            if runs and run["check"] != runs[0]["check"]:
                raise ValueError("Different addresses, fallback counts or dependency versions")
            runs.append(dict(pair=pair, version=version, **run))
            print(pair, version, run["peak_kib"], "KiB", flush=True)

    peaks = {k: median(r["peak_kib"] for r in runs if r["version"] == k) for k in versions}
    report = dict(system=platform.system(), arch=platform.machine(), python=platform.python_version(),
                  requested_threads=1, grids=179, shape_zyx=SHAPE, step_zyx=STEP,
                  points=179*48**3, plan_sha256=PLAN, manifest_sha256=MANIFEST,
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  median_peak_kib=peaks, runs=runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
