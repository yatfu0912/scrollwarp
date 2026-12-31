"""Check discrete addresses against unmodified upstream volreg on published r2 fits.

From a checkout of this project, with NumPy and SciPy installed:

    python examples/check_volreg.py --villa ../villa --source ../source --out ../reference \
        --fetch --extra --repeats 5

Reference commit: ScrollPrize/villa@9ee16ebed686ee367225fb700c64758f603a9459.
Only foundation/volume-registration/pipeline is needed from that checkout.
--fetch retrieves transform and holdout JSON only. Keep the JSON private.
Omit --extra for the 115 issue blocks alone. For a quick smoke test use --limit 2.
Set SCROLLWARP_NUMPY=1 to force the Python path on a system with the extension.
For native timing, build the extension in-place in this checkout using
SCROLLWARP_NATIVE=1 python setup.py build_ext --inplace and use --require-native.

The timed unit is one address grid, from integer origin and shape through int64
ZYX indices, excluding file IO, parsing, centre selection and label/CT reads.
The tangent control implements the issue author's published baseline (only on
unit grids), using volreg itself for centre and uncertain point evaluations.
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
from time import perf_counter
from urllib.error import URLError
from urllib.request import urlopen

# Set these before loading either implementation, including on macOS Accelerate.
for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy

from scrollwarp import transform

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
REFERENCE_SHA256 = "3c6360bd97f85e4ccf3504fc0880ceee9613056a32b4469ed85b880a4bc87b4b"
PAIRS = [
    ("PHerc0841", "20260319124803", "20250821151531"),
    ("PHerc0332", "20251211183505", "20231117143551"),
    ("PHerc0500P2", "20250526151718", "20250820143440"),
    ("PHerc0500P2", "20250528085330", "20250526151718"),
    ("PHercMANBp", "20260427100434", "20251216152116"),
    ("PHerc0814", "20260309142202", "20250804134230"),
    ("PHerc0343P", "20250521134555", "20260304131111"),
    ("PHerc0139", "20260102150214", "20250728140407"),
    ("PHerc0139", "20260413113053", "20260102150214"),
    ("PHerc1667", "20251217075048", "20231117161658"),
    ("PHerc1667", "20260323082859", "20251217075048"),
    ("PHercParis4", "20260608103018", "20260411134726"),
    ("PHerc0009B", "20250521125136", "20250820154339"),
]

# Fixed XYZ centres published in https://github.com/ScrollPrize/villa/issues/3213
COORDS = {
    13440: [(2176,5312),(1728,2368),(2048,2560),(2048,2240),(1920,1920),(2176,1984),
            (2112,1600),(2496,1984),(2368,1728),(2432,1408),(2816,1856),(2752,1536),
            (3392,4288),(3008,3840),(3200,3520),(3072,2816)],
    14784: [(2496,5760),(2240,5760),(2368,5504),(1408,4352),(1664,4288),(1152,4352),
            (1536,3008),(1600,3328),(1344,3264),(2752,1920),(1536,2176),(1792,2304),
            (2944,4096),(2688,4032),(3072,3648),(3264,3392)],
    16256: [(1280,5184),(1792,5056),(1536,5120),(1344,4480),(1088,3200),(960,4032),
            (2048,2560),(1344,2688),(1856,2816),(1728,1920),(1920,2240),(2560,2048),
            (3008,4480),(2880,3840),(2624,3520),(3328,2752)],
}
ISSUE = np.array([(x, y, z) for z, pairs in COORDS.items() for x, y in pairs], float)
UNIT = (1, 1, 1)


def inputs(source, pair, fetch):
    scroll, moving, fixed = pair
    prefix = f"{BUCKET}/{scroll}/transforms/{moving}-to-{fixed}-r2"
    docs, hashes = [], {}
    for suffix, endpoint in (("", "fit/transform.json"), ("_holdout", "holdout.json")):
        file = source / f"{scroll}_{moving}{suffix}.json"
        if fetch and not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(3):
                try:
                    with urlopen(f"{prefix}/{endpoint}", timeout=60) as response:
                        body = response.read()
                    break
                except URLError:
                    if attempt == 2:
                        raise
            json.loads(body)  # reject truncated data before caching
            file.write_bytes(body)
        raw = file.read_bytes()
        docs.append(json.loads(raw))
        hashes[endpoint] = hashlib.sha256(raw).hexdigest()
    doc, holdout = docs
    if not doc["fixed_volume"].startswith(fixed + "-") or doc["schema_version"] != "1.3.0":
        raise ValueError(f"wrong input for {pair}")
    # Holdouts use coarse/fine, not fixed/moving (volreg/scoring.py). Three
    # of these fits map the coarser scan to the finer fixed scan. Check the
    # direction against each observed correspondence, not only the volume IDs.
    matrix = np.asarray(doc["transformation_matrix"])
    coarse = np.array([p["centre_zyx"][::-1] for p in holdout["patches"]], float)
    fine = np.array([p["fine_zyx"][::-1] for p in holdout["patches"]], float)
    centres, other = (coarse, fine) if abs(np.linalg.det(matrix[:, :3])) < 1 else (fine, coarse)
    residual = other @ matrix[:, :3].T + matrix[:, 3] - centres
    if not np.median(np.linalg.norm(residual, axis=1)) < 10:
        raise ValueError(f"unexpected holdout direction for {pair}")
    return doc, centres, hashes


def grid_xyz(origin, shape, step):
    axes = [s * (np.arange(n) + o) + 0.5 * (s - 1) for o, n, s in zip(origin, shape, step)]
    return np.stack(np.meshgrid(*axes, indexing="ij")[::-1], -1).reshape(-1, 3)


def dense(ref, origin, shape, step, source_step):
    mapped = ref.apply(grid_xyz(origin, shape, step))
    # Index i corresponds to [i*s - 0.5, (i+1)*s - 0.5).
    idx = np.floor((mapped + 0.5) / source_step[::-1]).astype(np.int64)
    return idx[:, ::-1].reshape(*shape, 3)


def tangent_control(ref, origin, shape):
    """Reproduce #3213's linearization, including the pointwise remainder test."""
    center = (origin + (np.array(shape) - 1) / 2)[::-1]
    s = ref.spline
    delta = (center - s.centre) / s.scale - s.control
    dist = np.linalg.norm(delta, axis=1)
    regular = dist > 0
    unit = delta[regular] / dist[regular, None]
    gradient = ref.matrix[:, :3] + (s.affine[1:].T - s.weights[regular].T @ unit) / s.scale
    base = ref.apply(center[None])[0]
    # Use separable arrays to avoid an N x 3 point list for the linear control.
    z, y, x = np.ogrid[tuple(slice(n) for n in shape)]
    z, y, x = [i - (n - 1) / 2 for i, n in zip((z, y, x), shape)]
    radius2 = (x*x + y*y + z*z) / s.scale**2
    coef = (0.5 / dist[regular]) @ np.abs(s.weights[regular])
    idx = np.empty((*shape, 3), dtype=np.int64)
    uncertain = np.zeros(shape, bool)
    for j, (gx, gy, gz) in enumerate(gradient):
        pred = (base[j] + gx*x + gy*y) + gz*z
        bound = radius2 * coef[j]
        if not regular.all():
            bound += np.sqrt(radius2) * np.abs(s.weights[~regular, j]).sum()
        raw = np.floor(pred + 0.5)
        uncertain |= 0.5 - np.abs(pred - raw) <= bound + 1e-7
        idx[..., 2-j] = raw
    selected = np.unravel_index(np.flatnonzero(uncertain), shape)
    points = (np.column_stack(selected) + origin)[:, ::-1]
    exact = np.floor(ref.apply(points) + 0.5)[:, ::-1].astype(np.int64)
    previous = idx[selected]
    idx[selected] = exact
    return idx, previous, exact


def blocks(primary, reference, holdout, limit, extra):
    inv = reference.inverted()
    if primary:
        fixed_xyz = np.concatenate((ISSUE, holdout))
        if len(fixed_xyz) != 115:
            raise ValueError("expected the 48 + 67 issue centres")
        for i, point in enumerate(inv.apply(fixed_xyz[:limit])):
            origin = np.floor(point[::-1] + 0.5).astype(int) - (16, 32, 32)
            yield "issue", i, False, origin, (32, 64, 64), UNIT, UNIT
    if extra:
        # Distinct shape and step on each axis to expose XYZ/ZYX mistakes.
        layouts = [(UNIT, UNIT), ((4, 4, 4), UNIT), ((1, 2, 4), (4, 2, 1))]
        for i in [0, len(holdout) // 2, len(holdout) - 1][:limit]:
            for reverse in [False, True]:
                p = holdout[i] if reverse else inv.apply(holdout[i:i + 1])[0]
                for step, src in layouts:
                    origin = np.floor((p[::-1] + 0.5) / step).astype(int) - (8, 12, 16)
                    yield "extra", i, reverse, origin, (17, 25, 33), step, src


def measure(ref, candidate, block, repeats, swap, method):
    suite, index, reverse, origin, shape, step, src = block
    if reverse:
        ref, candidate = ref.inverted(), candidate.inverted()
    methods = {
        "volreg": lambda: dense(ref, origin, shape, step, src),
        "fast": lambda: candidate.indices(origin, shape, step_zyx=step, source_step_zyx=src,
                                           method=method),
    }
    if suite == "issue":
        methods["tangent"] = lambda: tangent_control(ref, origin, shape)
    timing = {name: [] for name in methods}
    order = list(methods)
    for run in range(repeats):
        result = {}
        offset = (run + swap) % len(order)
        for name in order[offset:] + order[:offset]:
            start = perf_counter()
            output = methods[name]()
            dt = perf_counter() - start
            timing[name].append(dt * 1000)
            result[name] = output
        truth, (fast, count) = result["volreg"], result["fast"]
        if fast.dtype != np.int64 or fast.shape != truth.shape:
            raise AssertionError((fast.shape, fast.dtype, truth.shape))
        misses = int(np.any(fast != truth, axis=-1).sum())
        if misses:
            raise AssertionError((block, "fast disagrees with volreg", misses))
        if suite == "issue":
            corrected, previous, exact = result["tangent"]
            residual = int(np.any(corrected != truth, axis=-1).sum())
            if residual:
                raise AssertionError((block, "guarded tangent disagrees", residual))
    points = grid_xyz(origin, shape, step)
    affine = points @ ref.matrix[:, :3].T + ref.matrix[:, 3]
    affine_idx = np.floor((affine + 0.5) / src[::-1])
    dropped = np.any(affine_idx[:, ::-1] != truth.reshape(-1, 3), axis=1)
    row = dict(suite=suite, center_id=index, reverse=int(reverse), step="x".join(map(str, step)),
               source_step="x".join(map(str, src)), points=int(np.prod(shape)),
               affine_mismatches=int(dropped.sum()), fast_mismatches=misses, fast_fallbacks=int(count),
               raw_tangent_mismatches=None, tangent_mismatches=None, tangent_fallbacks=None,
               tangent_ms=None)
    if suite == "issue":
        # All unflagged indices matched truth. Only replaced rows can differ.
        row.update(raw_tangent_mismatches=int(np.any(previous != exact, axis=1).sum()),
                   tangent_mismatches=residual, tangent_fallbacks=len(previous))
    return {**row, **{name + "_ms": float(np.median(vals)) for name, vals in timing.items()}}


def summary(rows):
    def stats(seq):
        return dict(min=float(np.min(seq)), p50=float(np.median(seq)), max=float(np.max(seq)))
    counts = ("points", "affine_mismatches", "fast_mismatches", "fast_fallbacks",
              "raw_tangent_mismatches", "tangent_mismatches", "tangent_fallbacks")
    totals = {k: sum(r[k] for r in rows) for k in counts if rows[0][k] is not None}
    times = {}
    for method in ("volreg", "fast", "tangent"):
        key = method + "_ms"
        if rows[0][key] is not None:
            times[method] = np.array([r[key] for r in rows])
            totals[key] = dict(total=float(times[method].sum()), **stats(times[method]))
    for baseline in ("volreg", "tangent"):
        if baseline in times:
            totals["fast_vs_" + baseline] = stats(times[baseline] / times["fast"])
    return {"blocks": len(rows), **totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("villa", "source", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--extra", action="store_true", help="also check 13 fits, both ways, three scales")
    parser.add_argument("--fetch", action="store_true", help="download missing input JSON from S3")
    parser.add_argument("--limit", type=int, help="maximum centers per group")
    parser.add_argument("--repeats", type=int, default=1, help="take the median per block")
    parser.add_argument("--method", default="fast", help="Transform.indices method to compare")
    parser.add_argument("--require-native", action="store_true", help="fail on a missing extension")
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--limit and --repeats must be positive")
    if args.require_native and (getattr(transform, "_native_grid", None) is None
                                or args.method != "fast"):
        parser.error("--require-native needs a loaded native extension and --method fast")
    sys.path.insert(0, str(args.villa / "foundation/volume-registration/pipeline"))
    from volreg.cores import deformable
    digest = hashlib.sha256(Path(deformable.__file__).read_bytes()).hexdigest()
    if digest != REFERENCE_SHA256:
        raise ValueError("volreg/deformable.py differs from the pinned upstream commit")
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  system=platform.system(), arch=platform.machine(), requested_threads=1,
                  native_loaded=getattr(transform, "_native_grid", None) is not None,
                  forced_numpy=os.getenv("SCROLLWARP_NUMPY") == "1",
                  repeats=args.repeats, method=args.method, volreg_sha256=digest, fits={},
                  transform_sha256=hashlib.sha256(Path(transform.__file__).read_bytes()).hexdigest())
    if report["native_loaded"]:
        cpp = Path(transform.__file__).with_name("grid.cpp")
        if cpp.is_file():
            report["grid_cpp_sha256"] = hashlib.sha256(cpp.read_bytes()).hexdigest()
    rows = []
    for pair in PAIRS if args.extra else PAIRS[:1]:
        doc, holdout, hashes = inputs(args.source, pair, args.fetch)
        ref = deformable.correction_from_json(doc["transformation_matrix"], doc["deformation"])
        candidate = transform.Transform.from_dict(doc)
        name = "_".join(pair[:2])
        error = []
        for a, b in [(ref, candidate), (ref.inverted(), candidate.inverted())]:
            sample = np.vstack((a.spline.points, a.spline.centre))
            error.append(float(np.abs(a.apply(sample) - b.apply(sample)).max()))
        if max(error) > 1e-8:
            raise AssertionError((name, "pointwise disagreement", error))
        report["fits"][name] = dict(hashes=hashes, controls=len(ref.spline.control),
                                    fwd_max_abs_vox=error[0], inv_max_abs_vox=error[1])
        primary = pair == PAIRS[0]
        cases = list(blocks(primary, ref, holdout, args.limit, args.extra))
        measure(ref, candidate, cases[0], 1, 0, args.method)  # untimed warmup
        for block in cases:
            row = measure(ref, candidate, block, args.repeats, len(rows), args.method)
            rows.append({"fit": name, **row})
        print(name, len(cases), "blocks passed", flush=True)
    for suite in ("issue", "extra"):
        group = [r for r in rows if r["suite"] == suite]
        if group:
            report[suite] = summary(group)
            print(suite, json.dumps(report[suite], indent=2), flush=True)
    if len([r for r in rows if r["suite"] == "issue"]) == 115:
        issue = report["issue"]
        if (issue["raw_tangent_mismatches"], issue["tangent_fallbacks"]) != (680, 49948):
            raise AssertionError("tangent control differs from the published issue")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "blocks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
