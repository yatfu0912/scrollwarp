"""Replay the local parser failure and verify a real Zarr transfer for PHerc0841.

Use the cache from demo.py --fetch. Only holdout p0026 is sampled here.
No network requests, model training or changes to the Villa checkout.

    python examples/reproduce_3213.py --villa ../villa --cache local/data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType

COMMIT = "9ee16ebed686ee367225fb700c64758f603a9459"
PARSER = "vesuvius/src/vesuvius/data/affine.py"
PARSER_SHA = "1c983186f2669f5b6660a5d6aebafd0646af97d613a40d38aa35b648a80634d0"
FIT_SHA = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
LABELS_SHA = "94c2293dac458f276b6aca27c2bfbd9bd658acd148f8ab17e32b1a05cc0ddd07"


def probe(path, fit):
    """Run only the pinned local-file reader inside an isolated Python process."""
    parser_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    fit_hash = hashlib.sha256(fit.read_bytes()).hexdigest()
    if parser_hash != PARSER_SHA or fit_hash != FIT_SHA:
        raise ValueError("Parser or registration differs from the pinned input")

    stub = False
    try:
        reader = runpy.run_path(str(path))
    except ModuleNotFoundError as exc:
        if exc.name not in ("vc_reader", "vc_reader.reader"):
            raise

        def unavailable(*args, **kwargs):
            raise AssertionError("Local parsing should never invoke the remote ObjectStore")

        # The parser imports ObjectStore even for a local file. A fail-on-use
        # replacement is confined to this child when vc_reader is unavailable.
        remote = ModuleType("vc_reader.reader")
        remote.ObjectStore = unavailable
        sys.modules[remote.__name__] = remote
        stub = True
        reader = runpy.run_path(str(path))

    try:
        reader["read_transform_json"](fit)
    except ValueError as exc:
        if str(exc) != "Unsupported transform.json schema_version '1.3.0'; expected '1.0.0'":
            raise
        return dict(villa_commit=COMMIT, parser=PARSER, parser_sha256=parser_hash,
                    fit_sha256=fit_hash, unused_object_store_stub=stub,
                    error=f"ValueError: {exc}")
    raise AssertionError("Expected the pinned affine reader to reject schema 1.3.0")


def run(villa, cache):
    import numpy as np
    import zarr
    from paired import Pair, PublicCache, SIDE, STEP
    from scrollwarp import sample_labels
    from scrollwarp.__main__ import parser, transfer

    pair = Pair("PHerc0841", PublicCache(cache, fetch=False))
    before = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe",
         str(villa / PARSER), str(pair.transform_path)],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    report = json.loads(before.stdout)
    item, = (p for p in pair.patches if p["id"] == "p0026")
    origin = (np.floor((np.asarray(item["fine_zyx"]) - 1.5)/4 + .5).astype(int) - SIDE//2).tolist()
    shape = [SIDE]*3
    if origin != [48, 3225, 3476] or SIDE != 48 or STEP != (4, 4, 4):
        raise ValueError("Unexpected p0026 placement")

    # PublicArray checks the presence of every required chunk before the
    # ordinary Zarr CLI reader can interpret a missing file as a fill value.
    reference = sample_labels(pair.fixed, pair.t, origin, shape, step_zyx=STEP, method="dense")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "p0026.zarr"
        args = parser().parse_args([
            str(pair.transform_path), str(cache / pair.fixed.key), str(out),
            "--origin", *map(str, origin), "--shape", *map(str, shape), "--step", *map(str, STEP),
        ])
        meta = transfer(args)
        group = zarr.open_group(str(out), mode="r")
        labels, valid = group["labels"][:], group["valid"][:]
        if dict(group.attrs) != meta or meta["transform_sha256"] != FIT_SHA or not meta["deformed"]:
            raise AssertionError("Output provenance mismatch")
    np.testing.assert_array_equal(labels, reference.labels, strict=True)
    np.testing.assert_array_equal(valid, reference.valid, strict=True)
    digest = hashlib.sha256(labels.tobytes(order="C")).hexdigest()
    count = int(np.count_nonzero(labels))
    if digest != LABELS_SHA or count != 35859 or not valid.all():
        raise AssertionError("Unexpected p0026 labels or support")

    return dict(
        issue="https://github.com/ScrollPrize/villa/issues/3213",
        scope="Local parser and standalone preprocessing only. No training or upstream edits.",
        scroll=pair.name, patch=item["id"], moving_volume="20260319124803",
        fixed_volume="20250821151531", revision=2, source="surface-m7-L0-th0.2",
        origin_zyx=origin, shape_zyx=shape, step_zyx=list(STEP),
        before=report,
        after=dict(tool="scrollwarp", version=meta["scrollwarp"], error=None,
                   transform_sha256=meta["transform_sha256"], output="Zarr v2, labels and valid",
                   labels_dtype=str(labels.dtype), labels_sha256_c_order=digest,
                   voxels=int(labels.size), valid=int(valid.sum()), nonzero=count,
                   full_spline_evaluations=meta["full_spline_evaluations"],
                   mismatched_labels=int(np.count_nonzero(labels != reference.labels)),
                   mismatched_valid=int(np.count_nonzero(valid != reference.valid))),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--villa", type=Path, required=True, help=f"Villa checkout at {COMMIT}")
    ap.add_argument("--cache", type=Path, default=Path("local/data"))
    ap.add_argument("--out", type=Path, default=Path("local/issue3213.json"))
    args = ap.parse_args()
    text = json.dumps(run(args.villa, args.cache), indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if sys.argv[1:2] == ["--probe"]:
        print(json.dumps(probe(Path(sys.argv[2]), Path(sys.argv[3]))))
    else:
        main()
