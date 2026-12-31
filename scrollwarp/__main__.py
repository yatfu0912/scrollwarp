"""Write a bounded region of transferred labels and an in-bounds mask."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import zarr

from . import Transform, __version__, ct_crops, refine_ct, sample_labels
from .strict import StrictZarr
from .sample import _triple, tiles


def parser():
    p = argparse.ArgumentParser(
        description="Transfer discrete labels between two registered CT scans. All array arguments are Z Y X."
    )
    p.add_argument("transform", type=Path, help="volreg transform.json, moving to fixed")
    p.add_argument("source", type=Path, help="local Zarr array (e.g. labels.zarr/0) or 3-D .npy")
    p.add_argument("output", type=Path, help="new Zarr group containing labels and valid")
    p.add_argument("--origin", required=True, nargs=3, type=int, help="first output index in the target grid")
    p.add_argument("--shape", required=True, nargs=3, type=int, help="size of the output box")
    p.add_argument("--source-origin", nargs=3, type=int, default=[0, 0, 0],
                   help="position of a cropped input on its full grid")
    p.add_argument("--step", nargs=3, type=int, default=[1, 1, 1],
                   help="target block-reduction factors, e.g. 4 4 4 at level 2")
    p.add_argument("--source-step", nargs=3, type=int, default=[1, 1, 1],
                   help="input block-reduction factors")
    p.add_argument("--reverse", action="store_true", help="sample moving labels onto fixed instead")
    p.add_argument("--fill", type=int, default=0, help="label value outside the source grid")
    p.add_argument("--tile", type=int, default=48, help="tile edge, 1 to 128 voxels")
    p.add_argument("--dense", action="store_true", help="evaluate all spline terms at every point")
    p.add_argument("--strict", action="store_true",
                   help="require files for every chunk touched by local Zarr v2 label reads")
    p.add_argument("--refine-ct", type=Path, nargs=2, metavar=("TARGET_CT", "SOURCE_CT"),
                   help="try a local adjustment on one patch using two global Zarr v2 CT levels "
                        "with comparable voxel sizes (target first, label frame second)")
    return p


def transfer(args):
    dest = args.output.resolve()
    if dest.exists() or args.output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    if any(path.resolve() in dest.parents for path in [args.source, *(args.refine_ct or [])]):
        raise ValueError("Output must be outside all input arrays")
    shape = _triple(args.shape, "shape", positive=True)
    _triple(args.step, "step", positive=True)
    _triple(args.source_step, "source step", positive=True)
    if not 1 <= args.tile <= 128:
        raise ValueError("tile edge must be between 1 and 128")
    raw = args.transform.read_bytes()
    mapping = Transform.from_dict(json.loads(raw))
    if args.reverse:
        mapping = mapping.inverted()
    refinement = None
    if args.refine_ct:
        if max(shape) > 128:
            raise ValueError("CT refinement is limited to one patch of at most 128 per axis")
        levels = dict(step_zyx=args.step, source_step_zyx=args.source_step)
        (a, a0), (b, b0) = ct_crops(mapping, args.origin, shape,
                                    *(StrictZarr(path) for path in args.refine_ct), **levels)
        fit = refine_ct(mapping, args.origin, shape, a, b, target_origin_zyx=a0,
                        source_origin_zyx=b0, **levels)
        mapping = fit.mapping
        refinement = dict(
            status=fit.status, applied=fit.accepted, proposal_zyx=list(fit.proposal_zyx),
            shift_source_cells_zyx=list(fit.shift_zyx),
            fit_count=fit.fit_count, check_count=fit.check_count,
            fit_before=fit.fit_before, fit_after=fit.fit_after,
            check_before=fit.check_before, check_after=fit.check_after,
        )
        for key, crop, start in (("target", a, a0), ("source", b, b0)):
            refinement[key] = dict(origin_zyx=list(start), shape_zyx=list(crop.shape),
                                   dtype=crop.dtype.str,
                                   sha256=hashlib.sha256(crop.tobytes()).hexdigest())
    if args.strict:
        source = StrictZarr(args.source)
    elif args.source.suffix == ".npy":
        source = np.load(args.source, mmap_mode="r", allow_pickle=False)
    else:
        source = zarr.open_array(str(args.source), mode="r")
    if len(source.shape) != 3 or np.dtype(source.dtype).kind not in "bui":
        raise ValueError("Expected a 3-D array of integer or Boolean labels")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A failed read should never leave a seemingly complete training target.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".scrollwarp-") as tmp:
        staging = Path(tmp) / "result"
        group = zarr.open_group(str(staging), mode="w", zarr_format=2)
        chunks = tuple(min(n, args.tile) for n in shape)
        y = group.create_array("labels", shape=shape, chunks=chunks, dtype=source.dtype)
        valid = group.create_array("valid", shape=shape, chunks=chunks, dtype=bool)
        n_full = n_valid = 0
        for box in tiles(shape, args.tile):
            pos = tuple(x + s.start for x, s in zip(args.origin, box))
            extent = tuple(s.stop - s.start for s in box)
            patch = sample_labels(
                source, mapping, pos, extent, step_zyx=args.step,
                source_step_zyx=args.source_step, source_origin_zyx=args.source_origin,
                fill=args.fill, method="dense" if args.dense else "fast", tile=args.tile,
            )
            y[box] = patch.labels
            valid[box] = patch.valid
            n_full += patch.n_full
            n_valid += int(patch.valid.sum())
        meta = dict(
            scrollwarp=__version__, transform_sha256=hashlib.sha256(raw).hexdigest(),
            fixed_volume=mapping.fixed_volume, deformed=mapping.deformed,
            labels_from="moving" if args.reverse else "fixed",
            labels_to="fixed" if args.reverse else "moving",
            origin_zyx=args.origin, shape_zyx=args.shape, step_zyx=args.step,
            source_origin_zyx=args.source_origin, source_step_zyx=args.source_step,
            source_shape_zyx=list(source.shape), fill=args.fill, in_bounds=n_valid,
            full_spline_evaluations=n_full, method="dense" if args.dense else "fast",
        )
        if args.strict:
            meta["strict_source_chunks"] = True
        if refinement is not None:
            meta["ct_refinement"] = refinement
        group.attrs.update(meta)
        if dest.exists():
            raise FileExistsError(f"Output appeared during processing: {dest}")
        staging.rename(dest)
    return meta


def main():
    p = parser()
    args = p.parse_args()
    try:
        print(json.dumps(transfer(args), indent=2))
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
