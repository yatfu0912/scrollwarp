"""Compare CT edge alignment at the discrete addresses used for label transfer.

Each patch uses one public 128³ chunk per scan. Support is the intersection of
both methods, with masked or border voxels removed. Never download full scans.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter, gaussian_gradient_magnitude

from paired import Pair, PublicArray, PublicCache, PAIRS, SIDE, STEP, reviewed


def chunk(src, centre):
    if tuple(src.chunks) != (128, 128, 128):
        raise ValueError("Unexpected CT chunk size")
    start = np.floor((np.asarray(centre) + .5) / 128).astype(int) * 128
    box = tuple(slice(int(i), min(int(i)+128, n)) for i, n in zip(start, src.shape))
    return src[box], start


def edges(data, idx):
    # Only score where the centre, its neighbourhood and the single-chunk
    # read are valid. Never clip a point onto the edge and score it there.
    lo = (idx >= 0).all(axis=-1)
    hi = (idx < data.shape).all(axis=-1)
    ok = lo & hi
    safe = tuple(idx[ok].T)
    grad = gaussian_gradient_magnitude(data.astype(np.float32), sigma=.9, radius=4)
    interior = minimum_filter(data, size=9, mode="constant", cval=0) > 0
    out = np.zeros(ok.shape, dtype=np.float64)
    out[ok] = grad[safe]
    ok[ok] = interior[safe]
    return out, ok


def compare(pair, cts, item):
    centre = (np.array(item["fine_zyx"]) - 1.5) / 4
    moving, m0 = chunk(cts[0], centre)
    fixed, f0 = chunk(cts[1], item["centre_zyx"])
    origin = np.floor(centre+.5).astype(int) - SIDE//2
    dims = (SIDE,) * 3
    local = np.moveaxis(np.indices(dims), 0, -1) + origin - m0
    target, mask = edges(moving, local)
    candidates = []
    for t in (pair.t.affine_only(), pair.t):
        indices = t.indices(origin, dims, step_zyx=STEP)[0]
        image, good = edges(fixed, indices - f0)
        mask &= good
        candidates.append(image)
    n = int(mask.sum())
    row = dict(scroll=pair.name, patch=item["id"], lines_up=reviewed(item), common=n,
               affine_corr=None, spline_corr=None)
    if n >= 1000:
        xyz = np.stack([im[mask] for im in [target, *candidates]])
        if np.all(xyz.std(axis=1) > 0):
            row["affine_corr"], row["spline_corr"] = np.corrcoef(xyz)[0, 1:].tolist()
    return row


def summary(rows):
    valid = [r for r in rows if r["affine_corr"] is not None]
    result = dict(windows=len(rows), paired=len(valid))
    if valid:
        a, b = np.array([[r["affine_corr"], r["spline_corr"]] for r in valid]).T
        result.update(median_affine=float(np.median(a)), median_spline=float(np.median(b)),
                      mean_affine=float(a.mean()), mean_spline=float(b.mean()),
                      median_change=float(np.median(b-a)), improved=int((b>a).sum()),
                      tied=int((b==a).sum()), worse=int((b<a).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("local/data"))
    parser.add_argument("--out", type=Path, default=Path("local/ct"))
    parser.add_argument("--limit", type=int, default=12, help="first N holdouts per pair")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    cache = PublicCache(args.cache, args.fetch)
    rows = []
    info = {}
    for name in PAIRS:
        pair = Pair(name, cache)
        cts = [PublicArray(cache, k) for k in pair.ct_keys]
        part = [compare(pair, cts, item) for item in pair.patches[:args.limit]]
        info[name] = summary(part)
        rows.extend(part)
    info["all"] = summary(rows)
    info["lines_up"] = summary([row for row in rows if row["lines_up"]])
    print(json.dumps(info, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"ct.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out/"ct.json").write_text(json.dumps(info, indent=2)+"\n")
    (args.out/"ct_inputs.json").write_text(json.dumps(cache.manifest(), indent=2)+"\n")


if __name__ == "__main__":
    main()
