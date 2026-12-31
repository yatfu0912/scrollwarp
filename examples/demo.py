"""Make a self-contained, offline comparison of transferred masks on real CT.

    python examples/demo.py --fetch
    python examples/demo.py --fetch --refine
    python examples/demo.py --fetch --all --refine

No data file is bundled. Uses anonymous reads from the official public bucket.
"""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from ct_check import chunk
from fetch import prepare
from paired import PAIRS, SIDE, Pair, PublicArray, PublicCache
from refinement import local_comparison


def pack(pair, ct, item, source_ct=None):
    row, layers = pair.compare(item, verify=True)
    origin = np.array([row["z"], row["y"], row["x"]])
    data, start = chunk(ct, origin + SIDE//2)
    # Keep the preview to one downloaded chunk. Hatching marks unavailable
    # target CT. Every transferred mask is sampled over the entire patch.
    grid = np.moveaxis(np.indices((SIDE,)*3), 0, -1) + origin - start
    covered = ((grid >= 0) & (grid < data.shape)).all(axis=-1)
    preview = np.zeros(covered.shape, np.uint8)
    preview[covered] = data[tuple(grid[covered].T)]
    if source_ct is not None:
        info, adjusted = local_comparison(pair, (ct, source_ct), origin, layers[0], layers[2])
        row.update({k: v for k, v in info.items() if not k.startswith("unguarded")})
        layers = (*layers, adjusted)
    meta = np.packbits(np.stack([x > 0 for x in layers]+[covered]), bitorder="little")
    row["bits"] = b64encode(meta.tobytes()).decode()
    row["ct"] = b64encode(preview.tobytes()).decode()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("local/data"))
    ap.add_argument("--out", type=Path, default=Path("local/viewer.html"))
    ap.add_argument("--fetch", action="store_true", help="fetch missing inputs after checking local files")
    ap.add_argument("--all", action="store_true", help="first 12 holdouts of each of the three scan pairs")
    ap.add_argument("--refine", action="store_true", help="include the CT-only adjustment")
    ap.add_argument("--study", action="store_true", help="all 179 entries with CT adjustment")
    ap.add_argument("--zh", action="store_true", help="open the offline viewer in Traditional Chinese")
    args = ap.parse_args()
    refined = args.refine or args.study
    many = args.all or args.study
    group = ("adjust-pilot" if many else "adjust-demo") if refined else ("viewer" if many else "demo")
    prepare(args.cache, "adjust" if args.study else group, workers=4, verify_only=not args.fetch)
    cache = PublicCache(args.cache, fetch=False)
    rows = []
    for name in PAIRS if many else ["PHerc0841"]:
        pair = Pair(name, cache)
        ct = PublicArray(cache, pair.ct_keys[0])
        other = PublicArray(cache, pair.ct_keys[1]) if refined else None
        for i, item in enumerate(pair.patches if args.study else pair.patches[:12]):
            if many or item["id"] in ("p0026", "p0020"):
                entry = pack(pair, ct, item, other)
                entry["split"] = "pilot" if i < 12 else "evaluation"
                rows.append(entry)
    tpl = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    body = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    if args.zh:
        tpl = tpl.replace("/* ZH */false", "true")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tpl.replace("/* DATA */null", body), encoding="utf-8")
    print(f"{len(rows)} dense-checked windows · {len(cache.files)} objects · {args.out}")


if __name__ == "__main__":
    main()
