"""Make a self-contained, offline comparison of transferred masks on real CT.

    python examples/demo.py --fetch
    python examples/demo.py --fetch --all

No data file is bundled. Uses anonymous reads from the official public bucket.
"""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from ct_check import chunk
from paired import PAIRS, SIDE, Pair, PublicArray, PublicCache


def pack(pair, ct, item):
    row, layers = pair.compare(item, verify=True)
    origin = np.array([row["z"], row["y"], row["x"]])
    data, start = chunk(ct, origin + SIDE//2)
    # Keep the small CT preview to one downloaded chunk. A hatched area
    # indicates unavailable CT. All three masks cover the full patch.
    grid = np.moveaxis(np.indices((SIDE,)*3), 0, -1) + origin - start
    covered = ((grid >= 0) & (grid < data.shape)).all(axis=-1)
    preview = np.zeros(covered.shape, np.uint8)
    preview[covered] = data[tuple(grid[covered].T)]
    meta = np.packbits(np.stack([x > 0 for x in layers]+[covered]), bitorder="little")
    row["bits"] = b64encode(meta.tobytes()).decode()
    row["ct"] = b64encode(preview.tobytes()).decode()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("local/data"))
    ap.add_argument("--out", type=Path, default=Path("local/viewer.html"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--all", action="store_true", help="first 12 holdouts of each of the three scan pairs")
    args = ap.parse_args()
    cache = PublicCache(args.cache, args.fetch)
    rows = []
    for name in PAIRS if args.all else ["PHerc0841"]:
        pair = Pair(name, cache)
        ct = PublicArray(cache, pair.ct_keys[0])
        for item in pair.patches[:12]:
            if args.all or item["id"] in ("p0026", "p0020"):
                rows.append(pack(pair, ct, item))
    tpl = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    body = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(tpl.replace("/* DATA */null", body), encoding="utf-8")
    print(f"{len(rows)} dense-checked windows · {len(cache.files)} objects · {args.out}")


if __name__ == "__main__":
    main()
