"""Evaluate the optional CT adjustment on all top-level entries or a subset.

    python examples/fetch.py --set adjust
    python examples/refinement.py --out local/adjust
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from paired import PAIRS, Pair, PublicArray, PublicCache, SIDE, STEP
from scrollwarp import ct_crops, refine_ct, sample_labels


def local_comparison(pair, cts, origin, target, baseline, *, verify=True):
    """CT only for shift estimation. Target mask enters solely when scoring."""
    shape = (SIDE,) * 3
    (a, a0), (b, b0) = ct_crops(pair.t, origin, shape, *cts, step_zyx=STEP)
    fit = refine_ct(pair.t, origin, shape, a, b, target_origin_zyx=a0,
                    source_origin_zyx=b0, step_zyx=STEP)

    def read(t):
        p = sample_labels(pair.fixed, t, origin, shape, step_zyx=STEP)
        if verify:
            full = sample_labels(pair.fixed, t, origin, shape, step_zyx=STEP, method="dense")
            np.testing.assert_array_equal(p.labels, full.labels)
            np.testing.assert_array_equal(p.valid, full.valid)
        if not p.valid.all() or not np.isin(p.labels, (0, 255)).all():
            raise ValueError("Expected complete binary m7 labels")
        return p.labels

    adjusted = read(fit.mapping) if fit.accepted else baseline
    stats = dict(status=fit.status, accepted=fit.accepted, fit_count=fit.fit_count,
                 check_count=fit.check_count, fit_before=fit.fit_before, fit_after=fit.fit_after,
                 check_before=fit.check_before, check_after=fit.check_after,
                 proposed_z=fit.proposal_zyx[0], proposed_y=fit.proposal_zyx[1],
                 proposed_x=fit.proposal_zyx[2])
    # Negative control: use every available candidate, including rejected
    # ones. This is a diagnostic only. The unguarded map is never exported.
    unguarded = adjusted
    if verify and not fit.accepted and any(fit.proposal_zyx):
        matrix = pair.t.matrix.copy()
        matrix[:, 3] += fit.proposal_zyx[::-1]  # source CT and labels at L0
        unguarded = read(replace(pair.t, matrix=matrix, _reverse=None))
    for name, values in [("adjusted", adjusted), ("unguarded", unguarded)]:
        if not verify and name == "unguarded":
            continue
        positive = int(np.count_nonzero(values))
        both = int(np.count_nonzero(values & target))
        total = positive + int(np.count_nonzero(target))
        if not total:
            raise ValueError("Dice undefined on empty masks")
        stats.update({name+"_count": positive, name+"_intersection": both,
                      name+"_dice": 2*both/total,
                      name+"_changed": int(np.count_nonzero(values != baseline))})
    return stats, adjusted


def summary(rows):
    result = dict(windows=len(rows), applied=sum(r["accepted"] for r in rows),
                  status=dict(sorted(Counter(r["status"] for r in rows).items())))
    if not rows:
        return result
    for method in ("affine", "spline", "unguarded", "adjusted"):
        scores = np.array([r[method+"_dice"] for r in rows])
        delta = scores - [r["spline_dice"] for r in rows]
        result[method] = dict(mean=float(scores.mean()), mean_change=float(delta.mean()),
            median_change=float(np.median(delta)), improved=int((delta > 0).sum()),
            tied=int((delta == 0).sum()), worse=int((delta < 0).sum()),
            worst=float(delta.min()), best=float(delta.max()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("local/data"))
    parser.add_argument("--out", type=Path, default=Path("local/adjust"))
    parser.add_argument("--subset", choices=("demo", "pilot", "all"), default="all")
    args = parser.parse_args()
    cache = PublicCache(args.cache, fetch=False)
    rows = []
    for name in PAIRS if args.subset != "demo" else ["PHerc0841"]:
        pair = Pair(name, cache)
        cts = [PublicArray(cache, key) for key in pair.ct_keys]
        for i, item in enumerate(pair.patches):
            if args.subset == "demo" and item["id"] not in ("p0020", "p0026"):
                continue
            if args.subset == "pilot" and i >= 12:
                continue
            row, (target, _, spline) = pair.compare(item, verify=True)
            origin = tuple(row[k] for k in "zyx")
            info, _ = local_comparison(pair, cts, origin, target, spline)
            row.update(split="pilot" if i < 12 else "evaluation", **info)
            rows.append(row)
        print(name, "done", flush=True)
    report = {s: summary([r for r in rows if r["split"] == s]) for s in ("pilot", "evaluation")}
    report.update(all=summary(rows), lines_up=summary([r for r in rows if r["lines_up"]]))
    for paper in PAIRS:
        report[paper] = summary([r for r in rows if r["scroll"] == paper and r["split"] == "evaluation"])
    root = Path(__file__).resolve().parents[1]
    report["source_sha256"] = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__).resolve(), root / "scrollwarp/refine.py")}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, doc in [("summary", report), ("inputs", cache.manifest())]:
        (args.out / (name+".json")).write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
