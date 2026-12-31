"""Compare target caching across four epochs on verified, native CP26 windows.

No peer code is imported. Run with --verify-only to skip all clocked trials.
The CPU example tests repeated work and numerical parity, not model accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import zarr

from repeat_inputs import verified_inputs
from scrollwarp import transform
from scrollwarp.cache import CachedTargets

SEED = 3213
MODES = {
    "uncached": None,
    "unpacked_256k": dict(max_bytes=256 * 1024, packed=False),
    "packed_256k": dict(max_bytes=256 * 1024, packed=True),
    "unpacked_2m": dict(max_bytes=2 * 1024**2, packed=False),
}
# Each mode occupies each position once and immediately precedes every other mode once.
ORDERS = [[list(MODES)[(i + j) % 4] for i in (0, 1, 3, 2)] for j in range(4)]


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().contiguous().numpy()
        h.update(f"{array.dtype}:{array.shape}:".encode())
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def batch_record(batch, origin):
    image, target, known, valid, position = fields = [
        batch[k] for k in ("image", "target", "known", "valid", "origin_zyx")]
    if tuple(position[0].tolist()) != origin or not valid.all():
        raise AssertionError("Window order or bounds changed")
    if not torch.equal(known, image[:, 0] != 0) or not torch.equal(known, target != -100):
        raise AssertionError("Mask differs from binary supervision on positive CT")
    return dict(batch_sha256=digest(fields), ignored=int((~known).sum()),
                positive=int((target == 1).sum()))


def loader(dataset, order):
    return DataLoader(dataset, sampler=order, batch_size=1, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))


def check_cache(view, mode, indices):
    # These binary windows have all-true pre-CT masks. They store just class indices.
    if mode == "uncached":
        return None
    info = view.cache_info()._asdict()
    size = 64**3 // (8 if MODES[mode]["packed"] else 1)
    budget = MODES[mode]["max_bytes"]
    capacity = budget // size  # either 1 entry or all 8
    hits = (sum(a == b for a, b in zip(indices, indices[1:])) if capacity == 1
            else len(indices) - len(set(indices)))
    entries = min(capacity, len(set(indices)))
    misses = len(indices) - hits
    expected = dict(hits=hits, misses=misses, evictions=misses-entries, entries=entries,
                    payload_bytes=entries*size, max_bytes=budget)
    if info != expected:
        raise AssertionError((mode, info, expected))
    return info


def run(train, holdout, schedule, mode, *, timed=False):
    view = train if mode == "uncached" else CachedTargets(train, **MODES[mode])
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv3d(4, 2, 1))
    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    initial = digest(model.parameters())
    steps, batches, validation, counters, seconds, indices = [], [], [], [], [], []
    for order in schedule:
        iterator = iter(loader(view, order))
        elapsed = 0
        for index in order:
            if timed:
                start = perf_counter_ns()
            batch = next(iterator)
            opt.zero_grad(set_to_none=True)
            logits = model(batch["image"] / 255.)
            if not timed:
                logits.retain_grad()
            loss = nn.functional.cross_entropy(logits, batch["target"], ignore_index=-100)
            loss.backward()
            opt.step()
            if timed:
                elapsed += perf_counter_ns() - start
            else:
                batches.append(batch_record(batch, train.origins[index]))
                if torch.count_nonzero(logits.grad.masked_select(~batch["known"][:, None])):
                    raise AssertionError("Ignored output had a nonzero loss gradient")
            if not torch.isfinite(loss):
                raise AssertionError("Nonfinite training loss")
            steps.append(dict(loss=loss.item(), model_sha256=digest(model.parameters()),
                              momentum_sha256=digest(opt.state[p]["momentum_buffer"]
                                                     for p in model.parameters())))
        indices.extend(order)
        counters.append(check_cache(view, mode, indices))
        seconds.append(elapsed / 1e9)

    if not timed:
        if initial == steps[-1]["model_sha256"] or not sum(b["ignored"] for b in batches):
            raise AssertionError("Missing optimizer update or ignore control")
        model.eval()
        with torch.no_grad():
            for index, batch in enumerate(loader(holdout, range(len(holdout)))):
                logits = model(batch["image"] / 255.)
                loss = nn.functional.cross_entropy(logits, batch["target"], ignore_index=-100)
                validation.append(dict(loss=loss.item(), **batch_record(batch, holdout.origins[index])))
        if len(validation) != 10 or not all(np.isfinite(v["loss"]) for v in validation):
            raise AssertionError("Missing or nonfinite holdout loss")
    parity = dict(initial_model_sha256=initial, steps=steps)
    return parity, dict(batches=batches, holdout=validation), counters, seconds


def experiment(train, holdout, schedule, verify_only):
    cache_by_epoch = {}
    for mode in MODES:
        parity, checks, counters, _ = run(train, holdout, schedule, mode)
        if mode == "uncached":
            reference, verified = parity, checks
        elif parity != reference or checks != verified:
            raise AssertionError(f"{mode} differs from uncached training or validation")
        cache_by_epoch[mode] = counters
    result = dict(epoch_indices=schedule, cache_by_epoch=cache_by_epoch, **reference, **verified)
    if verify_only:
        return result

    times = {mode: [] for mode in MODES}
    for order in ORDERS:
        for mode in order:
            parity, _, counters, seconds = run(train, holdout, schedule, mode, timed=True)
            if parity != reference or counters != cache_by_epoch[mode]:
                raise AssertionError(f"{mode} timed trajectory or cache counters changed")
            times[mode].append(seconds)
    totals = {mode: list(map(sum, epochs)) for mode, epochs in times.items()}
    ratios = {mode: [a / b for a, b in zip(totals["uncached"], values)]
              for mode, values in totals.items()}
    result["timing"] = dict(orders=ORDERS, epoch_seconds=times,
                             median_total_seconds={k: median(v) for k, v in totals.items()},
                             uncached_over_mode=ratios,
                             median_paired_speedup={k: median(v) for k, v in ratios.items()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True, help="Pinned CP26 ZIP, metadata only")
    p.add_argument("--cache", type=Path, default=Path("local/data"))
    p.add_argument("--fetch", action="store_true", help="Fetch missing public inputs")
    p.add_argument("--out", type=Path, default=Path("local/repeat.json"))
    p.add_argument("--require-native", action="store_true")
    p.add_argument("--verify-only", action="store_true", help="Skip timing trials")
    args = p.parse_args()
    native = transform._native_grid is not None
    if args.require_native and not native:
        p.error("Native loop unavailable or disabled")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, holdout, inputs = verified_inputs(args.archive, args.cache, args.fetch)
    if (len(train), len(holdout)) != (8, 10):
        raise AssertionError("Expected 8 training and 10 holdout windows")
    rng = np.random.default_rng(SEED)
    schedules = dict(ordered=[list(range(8)) for _ in range(4)],
                     shuffled=[rng.permutation(8).tolist() for _ in range(4)])
    report = dict(
        scope="CP26 windows with transferred m7 predictions. Optimizer parity, no accuracy claim.",
        python=platform.python_version(), system=platform.system(), arch=platform.machine(),
        numpy=np.__version__, torch=str(torch.__version__), zarr=zarr.__version__, native_loaded=native,
        seed=SEED, torch_threads=torch.get_num_threads(), batch_size=1, workers=0,
        inputs=inputs, configurations=MODES, verify_only=args.verify_only,
        protocol="Fresh model and target cache per run. Read CT on every step. "
                 "Cache budgets count retained payload only. Counter snapshots are cumulative. "
                 "Each untimed run checks batches, ignored logit gradients and final holdout losses. "
                 "All runs check per-step losses and model and momentum hashes against uncached. "
                 "Epoch seconds sum next(batch) through SGD, excluding setup, checks and validation. "
                 "Ratios pair four-epoch totals within each balanced round.",
        schedules={},
    )
    counts = {split: [(w["zero_ct"], w["foreground"] - w["zero_ct_foreground"])
                      for w in inputs["windows"] if w["split"] == split]
              for split in ("train", "holdout")}
    for name, order in schedules.items():
        result = experiment(train, holdout, order, args.verify_only)
        expected = [counts["train"][i] for epoch in order for i in epoch] + counts["holdout"]
        observed = [(r["ignored"], r["positive"]) for r in result["batches"] + result["holdout"]]
        if observed != expected:
            raise AssertionError("Training or holdout supervision differs from verified inputs")
        report["schedules"][name] = result
        print(f"{name}: all four configurations matched", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
