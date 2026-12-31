"""Run a paired CPU optimizer check on real CT and transferred m7 predictions.

    python examples/fetch.py --set demo
    python examples/train_smoke.py
    python examples/fetch.py --set viewer
    python examples/train_smoke.py --all --repeats 5

Only local, hash-verified inputs. No model, scan or target data are saved.
This checks parity within the run, not model quality or generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
import zarr

from fetch import prepare, RESULTS, SETS
from paired import PAIRS, STEP, Pair, PublicCache, reviewed
from scrollwarp import transform
from scrollwarp.strict import StrictZarr
from scrollwarp.training import RegisteredDataset

SEED = 3213
SIDE = 32
METHODS = ("dense", "fast")


def build(cache, full, workers):
    """Use all positive-review centres with the full crop in one available CT chunk."""
    groups = {m: [] for m in METHODS}
    windows = []
    for name in PAIRS if full else ("PHerc0841",):
        pair = Pair(name, cache)
        fixed_name = pair.ct_keys[1].split("/")[-2]
        image = StrictZarr(cache.path / pair.ct_keys[0])
        source = StrictZarr(cache.path / pair.fixed.key)
        starts = []
        for item in pair.patches[:12]:
            if not full and item["id"] not in ("p0020", "p0026"):
                continue
            start = np.floor((np.asarray(item["fine_zyx"]) + .5)/4).astype(int) - SIDE//2
            if not reviewed(item) or np.any(start % image.chunks + SIDE > image.chunks):
                continue
            starts.append(start.tolist())
            windows.append(dict(scroll=name, patch=item["id"], origin_zyx=starts[-1]))
        for m in METHODS:
            groups[m].append(RegisteredDataset(
                image, source, pair.t, starts, (SIDE,)*3, fixed_volume=fixed_name,
                classes=(0, 255), step_zyx=STEP, exclude_zero_image=True, method=m,
            ))
    if len(windows) != (13 if full else 2):
        raise AssertionError("Test window selection changed")
    kwargs = dict(persistent_workers=True, multiprocessing_context="spawn") if workers else {}
    loaders = {m: DataLoader(ConcatDataset(datasets), batch_size=1, shuffle=False,
                             num_workers=workers, generator=torch.Generator().manual_seed(SEED),
                             **kwargs) for m, datasets in groups.items()}
    return loaders, windows


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        a = tensor.detach().contiguous().numpy()
        h.update(f"{a.dtype}:{a.shape}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def train(loader, windows):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv3d(4, 2, 1))
    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    initial = digest(model.parameters())
    rows = []
    for window, batch in zip(windows, loader, strict=True):
        image, target, known, valid = (batch[k] for k in ("image", "target", "known", "valid"))
        if batch["origin_zyx"][0].tolist() != window["origin_zyx"]:
            raise AssertionError("Unexpected window order")
        if not valid.all() or not torch.equal(known, image[:, 0] != 0):
            raise AssertionError("Expected binary, in-bounds m7 supervision on nonzero CT")
        if not torch.equal(known, target != -100) or not known.any():
            raise AssertionError("Invalid ignore mask")
        opt.zero_grad(set_to_none=True)
        logits = model(image / 255.)
        logits.retain_grad()
        loss = nn.functional.cross_entropy(logits, target, ignore_index=-100)
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite loss")
        loss.backward()
        if torch.count_nonzero(logits.grad.masked_select(~known[:, None])):
            raise AssertionError("Ignored voxel contributed to the loss gradient")
        opt.step()
        rows.append(dict(
            **window, known=int(known.sum()), positive=int((target == 1).sum()),
            ignored=int((~known).sum()), loss=loss.item(),
            batch_sha256=digest([image, target, known, valid, batch["origin_zyx"]]),
            model_sha256=digest(model.parameters()),
            momentum_sha256=digest(opt.state[p]["momentum_buffer"] for p in model.parameters()),
        ))
    if initial == rows[-1]["model_sha256"] or not sum(row["ignored"] for row in rows):
        raise AssertionError("Missing optimizer updates or ignore controls")
    return dict(initial_model_sha256=initial, steps=rows)


def time_loaders(loaders, repeats):
    """Time only full warm DataLoader iterations, without model or data hashing."""
    times = {m: [] for m in METHODS}
    for run in range(-1, repeats):
        for method in METHODS[::(-1 if run % 2 else 1)]:
            start = perf_counter_ns()
            for _ in loaders[method]:
                pass
            duration_ms = (perf_counter_ns() - start) / 1e6
            if run >= 0:
                times[method].append(duration_ms)
    ratios = [d/f for d, f in zip(times["dense"], times["fast"])]
    return dict(
        scope="One full local DataLoader iteration. Includes CT and m7 reads, mapping, "
              "mask, tensor collation. Excludes setup, checksums, model and optimizer.",
        order="One warm-up iteration per method after training, then dense-first on even "
              "repeats, fast-first on odd repeats, numbering from zero.",
        milliseconds=times, median_paired_dense_over_fast=statistics.median(ratios),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="use the viewer cache and all eligible windows")
    p.add_argument("--cache", type=Path, default=Path("local/data"))
    p.add_argument("--out", type=Path, default=Path("local/train_smoke.json"))
    p.add_argument("--workers", type=int, choices=(0, 1, 2), default=0, help="spawned workers per loader")
    p.add_argument("--repeats", type=int, default=0, help="optional warm loader timings")
    p.add_argument("--require-native", action="store_true")
    args = p.parse_args()
    native = transform._native_grid is not None
    if args.require_native and not native:
        p.error("No native loop loaded")
    if args.repeats < 0:
        p.error("--repeats must be nonnegative")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = "viewer" if args.all else "demo"
    prepare(args.cache, manifest, workers=2, verify_only=True)
    loaders, windows = build(PublicCache(args.cache, fetch=False), args.all, args.workers)
    runs = {m: train(loader, windows) for m, loader in loaders.items()}
    if runs["dense"] != runs["fast"]:
        raise AssertionError("Dense and fast batches, losses, model or momentum differ")
    report = dict(
        scope="Independent CPU PyTorch smoke test on transferred m7 predictions. "
              "No Villa trainer, manual truth, held-out evaluation or accuracy claim.",
        python=platform.python_version(), system=platform.system(), arch=platform.machine(),
        torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
        zarr=zarr.__version__, native_loaded=native, torch_threads=torch.get_num_threads(),
        workers_per_loader=args.workers, seed=SEED, batch_size=1, shape_zyx=[SIDE]*3,
        step_zyx=STEP, source_step_zyx=[1]*3, input_set=manifest,
        manifest_sha256=hashlib.sha256((RESULTS/SETS[manifest]).read_bytes()).hexdigest(),
        agreement="Exact per-step batch, model and SGD momentum hashes and losses. "
                  "Ignored logit gradients were zero. Shared records below.",
        voxels=len(windows)*SIDE**3, ignored=sum(row["ignored"] for row in runs["dense"]["steps"]),
        **runs["dense"],
    )
    if args.repeats:
        report["timing"] = time_loaders(loaders, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{len(windows)} paired CPU steps passed, {report['ignored']} ignored voxels. {args.out}")


if __name__ == "__main__":
    main()
