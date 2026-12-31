"""Check the published tables offline, without re-running machine-specific timings."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCROLLS = ("PHerc0841", "PHerc0814", "PHerc0500P2")


def table(path):
    with (RESULTS / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def report(path):
    return json.loads((RESULTS / path).read_text())


def key(row):
    return row["scroll"], row["patch"]


def first_windows():
    rows = table("surface/surface.csv")
    selected = []
    for name in SCROLLS:
        selected.extend([r for r in rows if r["scroll"] == name][:12])
    return selected


def check_scores(rows, summary, metric):
    groups = {name: [r for r in rows if r["scroll"] == name] for name in SCROLLS}
    groups.update(all=rows, lines_up=[r for r in rows if r["lines_up"] == "True"])
    for name, part in groups.items():
        stats = summary[name]
        assert stats["paired"] == stats["windows"] == len(part), name
        a, b = np.array([[r[f"affine_{metric}"], r[f"spline_{metric}"]] for r in part], float).T
        assert (np.abs([a, b]) <= 1).all(), name
        assert [stats[k] for k in ("improved", "tied", "worse")] == [
            (b > a).sum(), (b == a).sum(), (b < a).sum()], name
        expected = dict(mean_affine=a.mean(), mean_spline=b.mean(), median_change=np.median(b - a))
        if metric == "corr":
            expected.update(median_affine=np.median(a), median_spline=np.median(b))
        else:
            for field in ("voxels", "changed_labels"):
                assert stats[field] == sum(int(r[field]) for r in part), (name, field)
        for field, value in expected.items():
            assert stats[field] == pytest.approx(value, abs=1e-12), (name, field)


def test_mask_dice_from_intersections():
    rows = table("surface/surface.csv")
    assert len(rows) == len(set(map(key, rows))) == 179
    for r in rows:
        volume, target = int(r["voxels"]), int(r["target_count"])
        assert volume == 48**3 and 0 <= target <= volume, key(r)
        assert 0 <= int(r["changed_labels"]) <= volume, key(r)
        for method in ("affine", "spline"):
            count, overlap = int(r[method+"_count"]), int(r[method+"_intersection"])
            assert 0 <= overlap <= min(target, count) and target + count - overlap <= volume, key(r)
            assert float(r[method+"_dice"]) == pytest.approx(2*overlap/(target+count), abs=1e-12), key(r)
    check_scores(rows, report("surface/surface.json"), "dice")


def test_ct_uses_first_twelve_matching_windows():
    rows = table("ct36/ct.csv")
    assert len(rows) == 36 and list(map(key, rows)) == list(map(key, first_windows()))
    for r, source in zip(rows, first_windows()):
        assert r["lines_up"] == source["lines_up"], key(r)
        assert 1000 <= int(r["common"]) <= int(source["voxels"]), key(r)
    check_scores(rows, report("ct36/ct.json"), "corr")


def test_read_ratios_from_repeated_pulls():
    rows, summary = table("read/patches.csv"), report("read/summary.json")
    assert len(rows) == 36 and list(map(key, rows)) == list(map(key, first_windows()))
    assert summary["repeats"] == 5
    for r, source in zip(rows, first_windows()):
        for field in ("z", "y", "x", "voxels", "fallback"):
            assert r[field] == source[field], (key(r), field)
        assert r["changed_vs_affine"] == source["changed_labels"], key(r)
        for method in ("affine", "dense", "fast"):
            ms = [float(r[f"{method}_ms_{i}"]) for i in range(1, summary["repeats"] + 1)]
            assert min(ms) > 0 and np.isfinite(ms).all(), (key(r), method)
            assert float(r[method+"_ms"]) == pytest.approx(np.median(ms), abs=1e-10), key(r)
        ratio = float(r["dense_ms"]) / float(r["fast_ms"])
        assert float(r["dense_over_fast"]) == pytest.approx(ratio, abs=1e-10), key(r)
    for name in (*SCROLLS, "all"):
        part = [r for r in rows if name == "all" or r["scroll"] == name]
        assert summary[name]["windows"] == len(part), name
        for field in ("affine_ms", "fast_ms", "dense_ms", "dense_over_fast"):
            ms = [float(r[field]) for r in part]
            assert summary[name][field]["p50"] == pytest.approx(np.median(ms), abs=1e-10), (name, field)


def test_address_engines_agree_and_match_recorded_totals():
    previous = None
    for engine in ("numpy", "native"):
        rows = table(f"{engine}/blocks.csv")
        summary = report(f"{engine}/summary.json")
        assert summary["native_loaded"] == (engine == "native")
        counts = [{k: v for k, v in r.items() if not k.endswith("_ms")} for r in rows]
        if previous is not None:
            assert counts == previous
        previous = counts
        ids = ("fit", "suite", "center_id", "reverse", "step", "source_step")
        assert len({tuple(r[k] for k in ids) for r in rows}) == len(rows) == 115 + 234, engine
        for suite, n in (("issue", 115), ("extra", 234)):
            part = [r for r in rows if r["suite"] == suite]
            stats = summary[suite]
            assert stats["blocks"] == len(part) == n, (engine, suite)
            expected_points = 32*64*64 if suite == "issue" else 17*25*33
            assert all(int(r["points"]) == expected_points for r in part), (engine, suite)
            assert all(int(r["fast_mismatches"]) == 0 for r in part), (engine, suite)
            for field in ("points", "affine_mismatches", "fast_mismatches", "fast_fallbacks",
                          "raw_tangent_mismatches", "tangent_mismatches", "tangent_fallbacks"):
                if part[0][field]:
                    assert stats[field] == sum(int(r[field]) for r in part), (engine, suite, field)
            for ref in (("volreg", "tangent") if suite == "issue" else ("volreg",)):
                ratios = [float(r[ref+"_ms"]) / float(r["fast_ms"]) for r in part]
                assert stats["fast_vs_"+ref]["p50"] == pytest.approx(np.median(ratios), abs=1e-10)


def test_inputs_and_source_checksums():
    inputs = report("read/inputs.json")
    surface = report("surface/surface_inputs.json")
    assert inputs and inputs.items() <= surface.items()
    hashes = report("read/summary.json")["source_sha256"]
    for name, expected in hashes.items():
        path = ROOT / ("examples" if name in ("paired.py", "time_read.py") else "scrollwarp") / name
        data = path.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == expected, name
    for engine in ("native", "numpy"):
        stats = report(f"{engine}/summary.json")
        assert stats["transform_sha256"] == hashes["transform.py"]
        if stats["native_loaded"]:
            assert stats["grid_cpp_sha256"] == hashes["grid.cpp"]
