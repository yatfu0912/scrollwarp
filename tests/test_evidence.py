"""Recompute measurements from per-grid, per-step and per-window records."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name):
    return json.loads((RESULTS/name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_peer_benchmark_uses_each_grid_and_all_repetitions():
    report = load("peer/benchmark.json")
    rows, stats = report["rows"], report["summary"]
    assert report["batch"] == 8192 and report["repeats"] == 5 and report["warmups"] == 1
    assert len(rows) == len({(x["paper"], x["id"]) for x in rows}) == 12
    assert Counter(q["paper"] for q in rows) == {"PHerc0841": 4, "PHerc0814": 4, "PHerc0139": 4}
    assert sum(x["points"] for x in rows) == stats["points"] == 5_013_504
    for filename in ("transform.py", "grid.cpp"):
        assert report["sha256"][filename] == digest(ROOT / "scrollwarp" / filename)
    for method in ("fenix", "numpy", "native"):
        rss = load(f"peer/rss-{method}.json")
        assert rss["method"] == method and rss["grids"] == len(rows)
        assert rss["prebuilt_points"] and not rss["reference_evaluated"]
        assert 0 < rss["initial_peak_kib"] <= rss["peak_kib"]
        assert rss["sha256"] == report["sha256"]
        assert sum(x["mismatches"][method] for x in rows) == stats["mismatches"][method] == 0
        count = sum(x["fallback"][method] for x in rows)
        assert count == stats["fallbacks"][method] == (13326 if method == "fenix" else 91)
        for row in rows:
            times = row["raw_ms"][method]
            assert len(times) == 5 and min(times) > 0 and median(times) == row["median_ms"][method]
            assert row["shape_zyx"] in ([64]*3, [96]*3) and row["points"] == row["shape_zyx"][0]**3
        if method != "fenix":
            ratios = [r["median_ms"]["fenix"]/r["median_ms"][method] for r in rows]
            assert median(ratios) == pytest.approx(stats["paired_speedup_over_fenix"][method]["median"])


def test_training_record_is_consistent():
    run = load("train_smoke.json")
    assert run["manifest_sha256"] == digest(RESULTS/"viewer_inputs.json")
    assert run["native_loaded"] and run["workers_per_loader"] == 0
    assert run["voxels"] == 13*32**3
    assert len(run["steps"]) == 13
    assert sum(r["positive"] for r in run["steps"]) == 127759
    assert sum(r["ignored"] for r in run["steps"]) == run["ignored"] == 5
    assert all(r["known"]+r["ignored"] == 32**3 and r["loss"] > 0 for r in run["steps"])
    assert len({r["model_sha256"] for r in run["steps"]} | {run["initial_model_sha256"]}) == 14
    times = run["timing"]["milliseconds"]
    assert len(times["dense"]) == len(times["fast"]) == 5
    ratios = [x/y for x,y in zip(times["dense"], times["fast"])]
    assert median(ratios) == pytest.approx(run["timing"]["median_paired_dense_over_fast"])


def test_adjustments_unabridged_and_paired():
    def read(name):
        with (RESULTS/name).open(newline="") as f:
            return list(csv.DictReader(f))
    stats = load("adjust/summary.json")
    rows = read("adjust/windows.csv")
    for name, expected in stats["source_sha256"].items():
        assert digest(ROOT/name) == expected
    assert len(rows) == 179
    seen = Counter()
    for row, old in zip(rows, read("surface/surface.csv"), strict=True):
        assert all(row[key] == val for key, val in old.items())
        name = row["scroll"]
        assert row["split"] == ("pilot" if seen[name] < 12 else "evaluation")
        seen[name] += 1
        active = row["status"] == "accepted"
        assert (row["accepted"] == "True") == active
        for method in ("adjusted", "unguarded"):
            both = int(row[method+"_intersection"])
            count = int(row[method+"_count"])
            target = int(row["target_count"])
            assert 0 <= both <= min(count, target)
            assert count + target - both <= 48**3
            assert float(row[method+"_dice"]) == pytest.approx(2*both/(count+target))
        if active:
            assert min(int(row[q+"_count"]) for q in ("fit", "check")) >= 128
            for q in ("fit", "check"):
                after = float(row[q+"_after"])
                assert after >= .55 and after - float(row[q+"_before"]) >= .035
            assert max(abs(float(row["proposed_"+q])) for q in "zyx") < 2
            assert row["unguarded_dice"] == row["adjusted_dice"]
        else:
            assert int(row["adjusted_changed"]) == 0
            assert row["adjusted_dice"] == row["spline_dice"]
    groups = {k: [r for r in rows if r["split"] == k] for k in ("pilot", "evaluation")}
    assert (len(groups["pilot"]), len(groups["evaluation"])) == (36, 143)
    groups.update({s: [r for r in groups["evaluation"] if r["scroll"] == s] for s in seen})
    groups.update(all=rows, lines_up=[r for r in rows if r["lines_up"] == "True"])
    for key, group in groups.items():
        data = stats[key]
        assert data["status"] == Counter(r["status"] for r in group)
        assert data["windows"] == len(group)
        assert data["applied"] == sum(r["accepted"] == "True" for r in group)
        for method in ("affine", "spline", "unguarded", "adjusted"):
            values = [float(r[method+"_dice"]) for r in group]
            deltas = [v-float(r["spline_dice"]) for v,r in zip(values, group)]
            record = data[method]
            assert record["mean"] == pytest.approx(sum(values)/len(group))
            assert record["mean_change"] == pytest.approx(sum(deltas)/len(group))
            assert record["median_change"] == pytest.approx(median(deltas))
            assert [record[k] for k in ("improved", "tied", "worse")] == [
                sum(d > 0 for d in deltas), deltas.count(0), sum(d < 0 for d in deltas)]
            assert (record["worst"], record["best"]) == (min(deltas), max(deltas))


def test_quick_start_in_english_and_strict_subsets():
    from examples.fetch import manifest
    tpl = (ROOT/"examples/viewer.html").read_text(encoding="utf-8")
    assert 'lang="en"' in tpl and '/* ZH */false' in tpl and 'navigator.language' not in tpl
    assert len(manifest("adjust-demo")) == 22
    assert manifest("demo").items() < manifest("adjust-demo").items()
    assert manifest("adjust-demo").items() < manifest("adjust-pilot").items()
    assert manifest("viewer").items() < manifest("adjust-pilot").items()
    assert manifest("adjust-pilot").items() < manifest("adjust").items()


def test_peak_memory_pairs_change_only_the_grid_source():
    runs = {v: [load(f"peer/memory/{v}-{i}.json") for i in range(1, 4)]
            for v in ("old", "new")}
    for a, b in zip(runs["old"], runs["new"]):
        assert a["method"] == b["method"] == "numpy"
        assert a["grids"] == b["grids"] == 12
        assert a["prebuilt_points"] and b["prebuilt_points"]
        assert a["sha256"]["transform.py"].startswith("c3f9811a")
        assert b["sha256"]["transform.py"] == digest(ROOT/"scrollwarp/transform.py")
        assert set(a["sha256"].items()) ^ set(b["sha256"].items()) == {
            ("transform.py", r["sha256"]["transform.py"]) for r in (a, b)}
    before, after = [median(r["peak_kib"] for r in group) for group in runs.values()]
    assert (before, after) == (229568, 154608)
    assert round(100*(1-after/before), 2) == 32.65


def test_notebook_pins_the_demo_without_distributing_outputs():
    path = ROOT / "examples/Quickstart.ipynb"
    book = json.loads(path.read_text(encoding="utf-8"))
    assert book["nbformat"] == 4
    sources = []
    for cell in book["cells"]:
        text = "".join(cell["source"])
        assert not cell.get("attachments")
        assert cell["cell_type"] in ("code", "markdown")
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile(text, str(path), "exec")
        sources.append(text)
    source = "\n".join(sources)
    assert "5f4604a8fc6d5a4816ac6b8fdd8421e46bf86f0d" in source
    assert 'sandbox="allow-scripts"' in source and "allow-same-origin" not in source
    assert '"--set", "adjust-demo"' in source and '"examples/demo.py", "--refine"' in source
    assert not any("\u4e00" <= c <= "\u9fff" for c in source)
    assert "examples/Quickstart.ipynb" in (ROOT / "README.md").read_text(encoding="utf-8")
