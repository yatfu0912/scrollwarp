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


def test_memory_replay_matches_surface_plan_and_sources():
    import struct

    report = load("memory.json")
    plan = RESULTS / "surface/surface.csv"
    assert report["plan_sha256"] == digest(plan)
    assert report["manifest_sha256"] == digest(RESULTS / "surface/surface_inputs.json")
    assert report["script_sha256"] == digest(ROOT / "examples/memory.py")
    assert report["requested_threads"] == 1
    assert report["shape_zyx"] == [48]*3 and report["step_zyx"] == [4]*3
    with plan.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert report["grids"] == len(rows) == 179
    assert report["points"] == sum(int(r["voxels"]) for r in rows) == 179*48**3
    fits = [k.split("/")[0] for k in load("surface/surface_inputs.json") if k.endswith("/fit/transform.json")]
    assert len(fits) == 3 and set(fits) == {r["scroll"] for r in rows}
    counts = [int(r["fallback"]) for r in rows]
    packed = b"".join(struct.pack("<Q", n) for n in counts)
    runs = report["runs"]
    assert [(r["pair"], r["version"]) for r in runs] == [
        (1, "before"), (1, "after"), (2, "after"), (2, "before"), (3, "before"), (3, "after")]
    # The first release and the full index arrays are not bundled in a source checkout.
    sources = {"before": "c3f9811a0573b28c6618ebf49c408d8ec731d71dc139722dad4c982821d4f407",
               "after": digest(ROOT / "scrollwarp/transform.py")}
    check = runs[0]["check"]
    assert check["zyx_int64_sha256"] == "4ed397fb75553ff4f1a3cfeb4ef25d3e9943cf363600e4200ecc1888928c305d"
    assert check["fallbacks"] == sum(counts) == 9080
    assert check["fallback_sha256"] == hashlib.sha256(packed).hexdigest()
    for run in runs:
        assert run["check"] == check
        assert run["transform_sha256"] == sources[run["version"]]
        assert 0 < run["initial_peak_kib"] <= run["peak_kib"]
    peaks = {v: median(r["peak_kib"] for r in runs if r["version"] == v) for v in sources}
    assert report["median_peak_kib"] == peaks
    before, after = peaks["before"], peaks["after"]
    claim = f"{before:,} to {after:,} KiB ({1-after/before:.2%})"
    assert claim in (ROOT / "REPRODUCE.md").read_text(encoding="utf-8")


def test_overview_matches_raw_reads_evaluation_and_readme():
    from examples.overview import measures

    speed, scrolls, study, changes = measures(RESULTS)
    ratios = {}
    with (RESULTS / "read/patches.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            dense, fast = (median(float(row[f"{m}_ms_{i}"]) for i in range(1, 6))
                           for m in ("dense", "fast"))
            ratios.setdefault(row["scroll"], []).append(dense/fast)
    assert len(ratios) == 3 and all(len(v) == 12 for v in ratios.values())
    assert scrolls == pytest.approx({k: median(v) for k, v in ratios.items()})
    assert speed == pytest.approx(median(x for group in ratios.values() for x in group))

    with (RESULTS / "adjust/windows.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "evaluation"]
    assert study["windows"] == len(rows) == 143
    scores = {}
    for method in ("spline", "adjusted"):
        values = [2*int(r[method+"_intersection"])/(int(r["target_count"])+int(r[method+"_count"]))
                  for r in rows]
        assert study[method]["mean"] == pytest.approx(sum(values)/len(rows))
        scores[method] = values
    deltas = [a-b for a, b in zip(scores["adjusted"], scores["spline"])]
    assert changes == [sum(d > 0 for d in deltas), deltas.count(0), sum(d < 0 for d in deltas)]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(results/figures/overview.png)" in readme
    assert (RESULTS / "figures/overview.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert f"{speed:.2f}× faster" in readme and "[36 windows]" in readme
    improved, unchanged, declined = changes
    assert f"{improved} of {len(rows)} evaluation windows" in readme
    assert f"{unchanged} unchanged" in readme and f"reduced agreement in {declined}" in readme
