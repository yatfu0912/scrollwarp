"""Check the full native replay records offline, without a PyTorch install."""
from itertools import permutations
import json
from pathlib import Path
from statistics import median

import pytest

from examples.fetch import manifest

ROOT = Path(__file__).resolve().parents[1]


def run_record():
    return json.loads((ROOT / "results/repeat/training.json").read_bytes())


def test_reject_modified_archive_before_any_download(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from repeat_inputs import verified_inputs
    archive = tmp_path / "not-the-archive.zip"
    archive.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="CP26 archive"):
        verified_inputs(archive, tmp_path / "cache", fetch=True)
    assert not (tmp_path / "cache").exists()


def test_native_replay_coverage_and_supervision():
    record = run_record()
    data = record["inputs"]
    inputs = manifest("repeat")
    assert record["native_loaded"] and not record["verify_only"]
    assert len(inputs) == data["objects"] == 44 and data["bytes"] == 47976756
    assert [v for k, v in inputs.items() if k.endswith("transform.json")] == [data["transform_sha256"]]
    script = (ROOT / "examples/repeat_inputs.py").read_text(encoding="utf-8")
    assert data["archive_sha256"] in script
    assert data["shape_zyx"] == [64]*3 and data["tile"] == 64
    assert len(data["windows"]) == len({row["id"] for row in data["windows"]}) == 18
    assert data["voxels"] == 18*64**3
    assert data["unique_source_addresses"] == {"train": 40052, "holdout": 50535}
    assert data["shared_source_addresses"] == 0
    train, check = [[w for w in data["windows"] if w["split"] == split]
                    for split in ("train", "holdout")]
    assert (len(train), len(check)) == (8, 10)
    assert [sum(w["zero_ct"] for w in rows) for rows in (train, check)] == [3238, 1042]
    assert [sum(w["zero_ct_foreground"] for w in rows) for rows in (train, check)] == [841, 241]
    assert set(record["schedules"]) == {"ordered", "shuffled"}
    by_id = {}
    for schedule in record["schedules"].values():
        orders = schedule["epoch_indices"]
        assert len(orders) == 4 and all(sorted(epoch) == list(range(8)) for epoch in orders)
        assert len(schedule["steps"]) == len(schedule["batches"]) == 32
        assert len(schedule["holdout"]) == 10
        rows = [train[i] for epoch in orders for i in epoch] + check
        for w, b in zip(rows, schedule["batches"] + schedule["holdout"], strict=True):
            assert w["zero_ct"] == b["ignored"]
            assert w["foreground"] - w["zero_ct_foreground"] == b["positive"]
            assert by_id.setdefault(w["id"], b["batch_sha256"]) == b["batch_sha256"]
        assert all(s["loss"] > 0 for s in schedule["steps"] + schedule["holdout"])
        for key in ("model_sha256", "momentum_sha256"):
            assert len({step[key] for step in schedule["steps"]}) == 32
    assert len(set(by_id.values())) == 18


def test_repeat_cache_budgets_and_timings():
    record = run_record()
    configs = record["configurations"]
    for name, result in record["schedules"].items():
        timing = result["timing"]
        rounds = timing["orders"]
        assert len(rounds) == 4 and all(set(o) == set(configs) for o in rounds)
        assert all(set(o) == set(configs) for o in zip(*rounds))
        assert {(x, y) for order in rounds for x, y in zip(order, order[1:])} == set(permutations(configs, 2))
        totals = {k: [sum(t) for t in values] for k, values in timing["epoch_seconds"].items()}
        for key, config in configs.items():
            values = timing["epoch_seconds"][key]
            assert len(values) == 4 and all(len(t) == 4 and min(t) > 0 for t in values)
            assert median(totals[key]) == pytest.approx(timing["median_total_seconds"][key])
            ratios = [u/t for u,t in zip(totals["uncached"], totals[key])]
            assert timing["uncached_over_mode"][key] == pytest.approx(ratios)
            assert timing["median_paired_speedup"][key] == pytest.approx(median(ratios))
            if config is None:
                continue
            counts = result["cache_by_epoch"][key]
            assert len(counts) == 4
            for step, counter in enumerate(counts, 1):
                assert counter["hits"] + counter["misses"] == 8*step
                assert counter["misses"] - counter["evictions"] == counter["entries"]
                expected = counter["entries"] * 64**3 // (8 if config["packed"] else 1)
                assert expected == counter["payload_bytes"] == config["max_bytes"]
            hits = (int(name == "shuffled") if key == "unpacked_256k" else 24)
            assert counts[-1]["hits"] == hits
