"""Render the README overview from aggregate measurements, without scan inputs."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

INK, MUTED = "#122D3D", "#476274"
TEAL, GRAY, RUST = "#087970", "#91A9B7", "#C4582D"


def measures(root):
    with (root / "read/patches.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups, ratios = {}, []
    for row in rows:
        ratio = float(row["dense_ms"]) / float(row["fast_ms"])
        if not isclose(ratio, float(row["dense_over_fast"])) or int(row["voxels"]) != 48**3:
            raise ValueError("Inconsistent read ratio or patch geometry")
        groups.setdefault(row["scroll"], []).append(ratio)
        ratios.append(ratio)
    if (len(groups) != 3 or any(len(group) != 12 for group in groups.values())
            or len({(r["scroll"], r["patch"]) for r in rows}) != 36):
        raise ValueError("Expected 12 distinct windows per scroll")
    study = json.loads((root / "adjust/summary.json").read_text(encoding="utf-8"))["evaluation"]
    after = study["adjusted"]
    changes = [after[k] for k in ("improved", "tied", "worse")]
    if sum(changes) != study["windows"] or study["windows"] != 143:
        raise ValueError("Expected 143 evaluation windows")
    return median(ratios), {k: median(v) for k, v in groups.items()}, study, changes


def build(root, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    speed, scrolls, study, changes = measures(root)
    fig = plt.figure(figsize=(10.4, 3.75), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1040), ylim=(375, 0))
    ax.set_axis_off()

    def text(x, y, value, size=12, *, bold=False, color=INK, align="left"):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
                fontfamily="DejaVu Sans", weight="bold" if bold else "normal")

    def bars(x, names, values, colors, fmt):
        for y, label, value, color in zip((167, 217, 267), names, values, colors):
            text(x, y, label)
            ax.add_patch(Rectangle((x + 133, y - 10), 233 * value / max(values), 20,
                                   color=color, linewidth=0))
            text(x + 456, y, fmt.format(value), 13, bold=True, align="right")

    ax.plot([520, 520], [24, 351], color="#D6E0E4", linewidth=1)
    for x in (30, 550):
        ax.plot([x, x + 456], [305, 305], color="#D6E0E4", linewidth=.8)
    text(30, 31, "LOCAL LABEL READS", 11, bold=True, color=MUTED)
    text(30, 79, f"{speed:.2f}×", 31, bold=True, color=TEAL)
    text(208, 83, "median speedup", 17, bold=True)
    text(30, 120, "36 windows  ·  warm local Zarr  ·  48³ voxels", color=MUTED)
    bars(30, scrolls, scrolls.values(), [TEAL] * 3, "{:.2f}×")
    text(30, 337, "Native vs dense  ·  12 windows per scroll", 11.5, color=MUTED)

    text(550, 31, "OPTIONAL CT ADJUSTMENT", 11, bold=True, color=MUTED)
    text(550, 79, f"{study['spline']['mean']:.4f} → {study['adjusted']['mean']:.4f}", 29, bold=True)
    text(550, 120, "Mean Dice vs r2  ·  143 evaluation windows", color=MUTED)
    bars(550, ("Improved", "Unchanged", "Declined"), changes, [TEAL, GRAY, RUST], "{:d}")
    text(550, 337, "Dice measures agreement between m7 predictions.", 11.5, color=MUTED)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("local/overview.png"))
    args = parser.parse_args()
    build(args.results, args.out)
