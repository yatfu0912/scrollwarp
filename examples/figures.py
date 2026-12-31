"""Draw paired results from CSV measurements and spatial summaries from local data.

Only aggregate statistics are plotted. No CT intensities or foreground classes
are stored in the figures. Run paired.py and ct_check.py first to fill the cache.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np

from paired import Pair, PublicCache, PAIRS

INK, SUB, BASE = "#132d3a", "#49616e", "#dce6e9"
POS, NEG = "#087f72", "#c0542c"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def score_change(row, metric):
    return float(row["spline_" + metric]) - float(row["affine_" + metric])


def paired_plot(surface, ct, dest):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True)
    fig.subplots_adjust(left=.075, right=.977, top=.71, bottom=.233, wspace=.105)
    fig.text(.035, .90, "How often did alignment improve?", size=19, weight="bold", color=INK)
    fig.text(.035, .828, "Each bar is one window. Height shows the full fit minus the affine component, sorted within each scroll.",
             color=SUB, size=11)
    for i, (ax, rows, key, title) in enumerate(zip(
        axes, [surface, ct], ["dice", "corr"], ["Surface mask Dice", "CT edge correlation"]
    )):
        wins = sum(score_change(r, key) > 0 for r in rows)
        losses = sum(score_change(r, key) < 0 for r in rows)
        ax.set_title(title, loc="left", pad=12, color=INK, weight="bold", fontsize=13)
        ax.set_title(f"{wins} higher  /  {losses} lower", loc="right", pad=12, fontsize=10, color=SUB)
        ticks = []
        for j, name in enumerate(PAIRS):
            v = np.sort([score_change(r, key) for r in rows if r["scroll"] == name])
            x = j + (np.arange(len(v)) + .5) * .89 / len(v)
            ax.bar(x, v, width=(.90 if i == 0 else .77)*.89 / len(v),
                   color=np.where(v > 0, POS, NEG), linewidth=0, zorder=2)
            ticks.append(f"{name}\nn = {len(v)}")
        ax.set_xlim(-.03, 2.92)
        ax.set_ylim(-.113, .342)
        ax.set_xticks(np.arange(3)+.445, ticks)
        ax.tick_params(axis="both", colors=SUB, pad=7, labelsize=9, length=0)
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.1f}" if abs(x)>1e-6 else "0"))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=BASE, linewidth=.8, zorder=0)
        ax.axhline(0, color=INK, linewidth=1, zorder=3)
    fig.text(.035, .058, "All 179 surface windows and the first 12 CT windows per pair. The two panels use different measurements.",
             size=10, color=SUB)
    fig.savefig(dest / "changes.png", dpi=170, facecolor="white")
    plt.close(fig)


def spatial_plot(surface, ct, cache, dest):
    # Restrict the illustrative selection to the 12 windows per pair that
    # have both measurements and a positive top-level alignment review.
    eligible = {(r["scroll"], r["patch"]) for r in ct if r["lines_up"] == "True"}
    cmap = LinearSegmentedColormap.from_list("errors", ["#f3f7f7", "#9fc6c9", "#417d8c", "#102c3b"])
    fig = plt.figure(figsize=(11.4, 6.45))
    fig.text(.035, .925, "Where do the surface predictions disagree?", fontsize=18, weight="bold", color=INK)
    fig.text(.035, .866, "Each square measures disagreement in a 3 × 3 × 48 column. Darker squares indicate more differing labels.",
             color=SUB, size=11)
    for j, name in enumerate(PAIRS):
        pair = Pair(name, cache)
        rows = [r for r in surface if r["scroll"] == name and (name, r["patch"]) in eligible]
        ranked = sorted(rows, key=lambda r: score_change(r, "dice"))
        x0 = .035 + j * .321
        fig.text(x0, .79, name, weight="bold", color=INK, size=13)
        for k, row in enumerate([ranked[-1], ranked[0]]):
            item = next(p for p in pair.patches if p["id"] == row["patch"])
            scores, (target, a, b) = pair.compare(item, verify=True)
            y0 = .495 - k * .345
            gain = score_change(row, "dice")
            fig.text(x0, y0 + .242, row["patch"], color=SUB, size=10)
            fig.text(x0 + .293, y0 + .242, f"Δ Dice {gain:+.3f}", ha="right",
                     color=POS if gain > 0 else NEG, size=10, weight="bold")
            for i, (arr, key, title) in enumerate(((a, "affine_dice", "Affine"), (b, "spline_dice", "Full"))):
                if abs(scores[key] - float(row[key])) > 1e-12:
                    raise ValueError("Figure inputs differ from the recorded run")
                # Full z depth, binned into 16 by 16 XY sites.
                err = (arr != target).reshape(48, 16, 3, 16, 3).mean(axis=(0, 2, 4))
                ax = fig.add_axes([x0 + .155*i, y0, .137, .218])
                im = ax.imshow(err, interpolation="nearest", cmap=cmap, vmin=0, vmax=.5, aspect="auto")
                ax.set_xticks([])
                ax.set_yticks([])
                for edge in ax.spines.values():
                    edge.set_color(BASE)
                ax.set_xlabel(f"{title}   {scores[key]:.3f}", color=INK, labelpad=5, size=10)
    cax = fig.add_axes([.047, .056, .18, .017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, .25, .5])
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["0%", "25%", "≥50%"])
    cb.ax.tick_params(length=0, colors=SUB, labelsize=9)
    fig.text(.275, .059, "Top and bottom Dice changes among the CT subset’s ‘lines-up’ patches.",
             color=SUB, fontsize=10)
    fig.text(.275, .026, "Scores compare m7 predictions from two scans. Neither is a manual reference.", color=SUB, fontsize=10)
    fig.savefig(dest / "spatial.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("local/data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("local/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    surface = read(args.results/"surface/surface.csv")
    ct = read(args.results/"ct36/ct.csv")
    paired_plot(surface, ct, args.out)
    spatial_plot(surface, ct, PublicCache(args.cache, False), args.out)


if __name__ == "__main__":
    main()
