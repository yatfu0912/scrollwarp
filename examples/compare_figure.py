"""Render the overview solely from the included measurements. No scan data needed."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

INK, MUTED, GRID = "#132d3a", "#49616e", "#dce6e9"
GREEN, ORANGE, SAME = "#087f72", "#b84621", "#cfdbdf"


def build(root, destination):
    bench = json.loads((root/"peer/benchmark.json").read_text())["summary"]
    study = json.loads((root/"adjust/summary.json").read_text())["evaluation"]
    fig = plt.figure(figsize=(12.6, 4.6), facecolor="white")
    fig.text(.035, .895, "Sampling speed and local alignment", fontsize=20, weight="bold", color=INK)
    fig.text(.035, .807, "Two separate CPU experiments on three scan pairs each. All windows are included within each test.",
             fontsize=11.3, color=MUTED)
    fig.add_artist(Line2D([.5,.5], [.17,.725], color=GRID, lw=1, transform=fig.transFigure))
    fig.text(.035,.68,"Same addresses",size=14,weight="bold",color=INK)
    fig.text(.035,.61,f"{bench['points']:,} locations across {bench['grids']} regular grids",size=10.5,color=MUTED)
    fig.text(.53,.68,"Changes in mask agreement",size=14,weight="bold",color=INK)
    fig.text(.53,.61,f"Dice vs published r2 on {study['windows']} evaluation windows",size=10.5,color=MUTED)
    left = fig.add_axes([.153,.228,.312,.335])
    for i, k in enumerate(("fenix","numpy","native")):
        ms = bench["median_ms_per_grid"][k]["median"]
        left.barh(2-i, ms, height=.58, color=("#54707f","#61afa7",GREEN)[i])
        left.text(ms+.45, 2-i, f"{ms:.2f}", fontsize=11, color=INK, va="center", weight="bold")
    left.set_yticks([2,1,0], ["FÉNIX VII", "ScrollWarp NumPy", "ScrollWarp native"])
    left.xaxis.set_major_locator(MultipleLocator(10))
    left.set_xlim(0,34)
    left.set_ylim(-.55,2.55)
    left.set_axisbelow(True)
    left.grid(axis="x", color=GRID)
    right = fig.add_axes([.627,.262,.327,.245])
    for i, key in enumerate(["unguarded","adjusted"]):
        start = 0
        for name,color in zip(["improved","tied","worse"], [GREEN,SAME,ORANGE]):
            n = study[key][name]
            right.barh(1-i, n, left=start, height=.66, color=color)
            right.text(start+n/2, 1-i, str(n), ha="center", va="center", size=9.5,
                       color=INK if name=="tied" else "white", weight="bold")
            start += n
    right.set_yticks([1,0], ["All proposals", "With checks"])
    right.set_xticks([])
    right.set_ylim(-.6,1.6)
    right.set_xlim(0,study["windows"])
    legend = [Patch(color=c, label=s) for c,s in zip([GREEN,SAME,ORANGE],["Higher","Unchanged","Lower"])]
    right.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5,.03),
                 frameon=False, ncol=3, fontsize=10, handlelength=1.1, labelcolor=MUTED)
    for axis in [left,right]:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7, colors=INK, labelsize=10)
    fig.text(.035,.068,"Median time per grid in milliseconds. Excludes data loading.",size=10.3,color=MUTED)
    fig.text(.53,.068,"The two m7 predictions are proxies for surface alignment.",size=10.3,color=MUTED)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("local/comparison.png"))
    args = parser.parse_args()
    build(args.results, args.out)
