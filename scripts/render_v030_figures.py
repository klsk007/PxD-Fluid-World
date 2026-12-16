"""Plot one v0.3 benchmark report. No simulation, timing or curve fitting."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

INK = "#17354a"
TEAL = "#00786d"
RUST = "#c04b12"
VIOLET = "#70439e"
GREY = "#536b7c"
WIDTH = 17.78 / 2.54
METHODS = {
    "pxd": ("PxD V3", TEAL, "-"),
    "unconstrained": ("No SCF", RUST, "--"),
    "fno": ("FNO2d", VIOLET, "-."),
}
SCALE_METHODS = (("Sternheimer adjoint", TEAL, "-", "o"), ("Batched central FD", RUST, "--", "s"))
SHAPES = (("L", "L-shaped body", TEAL, "-"), ("twins", "Staggered pair", VIOLET, "--"))


def chart(fig, spec, title, xlabel):
    ax = fig.add_subplot(spec)
    ax.set_title(title, weight="bold", loc="left", pad=9)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.65, color="#d6e2e8")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adbdc7")
    ax.tick_params(color="#adbdc7")
    ax.margins(x=0.03, y=0.1)
    return ax


def key(fig, styles, y):
    handles = [
        Line2D([], [], color=c, ls=ls, lw=1.6, marker=m[0] if m else None, ms=4, label=name)
        for name, c, ls, *m in styles
    ]
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.5, y),
        handlelength=2.4,
        columnspacing=1.7,
        frameon=False,
    )


def tile(fig, spec, data, low, high, cmap, label=""):
    ax = fig.add_subplot(spec)
    im = ax.imshow(
        data.T,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        vmin=low,
        vmax=high,
        cmap=cmap,
        extent=[0, 1, 0, 1],
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set(linewidth=0.45, color="#c0cdd6")
    if label:
        ax.set_title(label, weight="bold", pad=5)
    return im


def bar(fig, spec, im, ticks, labels=None):
    cax = fig.add_subplot(spec)
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    if labels:
        cb.set_ticklabels(labels)
    cb.outline.set_visible(False)
    cax.tick_params(length=2, pad=3)


def cfd_figure(data):
    fig = plt.figure(figsize=(WIDTH, 8.32))
    grid = fig.add_gridspec(
        6,
        1,
        height_ratios=[1.2, 1.0, 0.85, 1.35, 0.12, 1.55],
        top=0.923,
        bottom=0.078,
        left=0.032,
        right=0.885,
        hspace=0.39,
    )
    examples = data["examples"]
    columns = ("reference", *METHODS)
    problems = ("cylinder", "dam", "tube", "cavity")
    for i, p in enumerate(problems):
        ex = examples[p]
        spec = grid[i].subgridspec(1, 5, width_ratios=[1] * 4 + [0.052], wspace=0.07)
        fluid = np.array(ex["fluid"])
        fields = np.array([ex["fields"][k] for k in columns])
        nx, ny = fluid.shape
        if p == "tube":
            maps = np.hypot(fields[:, 0], fields[:, 1])
            low, high = 0, np.quantile(maps[0], 0.998)
            cmap, quantity = "viridis", "speed (m/s)"
        else:
            maps = np.gradient(fields[:, 1], ex["lx"] / nx, axis=-2) - np.gradient(
                fields[:, 0], ex["ly"] / ny, axis=-1
            )
            high = np.quantile(np.abs(maps[0, fluid]), 0.97)
            low, cmap = -high, "RdBu_r"
            quantity = ("estimated " if p == "cylinder" else "") + r"vorticity (s$^{-1}$)"
        palette = mpl.colormaps[cmap].with_extremes(bad=INK)
        for j, (name, values) in enumerate(zip(columns, maps)):
            im = tile(fig, spec[j], np.ma.array(values, mask=~fluid), low, high, palette)
            if not i:
                tag = "Reference" if not j else METHODS[name][0]
                color = INK if not j else METHODS[name][1]
                im.axes.text(
                    0.5,
                    1.34,
                    tag,
                    transform=im.axes.transAxes,
                    color=color,
                    weight="bold",
                    ha="center",
                    va="bottom",
                )
            if not j:
                label = f"({chr(97 + i)})  {p.capitalize()}   /   {quantity}"
                im.axes.text(
                    0, 1.045, label, transform=im.axes.transAxes, va="bottom", weight="bold"
                )
        ticks = [high, (high + low) / 2, low]
        labels = [f"{t:.3g}" if high < 10 else f"{t:.0f}" for t in ticks]
        bar(fig, spec[4], im, ticks, labels)
        box = grid[i].get_position(fig)
        name = ex["case"].split("/")[-1]
        fig.text(box.x1, box.y1 + 0.009, name, ha="right", color=GREY)
    key(fig, METHODS.values(), grid[4].get_position(fig).y0 + 0.004)
    sub = fig.add_gridspec(
        1,
        2,
        left=0.103,
        right=0.974,
        bottom=0.078,
        top=grid[5].get_position(fig).y1 - 0.01,
        wspace=0.42,
    )
    a = chart(fig, sub[0], "(e)  Mean NRMSE", "Rollout step")
    b = chart(fig, sub[1], r"(f)  Peak divergence (s$^{-1}$)", "Rollout step")
    horizon = data["horizon"]
    steps = np.arange(1, horizon + 1)
    rows = [r for r in data["cases"] if r["split"] == "ood_geo"]
    for name, (_, color, line) in METHODS.items():
        for ax, metric, aggr in [(a, "nrmse_curve", np.mean), (b, "divergence_curve", np.max)]:
            y = aggr([r["models"][name][metric] for r in rows], axis=0)
            ax.plot(steps, y, color=color, ls=line, lw=1.5)
    for ax in (a, b):
        ax.set_xticks([1, 10, 20, 30, 40] if horizon == 40 else steps)
    a.yaxis.set_major_locator(MaxNLocator(nbins=4))
    a.set_ylim(bottom=0)
    b.set_yscale("log")
    b.set_yticks([1e-12, 1e-8, 1e-4, 1, 1e4])
    b.minorticks_off()
    return fig


def tomography_figure(data):
    fig = plt.figure(figsize=(WIDTH, 11.75))
    top = fig.add_gridspec(2, 1, left=0.033, right=0.9, bottom=0.245, top=0.944, hspace=0.12)
    sensors = (np.array(data["sensors"]) + 0.5) / data["resolution"]
    headings = ("Ground truth", "Initial field + probes", "Reconstruction")
    for i, (name, title, color, _) in enumerate(SHAPES):
        row = data["cases"][name]
        sub = top[i].subgridspec(2, 4, width_ratios=[1] * 3 + [0.044], wspace=0.055, hspace=0.13)
        fields = [np.array(row["fields"][k]) for k in ("true", "initial", "estimated")]
        high = np.ceil(np.quantile(abs(fields[0][3]), 0.98))
        for j, (alpha, _, _, curl) in enumerate(fields):
            a = tile(fig, sub[0, j], alpha, 0, 1, "Blues_r")
            c = tile(fig, sub[1, j], curl, -high, high, "RdBu_r")
            for im in (a, c):
                im.axes.set_aspect("equal")
            if not i:
                a.axes.text(
                    0.5,
                    1.185,
                    headings[j],
                    transform=a.axes.transAxes,
                    ha="center",
                    va="bottom",
                    weight="bold",
                )
            if j == 1:
                a.axes.scatter(*sensors.T, color=RUST, s=13, edgecolor="white", linewidth=0.5)
            if j == 2:
                a.axes.contour(
                    (np.arange(len(alpha)) + 0.5) / len(alpha),
                    (np.arange(len(alpha)) + 0.5) / len(alpha),
                    fields[0][0].T,
                    levels=[0.5],
                    colors=[RUST],
                    linewidths=0.85,
                )
        bar(fig, sub[0, 3], a, [0, 0.5, 1])
        bar(fig, sub[1, 3], c, [-high, 0, high])
        pos = top[i].get_position(fig)
        fig.text(pos.x0, pos.y1 + 0.008, f"({chr(97 + i)})  {title}", color=color, weight="bold")
        fig.text(
            pos.x1,
            pos.y1 + 0.008,
            f"IoU {row['iou']:.3f}    Dice {row['dice']:.3f}",
            ha="right",
            weight="bold",
        )
    key(fig, [v[1:] for v in SHAPES], 0.217)
    sub = fig.add_gridspec(1, 2, left=0.108, right=0.97, bottom=0.055, top=0.172, wspace=0.34)
    a = chart(fig, sub[0], "(c)  Scaled probe MSE", "Adam update")
    b = chart(fig, sub[1], "(d)  Obstacle IoU", "Adam update")
    for name, _, color, style in SHAPES:
        row = data["cases"][name]
        a.plot(row["loss_history"], color=color, ls=style, lw=1.5)
        b.plot(row["iou_history"], color=color, ls=style, lw=1.5)
    a.set_yscale("log")
    a.minorticks_off()
    b.set_ylim(-0.035, 1.035)
    b.set_yticks([0, 0.5, 1])
    for ax in (a, b):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    return fig


def scaling_figure(data):
    rows = data["rows"]
    x = np.array([r["num_params"] for r in rows])
    fig = plt.figure(figsize=(WIDTH, 3.72))
    key(fig, SCALE_METHODS, 0.94)
    spec = fig.add_gridspec(1, 2, left=0.114, right=0.964, bottom=0.25, top=0.772, wspace=0.38)
    time = chart(fig, spec[0], "(a)  Gradient time (ms)", "Parameters")
    count = chart(fig, spec[1], "(b)  Trajectory passes", "Parameters")
    for prefix, (_, color, style, marker) in zip(("adjoint", "fd"), SCALE_METHODS):
        t = [r[prefix + "_ms"] for r in rows]
        n = [r[prefix + "_forward"] + r[prefix + "_backward"] for r in rows]
        for ax, series in ((time, t), (count, n)):
            ax.loglog(x, series, ls=style, lw=1.6, color=color, marker=marker, ms=4)
            ax.xaxis.set_major_locator(FixedLocator(x))
            ax.set_xticklabels([str(v) for v in x], rotation=32, ha="right", rotation_mode="anchor")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.margins(x=0.06, y=0.13)
    speed = rows[-1]["speedup"]
    background = dict(facecolor="white", edgecolor="none", pad=1.2)
    time.text(
        0.025,
        0.97,
        f"{speed:.1f}× at {x[-1]:,}",
        color=TEAL,
        weight="bold",
        va="top",
        transform=time.transAxes,
        bbox=background,
    )
    count.text(
        0.025,
        0.97,
        f"{2 * x[-1] + 1:,} FD runs",
        color=RUST,
        weight="bold",
        va="top",
        transform=count.transAxes,
        bbox=background,
    )
    faster = next((i for i, r in enumerate(rows) if r["speedup"] > 1), None)
    if faster is not None:
        time.axvline(x[faster], color=GREY, ls=":", lw=0.9, ymax=0.67, zorder=0)
        time.text(
            0.025,
            0.83,
            f"Faster from P = {x[faster]:,}",
            color=GREY,
            va="top",
            transform=time.transAxes,
            bbox=background,
        )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v030_gpu_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf8"))
    if report["mode"] != "gpu" and args.output.resolve() == Path("outputs").resolve():
        parser.error("Write smoke previews separately with --output data/smoke_v030")
    args.output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.linewidth": 0.8,
            "mathtext.fontset": "dejavusans",
        }
    )
    for section, plot, filename in (
        ("cfdbench", cfd_figure, "v030_four_problem_cfdbench"),
        ("tomography", tomography_figure, "v030_freeform_4096d_tomography"),
        ("scaling", scaling_figure, "v030_adjoint_vs_fd_scaling"),
    ):
        fig = plot(report[section])
        if report["mode"] != "gpu":
            fig.text(0.5, 0.006, "CPU smoke test", ha="center", color=RUST)
        fig.savefig(
            args.output / f"{filename}.png", dpi=args.dpi, metadata={"Source": args.input.name}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
