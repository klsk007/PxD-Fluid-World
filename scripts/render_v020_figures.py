"""Render the three diagnostics from one v0.2.0 benchmark report, without rerunning it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import LogLocator, MaxNLocator

INK = "#172d42"
TEAL = "#007e78"
ORANGE = "#cd5519"
PURPLE = "#7052ae"
MODELS = {
    "reference": ("Reference", INK, "-"),
    "pxd": ("PxD v2", TEAL, "-"),
    "unconstrained": ("No SCF", ORANGE, "--"),
    "fno": ("FNO2d", PURPLE, "-."),
}
SOLVERS = {
    "cold": ("Cold Jacobi", INK, "-"),
    "warm": ("Warm Jacobi", ORANGE, "--"),
    "xl": ("XL + multigrid", TEAL, "-"),
}
WIDTH = 17.78 / 2.54


def _chart(fig, spec, label, xlabel, log=False):
    ax = fig.add_subplot(spec)
    ax.set_title(label, loc="left", weight="bold", pad=8)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae3e9", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aabac6")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.minorticks_off()
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.margins(x=0.025, y=0.10)
    return ax


def _legend(fig, styles, y):
    handles = [
        Line2D([], [], color=color, ls=style, lw=1.8, label=label)
        for label, color, style in styles.values()
    ]
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        handlelength=2.0,
        handletextpad=0.5,
        columnspacing=1.8,
    )


def _series(ax, y, style, x=None):
    _, color, ls = style
    x = np.arange(1, len(y) + 1) if x is None else x
    ax.plot(x, y, color=color, ls=ls, lw=1.5)


def _maps(fig, spec, fields, names, obstacle=None):
    """Shared scales per row. Show cell centers on normalized x and y axes."""
    n = len(names)
    panels = spec.subgridspec(2, n + 1, width_ratios=[1] * n + [0.053], hspace=0.075, wspace=0.075)
    speed = np.hypot(fields[:, 0], fields[:, 1])
    curl = fields[:, 2]
    # Preserve faint wake structures even when the shear in wall cells is large.
    limit = np.quantile(abs(curl), 0.97)
    rows = (
        (speed, "viridis", 0, speed.max(), "(a)  Speed"),
        (curl, "RdBu_r", -limit, limit, "(b)  Vorticity"),
    )
    for row, (values, cmap, low, high, label) in enumerate(rows):
        for col, name in enumerate(names):
            ax = fig.add_subplot(panels[row, col])
            image = ax.imshow(
                values[col].T,
                origin="lower",
                extent=(0, 1, 0, 1),
                aspect="equal",
                interpolation="nearest",
                cmap=cmap,
                vmin=low,
                vmax=high,
            )
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(name, weight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(label, weight="bold", labelpad=7)
            if obstacle is not None:
                cx, cy, r = obstacle[("true", "initial", "estimated")[col]]
                ax.add_patch(Circle((cx, cy), r, ec=INK, lw=1.5, fill=False))
                ax.add_patch(Circle((cx, cy), r, ec="white", lw=0.8, fill=False))
                xy = (np.array(obstacle["sensors"]) + 0.5) / np.array(values[col].shape)
                ax.scatter(*xy.T, s=16, marker="o", facecolor="white", edgecolor=INK, lw=0.9)
        ticks = np.linspace(low, high, 5 if row else 4)
        bar = fig.colorbar(
            image,
            cax=fig.add_subplot(panels[row, -1]),
            ticks=ticks,
            format="%.0f" if high >= 100 else "%.3g",
            extend="both" if row else "neither",
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)


def cfdbench(report):
    example = report["example"]
    curves = example["curves"]
    n = len(curves["pxd"]["nrmse"])
    velocity = np.array([example["fields"][key] for key in MODELS])
    _, _, nx, ny = velocity.shape
    curl = np.gradient(velocity[:, 1], example["lx"] / nx, axis=1) - np.gradient(
        velocity[:, 0], example["ly"] / ny, axis=2
    )
    fig = plt.figure(figsize=(WIDTH, 6.95))
    fig.text(
        0.5,
        0.975,
        f"{example['case']}    /    Domain {example['lx']:.3g} × {example['ly']:.3g}"
        f"    /    Step {n}",
        ha="center",
        va="top",
    )
    maps = fig.add_gridspec(1, 1, top=0.89, bottom=0.48, left=0.070, right=0.906)
    _maps(
        fig,
        maps[0],
        np.concatenate((velocity, curl[:, None]), axis=1),
        [style[0] for style in MODELS.values()],
    )
    _legend(fig, MODELS, 0.43)
    charts = fig.add_gridspec(1, 3, left=0.085, right=0.98, top=0.335, bottom=0.1, wspace=0.55)
    error = _chart(fig, charts[0], "(c)  NRMSE", "Rollout step")
    div = _chart(fig, charts[1], r"(d)  Max $|\nabla\!\cdot\!u|$", "Rollout step", log=True)
    energy = _chart(fig, charts[2], "(e)  Energy", "Fourier shell k", log=True)
    for key, style in MODELS.items():
        if key != "reference":
            _series(error, curves[key]["nrmse"], style)
            _series(div, curves[key]["divergence"], style)
        _series(energy, example["spectra"][key][1:], style)
    error.set_ylim(bottom=0)
    caption = (
        f"{example['case']}, step {n}. (a) Speed and (b) vorticity on the normalized grid. "
        "(c) Velocity NRMSE and (d) peak absolute MAC divergence over the rollout. "
        "(e) Final kinetic energy by Fourier shell, excluding k = 0. "
        "Navy denotes reference, teal PxD v2, dashed orange unprojected U-Net and "
        "dash-dot purple FNO2d. Vorticity colors saturate at the pooled 97th percentile "
        "of absolute vorticity. Fields use the source data units."
    )
    return fig, caption


def tomography(report):
    tomo = report["tomography"]
    fields = np.array([tomo["fields"][k] for k in ("true", "initial", "estimated")])
    n = report["resolution"]
    fig = plt.figure(figsize=(WIDTH, 7.65))
    fig.text(
        0.5,
        0.975,
        f"{len(tomo['sensors'])} downstream probes    /    Noise σ = {report['noise_std']:g}"
        f"    /    Step {tomo['steps']}",
        ha="center",
        va="top",
    )
    maps = fig.add_gridspec(1, 1, top=0.9, bottom=0.41, left=0.076, right=0.905)
    _maps(fig, maps[0], fields, ["Truth", "Initial guess", "Adjoint fit"], tomo)
    charts = fig.add_gridspec(1, 2, left=0.11, right=0.976, top=0.308, bottom=0.092, wspace=0.36)
    loc = _chart(fig, charts[0], "(c)  Geometry error (cells)", "L-BFGS trial", log=True)
    loss = _chart(fig, charts[1], "(d)  Probe MSE", "Forward rollouts", log=True)
    history = np.array(tomo["trajectory"])
    delta = n * (history[:, :3] - tomo["true"])
    trials = np.arange(1, len(delta) + 1)
    loc.plot(trials, np.hypot(*delta[:, :2].T), color=TEAL, lw=1.5, label="Center")
    loc.plot(trials, abs(delta[:, 2]), color=ORANGE, lw=1.5, ls="--", label="Radius")
    for fit, name, color, ls in (
        (tomo, "Adjoint", TEAL, "-"),
        (tomo["finite_difference"], "Central FD", ORANGE, "--"),
    ):
        trace = np.array(fit["trajectory"])
        counts = np.arange(1, len(trace) + 1) * (1 if fit is tomo else 7)
        counts[-1] = fit["evaluations"]
        loss.plot(counts, trace[:, -1], color=color, ls=ls, lw=1.5, label=name)
    for ax in (loc, loss):
        ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="none")
    caption = (
        "Synthetic hidden-cylinder inversion. (a) Speed and (b) vorticity in the unit "
        "channel. Circles mark the cylinder, white dots the velocity probes. Vorticity "
        "colors saturate at the pooled 97th percentile of absolute vorticity. "
        "(c) Center distance (teal) and absolute radius error (dashed orange) for each "
        "adjoint optimizer trial. (d) Mean squared velocity misfit by forward-simulation "
        "count for adjoint (teal) and central differences (dashed orange)."
    )
    return fig, caption


def acceleration(report):
    sizes = sorted((key for key in report if key.isdigit()), key=int)
    fig = plt.figure(figsize=(WIDTH, 0.9 + 2.5 * len(sizes)))
    _legend(fig, SOLVERS, 0.95)
    charts = fig.add_gridspec(
        len(sizes), 2, left=0.103, right=0.97, top=0.834, bottom=0.115, hspace=0.54, wspace=0.30
    )
    labels = []
    for i, size in enumerate(sizes):
        methods = report[size]["methods"]
        for j, (key, name) in enumerate((("iterations", "Iterations"), ("ms", "Time (ms)"))):
            letter = chr(97 + 2 * i + j)
            label = f"({letter})  {size}²   /   {name}"
            labels.append(label)
            ax = _chart(fig, charts[i, j], label, "Rollout step" if i == len(sizes) - 1 else "")
            for method, style in SOLVERS.items():
                _series(ax, methods[method][key], style)
            ax.set_ylim(bottom=0)
    caption = (
        "Pressure projection over a cylinder rollout. "
        + ", ".join(labels)
        + ". Total iterations include iterative refinement. Navy is cold Jacobi, "
        "dashed orange warm Jacobi and teal XL with multigrid. All times are per step."
    )
    return fig, caption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v020_gpu_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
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
            "xtick.color": INK,
            "ytick.color": INK,
            "mathtext.fontset": "dejavusans",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    for part, render, name in (
        ("cfdbench", cfdbench, "cfdbench_ood_rollout"),
        ("inverse", tomography, "hidden_obstacle_tomography"),
        ("solver", acceleration, "xl_scf_acceleration"),
    ):
        fig, caption = render(data[part])
        path = args.output / f"v020_{name}.png"
        fig.savefig(path, dpi=600, metadata={"Description": caption, "Source": str(args.input)})
        plt.close(fig)
        print(path, caption)


if __name__ == "__main__":
    main()
