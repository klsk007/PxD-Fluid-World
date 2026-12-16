"""Render the v0.4.0 non-twin inversions from a single benchmark JSON report."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

WIDTH = 17.78 / 2.54
INK, GREY, RULE = "#142e42", "#4d6577", "#c3d2db"
TEAL, PURPLE, RUST = "#007368", "#7545a0", "#b5440d"
ORANGE, GOLD = "#ed6017", "#ffc442"
SHAPES = {"L": "L-shaped body", "twins": "Staggered pair", "disk": "Disk", "bar": "Bar"}
METHODS = {"PDE": INK, "PxD": TEAL, "No SCF": RUST}


# The table entries, column headings and maps share the same physical coordinates.
# Measure the layout in inches from the top left of a double-column figure.
def label(fig, x, y, text, align="center", color=INK, bold=False, **kwargs):
    fig.text(
        x / WIDTH,
        1 - y / fig.get_figheight(),
        text,
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        **kwargs,
    )


def panel(fig, x, y, width, height):
    h = fig.get_figheight()
    return fig.add_axes([x / WIDTH, 1 - (y + height) / h, width / WIDTH, height / h])


def rule(fig, x, y, width, color=RULE):
    pos = 1 - y / fig.get_figheight()
    fig.add_artist(Line2D([x / WIDTH, (x + width) / WIDTH], [pos, pos], color=color, lw=0.8))


def tile(fig, x, y, size, values, cmap, low, high):
    ax = panel(fig, x, y, size, size)
    ax.imshow(
        np.asarray(values).T,
        origin="lower",
        interpolation="nearest",
        extent=(0, 1, 0, 1),
        cmap=cmap,
        vmin=low,
        vmax=high,
    )
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=RULE, linewidth=0.6)
    return ax


def probes(ax, locations, color):
    ax.scatter(*np.array(locations).T, s=10, facecolor=color, edgecolor=INK, linewidth=0.4)


def boundary(ax, mask, color):
    # The contour stays in the native truth coordinates even on coarse maps.
    ax.contour(
        np.asarray(mask).T,
        levels=[0.5],
        colors=[color],
        linewidths=0.9,
        origin="lower",
        extent=(0, 1, 0, 1),
    )


def scale(fig, y, cmap, low, high, name):
    label(fig, 0.2, y, name, "left", bold=True)
    cax = panel(fig, 1.74, y - 0.045, 1.45, 0.09)
    cax.imshow(np.linspace(0, 1, 256)[None], cmap=cmap, aspect="auto")
    cax.set_axis_off()
    label(fig, 1.68, y, f"{low:g}".replace("-", "−"), "right")
    label(fig, 3.25, y, f"{high:g}", "left")


def chart(fig, x, y, title, xlabel):
    ax = panel(fig, x, y, 2.56, 1.46)
    ax.set_title(title, loc="left", pad=10, weight="bold")
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(color=RULE)
    ax.margins(x=0.08, y=0.12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    return ax


def legend(fig, y, lines):
    fig.legend(
        handles=lines,
        ncol=len(lines),
        loc="center",
        handlelength=2.35,
        frameon=False,
        bbox_to_anchor=(0.5, 1 - y / fig.get_figheight()),
    )


def tomography_figure(data):
    fig = plt.figure(figsize=(WIDTH, 7.7))
    cases = {c["name"]: c for c in data["cases"]}
    truth_n = len(cases["L"]["truth"]["mask"])
    fit_n = len(cases["L"]["fits"][0]["alpha"])
    names = ("L", "twins")
    styles = (dict(color=TEAL, marker="o", ls="-"), dict(color=PURPLE, marker="s", ls="--"))
    scale(fig, 0.18, "Blues_r", 0, 1, r"Permeability $\alpha$")
    label(fig, 6.8, 0.18, f"Sharp RK2 {truth_n}²   →   Brinkman {fit_n}²", "right")
    for i, name in enumerate(names):
        case = cases[name]
        mask = np.asarray(case["truth"]["mask"])
        fits = sorted(case["fits"], key=lambda r: r["sigma"])
        y = 0.66 + 2.17 * i
        label(fig, 0.18, y - 0.19, f"({'ab'[i]})  {SHAPES[name]}", "left", bold=True)
        ax = tile(fig, 0.18, y, 1.6, 1 - mask, "Blues_r", 0, 1)
        probes(ax, data["probes"], ORANGE)
        label(fig, 0.98, y + 1.75, f"Truth + {len(data['probes'])} probes", color=GREY)
        for j, fit in enumerate(fits):
            x = 1.86 + 1.68 * j
            label(fig, x + 0.8, y - 0.19, f"σ = {fit['sigma']:.3f}", bold=True)
            ax = tile(fig, x, y, 1.6, fit["alpha"], "Blues_r", 0, 1)
            boundary(ax, mask, ORANGE)
            label(fig, x + 0.8, y + 1.75, f"IoU  {fit['iou']:.3f}", color=styles[i]["color"])

    lines = []
    for k, (title, metric) in enumerate(
        (
            ("(c)  Boundary Chamfer (cells)", "chamfer"),
            ("(d)  Wake velocity RMSE", "wake_velocity_rmse"),
        )
    ):
        ax = chart(fig, 0.76 + 3.45 * k, 5.54, title, "Noise σ")
        for name, style in zip(names, styles):
            fits = sorted(cases[name]["fits"], key=lambda r: r["sigma"])
            sigma = [f["sigma"] for f in fits]
            (line,) = ax.plot(sigma, [f[metric] for f in fits], label=SHAPES[name], ms=5, **style)
            if k == 0:
                lines.append(line)
            ax.set_xticks(sigma, [f"{s:.3f}" for s in sigma])
            margin = 0.08 * (max(sigma) - min(sigma))
            ax.set_xlim(min(sigma) - margin, max(sigma) + margin)
        ax.set_ylim(bottom=0)
        if not np.isfinite(ax.dataLim.ymax):
            ax.set_yticks([])
            ax.text(0.5, 0.5, "No recovered boundary", ha="center", transform=ax.transAxes)
    legend(fig, 4.95, lines)
    return fig


def curl_limit(data):
    # One symmetric range for every snapshot, shape and model in this figure.
    refs = np.array([c["truth"]["curl"] for c in data["cases"]])
    return max(1, int(np.ceil(np.quantile(abs(refs), 0.98))))


def wake(fig, x, y, size, limit, case, frame, fit=None, sensors=None):
    row = case["truth"] if fit is None else fit
    ax = tile(fig, x, y, size, row["curl"][frame], "RdBu_r", -limit, limit)
    # Overlay binary silhouettes without changing the sampling of the curl data.
    mask = np.asarray(case["truth"]["mask"]) if fit is None else np.asarray(fit["alpha"]) < 0.5
    solid = mpl.colors.ListedColormap(["none", INK])
    ax.imshow(
        mask.T,
        cmap=solid,
        vmin=0,
        vmax=1,
        origin="lower",
        interpolation="nearest",
        extent=(0, 1, 0, 1),
    )
    if fit is not None:
        boundary(ax, case["truth"]["mask"], GOLD)
    if sensors is not None:
        probes(ax, sensors, GOLD)


def vortex_figure(data):
    (case,) = data["cases"]
    fits = {(f["parameterization"], f["method"]): f for f in case["fits"]}
    params = {"disk": "Disk", "pixels": "Free-form"}
    methods = {"single": ("Single", GREY, "--"), "progressive": ("Progressive", TEAL, "-")}
    rows = [None] + [fits[p, m] for p in params for m in methods]
    snapshots = data["snapshots"]
    limit = curl_limit(data)
    fig = plt.figure(figsize=(WIDTH, 5.51 + 1.29 * len(snapshots)))
    scale(fig, 0.17, "RdBu_r", -limit, limit, "Vorticity")
    label(fig, 6.8, 0.17, f"{len(data['probes'])} downstream probes", "right")
    label(fig, 0.47, 0.47, "(a)  Wake", "left", bold=True)
    for j, param in enumerate(params.values()):
        x = 1.75 + 2.56 * j
        label(fig, x + 1.25, 0.47, param, bold=True)
        rule(fig, x, 0.61, 2.5)
    for j, fit in enumerate(rows):
        x = 0.47 + 1.28 * j
        text, color, _ = ("Truth", INK, "") if fit is None else methods[fit["method"]]
        label(fig, x + 0.61, 0.79, text, color=color, bold=True)
        for i, step in enumerate(snapshots):
            y = 0.96 + 1.29 * i
            if j == 0:
                label(fig, 0.245, y + 0.61, f"Step {step}", rotation=90)
            wake(
                fig,
                x,
                y,
                1.22,
                limit,
                case,
                i,
                fit,
                sensors=data["probes"] if fit is None else None,
            )

    base = 1.16 + 1.29 * len(snapshots)
    label(fig, 0.17, base, "(b)  Joint inversion", "left", bold=True)
    label(fig, 6.8, base, f"Truth    U = {case['u_in']:.4g}    μ = {case['mu']:.4g}", "right")
    table = (
        ("IoU", "iou", ".3f"),
        ("Inlet U", "u_in", ".4f"),
        ("μ × 10³", "mu", ".3f"),
        (r"Wake RMSE · $\mathbf{u}$", "wake_velocity_rmse", ".3g"),
        ("Wake RMSE · ω", "wake_vorticity_rmse", ".3g"),
    )
    rule(fig, 0.17, base + 0.15, 6.62)
    for i, (title, key, fmt) in enumerate(table):
        y = base + 0.31 + 0.23 * i
        label(fig, 0.17, y, title, "left", color=GREY)
        for j, fit in enumerate(rows[1:], 1):
            value = fit[key] * (1000 if key == "mu" else 1)
            label(fig, 1.08 + 1.28 * j, y, format(value, fmt), bold=i == 0)
    rule(fig, 0.17, base + 1.39, 6.62)

    lines = []
    axes = []
    for i, (param, name) in enumerate(params.items()):
        ax = chart(fig, 0.74 + 3.45 * i, base + 2.15, f"({'cd'[i]})  {name} probe MSE", "Update")
        axes.append(ax)
        for method, (text, color, ls) in methods.items():
            fit = fits[param, method]
            changes = np.flatnonzero(np.diff(fit["horizon_history"])) + 1
            for step in changes:
                ax.axvline(step - 0.5, color=GREY, lw=0.8, ls=":")
            schedule = " → ".join(str(t) for t in dict.fromkeys(fit["horizon_history"]))
            (line,) = ax.semilogy(
                fit["loss_history"], color=color, ls=ls, label=f"{text}   {schedule}", lw=1.6
            )
            if not i:
                lines.append(line)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.minorticks_off()
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)
        if high / low < 100:
            # A short smoke run can fit entirely between two major log ticks.
            ticks = np.geomspace(low, high, 5)
            ax.set_yticks(ticks, [f"{t:.1e}".replace("e-0", "e−") for t in ticks])
    legend(fig, base + 1.67, lines)
    return fig


def comparison_figure(data):
    cases = {case["name"]: case for case in data["cases"]}
    names = [name for name in ("disk", "bar", "L", "twins") if name in cases]
    limit = curl_limit(data)
    fig = plt.figure(figsize=(WIDTH, 2.37 + 1.96 * len(names)))
    scale(fig, 0.18, "RdBu_r", -limit, limit, "Vorticity")
    label(fig, 6.8, 0.18, f"Step {data['steps']}   ·   {len(names)} held-out cases", "right")
    for i, name in enumerate(names):
        case = cases[name]
        fits = {f["method"]: f for f in case["fits"]}
        y = 0.71 + 1.96 * i
        for j, method in enumerate(["Truth", *METHODS]):
            fit = fits[method] if j else None
            x = 0.18 + 1.68 * j
            color = METHODS.get(method, INK)
            if not i:
                n = len(case["truth"]["mask"] if fit is None else fit["alpha"])
                title = "PxD V4" if method == "PxD" else method
                label(fig, x + 0.8, 0.5, f"{title} {n}²", color=color, bold=True)
            wake(fig, x, y, 1.6, limit, case, -1, fit)
            text = f"({'abcd'[i]})  {SHAPES[name]}" if j == 0 else f"IoU  {fit['iou']:.3f}"
            label(fig, x + 0.8, y + 1.76, text, color=color, bold=j == 0)

    base = 0.91 + 1.96 * len(names)
    label(fig, 0.18, base, f"({'abcde'[len(names)]})  Inversion results", "left", bold=True)
    label(fig, 6.8, base, "Mean IoU and wake errors, peak divergence and total time", "right", GREY)
    columns = (1.52, 2.46, 3.46, 4.57, 5.65, 6.49)
    titles = (
        "IoU",
        r"RMSE · $\mathbf{u}$",
        "RMSE · ω",
        "Peak div.",
        "Time (s)",
        r"$t_{\rm PDE}/t$",
    )
    for x, title in zip(columns, titles):
        label(fig, x, base + 0.29, title, color=GREY)
    rule(fig, 0.18, base + 0.44, 6.62)
    fits = [f for name in names for f in cases[name]["fits"]]
    pde_time = sum(f["seconds"] for f in fits if f["method"] == "PDE")
    for i, (method, color) in enumerate(METHODS.items()):
        subset = [f for f in fits if f["method"] == method]
        seconds = sum(f["seconds"] for f in subset)
        values = (
            f"{np.mean([f['iou'] for f in subset]):.3f}",
            f"{np.mean([f['wake_velocity_rmse'] for f in subset]):.3g}",
            f"{np.mean([f['wake_vorticity_rmse'] for f in subset]):.3g}",
            f"{max(f['peak_divergence'] for f in subset):.3g}",
            f"{seconds:.1f}" if seconds > 1 else f"{seconds:.3g}",
            f"{pde_time / seconds:.2f}×",
        )
        y = base + 0.62 + 0.27 * i
        label(fig, 0.18, y, method, "left", color, True)
        for x, value in zip(columns, values):
            label(fig, x, y, value)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v040_gpu_benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf8"))
    plots = (
        ("tomography", tomography_figure, "v040_nontwin_256_tomography"),
        ("vortex", vortex_figure, "v040_long_horizon_vortex_4dvar"),
        ("comparison", comparison_figure, "v040_world_model_4dvar_comparison"),
    )
    # The benchmark also saves intermediate results between experiments.
    for section, _, _ in plots:
        if section not in report:
            parser.error(f"Incomplete benchmark report, missing {section}")
    smoke = report["mode"] != "gpu"
    if smoke and args.output_dir.resolve() == Path("outputs").resolve():
        parser.error("Write smoke previews separately with --output-dir data/smoke_v040")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.linewidth": 0.8,
        }
    )
    for section, plot, filename in plots:
        fig = plot(report[section])
        if smoke:
            label(fig, 3.5, fig.get_figheight() - 0.1, "CPU smoke test", color=RUST)
        fig.savefig(
            args.output_dir / f"{filename}.png", dpi=args.dpi, metadata={"Source": args.input.name}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
