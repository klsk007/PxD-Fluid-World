"""Render the three in-situ benchmark figures directly from the measured JSON."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

WIDTH = 17.78 / 2.54  # double column
INK, MUTED, GRID = "#162d43", "#405f74", "#c6d4dc"
TEAL, AMBER, PURPLE, BLUE = "#007766", "#bd580f", "#8a508f", "#32659d"
# Draw dashed curves last so that the solid reference remains visible on overlaps.
STYLES = {
    "cold": ("Cold", INK, "-"),
    "prev": ("Prev", BLUE, "-"),
    "linear": ("Linear", AMBER, ":"),
    "xl": ("XL", PURPLE, "-."),
    "oracle": ("Oracle", "#697b86", ":"),
    "frozen": ("Frozen", AMBER, "-"),
    "insitu_ml": ("Online", TEAL, "--"),
    "dual": ("Dual ML", TEAL, "--"),
}


def label(fig, x, y, text, align="left", *, bold=False, color=INK):
    """Coordinates in inches from the upper left, shared by plots and tables."""
    fig.text(
        x / WIDTH,
        1 - y / fig.get_figheight(),
        text,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
        color=color,
    )


def box(fig, x, y, w, h):
    height = fig.get_figheight()
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def chart(fig, x, y, w, h, *, axis="y"):
    ax = fig.add_axes(box(fig, x, y, w, h))
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.5, color=GRID)
    ax.tick_params(color=GRID)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.margins(x=0.01, y=0.13)
    return ax


def curve(ax, key, values):
    _, color, style = STYLES[key]
    ax.plot(np.arange(1, len(values) + 1), values, ls=style, c=color, lw=1.55)


def time_axis(ax, n):
    """Include the first and last measured steps on synchronized time axes."""
    ticks = MaxNLocator(nbins=5, integer=True).tick_values(0, n)
    middle = ticks[(ticks > 1 + 0.12 * n) & (ticks < 0.88 * n)]
    ax.set_xticks([1, *middle, n])
    ax.set_xlim(0.5, n + 0.5)


def legend(fig, y, handles, *, x=3.5, loc="center"):
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc=loc,
        borderaxespad=0,
        frameon=False,
        bbox_to_anchor=(x / WIDTH, 1 - y / fig.get_figheight()),
        columnspacing=1.0,
        handlelength=1.65,
        handletextpad=0.38,
    )


def lines(keys):
    return [Line2D([], [], c=c, ls=s, lw=1.65, label=t) for t, c, s in map(STYLES.get, keys)]


def speedup_table(fig, cases):
    """One shared color scale, with parity at the neutral midpoint."""
    keys = ("classical_speedup", "effective_speedup")
    table = {(c["nx"], c["ny"], c["re"], c["cfl"]): c["methods"]["insitu_ml"] for c in cases}
    radius = max(0.04, max(abs(m[k] - 1) for m in table.values() for k in keys))
    norm = TwoSlopeNorm(vcenter=1, vmin=1 - radius, vmax=1 + radius)
    cmap = LinearSegmentedColormap.from_list("ratio", ["#f2ae7a", "#f7f9fa", "#69c7b4"])
    label(fig, 0.12, 2.85, "(b)  Online ML speedup relative to Prev", bold=True)
    legend(
        fig,
        2.85,
        [Patch(color=cmap(0.0), label="Slower"), Patch(color=cmap(1.0), label="Faster")],
        x=6.9,
        loc="center right",
    )
    label(fig, 0.53, 3.47, "Grid", "center", bold=True)
    label(fig, 1.27, 3.47, "Re", "center", bold=True)
    for j, group in enumerate(("Classical", "Effective")):
        x = 1.56 + 2.68 * j
        label(fig, x + 1.31, 3.18, group, "center", bold=True)
        for col, cfl in enumerate((1, 3, 5, 10)):
            left = x + 0.655 * col
            label(fig, left + 0.32, 3.47, f"CFL {cfl}", "center")
            for i, (nx, ny) in enumerate(((128, 64), (256, 128))):
                for k, re in enumerate((50, 100, 150)):
                    y = 3.78 + 0.87 * i + 0.27 * k
                    if j == col == 0:
                        if k == 1:
                            label(fig, 0.53, y, f"{nx}×{ny}", "center", bold=True)
                        label(fig, 1.27, y, str(re), "center")
                    ratio = table[nx, ny, re, cfl][keys[j]]
                    a, b, w, h = box(fig, left, y - 0.13, 0.64, 0.26)
                    fig.add_artist(Rectangle((a, b), w, h, color=cmap(norm(ratio)), lw=0))
                    label(fig, left + 0.32, y, f"{ratio:.2f}", "center")


def sweep_figure(cases):
    case = next(c for c in cases if (c["nx"], c["re"], c["cfl"]) == (256, 100, 5))
    methods = case["methods"]
    fig = plt.figure(figsize=(WIDTH, 8.5))
    label(fig, 0.12, 0.18, "(a)  Outer iterations per step", bold=True)
    label(fig, 6.85, 0.18, "256 × 128     Re = 100     CFL = 5", "right", color=MUTED)
    order = ("prev", "linear", "xl", "insitu_ml", "oracle")
    legend(fig, 0.49, lines(order))
    ax = chart(fig, 0.63, 0.77, 6.08, 1.35)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for key in order:
        curve(ax, key, methods[key]["outer"])
    ax.set_xlabel("Time step")
    speedup_table(fig, cases)

    label(fig, 0.12, 5.67, "(c)  Cumulative wall time (s)", bold=True)
    label(fig, 3.59, 5.67, "(d)  Time saved by online ML (s)", bold=True)
    ax = chart(fig, 0.63, 5.98, 2.63, 1.53)
    times = {k: np.cumsum(methods[k]["wall_ms"]) / 1000 for k in ("prev", "insitu_ml")}
    for key, values in times.items():
        curve(ax, key, values)
    ax.set(xlabel="Time step", ylim=(0, None))
    ax = chart(fig, 4.14, 5.98, 2.61, 1.53)
    ax.axhline(0, color=MUTED, lw=0.9)
    curve(ax, "insitu_ml", times["prev"] - times["insitu_ml"])
    ax.set_xlabel("Time step")
    step = methods["insitu_ml"]["amortization_steps"]
    text = "Online ML did not break even within this window."
    if step is not None:
        ax.axvline(step, ls=":", color=AMBER, lw=1.5)
        text = f"Online ML breaks even at step {step}"
        if case["period_steps"]:
            text += f"  ({step / case['period_steps']:.2f} shedding cycles)"
    for ax in fig.axes:
        time_axis(ax, len(times["prev"]))
    label(fig, 3.5, 8.23, text, "center", color=MUTED)
    return fig


def acceptance(flags, window=5):
    # Warmup has no proposal and must not enter the denominator.
    attempted = np.flatnonzero([v is not None for v in flags])
    rate = np.full(len(flags), np.nan)
    choices = np.array(flags)[attempted].astype(float)
    for j, t in enumerate(attempted):
        rate[t] = 100 * choices[max(0, j + 1 - window) : j + 1].mean()
    return rate


def adaptation_figure(case):
    fig = plt.figure(figsize=(WIDTH, 9.1))
    methods = case["methods"]
    label(fig, 0.12, 0.18, "(a)  Inflow speed", bold=True)
    label(fig, 6.85, 0.18, "128 × 64     Shading marks the inflow shift", "right", color=MUTED)
    label(fig, 0.12, 1.91, "(b)  Outer iterations", bold=True)
    order = ("prev", "xl", "frozen", "insitu_ml")
    legend(fig, 1.91, lines(order), x=6.9, loc="center right")
    label(fig, 0.12, 4.13, "(c)  ML guesses accepted (%)", bold=True)
    label(fig, 6.85, 4.13, "Trailing five proposals", "right", color=MUTED)
    inflow, outer, rates = [
        chart(fig, 0.62, y, 6.1, h) for y, h in ((0.48, 1.07), (2.22, 1.53), (4.47, 1.17))
    ]
    start, end = case["shift"]
    for ax in (inflow, outer, rates):
        ax.axvspan(start + 0.5, end + 0.5, color="#fce8cb", lw=0, zorder=0)
        time_axis(ax, len(case["inflow"]))
        ax.tick_params(labelbottom=ax is rates)
    inflow.plot(np.arange(1, len(case["inflow"]) + 1), case["inflow"], color=INK, lw=1.7)
    for key in order:
        curve(outer, key, methods[key]["outer"])
    outer.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for key in ("frozen", "insitu_ml"):
        curve(rates, key, acceptance(methods[key]["accepted"]))
    rates.set(xlabel="Time step", ylim=(-8, 108), yticks=(0, 50, 100))

    label(fig, 0.12, 6.35, "(d)  Final vorticity (U/D)", bold=True)
    fields = np.array([case["vorticity"][k] for k in ("prev", "insitu_ml")], dtype=float)
    limit = max(1, int(np.ceil(np.nanquantile(np.abs(fields), 0.99))))
    cmap = mpl.colormaps["RdBu_r"].with_extremes(bad=INK)
    for j, title in enumerate(("Prev", "Online ML")):
        x = 0.15 + j * 3.45
        label(fig, x + 1.625, 6.69, title, "center", bold=True)
        ax = fig.add_axes(box(fig, x, 6.88, 3.25, 1.625))
        ax.imshow(
            fields[j].T, cmap=cmap, origin="lower", interpolation="nearest", vmin=-limit, vmax=limit
        )
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(color=GRID, linewidth=0.6)
    label(fig, 4.48, 6.35, f"−{limit}", "right")
    bar = fig.add_axes(box(fig, 4.57, 6.285, 1.82, 0.13))
    bar.imshow(np.linspace(-1, 1, 256)[None], cmap=cmap, aspect="auto")
    bar.set_axis_off()
    label(fig, 6.48, 6.35, f"+{limit}")
    ml = methods["insitu_ml"]
    label(
        fig,
        3.5,
        8.80,
        f"Peak differences from Prev     |Δu| = {ml['max_du']:.2e}     |Δp| = {ml['max_dp']:.2e}",
        "center",
        color=MUTED,
    )
    return fig


def cost_bars(fig, x, methods, order, colors):
    ax = chart(fig, x, 7.17, 2.58, 1.23, axis="x")
    rows = [methods[key] for key in order]

    def mean(k):
        return np.array([np.mean(r[k]) for r in rows])

    total = mean("total_ms")
    predict = mean("infer_ms") + mean("train_ms") + mean("safeguard_ms")
    parts = [mean("forward_ms"), mean("adjoint_ms"), mean("setup_ms"), predict]
    parts.append(total - np.sum(parts, axis=0))
    left = np.zeros_like(total)
    for part, color in zip(parts, colors):
        ax.barh(range(len(rows)), part, left=left, height=0.62, color=color)
        left += part
    for j, ms in enumerate(total):
        ax.text(ms + 0.035 * total.max(), j, f"{ms:.1f}", va="center")
    ax.set_yticks(range(len(rows)), [STYLES[key][0] for key in order])
    ax.set_xlim(0, total.max() * 1.43)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.invert_yaxis()


def dual_figure(section):
    fig = plt.figure(figsize=(WIDTH, 8.85))
    order = ("cold", "prev", "xl", "dual")
    legend(fig, 0.18, lines(order))
    label(fig, 0.12, 0.54, "(a)  Forward PCG iterations per trial", bold=True)
    label(fig, 0.12, 2.42, "(b)  Adjoint PCG iterations per trial", bold=True)
    label(fig, 0.12, 4.10, "(c)  Relative gradient error against Cold", bold=True)
    label(fig, 6.84, 4.10, "Dotted line at 10⁻⁸", "right", color=MUTED)
    label(fig, 0.12, 6.45, "(d)  Mean wall time per trial (ms)", bold=True)
    colors = (BLUE, "#8eb9d2", "#ffba58", TEAL, "#cdd6df")
    names = ("Forward", "Adjoint", "Setup", "Prediction", "Other")
    legend(fig, 6.8, [Patch(color=c, label=n) for n, c in zip(names, colors)])
    for j, case in enumerate(sorted(section["cases"], key=lambda c: c["n"])):
        x = 0.77 + 3.44 * j
        methods = case["methods"]
        label(fig, x + 1.28, 0.84, f"{case['n']}²", "center", bold=True)
        for y, metric in ((1.05, "forward_iters"), (2.73, "adjoint_iters")):
            ax = chart(fig, x, y, 2.55, 1.02)
            for key in order:
                curve(ax, key, methods[key][metric])
            time_axis(ax, section["trials"])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.tick_params(labelbottom=False)
        ax = chart(fig, x, 4.43, 2.55, 1.32)
        ax.set_yscale("log")
        ax.axhline(1e-8, color=INK, ls=":", lw=1.25)
        for key in order[1:]:
            error = np.array(methods[key]["gradient_rel_error"])
            curve(ax, key, np.where(error > 0, error, np.nan))
        ax.set_xlabel("Optimization trial")
        time_axis(ax, section["trials"])
        cost_bars(fig, x, methods, order, colors)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v060_gpu_benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf8"))
    smoke = report["mode"] != "gpu"
    if smoke and args.output_dir.resolve() == Path("outputs").resolve():
        parser.error("Pass --output-dir data/smoke_v060 for preview data")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.linewidth": 0.8,
        }
    )
    for name, plot, data in (
        ("insitu_cfl_re_speedup", sweep_figure, "exp1"),
        ("nonstationary_adaptation", adaptation_figure, "exp2"),
        ("dual_adjoint_4dvar_speedup", dual_figure, "exp3"),
    ):
        fig = plot(report[data])
        if smoke:
            label(fig, 0.12, fig.get_figheight() - 0.10, "PREVIEW", color=AMBER, bold=True)
        fig.savefig(
            args.output_dir / f"v060_{name}.png", dpi=args.dpi, metadata={"Source": args.input.name}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
