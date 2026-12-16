"""Reproduce the three V5 figures from the benchmark JSON, without model weights."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

WIDTH = 17.78 / 2.54
INK, MUTED, LINE = "#10283e", "#415c72", "#bbcbd4"
TEAL, PURPLE, GOLD = "#007368", "#75439a", "#ffb21c"
PALE, STRIPE = "#d8f0e9", "#eef4f6"
SHAPES = {"L": "L", "twins": "Pair", "disk": "Disk", "bar": "Bar"}
METHODS = ("Fixed-Init", "Fine PDE", "Coarse PDE", "PxD JM", "PxD MSE", "No SCF")
STARTS = ("Cold", "Warm-1", "XL")
PARTS = ("mg_setup_ms", "primary_pcg_ms", "refinement_ms", "adjoint_pcg_ms")
COLORS = ("#efab30", "#285a95", "#8ac8e3", "#008372", "#cdd5db")


# Use inches from the top left to align plots with individual table cells.
def label(fig, x, y, text, *, left=False, bold=False, color=INK, **kwargs):
    fig.text(
        x / WIDTH,
        1 - y / fig.get_figheight(),
        text,
        va="center",
        ha="left" if left else "center",
        color=color,
        weight="bold" if bold else "normal",
        **kwargs,
    )


def box(fig, x, y, w, h):
    height = fig.get_figheight()
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def band(fig, y, color, *, x=0.13, w=6.74, h=0.27):
    a, b, c, d = box(fig, x, y - h / 2, w, h)
    fig.add_artist(Rectangle((a, b), c, d, transform=fig.transFigure, color=color, lw=0))


def legend(fig, y, handles):
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        frameon=False,
        bbox_to_anchor=(0.5, 1 - y / fig.get_figheight()),
        columnspacing=1.2,
        handlelength=1.55,
        handletextpad=0.4,
    )


def chart(fig, x, y, w, h, axis):
    ax = fig.add_axes(box(fig, x, y, w, h))
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LINE, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LINE)
    ax.tick_params(color=LINE)
    return ax


def solver_figure(data):
    """Show every primary solve, then disentangle setup and per-step costs."""
    cases = data["cases"]
    sizes = sorted({case["n"] for case in cases})
    steps = data["steps"]
    fig = plt.figure(figsize=(WIDTH, 8.75))
    label(fig, 0.15, 0.18, "(a)  Mean primary PCG iterations", left=True, bold=True)
    label(fig, 3.65, 0.18, f"{steps} frames including the cold start", left=True, color=MUTED)
    label(fig, 3.29, 0.48, "Jacobi", bold=True)
    label(fig, 5.69, 0.48, "Multigrid", bold=True)
    for x, title in zip((0.45, 1.13, 1.8), ("Body", "α", "Grid")):
        label(fig, x, 0.75, title, bold=True)
    for i, start in enumerate(STARTS * 2):
        label(fig, 2.49 + 0.8 * i, 0.75, start, bold=True)
    rows = sorted(cases, key=lambda c: (c["shape"], c["alpha"], c["n"]))
    counts = [r["mean_iters"] for c in rows for r in c["rows"] if r["cached"]]
    norm = LogNorm(vmin=min(counts), vmax=max(counts))
    cmap = LinearSegmentedColormap.from_list("iterations", ["#eaf7f3", "#76c4be", "#194572"])
    dy = 3.12 / len(rows)
    for i, case in enumerate(rows):
        y = 0.91 + dy * (i + 0.5)
        if i % len(sizes) == 0:
            band(fig, y - dy / 2, LINE, h=0.012)
            middle = y + dy * (len(sizes) - 1) / 2
            label(fig, 0.45, middle, SHAPES[case["shape"]], bold=True)
            label(fig, 1.13, middle, "1" if case["alpha"] == "uniform" else "100∶1")
        label(fig, 1.8, y, f"{case['n']}²")
        cached = {(r["preconditioner"], r["start"]): r for r in case["rows"] if r["cached"]}
        for j, start in enumerate(STARTS * 2):
            pc = "jacobi" if j < 3 else "multigrid"
            value = cached[pc, start]["mean_iters"]
            x = 2.49 + j * 0.8
            band(fig, y, cmap(norm(value)), x=x - 0.39, w=0.78, h=dy - 0.01)
            label(fig, x, y, f"{value:.1f}", color="white" if norm(value) > 0.76 else INK)

    def average(n, pc, start, cache, key):
        return np.mean(
            [
                r[key]
                for case in cases
                if case["n"] == n and case["alpha"] == "variable"
                for r in case["rows"]
                if r["preconditioner"] == pc
                and r["cached"] == cache
                and (start is None or r["start"] == start)
            ]
        )

    n = max(sizes)
    label(fig, 0.15, 4.33, f"(b)  {n}², variable α", left=True, bold=True)
    label(fig, 2.04, 4.33, "Milliseconds per frame with plan reuse, both bodies", left=True)
    parts = ("Setup", "Primary", "Refinement", "Adjoint", "Other")
    legend(fig, 4.62, [Patch(color=c, label=k) for k, c in zip(parts, COLORS)])
    for i, pc in enumerate(("jacobi", "multigrid")):
        x = 0.93 + i * 3.43
        ax = chart(fig, x, 5.15, 2.47, 1.02, "x")
        label(fig, x + 1.05, 4.96, pc.title(), bold=True)
        times = np.array(
            [[average(n, pc, s, True, k) / steps for s in STARTS] for k in (*PARTS, "total_ms")]
        )
        total = times[-1].copy()
        times[-1] -= times[:-1].sum(axis=0)
        left = np.zeros(len(STARTS))
        for values, color in zip(times, COLORS):
            ax.barh(STARTS, values, left=left, color=color, height=0.6)
            left += values
        for j, value in enumerate(total):
            ax.text(value + 0.035 * total.max(), j, f"{value:.1f}", va="center")
        ax.set_xlim(0, 1.38 * total.max())
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

    label(fig, 0.15, 6.72, "(c)  Variable α, multigrid", left=True, bold=True)
    label(fig, 2.90, 6.72, "Both bodies and all three pressure starts", left=True)
    for x, title in zip((0.50, 1.93, 4.12, 6.11), ("Grid", "Setup (ms)", "Total (ms)", "Speedup")):
        label(fig, x, 7.03, title, bold=True)
    cols = (1.39, 2.47, 3.58, 4.66, 5.75, 6.48)
    for x, title in zip(cols, ("Rebuild", "Reuse", "Rebuild", "Reuse", "Setup", "Total")):
        label(fig, x, 7.29, title)
    for i, n in enumerate(sizes):
        y = 7.60 + 0.27 * i
        band(fig, y, STRIPE if i % 2 == 0 else "white")
        label(fig, 0.50, y, f"{n}²")
        vals = [
            average(n, "multigrid", None, cached, key) / steps
            for key in ("mg_setup_ms", "total_ms")
            for cached in (False, True)
        ]
        for x, v in zip(cols, vals):
            label(fig, x, y, f"{v:.2f}")
        for x, ratio in zip(cols[-2:], (vals[0] / vals[1], vals[2] / vals[3])):
            label(fig, x, y, f"{ratio:.2f}×", bold=True, color=TEAL)
    label(
        fig, 3.5, 8.51, "Times per frame. Speedup is mean rebuild time divided by mean reuse time."
    )
    return fig


def curl_limit(cases):
    # Suppress wall-layer outliers without independently rescaling each method.
    reference = np.array([case["truth"]["curl"] for case in cases])
    return max(1, int(np.ceil(np.quantile(np.abs(reference), 0.98))))


def field(fig, x, y, size, truth, row, frame, lim, probes=None):
    ax = fig.add_axes(box(fig, x, y, size, size))
    extent = (0, 1, 0, 1)
    opts = dict(origin="lower", extent=extent, interpolation="nearest")
    mask = np.array(truth["mask"])
    solid = (
        mask
        if row is None
        else (1 - np.array(row["alpha"])) / (1 - row["config"]["alpha_min"]) >= 0.5
    )
    curl = np.asarray((truth if row is None else row)["curl"][frame])
    ax.imshow(curl.T, cmap="RdBu_r", vmin=-lim, vmax=lim, **opts)
    ax.imshow(np.ma.masked_equal(solid.T, 0), cmap=mpl.colors.ListedColormap([INK]), **opts)
    if row is not None:
        ax.contour(mask.T, [0.5], colors=[GOLD], linewidths=0.9, origin="lower", extent=extent)
    if probes is not None:
        ax.scatter(*np.array(probes).T, s=5.5, facecolor=GOLD, edgecolor=INK, linewidth=0.4)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=LINE, linewidth=0.5)


def scale(fig, y, lim, sensors=False):
    label(fig, 0.13, y, "Vorticity", left=True, bold=True)
    label(fig, 1.17, y, f"−{lim}")
    ax = fig.add_axes(box(fig, 1.44, y - 0.055, 1.12, 0.11))
    ax.imshow(np.linspace(0, 1, 256)[None], cmap="RdBu_r", aspect="auto")
    ax.set_axis_off()
    label(fig, 2.79, y, str(lim))
    band(fig, y, INK, x=3.12, w=0.14, h=0.14)
    label(fig, 3.34, y, "Solid", left=True)
    band(fig, y, GOLD, x=3.99, w=0.20, h=0.035)
    label(fig, 4.27, y, "Sharp outline", left=True)
    if sensors:
        label(fig, 5.78, y, "●", color="#ce8a00")
        label(fig, 5.92, y, "Probes", left=True)


def matrix_figure(data):
    fig = plt.figure(figsize=(WIDTH, 8.46))
    lim = curl_limit(data["cases"])
    fine, n = data["truth_resolution"], data["resolution"]
    label(fig, 0.13, 0.18, "(a)  Recovered solids, final vorticity and IoU", left=True, bold=True)
    label(fig, 4.87, 0.18, f"Scored on {n}² cells", left=True, color=MUTED)
    names = ("Truth", "Fixed", "PDE", "PDE", "PxD JM", "PxD MSE", "No SCF")
    for j, name in enumerate(names):
        label(fig, 0.96 + j * 0.91, 0.46, name, bold=True)
        label(fig, 0.96 + j * 0.91, 0.67, f"{fine if j in (0, 2) else n}²", color=MUTED)
    for i, case in enumerate(data["cases"]):
        y = 0.82 + i * 1.16
        label(fig, 0.25, y + 0.43, SHAPES[case["name"]], rotation=90, bold=True)
        fits = {r["method"]: r for r in case["fits"]}
        for j, method in enumerate((None, *METHODS)):
            row = fits.get(method)
            x = 0.96 + j * 0.91
            field(fig, x - 0.435, y, 0.87, case["truth"], row, -1, lim)
            label(fig, x, y + 0.98, "IoU" if row is None else f"{row['iou']:.3f}")
    scale(fig, 5.58, lim)
    label(fig, 0.13, 5.98, "(b)  Four-case means and peak divergence", left=True, bold=True)
    label(fig, 4.58, 5.98, "Costs in seconds per case", left=True, color=MUTED)
    cols = (1.58, 2.18, 2.78, 3.45, 4.08, 4.92, 5.78, 6.51)
    label(fig, 0.2, 6.29, "Method", left=True, bold=True)
    for x, title in zip(cols, ("IoU", "U %", "μ %", "Cos.", "Ratio", "Peak div.", "Fit", "Amort.")):
        label(fig, x, 6.29, title, bold=True)
    for i, method in enumerate(METHODS):
        stats = data["summary"][method]
        m = {k: v["mean"] for k, v in stats["metrics"].items()}
        y = 6.57 + i * 0.27
        band(fig, y, PALE if method == "PxD JM" else STRIPE if i % 2 == 0 else "white")
        label(fig, 0.2, y, method, left=True)
        values = (
            f"{m['iou']:.3f}",
            f"{m['u_error_pct']:.1f}",
            f"{m['mu_error_pct']:.1f}",
            f"{m['mu_cosine']:.3f}",
            f"{m['mu_norm_ratio']:.2f}",
            f"{stats['peak_divergence']:.1e}",
            f"{m['seconds']:.2f}",
            f"{stats['amortized_seconds']:.2f}",
        )
        for x, value in zip(cols, values):
            label(fig, x, y, value)
    label(
        fig,
        3.5,
        8.23,
        "Cosine and norm ratio compare log μ tangents. Amortized cost includes training.",
    )
    return fig


def noise_chart(fig, x, y, case, key):
    ax = chart(fig, x, y, 2.56, 1.16, "y")
    for method, color, marker, style in (
        ("projection", PURPLE, "s", "--"),
        ("dynamics", TEAL, "o", "-"),
    ):
        rows = sorted(
            (r for r in case["summary"] if r["method"] == method), key=lambda r: r["sigma"]
        )
        sigma = [r["sigma"] for r in rows]
        metrics = [r["metrics"].get(key, {}) for r in rows]
        ax.errorbar(
            sigma,
            [m.get("mean", np.nan) for m in metrics],
            yerr=[m.get("std", np.nan) for m in metrics],
            color=color,
            marker=marker,
            ls=style,
            lw=1.4,
            capsize=4,
            markersize=5,
            markerfacecolor="white" if method == "projection" else color,
        )
    if not ax.has_data() or all(key not in r["metrics"] for r in case["summary"]):
        ax.text(0.5, 0.5, "Empty masks", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(sigma, [f"{v:.3f}" for v in sigma])
    pad = 0.15 * np.ptp(sigma)
    ax.set_xlim(sigma[0] - pad, sigma[-1] + pad)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.margins(y=0.18)
    low, high = ax.get_ylim()
    if high - low < 0.01:
        middle = 0.5 * (low + high)
        ax.set_ylim(middle - 0.005, middle + 0.005)
    ax.set_ylabel("IoU" if key == "iou" else "Chamfer (cells)")
    if key != "iou":
        ax.set_xlabel("Noise σ")


def wake_figure(wake, noise):
    fig = plt.figure(figsize=(WIDTH, 8.82))
    case = wake["cases"][0]
    fits = {r["method"]: r for r in case["fits"]}
    lim = curl_limit(wake["cases"])
    label(fig, 0.13, 0.18, "(a)  Far-wake assimilation", left=True, bold=True)
    label(fig, 3.65, 0.18, "(b)  Joint recovery", left=True, bold=True)
    for j, t in enumerate(wake["snapshots"]):
        label(fig, 0.86 + j * 1.06, 0.48, f"Step {t}")
    for i, name in enumerate(("Truth", "Upwind", "MUSCL")):
        y = 0.65 + i * 1.06
        label(fig, 0.17, y + 0.51, name, rotation=90, bold=True)
        for j in range(3):
            field(
                fig,
                0.35 + j * 1.06,
                y,
                1.02,
                case["truth"],
                fits.get(name.lower()),
                j,
                lim,
                probes=wake["probes"] if i == 0 else None,
            )
    scale(fig, 4.02, lim, sensors=True)
    cols = (4.84, 5.60, 6.44)
    for x, title in zip(cols, ("Truth", "Upwind", "MUSCL")):
        label(fig, x, 0.48, title, bold=True)
    for j, name in enumerate(
        (
            "x",
            "y",
            "Radius",
            "U",
            "μ × 10³",
            "U err. %",
            "μ err. %",
            "IoU",
            "u RMSE",
            "ω RMSE",
            "Fit (s)",
        )
    ):
        y = 0.79 + j * 0.285
        band(fig, y, STRIPE if j % 2 == 0 else "white", x=3.6, w=3.26, h=0.285)
        label(fig, 3.65, y, name, left=True)
    for x, r in zip(cols, (case, fits["upwind"], fits["muscl"])):
        values = [f"{v:.3f}" for v in (*r["geometry"], r["u_in"], 1e3 * r["mu"])]
        if r is case:
            values += ["–"] * 6
        else:
            values += [
                f"{r['u_error_pct']:.1f}",
                f"{r['mu_error_pct']:.1f}",
                f"{r['iou']:.3f}",
                f"{r['wake_velocity_rmse']:.4f}",
                f"{r['wake_vorticity_rmse']:.3f}",
                f"{r['seconds']:.1f}",
            ]
        for j, val in enumerate(values):
            label(fig, x, 0.79 + j * 0.285, val)

    label(fig, 0.13, 4.47, "(c)  Noise sensitivity", left=True, bold=True)
    label(fig, 2.19, 4.47, "Mean ± sample SD across three draws at each σ", left=True)
    legend(
        fig,
        4.77,
        [
            Line2D(
                [],
                [],
                color=PURPLE,
                marker="s",
                markerfacecolor="white",
                ls="--",
                label="Projection at t = 0",
            ),
            Line2D([], [], color=TEAL, marker="o", label=f"{noise['steps']} MUSCL steps"),
        ],
    )
    for i, case in enumerate(noise["cases"]):
        x = 0.77 + i * 3.45
        label(
            fig,
            x + 1.28,
            5.09,
            "L-shaped body" if case["name"] == "L" else "Staggered pair",
            bold=True,
        )
        noise_chart(fig, x, 5.32, case, "iou")
        noise_chart(fig, x, 7.02, case, "chamfer")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/v050_gpu_benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf8"))
    smoke = report["mode"] != "gpu"
    if smoke and args.output_dir.resolve() == Path("outputs").resolve():
        parser.error("Select --output-dir data/smoke_v050 for CPU previews")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.linewidth": 0.8,
        }
    )
    plots = (
        ("solver_ablation_256", solver_figure, ("solver",)),
        ("equal_res_4dvar_matrix", matrix_figure, ("matrix",)),
        ("muscl_long_horizon_and_noise", wake_figure, ("wake", "noise")),
    )
    for name, plot, keys in plots:
        fig = plot(*(report[k] for k in keys))
        if smoke:
            y = {"solver": 8.15, "matrix": 5.58, "wake": 0.18}[keys[0]]
            label(fig, 6.13, y, "CPU SMOKE", color="#a8230c", bold=True)
        fig.savefig(
            args.output_dir / f"v050_{name}.png", dpi=args.dpi, metadata={"Source": args.input.name}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
