"""Rebuild the three v0.9 figures from measured fields and traces in the benchmark JSON.

Run 'python scripts/render_v090_figures.py' for the release figures. The
--smoke option writes layout checks under data/ only. All panels use the
stored samples. Crops and display limits never enter the score calculations.
"""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 17.78 / 2.54
INK, GRAY, RULE, PALE = "#142d40", "#466173", "#bfd0d6", "#edf4f6"
TEAL, AMBER, BLUE = "#006e65", "#ad4813", "#22559e"
CASES = {"sphere": "Sphere", "elbow": "Curved elbow", "torus": "Torus", "array": "Staggered pair"}
ARMS = {"pxd": ("PxD", TEAL), "baseline": ("Unconstrained", AMBER)}
SPEED = LinearSegmentedColormap.from_list(
    "speed", ["#09182f", "#22519b", "#1596ad", "#c5e8e1", "#ffdb78", "#ef7928", "#94173a"]
)
SOLID = LinearSegmentedColormap.from_list("solid", [PALE, "#62c1b4", "#004c50"])
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.8,
    "axes.labelpad": 1,
    "xtick.labelcolor": GRAY,
    "ytick.labelcolor": GRAY,
    "xtick.color": RULE,
    "ytick.color": RULE,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "grid.linewidth": 0.5,
}


def box(fig, x, y, w, h):
    """Position in print inches from the top left, including outer margins."""
    height = fig.get_figheight()
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def label(fig, x, y, text, color=INK, *, bold=False, align="left", rotation=0):
    fig.text(
        *box(fig, x, y, 0, 0)[:2],
        text,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
        rotation=rotation,
    )


def fill(fig, x, y, w, h, color=PALE):
    a, b, c, d = box(fig, x, y, w, h)
    fig.add_artist(Rectangle((a, b), c, d, facecolor=color, edgecolor="none", zorder=-2))


def scale(fig, x, y, width, cmap, ticks, labels=None):
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(ticks[0], ticks[-1]), cmap=cmap),
        cax=fig.add_axes(box(fig, x, y, width, 0.09)),
        orientation="horizontal",
        ticks=ticks,
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=2)
    if labels:
        bar.set_ticklabels(labels)


def scores(fig, rows, top):
    """One terminal wake error and two constraint checks per geometry and arm."""
    label(fig, 0.1, top + 0.13, "(e)  Diagnostics", bold=True)
    label(fig, 0.1, top + 0.38, "Obstacle", GRAY)
    for j, title in enumerate(
        ["Wake NRMSE", r"Peak solid $|\mathbf{u}|$", r"Peak $|\nabla\!\cdot\!\mathbf{u}|$"]
    ):
        x = 2.35 + 1.83 * j
        label(fig, x, top + 0.13, title, bold=True, align="center")
        label(fig, x - 0.42, top + 0.38, "PxD", TEAL, align="center")
        label(fig, x + 0.42, top + 0.38, "Unconstr.", AMBER, align="center")
    for i, (name, caption) in enumerate(CASES.items()):
        y = top + 0.64 + i * 0.25
        if i % 2 == 0:
            fill(fig, 0.06, y - 0.125, 6.88, 0.25)
        label(fig, 0.1, y, caption)
        for k, (arm, (_, color)) in enumerate(ARMS.items()):
            group = rows[name][arm]
            f, z = group["decoded"], group["latent"]
            peak = max(f["divergence"], z["peak_divergence"])
            speed = max(z["solid_peak_speed"], f["solid_peak_speed"])
            values = [f"{f['wake_nrmse']:.2%}", f"{speed:.3g}", f"{peak:.2g}"]
            for j, value in enumerate(values):
                label(fig, 1.93 + 1.83 * j + 0.84 * k, y, value, color, align="center")


def rollout(report):
    """Aligned x-y speed and x-z vorticity cuts. x points to the right."""
    rows = report["ood"]
    fig = plt.figure(figsize=(WIDTH, 11.18))
    label(fig, 0.12, 0.19, r"Speed  $|\mathbf{u}|/U$", bold=True)
    scale(fig, 1.31, 0.09, 1.78, SPEED, [0, 1, 2], ["0", "1", "≥2"])
    label(fig, 3.33, 0.19, r"Vorticity  $\omega_y H/U$", bold=True)
    scale(fig, 4.78, 0.09, 1.85, "RdBu_r", [-24, 0, 24], ["≤−24", "0", "≥24"])
    width, height = 2.04, 1.02
    columns = {"dns": ("DNS", INK), "pxd": ("PxD-3D-Geom-LWM", TEAL), "baseline": ARMS["baseline"]}
    for j, (arm, (caption, color)) in enumerate(columns.items()):
        x = 0.65 + j * 2.11
        label(fig, x + width / 2, 0.54, caption, color, bold=True, align="center")
        for i, (name, case) in enumerate(CASES.items()):
            row = rows[name]
            frame = row[arm] if arm == "dns" else row[arm]["decoded"]
            top = 0.70 + i * 2.21
            if j == 0:
                label(
                    fig,
                    0.16,
                    top + 1.04,
                    f"({chr(97 + i)})  {case}",
                    bold=True,
                    rotation=90,
                    align="center",
                )
            for k, (plane, field, cmap, vmin, vmax) in enumerate(
                [("xy", "xy_speed", SPEED, 0, 2), ("xz", "xz_vorticity", "RdBu_r", -24, 24)]
            ):
                y = top + k * 1.055
                if j == 0:
                    label(
                        fig,
                        0.44,
                        y + height / 2,
                        "–".join(plane),
                        GRAY,
                        align="center",
                        rotation=90,
                    )
                a = np.asarray(frame[field]).T
                mask = np.asarray(row[plane + "_solid"]).T
                ax = fig.add_axes(box(fig, x, y, width, height))
                # Retain the entire streamwise extent. Show the central band of
                # height Lx/2 at equal physical aspect, without smoothing.
                ax.imshow(
                    a, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"
                )
                for line, size in (("white", 1.1), (INK, 0.55)):
                    ax.contour(mask, levels=[0.5], colors=[line], linewidths=size)
                middle = (a.shape[0] - 1) / 2
                ax.set_ylim(middle - a.shape[1] / 4, middle + a.shape[1] / 4)
                ax.set_axis_off()
    scores(fig, rows, 9.53)
    return fig


def compact(value):
    return f"{value:.3g}" if value < 1000 else f"{value / 1000:g}k"


def multigrid(report):
    """Matched points share one PCG problem, independent of method ordering."""
    rows = sorted(report["scaling"], key=lambda r: (r["shape"], r["geometry"], r["contrast"]))
    top = 0.87
    height = 0.275 * len(rows)
    fig = plt.figure(figsize=(WIDTH, height + 7.15))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="white", mew=1.4, color=AMBER, label="Cold Jacobi"),
        Line2D([], [], ls="", marker="D", color=TEAL, ms=5, label="Cached multigrid"),
    ]
    fig.legend(handles=handles, ncol=2, loc="upper center", frameon=False, handletextpad=0.25)
    for x, caption in [(0.09, "Grid"), (1.16, "Mask"), (1.80, "Contrast"), (6.26, "J / MG")]:
        label(fig, x, 0.64, caption, bold=True)
    shapes = list(dict.fromkeys(tuple(r["shape"]) for r in rows))
    for j, shape in enumerate(shapes):
        y = top + j * 1.1
        if j % 2 == 0:
            fill(fig, 0.05, y, 6.9, 1.1)
        if min(shape) == max(shape):
            label(fig, 0.10, y + 0.55, f"{shape[0]}³", bold=True)
        else:
            label(fig, 0.10, y + 0.43, f"{shape[0]} ×", bold=True)
            label(fig, 0.10, y + 0.68, f"{shape[1]} × {shape[2]}", bold=True)
    for i, r in enumerate(rows):
        y = top + (i + 0.5) * 0.275
        label(fig, 1.16, y, "Torus" if r["geometry"] == "torus" else "Elbow")
        label(fig, 2.22, y, f"{r['contrast']}∶1", align="center")
        label(fig, 6.91, y, f"{r['speedup']:.2f}×", align="right")
    for j, (key, title) in enumerate(
        [("iterations", "(a)  Iterations"), ("ms", "(b)  ms / solve")]
    ):
        x = 2.68 + j * 1.81
        label(fig, x + 0.76, 0.64, title, bold=True, align="center")
        ax = fig.add_axes(box(fig, x, top, 1.52, height), facecolor="none")
        a, b = [np.array([r[m][key] for r in rows]) for m in ("jacobi", "multigrid")]
        y = np.arange(len(rows))
        ax.set(xscale="log", ylim=(len(rows) - 0.5, -0.5), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.hlines(y, a, b, color=GRAY, linewidth=0.9)
        ax.plot(a, y, "o", color=AMBER, mfc="white", mew=1.3, ms=5)
        ax.plot(b, y, "D", color=TEAL, ms=4.2)
        low, high = min(a.min(), b.min()), max(a.max(), b.max())
        margin = (high / low) ** 0.1
        ax.set_xlim(low / margin, high * margin)
        ticks = sorted(set(float(f"{v:.1g}") for v in np.geomspace(low, high, 3)))
        ax.set_xticks(ticks, [compact(t) for t in ticks])
        ax.minorticks_off()
    speedup(fig, report, top + height + 0.54)
    return fig


def speedup(fig, report, top):
    data, cfg = report["ood"], report["forecast"]
    label(fig, 0.09, top, "(c)  DNS time / forecast time", bold=True)
    label(fig, 6.89, top, f"{cfg['steps']} latent steps   ·   one decode", GRAY, align="right")
    ax = fig.add_axes(box(fig, 1.35, top + 0.44, 5.44, 1.75))
    peak = max(data[k][m]["timing"]["speedup"] for k in CASES for m in ARMS)
    ax.set(
        yticks=np.arange(4),
        yticklabels=CASES.values(),
        ylim=(3.51, -0.51),
        xlim=(0, 1.20 * max(20, peak)),
    )
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x")
    ax.axvline(20, color=INK, ls="--", lw=1.1)
    for j, (arm, (caption, color)) in enumerate(ARMS.items()):
        y = np.arange(4) + (j - 0.5) * 0.37
        ratios = [data[k][arm]["timing"]["speedup"] for k in CASES]
        bars = ax.barh(y, ratios, height=0.29, color=color, label=caption)
        ax.bar_label(
            bars,
            fmt="%.1f×",
            padding=3,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=2,
        borderaxespad=0,
        handlelength=1.15,
    )
    label(fig, 6.88, top + 0.24, "Dashed line at 20×", GRAY, align="right")
    label(fig, 0.09, top + 2.69, "(d)  Synchronized wall time  (s)", bold=True)
    label(fig, 6.89, top + 2.69, report["environment"]["device"], GRAY, align="right")
    xs = [0.1, 1.48, 2.77, 3.58, 4.39, 5.20, 6.04, 6.9]
    titles = ["Obstacle", "Model", "DNS", "Encode", "Rollout", "Decode", "Total", "Ratio"]
    for j, (x, title) in enumerate(zip(xs, titles, strict=True)):
        label(fig, x, top + 3.02, title, bold=True, align="left" if j < 2 else "right")
    for i, (name, case) in enumerate(CASES.items()):
        row = data[name]
        y = top + 3.31 + i * 0.60
        if i % 2 == 0:
            fill(fig, 0.05, y - 0.15, 6.90, 0.60)
        label(fig, 0.1, y, case)
        label(fig, xs[2], y, f"{row['dns']['seconds']:.4g}", align="right")
        for k, (arm, (_, color)) in enumerate(ARMS.items()):
            t = row[arm]["timing"]
            yy = y + k * 0.30
            label(fig, xs[1], yy, "PxD" if k == 0 else "Unc.", color, bold=True)
            for x, key in zip(
                xs[3:7], ("encode_s", "rollout_s", "decode_s", "total_s"), strict=True
            ):
                label(fig, x, yy, f"{t[key]:.4g}", align="right")
            label(fig, xs[7], yy, f"{t['speedup']:.2f}×", color, align="right")


def probe_cloud(fig, row):
    """Axonometric projection of every probe and every solid voxel center."""
    ax = fig.add_axes(box(fig, 0.05, 5.0, 3.22, 3.06))
    mask = np.array(row["reference"], dtype=bool)
    probes = (np.asarray(row["probes"]) + 0.5) / mask.shape
    body = (np.argwhere(mask) + 0.5) / mask.shape
    proj = np.array([[0.866, -0.5], [0.866, 0.5], [0, 1.0]])
    for p in product([0, 1], repeat=3):
        for d in np.flatnonzero(np.asarray(p) == 0):
            q = np.array(p)
            q[d] = 1
            endpoints = np.array([p, q]) @ proj
            ax.plot(*endpoints.T, color=INK if not any(p) else RULE, lw=0.85)
    for coords, color, alpha, size in [(probes, BLUE, 0.44, 2.0), (body, AMBER, 0.48, 6.0)]:
        ax.scatter(*(coords @ proj).T, color=color, alpha=alpha, s=size, linewidths=0, zorder=3)
    for i, letter in enumerate("xyz"):
        ax.text(
            *(proj[i] * 0.5 + [-0.065, -0.085 if i == 0 else 0.055]),
            letter,
            ha="center",
            va="center",
        )
    ax.set_aspect("equal")
    ax.set_axis_off()


def tomography(report):
    row = report["tomography"]
    fig = plt.figure(figsize=(WIDTH, 8.73))
    ref = np.asarray(row["reference"])
    pred = np.asarray(row["occupancy"])
    center = np.rint(np.argwhere(ref).mean(axis=0) + 0.5).astype(int)
    n = ref.shape[0]
    label(fig, 0.1, 0.19, f"{n * 2}³ DNS   →   {n}³ inversion", bold=True)
    label(fig, 3.1, 0.19, "Solid fraction")
    scale(fig, 4.34, 0.08, 2.42, SOLID, [0, 0.5, 1])
    for j, (plane, d) in enumerate([("x–y", 2), ("x–z", 1), ("y–z", 0)]):
        x = 0.49 + 2.18 * j
        label(fig, x + 0.99, 0.54, f"({chr(97 + j)})  {plane}", bold=True, align="center")
        for i, field in enumerate([ref, pred]):
            y = 0.72 + 2.07 * i
            if j == 0:
                label(
                    fig,
                    0.2,
                    y + 1.0,
                    ("Reference", "Recovered")[i],
                    rotation=90,
                    bold=True,
                    align="center",
                )
            ax = fig.add_axes(box(fig, x, y, 1.99, 1.99))
            ax.imshow(
                np.take(field, center[d], axis=d).T,
                origin="lower",
                cmap=SOLID,
                interpolation="nearest",
                vmin=0,
                vmax=1,
            )
            if i:
                ax.contour(
                    np.take(ref, center[d], axis=d).T,
                    levels=[0.5],
                    colors=[AMBER],
                    linewidths=1.3,
                    linestyles="--",
                )
            cx, cy = np.delete(center, d) - 0.5
            ax.set(xlim=(cx - n / 4, cx + n / 4), ylim=(cy - n / 4, cy + n / 4))
            ax.set_axis_off()
    label(fig, 0.08, 5.03, "(d)  Probe locations", bold=True)
    probe_cloud(fig, row)
    label(fig, 0.1, 8.10, f"{row['probe_count']:,} fluid probes", BLUE, bold=True)
    label(fig, 0.1, 8.35, "Reference solid", AMBER, bold=True)
    label(fig, 0.1, 8.58, f"{row['unknowns']:,} unknowns    ·    Dice {row['dice']:.3f}", GRAY)
    for i, (title, key, color) in enumerate(
        [("(e)  Volumetric IoU", "iou_history", TEAL), ("(f)  Probe MSE", "loss", BLUE)]
    ):
        y = 5.03 + i * 1.72
        series = row[key]
        label(fig, 3.36, y, title, bold=True)
        label(fig, 6.9, y, f"Final  {series[-1]:.3g}", color, align="right")
        ax = fig.add_axes(box(fig, 3.94, y + 0.22, 2.9, 1.12))
        ax.grid()
        ax.plot(series, lw=1.75, color=color)
        ax.set(xlim=(0, row["iterations"]))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        if i:
            ax.set(yscale="log", xlabel="Optimization step")
            ticks = sorted(
                set(float(f"{v:.2g}") for v in np.geomspace(min(series), max(series), 3))
            )
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
        else:
            ax.set(ylim=(-0.025, 1.025), yticks=[0, 0.5, 1])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="preview the local plumbing check")
    smoke = parser.parse_args().smoke
    mode = "smoke" if smoke else "gpu"
    source = ROOT / "benchmarks" / f"v090_{mode}_benchmark.json"
    content = source.read_bytes()
    report = json.loads(content)
    if not report.get("complete") or report["mode"] != mode:
        raise ValueError("Need a complete benchmark for the requested mode")
    out = ROOT / ("data/v090_preview" if smoke else "outputs")
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for name, render in [
            ("ood_geometries_rollout", rollout),
            ("multigrid_and_speedup", multigrid),
            ("32768d_tomography", tomography),
        ]:
            fig = render(report)
            fig.savefig(
                out / f"v090_3d_{name}.png",
                dpi=150 if smoke else 600,
                metadata={"Source": f"{source.name} SHA256 {sha256(content).hexdigest()}"},
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
