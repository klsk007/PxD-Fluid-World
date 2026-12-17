"""Render the 600 dpi comparison directly from the two archived L40 reports.

Run with `python scripts/render_v080_figures.py`. All measurements including
wall units, spectra and timing sums come from the archived evaluations.
"""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WIDTH = 17.78 / 2.54
INK, MUTED, RULE, SHADE = "#112d43", "#465e70", "#ccdbe1", "#eaf2f6"
BLUE, ORANGE, GREEN, RED = "#006cb4", "#bd5100", "#007b5b", "#a5272e"
METHODS = {
    "dns": ("DNS", INK, "-"),
    "pxd": ("PxD-3D-LWM", BLUE, (0, (5, 2))),
    "baseline": ("Unconstrained", ORANGE, (0, (4, 2, 1, 2))),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.labelpad": 1.5,
    "xtick.labelcolor": MUTED,
    "ytick.labelcolor": MUTED,
    "xtick.color": RULE,
    "ytick.color": RULE,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def box(fig, x, y, w, h):
    """Layout in print inches, starting at the upper left."""
    height = fig.get_figheight()
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def fill(fig, x, y, w, h, color):
    left, bottom, width, height = box(fig, x, y, w, h)
    fig.add_artist(
        Rectangle((left, bottom), width, height, facecolor=color, edgecolor="none", zorder=-1)
    )


def text(fig, x, y, label, color=INK, *, bold=False, align="left"):
    fig.text(
        x / WIDTH,
        1 - y / fig.get_figheight(),
        label,
        color=color,
        weight="bold" if bold else "normal",
        va="center",
        ha=align,
    )


def canvas(height, title, subtitle):
    fig = plt.figure(figsize=(WIDTH, height))
    fill(fig, 0, 0, WIDTH, 0.34, INK)
    text(fig, 0.15, 0.17, title, "white", bold=True)
    text(fig, WIDTH - 0.15, 0.17, subtitle, "white", align="right")
    return fig


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"v080_{name}.png", dpi=600, facecolor="white")
    plt.close(fig)


def slices(fig, record, *, channel=False):
    field = "streak" if channel else "vorticity"
    # In a failed run compare the earliest common output, never mismatched times.
    last = all(field in record[m] for m in METHODS)
    step = record["config"]["outputs"][-1 if last else 0]
    states = [record[m] if last else record[m].get("first_output", {}) for m in METHODS]
    limit = np.percentile(np.abs(states[0][field]), 99.5)
    w = 2.16
    h = w * record["config"]["lz"] / record["config"]["lx"] if channel else w
    scale = mpl.colors.Normalize(-limit, limit)
    for i, (m, state) in enumerate(zip(METHODS, states, strict=True)):
        name, color, style = METHODS[m]
        x = 0.15 + 2.27 * i
        text(fig, x, 0.54, f"({chr(97 + i)})", bold=True)
        key = fig.add_axes(box(fig, x + 0.27, 0.48, 0.36, 0.12))
        key.plot([0, 1], [0, 0], ls=style, color=color, lw=1.8)
        key.set_axis_off()
        text(fig, x + 0.69, 0.54, name, color, bold=True)
        ax = fig.add_axes(box(fig, x, 0.69, w, h))
        if field in state:
            ax.imshow(
                np.asarray(state[field]).T,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                norm=scale,
                interpolation="nearest",
            )
        else:
            ax.text(0.5, 0.5, "No finite output", ha="center", va="center", color=RED)
        ax.set_axis_off()
        arm = record[m]
        if not arm.get("stable", True) or arm.get("invalid_wall_units"):
            warning = (
                f"Failed at step {arm['failure_step']}"
                if "failure_step" in arm
                else "Invalid wall units"
            )
            ax.text(
                0.5,
                0.12,
                warning,
                transform=ax.transAxes,
                va="center",
                ha="center",
                color=RED,
                weight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 2},
            )

    y = 0.69 + h + 0.18
    if channel:
        wall = (1 + states[0]["plane_y"]) * 180
        desc = rf"$u'$ in x–z   ·   nominal $y^+={wall:.1f}$"
    else:
        desc = r"Forced $\omega_z$ in x–y   ·   $z=\pi$"
    text(fig, 0.15, y, f"{desc}   ·   step {step}", MUTED)
    cax = fig.add_axes(box(fig, 4.85, y - 0.085, 1.8, 0.08))
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=scale, cmap="RdBu_r"),
        cax=cax,
        orientation="horizontal",
        ticks=[-limit, 0, limit],
    )
    bar.outline.set_visible(False)
    bar.set_ticklabels([f"−{limit:.1f}", "0", f"{limit:.1f}"])
    bar.ax.tick_params(length=0, pad=2)


def panel(fig, col, y, title, ylabel, xlabel, h=1.32):
    x = (0.75, 4.18)[col]
    text(fig, x - 0.60, y - 0.22, title, bold=True)
    ax = fig.add_axes(box(fig, x, y, 2.56, h))
    ax.set_axisbelow(True)
    ax.grid(which="major", color=RULE, linewidth=0.5)
    ax.set(ylabel=ylabel, xlabel=xlabel)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    return ax


def curve(ax, x, y, method):
    _, color, style = METHODS[method]
    ax.plot(x, y, ls=style, lw=1.45, color=color)


def markers(ax, x, y, *, source=False):
    ax.scatter(
        x,
        y,
        edgecolors=MUTED if source else GREEN,
        facecolors="white" if source else GREEN,
        s=12,
        linewidths=0.85,
        zorder=4,
    )


def reference_key(fig, y, entries):
    fig.legend(
        handles=entries,
        loc="center",
        ncol=len(entries),
        frameon=False,
        bbox_to_anchor=(0.5, 1 - y / fig.get_figheight()),
        columnspacing=1.4,
        handlelength=1.8,
        handletextpad=0.5,
    )


def spectra(ax, series, *, forced=False):
    ax.set(xscale="log", yscale="log", xlim=(0.9, 67) if forced else (0.70, 110))
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 10, 20, 50] + ([] if forced else [100])))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    for method, state in series.items():
        if state and "spectrum" in state:
            # Compare the same complete shells below the 128³ grid Nyquist.
            e = state["spectrum"][1:64]
            curve(ax, np.arange(1, len(e) + 1), e, method)
    # Preserve small tails. Use common log limits unless data extend beyond them.
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, 1e-7), max(high, 1.5 if forced else 0.7))


def speedups(ax, forced, cbc):
    peak = max(run[m]["speedup"] for run in (forced, cbc) for m in ("pxd", "baseline"))
    for j, run in enumerate((cbc, forced)):
        for offset, m in [(0.16, "pxd"), (-0.16, "baseline")]:
            speed = run[m]["speedup"]
            color = METHODS[m][1]
            ax.barh(j + offset, speed, color=color, height=0.26)
            ax.text(
                speed + 0.025 * peak,
                j + offset,
                f"{speed:.1f}×",
                color=color,
                va="center",
            )
    ax.set(yticks=[0, 1], yticklabels=["CBC", "Forced"], xlim=(0, peak * 1.46))
    ax.yaxis.grid(False)


def hit_figure(report):
    forced, cbc = report["forced"], report["cbc"]
    fig = canvas(10.61, "Isotropic turbulence   /   128³", "2,097,152 cells     ·     v0.8.0")
    slices(fig, forced)
    ax = panel(fig, 0, 3.64, "(d)  Forced HIT spectrum", r"$E(k)$", "Shell  k")
    ax.axvspan(4, 10, color=SHADE)
    spectra(ax, {m: forced[m] for m in METHODS}, forced=True)
    k = np.array([4, 20])
    guide = 3.4 * forced["dns"]["spectrum"][6] * (k / 6) ** (-5 / 3)
    ax.plot(k, guide, ":", color=MUTED, lw=1.5)
    ax.text(0.71, 0.87, r"$k^{-5/3}$", transform=ax.transAxes, color=MUTED)
    ax = panel(fig, 1, 3.64, "(e)  Forced energy   ·   ±4% band", r"$K/K_0$", "Macro-step")
    cfg = forced["config"]
    ax.axhspan(0.96, 1.04, color=SHADE)
    for m in METHODS:
        if "energy" in forced[m]:
            ratio = np.asarray(forced[m]["energy"]) / forced["initial"]["energy"]
            curve(ax, [0, *cfg["outputs"]], [1, *ratio], m)
    ax.set(xticks=np.linspace(0, cfg["steps"], 5, dtype=int), xlim=(0, cfg["steps"]))
    text(fig, 0.15, 5.50, "Fit over k = 4–10", MUTED)
    for x, m in zip((1.67, 3.05, 4.90), METHODS, strict=True):
        name, color, _ = METHODS[m]
        a = forced[m].get("alpha")
        value = f"{a:.3f}" if a is not None else "—"
        text(fig, x, 5.50, f"{name}  α = {value}", color)

    experiments = cbc["experiment"]["stations"]
    stations = []
    for col, (letter, station) in enumerate((("f", "98"), ("g", "171"))):
        ax = panel(
            fig,
            col,
            6.08,
            rf"({letter})  CBC at $U_0t/M={station}$",
            r"$E(k)$",
            "Wavenumber  k",
        )
        spectra(ax, {m: cbc[m].get("stations", {}).get(station) for m in METHODS})
        for s in ("42", station):
            point = experiments[s]
            markers(ax, point["k"], point["spectrum"], source=s == "42")
        stations.append(ax)
    bounds = [ax.get_ylim() for ax in stations]
    for ax in stations:
        ax.set_ylim(min(low for low, _ in bounds), max(high for _, high in bounds))
    reference_key(
        fig,
        7.95,
        [
            Line2D(
                [], [], ls="", marker="o", color=MUTED, mfc="white", ms=4, label="CBC 1971 at 42"
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                color=GREEN,
                ms=4,
                label="CBC 1971 at the indicated station",
            ),
        ],
    )
    ax = panel(fig, 0, 8.51, "(h)  Wind-tunnel decay", r"$K$", r"Station  $U_0t/M$")
    for m in METHODS:
        if "energy" in cbc[m]:
            curve(
                ax,
                [42, *np.add(42, cbc["config"]["outputs"])],
                [cbc["initial"]["energy"], *cbc[m]["energy"]],
                m,
            )
    markers(ax, [42, 98, 171], [experiments[s]["energy"] for s in ("42", "98", "171")])
    ax.set(xticks=[42, 70, 98, 135, 171], ylim=(0, None))
    ax = panel(fig, 1, 8.51, "(i)  End-to-end L40 speedup", "", "DNS time / forecast time")
    speedups(ax, forced, cbc)
    failed = [
        f"{METHODS[m][0]} at step {cbc[m]['failure_step']}"
        for m in METHODS
        if "failure_step" in cbc[m]
    ]
    if failed:
        text(fig, 0.15, 10.41, "CBC rollout failure   ·   " + "   /   ".join(failed), RED)
    else:
        relative = [
            cbc["dns"]["stations"][s]["energy"] / experiments[s]["energy"] - 1
            for s in ("98", "171")
        ]
        text(
            fig,
            0.15,
            10.41,
            f"DNS energy vs CBC 1971   ·   {relative[0]:+.2%} at 98   ·   {relative[1]:+.2%} at 171",
            MUTED,
        )
    save(fig, "hit3d_cbc_spectrum_and_speedup")


def wall_table(fig, y, run):
    text(fig, 3.58, y - 0.22, "(i)  Wall statistics", bold=True)
    x = [3.60, 4.82, 5.56, 6.20, 6.86]
    fill(fig, 3.55, y, 3.36, 0.25, SHADE)
    for pos, title in zip(
        x, ["", r"$Re_\tau$", r"$10^3 C_f$", r"$y_p^+$", r"$u_p^+$"], strict=True
    ):
        text(fig, pos, y + 0.125, title, align="right")
    for i, (m, name) in enumerate(
        zip(["mkm", *METHODS], ["MKM", "DNS", "PxD", "Unc."], strict=True)
    ):
        color = GREEN if m == "mkm" else METHODS[m][1]
        s = run["mkm"] if m == "mkm" else run[m].get("statistics")
        values = (
            [
                f"{s['re_tau']:.1f}",
                f"{1e3 * s['cf']:.3f}",
                f"{s['peak_y_plus']:.2f}",
                f"{s['peak_u_rms']:.2f}",
            ]
            if s
            else ["—"] * 4
        )
        center = y + 0.40 + 0.26 * i
        text(fig, x[0], center, name, color, bold=True)
        for pos, value in zip(x[1:], values, strict=True):
            text(fig, pos, center, value, color, align="right")
    text(fig, 3.59, y + 1.51, r"$p$ denotes the streamwise RMS peak.", MUTED)


def channel_figure(report):
    run = report["channel"]
    fig = canvas(
        9.36,
        "Turbulent channel   /   128 × 96 × 128",
        "1,572,864 cells     ·     v0.8.0",
    )
    slices(fig, run, channel=True)
    ref = run["mkm"]
    purple = "#854491"
    reference_key(
        fig,
        2.34,
        [
            Line2D([], [], ls="", marker="o", color=GREEN, ms=4, label="MKM 1999"),
            Line2D([], [], ls=":", color=MUTED, label=r"$U^+=y^+$"),
            Line2D([], [], ls="--", color=purple, label=r"$U^+=\ln(y^+)/0.41+5.2$"),
        ],
    )
    entries = [
        ("u_plus", "(d)  Mean velocity", r"$U^+$"),
        ("u_rms", "(e)  Streamwise RMS", r"$u_{\mathrm{rms}}^+$"),
        ("v_rms", "(f)  Wall-normal RMS", r"$v_{\mathrm{rms}}^+$"),
        ("w_rms", "(g)  Spanwise RMS", r"$w_{\mathrm{rms}}^+$"),
        ("minus_uv", "(h)  Reynolds shear", r"$-\overline{u'v'}^+$"),
    ]
    profiles = {m: run[m]["statistics"] for m in METHODS if "statistics" in run[m]}
    top = max(180, *(p["y_plus"][-1] for p in profiles.values()))
    for i, (key, title, label) in enumerate(entries):
        row, col = divmod(i, 2)
        ax = panel(fig, col, 2.91 + 2.17 * row, title, label, r"Wall distance  $y^+$")
        if i == 0:
            ax.set_xscale("log")
            y = np.geomspace(0.4, 7)
            ax.plot(y, y, ":", color=MUTED)
            y = np.geomspace(28, 180)
            ax.plot(y, np.log(y) / 0.41 + 5.2, "--", color=purple)
            ax.set(xlim=(0.38, top * 1.08))
        else:
            ax.set(xlim=(0, top))
            ax.xaxis.set_major_locator(MaxNLocator(6))
        if i == 1:
            ax.axvspan(11, 20, color=SHADE)
        for m, s in profiles.items():
            curve(ax, s["y_plus"], s[key], m)
        markers(ax, ref["y_plus"][::2], ref[key][::2])
    wall_table(fig, 7.25, run)
    n = len(run["config"]["outputs"])
    text(
        fig,
        0.15,
        9.15,
        f"Profiles average {n} outputs and both walls. Shading marks 11 ≤ y⁺ ≤ 20.",
        MUTED,
    )
    save(fig, "channel3d_wall_law_and_reynolds")


def measured(key, row):
    """Display descriptive values only. The benchmark determines every verdict."""
    if key == "stability":
        return f"{row['divergence']:.2e}" if row["stable"] else "Unstable"
    values = [v for k, v in row.items() if k != "status"]
    if not values or None in values:
        return "Unavailable"
    if key == "slope":
        return f"{row['vs_dns']:.3f} / {row['vs_kolmogorov']:.3f}"
    if key == "peak":
        return f"{row['y_plus']:.2f} / {max(row['dns'], row['mkm']):.2%}"
    if key == "hit_speed":
        return f"{row['minimum']:.2f}×"
    if key == "channel_speed":
        return f"{row['speedup']:.2f}×"
    return f"{max(values):.2%}"


def score_figure(report, previous):
    cards = [previous["scorecard"], report["scorecard"], report["baseline_scorecard"]]
    labels = [("v0.7.0", "pxd"), ("v0.8.0", "pxd"), ("v0.8.0", "baseline")]
    fig = canvas(8.75, "(a)  Three-dimensional validation", "Eight fixed criteria   /   float64")
    centers = [3.09, 4.60, 6.11]
    text(fig, 0.16, 0.55, "Criterion", bold=True)
    text(fig, 0.16, 0.75, "Hard threshold", MUTED)
    for x, (version, method), card in zip(centers, labels, cards, strict=True):
        name, color, _ = METHODS[method]
        n = sum(item["status"] == "PASS" for item in card.values())
        text(fig, x, 0.55, name, color, bold=True, align="center")
        text(fig, x, 0.75, f"{version}   ·   {n} / 8", MUTED, align="center")
    rows = [
        ("slope", "HIT inertial slope", "Δα ≤ 0.15 / 0.20"),
        ("decay", "CBC decay at 98, 171", "Each error ≤ 8%"),
        ("stability", "HIT stability", "Stable, max |∇·u| < 10⁻¹¹"),
        ("hit_speed", "HIT speedup", "Both ratios ≥ 25×"),
        ("wall_law", "Channel mean velocity", "Relative L₂ ≤ 5%"),
        ("friction", "Channel friction", r"$C_f$ and $Re_\tau$ errors ≤ 5%"),
        ("peak", "Channel RMS peak", "y⁺ ∈ [11, 20], error ≤ 12%"),
        ("channel_speed", "Channel speedup", "Ratio ≥ 20×"),
    ]
    for i, (key, title, threshold) in enumerate(rows):
        y = 0.91 + 0.49 * i
        fill(fig, 0.11, y, 2.21, 0.46, SHADE)
        text(fig, 0.16, y + 0.135, title, bold=True)
        text(fig, 0.16, y + 0.33, threshold, MUTED)
        for x, card in zip(centers, cards, strict=True):
            item = card[key]
            passed = item["status"] == "PASS"
            fill(fig, x - 0.74, y, 1.48, 0.46, "#e4f4ee" if passed else "#fcebea")
            text(
                fig,
                x,
                y + 0.135,
                item["status"],
                GREEN if passed else RED,
                bold=True,
                align="center",
            )
            text(fig, x, y + 0.33, measured(key, item), align="center")
    notes = [
        "Slope errors compare with DNS and 5/3. CBC uses both experiment and DNS.",
        "Channel errors use DNS and MKM, plus 180 for Reτ. Peak cells show y⁺ / error.",
        "Errors show the worst comparison. HIT speedup shows the slower ratio.",
    ]
    for i, note in enumerate(notes):
        text(fig, 0.16, 5.00 + 0.21 * i, note, MUTED)
    fill(fig, 0, 5.69, WIDTH, 0.34, INK)
    text(fig, 0.15, 5.86, "(b)  Synchronized wall time in seconds", "white", bold=True)
    text(fig, 6.85, 5.86, "v0.8.0   /   NVIDIA L40", "white", align="right")
    positions = [0.16, 1.04, 2.50, 3.37, 4.23, 5.10, 5.95, 6.86]
    columns = ["Case", "Model", "DNS", "Encode", "Rollout", "Decode", "Total", "Speedup"]
    for i, (x, col) in enumerate(zip(positions, columns, strict=True)):
        text(fig, x, 6.24, col, bold=True, align="left" if i < 2 else "right")
    for i, (case, label) in enumerate(
        [("forced", "Forced"), ("cbc", "CBC"), ("channel", "Channel")]
    ):
        y = 6.54 + i * 0.56
        if i % 2 == 0:
            fill(fig, 0.10, y - 0.14, 6.80, 0.56, SHADE)
        run = report[case]
        text(fig, positions[0], y, label, bold=True)
        text(fig, positions[2], y, f"{run['dns']['seconds']:.4f}", align="right")
        for j, (m, name) in enumerate([("pxd", "PxD"), ("baseline", "Unc.")]):
            arm = run[m]
            row = y + j * 0.28
            color = METHODS[m][1]
            text(fig, positions[1], row, name, color, bold=True)
            for x, key in zip(
                positions[3:7], ["encode_s", "rollout_s", "decode_s", "seconds"], strict=True
            ):
                text(fig, x, row, f"{arm[key]:.5f}", align="right")
            text(fig, positions[-1], row, f"{arm['speedup']:.2f}×", color, bold=True, align="right")
    text(
        fig,
        0.16,
        8.28,
        "Total includes one encode, the full latent rollout and all requested decodes.",
        MUTED,
    )
    unstable = any(
        not report[case][method]["stable"]
        for case in ("forced", "cbc", "channel")
        for method in ("pxd", "baseline")
    )
    if unstable:
        text(fig, 0.16, 8.50, "Speedup measures runtime even when the rollout is unstable.", RED)
    else:
        text(
            fig,
            0.16,
            8.50,
            "Speedup is DNS time divided by total. Training and diagnostics are excluded.",
            MUTED,
        )
    save(fig, "3d_pass_fail_scorecard")


def main():
    def load(version):
        path = ROOT / "benchmarks" / f"v{version}_gpu_benchmark.json"
        return json.loads(path.read_text(encoding="utf8"))

    with mpl.rc_context(STYLE):
        previous, report = load("070"), load("080")
        score_figure(report, previous)
        hit_figure(report)
        channel_figure(report)


if __name__ == "__main__":
    main()
