"""Rebuild all 600 dpi figures using just the archived L40 report."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
INK, MID, GRID = "#102f43", "#4c6574", "#d8e3e7"
BLUE, ORANGE, GREEN, RED = "#006ca8", "#be580d", "#007a61", "#ad3032"
METHODS = dict(
    dns=("DNS", INK, "-"), pxd=("PxD-3D-LWM", BLUE, "--"), baseline=("Unconstrained", ORANGE, "-.")
)
WIDTH = 8
OUT = ROOT / "outputs"


def canvas(height, title, subtitle):
    fig = plt.figure(figsize=(WIDTH, height))
    label(fig, 0.32, 0.29, title, 14, bold=True)
    label(fig, 0.32, 0.58, subtitle, 8, color=MID)
    return fig


def label(fig, x, y, s, size=8, *, bold=False, color=INK, align="left"):
    fig.text(
        x / WIDTH,
        1 - y / fig.get_figheight(),
        s,
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        size=size,
    )


def rect(fig, x, y, w, h):
    height = fig.get_figheight()
    return x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height


def panel(fig, x, y, w, h, title):
    ax = fig.add_axes(rect(fig, x, y, w, h))
    ax.set_axisbelow(True)
    ax.grid(which="major", linewidth=0.5, color=GRID)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.tick_params(which="both", color="#9db0bf", pad=2, length=2)
    ax.set_title(title, loc="left", pad=7, fontweight="bold", size=9)
    return ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"v070_{name}.png", dpi=600, facecolor="white")
    plt.close(fig)


def slices(fig, record, channel):
    field = "streak" if channel else "vorticity"
    last = all(field in record[m] for m in METHODS)
    states = [record[m] if last else record[m].get("first_output", {}) for m in METHODS]
    step = record["config"]["steps"] if last else record["config"]["outputs"][0]
    h = 1.12 if channel else 2.24
    vmax = np.percentile(np.abs(states[0][field]), 99.5)
    for j, ((method, (name, color, _)), state) in enumerate(zip(METHODS.items(), states)):
        x = 0.36 + 2.51 * j
        warn = record[method].get("failure_step")
        title = name + (f"  ·  failed at {warn}" if warn else "")
        label(fig, x, 0.92, title, 8.4, color=color, bold=True)
        ax = fig.add_axes(rect(fig, x, 1.07, 2.24, h))
        if field in state:
            im = ax.imshow(
                np.asarray(state[field]).T,
                origin="lower",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                aspect="auto",
                interpolation="nearest",
            )
        else:
            ax.text(0.5, 0.5, "No finite field", ha="center", va="center")
        ax.set_axis_off()
    y = 1.07 + h + 0.14
    bar = fig.colorbar(
        im,
        cax=fig.add_axes(rect(fig, 5.68, y - 0.03, 1.8, 0.06)),
        orientation="horizontal",
        ticks=[-vmax, 0, vmax],
        format="%g",
    )
    bar.outline.set_visible(False)
    bar.set_ticklabels([f"{-vmax:.1f}", "0", f"{vmax:.1f}"])
    bar.ax.tick_params(length=0, pad=2, labelsize=6.7)
    if channel:
        descriptor = (
            f"Streamwise fluctuation  ·  x–z at nominal y⁺ = {(1 + states[0]['plane_y']) * 180:.1f}"
        )
    else:
        descriptor = r"Spanwise vorticity $\omega_z$  ·  x–y at z = π"
    label(fig, 0.36, y + 0.03, descriptor + f"  ·  macro-step {step}", 7.6, color=MID)


def curve(ax, x, y, method, **kwargs):
    name, color, ls = METHODS[method]
    ax.plot(x, y, ls, color=color, lw=1.35, label=name, **kwargs)


def hit_figure(report):
    f, c = report["forced"], report["cbc"]
    fig = canvas(
        8.68,
        "Isotropic turbulence on 2,097,152 cells",
        "128³ periodic DNS   /   32³ latent grid   /   128 forced steps and 129 decay steps   /   one NVIDIA L40",
    )
    slices(fig, f, False)
    ax = panel(fig, 0.72, 4.10, 2.96, 1.55, "a    Constant-power forcing")
    ax.set(xscale="log", yscale="log", xlabel="Shell wavenumber  k", ylabel="Mean E(k)")
    ax.axvspan(4, 10, color="#e7f3fa")
    for m, (name, color, ls) in METHODS.items():
        if "spectrum" in f[m]:
            e = f[m]["spectrum"]
            ax.plot(
                range(1, 64),
                e[1:64],
                ls,
                lw=1.4,
                color=color,
                label=rf"{name}   α = {f[m]['alpha']:.2f}",
            )
    k = np.array([3, 21])
    ax.plot(
        k,
        3 * f["dns"]["spectrum"][6] * (k / 6) ** (-5 / 3),
        ":",
        lw=1.1,
        color=MID,
        label=r"$k^{-5/3}$",
    )
    ax.set(xlim=(1, 64), ylim=(1e-7, 1.5))
    ax.legend(loc="lower left", fontsize=6.5)
    ax = panel(fig, 4.58, 4.10, 3.02, 1.55, "b    Comte-Bellot & Corrsin spectra")
    ax.set(xscale="log", yscale="log", xlabel="Dimensionless wavenumber  k", ylabel="E(k)")
    legend = []
    for station, color in zip(["42", "98", "171"], [INK, GREEN, ORANGE]):
        exp = c["experiment"]["stations"][station]
        legend.append(Line2D([], [], ls="none", color=color, marker="o", ms=3, label=station))
        ax.scatter(exp["k"], exp["spectrum"], color=color, s=8, zorder=3)
        for m, style in (("dns", "-"), ("pxd", "--")):
            if station == "42":
                if m != "dns":
                    continue
                state = c["initial"]
            else:
                state = c[m].get("stations", {}).get(station)
            if state:
                ax.plot(range(1, 64), state["spectrum"][1:64], style, color=color, lw=1.05)
    ax.set(xlim=(0.67, 110), ylim=(1e-7, 0.7))
    legend += [
        Line2D([], [], ls=style, lw=1, color=MID, label=name)
        for name, style in (("DNS", "-"), ("PxD", "--"))
    ]
    ax.legend(handles=legend, loc="lower left", ncol=2, fontsize=6.5)
    ax = panel(fig, 0.72, 6.49, 2.96, 1.45, "c    Wind-tunnel decay")
    for m in METHODS:
        if "energy" in c[m]:
            curve(
                ax,
                [42, *np.add(42, c["config"]["outputs"])],
                [c["initial"]["energy"], *c[m]["energy"]],
                m,
            )
    ax.scatter(
        [42, 98, 171],
        [c["experiment"]["stations"][i]["energy"] for i in ("42", "98", "171")],
        color=GREEN,
        zorder=5,
        s=16,
        label="CBC 1971",
    )
    ax.set(
        xlabel=r"Station  $U_0 t/M$",
        ylabel="Kinetic energy  K",
        xticks=[42, 70, 98, 135, 171],
        ylim=(0, None),
    )
    ax.legend(fontsize=6.7, loc="upper right")
    ax = panel(fig, 4.58, 6.49, 3.02, 1.45, "d    End-to-end wall time")
    for y, (run, case) in enumerate([(c, "Decay"), (f, "Forced")]):
        for delta, m in [(0.16, "dns"), (-0.16, "pxd")]:
            s = run[m]["seconds"]
            ax.barh(y + delta, s, height=0.27, color=METHODS[m][1])
            ax.text(
                s + 0.015 * max(f["dns"]["seconds"], c["dns"]["seconds"]),
                y + delta,
                f"DNS  {s:.3f} s"
                if m == "dns"
                else f"PxD  {s:.3f} s   ·   {run[m]['speedup']:.1f}×",
                va="center",
                size=7,
                color=METHODS[m][1],
            )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Decay", "Forced"],
        xlim=(0, 1.33 * max(f["dns"]["seconds"], c["dns"]["seconds"])),
        xlabel="Seconds on the L40",
    )
    ax.yaxis.grid(False)
    label(
        fig,
        0.36,
        8.50,
        "Shading marks the exponent fit over shells 4–10. Dots in b show measured spectra. Decoding is included at all 16 outputs.",
        7,
        color=MID,
    )
    save(fig, "hit3d_cbc_spectrum_and_speedup")


def channel_figure(report):
    run = report["channel"]
    fig = canvas(
        8.3,
        "Turbulent channel on 1,572,864 cells",
        "128 × 96 × 128   /   nominal Reτ = 180   /   160 latent steps   /   averages over 20 outputs, both walls and x–z planes",
    )
    slices(fig, run, True)
    ref = run["mkm"]
    entries = [
        ("u_plus", r"a    Mean velocity", r"$U^+$"),
        ("u_rms", r"b    Streamwise", r"$u^+_{\rm rms}$"),
        ("v_rms", r"c    Wall-normal", r"$v^+_{\rm rms}$"),
        ("w_rms", r"d    Spanwise", r"$w^+_{\rm rms}$"),
        ("minus_uv", r"e    Reynolds shear", r"$-\overline{u'v'}^+$"),
    ]
    for i, (key, title, yname) in enumerate(entries):
        row, col = divmod(i, 2)
        ax = panel(fig, 0.68 + 3.83 * col, 3.12 + 1.68 * row, 3.02, 1.02, title)
        if not i:
            ax.set_xscale("log")
            y = np.geomspace(0.4, 7)
            ax.plot(y, y, ":", lw=1.2, color=MID, label=r"$U^+=y^+$")
            y = np.geomspace(28, 180)
            ax.plot(y, np.log(y) / 0.41 + 5.2, "-.", lw=1.1, color="#99598f", label="Log law")
            ax.set(xlim=(0.38, 195), ylim=(0, 24))
        else:
            ax.set(xlim=(0, 180), xticks=[0, 30, 60, 90, 120, 150, 180])
        if i == 1:
            ax.axvspan(11, 20, color="#deeff9")
        for m in METHODS:
            if "statistics" in run[m]:
                s = run[m]["statistics"]
                curve(ax, s["y_plus"], s[key], m)
        ax.scatter(
            ref["y_plus"][::2],
            ref[key][::2],
            edgecolors=GREEN,
            s=7,
            linewidths=0.65,
            facecolors="white",
            label="MKM 1999",
            zorder=4,
        )
        ax.set(ylabel=yname, xlabel=r"Wall distance  $y^+$")
        if not i:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="center",
                bbox_to_anchor=(0.5, 1 - 2.65 / fig.get_figheight()),
                ncol=6,
                fontsize=7.4,
            )
    label(fig, 4.51, 6.29, "f    Wall statistics", 9, bold=True)
    for x, txt in zip([4.51, 5.94, 6.84, 7.58], ["Source", r"$Re_\tau$", "$C_f$", "Peak y⁺"]):
        label(fig, x, 6.54, txt, 7.5, align="left" if x == 4.51 else "right", color=MID)
    for i, (name, s, color) in enumerate(
        [("MKM", ref, GREEN)] + [(v[0], run[m].get("statistics"), v[1]) for m, v in METHODS.items()]
    ):
        label(fig, 4.51, 6.76 + 0.215 * i, name, 7.4, bold=True, color=color)
        values = (
            (f"{s['re_tau']:.2f}", f"{s['cf']:.6f}", f"{s['peak_y_plus']:.2f}")
            if s
            else ("—", "—", "—")
        )
        for x, v in zip([5.94, 6.84, 7.58], values):
            label(fig, x, 6.76 + 0.215 * i, v, 7.4, align="right", color=color)
    label(
        fig,
        0.36,
        8.1,
        "Shading marks the allowed peak location. Friction velocity comes from measured wall shear. Log law uses κ = 0.41 and B = 5.2.",
        7,
        color=MID,
    )
    save(fig, "channel3d_wall_law_and_reynolds")


def score_figure(report):
    cards = report["scorecard"]
    count = sum(x["status"] == "PASS" for x in cards.values())
    fig = canvas(
        6.82,
        "PxD-3D-LWM   /   physical validation",
        f"{count} of 8 criteria passed    ·    float64 state    ·    one NVIDIA L40    ·    job {report['environment']['job']}",
    )

    def band(y, h, color):
        left, bottom, width, height = rect(fig, 0.30, y, 7.40, h)
        fig.add_artist(
            Rectangle((left, bottom), width, height, facecolor=color, edgecolor="none", zorder=-1)
        )

    def fmt(value, spec=".2%"):
        return format(value, spec) if value is not None else "n/a"

    def worst(key):
        a = [v for k, v in cards[key].items() if k != "status" and v is not None]
        return fmt(max(a)) if a else "n/a"

    peak = cards["peak"]
    slope = cards["slope"]
    rows = [
        (
            "HIT   /   Inertial slope",
            "Δα ≤ 0.15 / 0.20",
            f"{fmt(slope['vs_dns'], '.3f')} / {fmt(slope['vs_kolmogorov'], '.3f')}",
        ),
        ("HIT   /   CBC decay", "Both stations ≤ 8%", worst("decay")),
        (
            "HIT   /   Stable and solenoidal",
            "Stable, max |∇·u| < 10⁻¹¹",
            fmt(cards["stability"]["divergence"], ".3e")
            if cards["stability"]["stable"]
            else "Unstable",
        ),
        ("HIT   /   Speedup", "Both runs ≥ 25×", f"{cards['hit_speed']['minimum']:.2f}×"),
        ("Channel   /   Mean velocity", "Relative L₂ ≤ 5%", worst("wall_law")),
        (r"Channel   /   $C_f$ and $Re_\tau$", "All errors ≤ 5%", worst("friction")),
        (
            "Channel   /   Streamwise peak",
            "y⁺ ∈ [11, 20], error ≤ 12%",
            f"{fmt(peak['y_plus'], '.2f')} / {fmt(max(peak['dns'], peak['mkm']) if peak['dns'] is not None else None)}",
        ),
        ("Channel   /   Speedup", "≥ 20×", f"{cards['channel_speed']['speedup']:.2f}×"),
    ]
    band(0.81, 0.32, INK)
    for x, name in zip(
        [0.43, 2.95, 5.20, 6.98], ["Criterion", "Hard threshold", "Measured", "Result"]
    ):
        label(fig, x, 0.97, name, 8, bold=True, color="white")
    keys = (
        "slope",
        "decay",
        "stability",
        "hit_speed",
        "wall_law",
        "friction",
        "peak",
        "channel_speed",
    )
    for i, (key, (a, b, c)) in enumerate(zip(keys, rows, strict=True)):
        d = cards[key]
        y = 1.295 + i * 0.33
        if i % 2 == 0:
            band(y - 0.165, 0.33, "#edf4f7")
        for x, txt in zip([0.43, 2.95, 5.20], [a, b, c]):
            label(fig, x, y, txt, 8)
        label(
            fig, 6.98, y, d["status"], 8.4, bold=True, color=GREEN if d["status"] == "PASS" else RED
        )
    label(
        fig,
        0.34,
        3.98,
        "Slope errors are absolute differences from the DNS exponent and 5/3, respectively. Other errors show the worst comparison.",
        7.3,
        color=MID,
    )
    label(
        fig,
        0.34,
        4.19,
        "Decay uses CBC and DNS. Wall profiles, friction and the stress peak use MKM and DNS. HIT speed shows the slower ratio.",
        7.3,
        color=MID,
    )
    label(fig, 0.33, 4.62, "Synchronized wall time in seconds", 10.6, bold=True)
    band(4.84, 0.31, INK)
    for x, txt in zip(
        [0.43, 2.36, 3.35, 4.42, 5.42, 6.52, 7.56],
        ["Experiment", "DNS", "Encode", "Rollout", "Decode", "PxD total", "Speedup"],
    ):
        label(
            fig,
            x,
            4.995,
            txt,
            7.9,
            bold=True,
            color="white",
            align="left" if x == 0.43 else "right",
        )
    for i, (key, title) in enumerate(
        zip(["forced", "cbc", "channel"], ["Forced HIT", "CBC decay", "Channel"])
    ):
        y = 5.32 + i * 0.34
        if i != 1:
            band(y - 0.17, 0.34, "#edf4f7")
        label(fig, 0.43, y, title)
        p = report[key]["pxd"]
        vals = [
            report[key]["dns"]["seconds"],
            p["encode_s"],
            p["rollout_s"],
            p["decode_s"],
            p["seconds"],
        ]
        for x, v in zip([2.36, 3.35, 4.42, 5.42, 6.52], vals):
            label(fig, x, y, f"{v:.5f}", 7.9, align="right")
        label(fig, 7.56, y, f"{p['speedup']:.2f}×", 8, bold=True, align="right", color=BLUE)
    label(
        fig,
        0.34,
        6.40,
        "Each forecast encodes once. Rollout stays on 32³ sites. Decoding covers all 16 HIT or 20 channel output volumes.",
        7.3,
        color=MID,
    )
    label(
        fig,
        0.34,
        6.60,
        "DNS and PxD cover identical physical intervals. Timing excludes training, graph setup, diagnostics and file I/O.",
        7.3,
        color=MID,
    )
    save(fig, "3d_pass_fail_scorecard")


def main():
    report = json.loads((ROOT / "benchmarks/v070_gpu_benchmark.json").read_text(encoding="utf8"))
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.labelsize": 8,
            "axes.labelpad": 2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MID,
            "ytick.color": MID,
            "legend.frameon": False,
            "legend.handlelength": 2,
            "legend.borderpad": 0.12,
            "legend.labelspacing": 0.28,
        }
    )
    hit_figure(report)
    channel_figure(report)
    score_figure(report)


if __name__ == "__main__":
    main()
