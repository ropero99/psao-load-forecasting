"""Data figures of the manuscript's Results (illustrative results, accuracy, non-inferiority, fitting time).

Every plotted value is read from the run records under pi5rc/Results; nothing is typed by hand.
The illustrative figures read the records scripts/build_illustrative.py writes under
pi5rc/Results/illustrative from the same runs (no retraining).
The figures replace the former main-text tables of pooled NRMSE, of the Diebold-Mariano
non-inferiority tests and of the fitting times, whose exact values move to the Supplementary
Material.

Run from the repository root:
    .venv/bin/python scripts/paper_figures.py [<id> ...]
(no id draws every figure).

Writes pi5rc/Results/figures/<id>.pdf, a PNG preview and <id>.provenance.json per figure.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import matplotlib  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.text  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from pi5rc_Benchmark.ps_figures import (  # noqa: E402
    PAD_INCHES, apply_style, grouped_bars, interval_plot, save_figure)

RESULTS = REPO / "pi5rc" / "Results"
OUT = RESULTS / "figures"
#: The canonical manuscript (paper/main.tex): article, 11 pt, a4, geometry margin 2.5 cm,
#: so \textwidth = 210 mm - 50 mm = 160 mm = 455.24 TeX pt.
BODY_PT = 11
TEXT_WIDTH_PT = 455.24
#: The Energy and Buildings build (paper/venues/energy-and-buildings): elsarticle, 12 pt,
#: \textwidth 390 TeX pt. Every figure is drawn at this size (the venue's print floor is the
#: binding one) and is included at \linewidth in both layouts.
VENUE_BODY_PT = 12
VENUE_TEXT_WIDTH_PT = 390.0
#: Printed text must stay within [0.70, 0.90] x body in both layouts (papersmith `place` and
#: `venue build`). The same PDF prints 455.24 / 390 = 1.167 times larger in the canonical
#: layout, so the window left is [0.70 x 12 x 1.167, 0.90 x 11] = [9.81, 9.90] TeX pt there,
#: about 1 %: every text role (labels, ticks, legend, panel tags) gets one size, aimed at the
#: middle of that window.
PRINTED_FLOOR_TEX = 0.70 * VENUE_BODY_PT * TEXT_WIDTH_PT / VENUE_TEXT_WIDTH_PT
PRINTED_CAP_TEX = 0.90 * BODY_PT
CANONICAL_TARGET_TEX = (PRINTED_FLOOR_TEX + PRINTED_CAP_TEX) / 2
TEXT_ROLES = ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize", "ytick.labelsize",
              "legend.fontsize", "legend.title_fontsize", "figure.titlesize")
#: First guess of the uniform text size in matplotlib (PDF) points; `fit_text` refines it
#: from the width the tight crop actually saves.
TEXT_PT = 8.42

SOURCES = {
    "e10": "full-v22/e10.json",
    "e12": "full-v22/e12.json",
    "e14": "full-v23/e14.json",
    "e1": "full-v17/e1.json",
    "significance": "significance_full.json",
    "e9": "full-v18/e9.json",
    # the illustrative records, written by scripts/build_illustrative.py from the same runs
    "representation": "illustrative/representation.json",
    "profile": "illustrative/profile.json",
    "forecasts": "illustrative/forecasts.json",
}
#: The newer copy of ps_figures shipped in scripts/, which carries the illustrative-result helper
#: `forecast_plot`; the package's own src/pi5rc_Benchmark/ps_figures.py predates it.
KIT = REPO / "scripts" / "ps_figures_kit.py"
MODES = ("one_step", "day_ahead")
MODE_LABEL = {"one_step": "1 h", "day_ahead": "24 h"}
P_HOUSES = ("Y1", "Y2", "N2")  # the confirmatory heat-pump houses; O5 is descriptive


def style(text_pt: float = TEXT_PT) -> float:
    """apply_style at the venue's 12 pt body and 390 pt text width, then one size for every
    text role; return the figure width in inches."""
    width, _ = apply_style(VENUE_BODY_PT, 1.0, VENUE_TEXT_WIDTH_PT)
    matplotlib.rcParams.update({role: text_pt for role in TEXT_ROLES})
    return width


def saved_width_in(fig) -> float:
    """The width `save_figure` writes (tight crop plus its pad), in inches."""
    fig.canvas.draw()
    return fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * PAD_INCHES


def clipped_texts(fig) -> list:
    """The visible texts that reach past the figure's edge (the saved PDF cuts them)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    edge = fig.bbox
    ticks, drawn = set(), set()
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                labels = {id(tick.label1), id(tick.label2)}
                ticks |= labels
                if low - 1e-9 <= tick.get_loc() <= high + 1e-9:
                    drawn |= labels
    clipped = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if id(text) in ticks and id(text) not in drawn:
            continue  # a tick outside the axis limits is never drawn
        box = text.get_window_extent(renderer)
        if box.x0 < edge.x0 - 0.5 or box.x1 > edge.x1 + 0.5 or box.y0 < edge.y0 - 0.5 or box.y1 > edge.y1 + 0.5:
            clipped.append(text.get_text())
    return clipped


def printed_tex(text_pt: float, saved_in: float, text_width_pt: float) -> float:
    """Printed size in TeX points of `text_pt` (PDF points) in a figure `saved_in` inches wide
    included at `text_width_pt` (TeX points)."""
    return text_pt * text_width_pt / (72.0 * saved_in)


def fit_text(draw, *args):
    """Draw the figure with the uniform text size that prints at CANONICAL_TARGET_TEX in the
    canonical layout (and so above the venue floor); a few redraws absorb the crop."""
    text_pt = TEXT_PT
    for _ in range(8):
        fig = draw(*args, text_pt=text_pt)
        wanted = CANONICAL_TARGET_TEX * 72.0 * saved_width_in(fig) / TEXT_WIDTH_PT
        if abs(wanted - text_pt) < 1e-3:
            return fig, text_pt
        plt.close(fig)
        text_pt = round(wanted, 4)
    raise RuntimeError(f"{draw.__name__}: the text size did not settle ({text_pt} pt)")


def load(name: str) -> dict:
    return json.loads((RESULTS / SOURCES[name]).read_text())


def _pooled(record: dict, level: str, arm: str) -> tuple:
    nrmse = record["levels"][level]["nrmse"]
    return tuple(nrmse[mode][arm]["pooled"] for mode in MODES)


# ------------------------------------------------------------------ pooled NRMSE (former Table 2)

def accuracy_rows() -> dict:
    """Per level panel, the rows of (label, one-step NRMSE, day-ahead NRMSE), top to bottom,
    in the order and with the arm names of the former main-text table."""
    e10, e12, e14, e1 = load("e10"), load("e12"), load("e14"), load("e1")
    box = e10["levels"]["T"]["strongest_box"]
    untuned = tuple(e10["levels"]["T"]["nrmse"][mode][box[mode]["box"]]["pooled"] for mode in MODES)
    # the open-loop physics is driven by the weather alone, so its error does not depend on
    # the horizon: the record holds one pooled value, reported for both horizons
    open_loop = e1["scores"]["physics"]["pooled"]
    if e1["mode"] != "one_step":
        raise ValueError("full-v17/e1.json: expected the one-step record of the open-loop physics")
    return {
        "T": [
            ("T1 PSAO", *_pooled(e10, "T", "assimilated_memory")),
            ("T1 Untuned black box", *untuned),
            ("T1 Base without correction", *_pooled(e10, "T", "base_memory")),
            ("T2 PSAO", *_pooled(e12, "T", "assimilated_memory")),
            ("T2 Kalman grey-box", *_pooled(e12, "T", "kalman_greybox")),
            ("T3 PSAO", *_pooled(e14, "T", "assimilated_memory")),
            ("T3 Seasonal Kalman grey-box", *_pooled(e14, "T", "kalman_seasonal")),
            ("T3 SARIMAX", *_pooled(e14, "T", "sarimax")),
            ("T3 Tuned LightGBM", *_pooled(e14, "T", "lightgbm_tuned")),
            ("T3 PSAO without memory", *_pooled(e14, "T", "assimilated_static")),
        ],
        "C": [
            ("PSAO", *_pooled(e10, "C", "assimilated_memory")),
            ("LightGBM", *_pooled(e10, "C", "lightgbm")),
            ("DLinear", *_pooled(e10, "C", "dlinear")),
            ("Data-only MLP", *_pooled(e10, "C", "mlp_data_only_simple")),
            ("Persistence", *_pooled(e10, "C", "persistence")),
            ("Kalman grey-box", *_pooled(e12, "C", "kalman_greybox")),
            ("Seasonal Kalman grey-box", *_pooled(e14, "C", "kalman_seasonal")),
            ("SARIMAX", *_pooled(e14, "C", "sarimax")),
            ("Tuned LightGBM", *_pooled(e14, "C", "lightgbm_tuned")),
            ("PSAO without memory", *_pooled(e14, "C", "assimilated_static")),
            ("Base without correction", *_pooled(e10, "C", "base_memory")),
            ("Open-loop 5R1C physics", open_loop, open_loop),
        ],
        "P": [
            ("PSAO", *_pooled(e10, "P", "assimilated_memory")),
            ("LightGBM", *_pooled(e10, "P", "lightgbm")),
            ("Kalman grey-box", *_pooled(e12, "P", "kalman_greybox")),
            ("Seasonal Kalman grey-box", *_pooled(e14, "P", "kalman_seasonal")),
            ("SARIMAX", *_pooled(e14, "P", "sarimax")),
            ("Tuned LightGBM", *_pooled(e14, "P", "lightgbm_tuned")),
            ("Base without correction", *_pooled(e10, "P", "base_memory")),
        ],
    }


def _paired_barh(ax, rows, xmax):
    labels = [r[0] for r in rows]
    centres = range(len(rows))
    height = 0.38
    colours = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, mode in enumerate(MODES):
        offset = (index - 0.5) * height
        ax.barh([c + offset for c in centres], [r[1 + index] for r in rows], height,
                color=colours[index], label={"one_step": "One step", "day_ahead": "Day ahead"}[mode])
    ax.set_yticks(list(centres), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Pooled NRMSE (%)")


def accuracy_figure(rows: dict | None = None, *, text_pt: float = TEXT_PT):
    rows = rows or accuracy_rows()
    width = style(text_pt)
    # one panel per row: at the venue's print size the arm names leave no room for two
    # panels side by side
    fig = plt.figure(figsize=(width, 6.0), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[len(rows["T"]), len(rows["P"]), len(rows["C"])])
    ax_t = fig.add_subplot(grid[0])
    ax_p = fig.add_subplot(grid[1])
    ax_c = fig.add_subplot(grid[2])
    _paired_barh(ax_t, rows["T"], 32)
    _paired_barh(ax_p, rows["P"], 170)
    _paired_barh(ax_c, rows["C"], 85)
    for separator in (2.5, 4.5):
        ax_t.axhline(separator, color="0.6", linewidth=0.5)
    for ax, tag in ((ax_t, "(a) Level T"), (ax_p, "(b) Level P"), (ax_c, "(c) Level C")):
        ax.set_xlabel(f"{tag}, NRMSE (%)")
    ax_c.legend(loc="center right", frameon=False)
    return fig


# ------------------------------------------------- non-inferiority tests (former Table 3)

def _test(tests, experiment, level, mode, family, comparator):
    found = [t for t in tests if t.get("experiment") == experiment and t.get("level") == level
             and t.get("mode") == mode and t.get("family") == family and t.get("comparator") == comparator
             and t.get("margin") is not None]
    if len(found) != 1:
        raise ValueError(f"{experiment} {level} {mode} {family} {comparator}: {len(found)} tests")
    return found[0]


#: (row prefix, experiment, level, family, comparator key, comparator label), in the order
#: of the former table; level P is drawn per confirmatory house.
NONINF_ROWS = (
    [("T1", "E10", "T", "pooled", "mlp_data_only_simple", "Data-only MLP", "one_step"),
     ("T1", "E10", "T", "pooled", "lightgbm", "LightGBM", "day_ahead")]
    + [("T2", "E12", "T", "pooled", "kalman_greybox", "Kalman grey-box", m) for m in MODES]
    + [("T3", "E14", "T", "pooled", key, label, m)
       for key, label in (("kalman_seasonal", "Seasonal Kalman"), ("sarimax", "SARIMAX"),
                          ("lightgbm_tuned", "Tuned LightGBM")) for m in MODES]
    + [("C", "E10", "C", "pooled", "lightgbm", "LightGBM", m) for m in MODES]
    + [("C", "E12", "C", "pooled", "kalman_greybox", "Kalman grey-box", m) for m in MODES]
    + [("P " + house, experiment, "P", house, key, label, m)
       for experiment, key, label in (("E10", "lightgbm", "LightGBM"), ("E12", "kalman_greybox", "Kalman grey-box"))
       for m in MODES for house in P_HOUSES]
)


def noninferiority_rows() -> list:
    """One dict per confirmatory contrast: label, the mean loss differential (PSAO minus
    comparator) over its margin with the block-bootstrap interval on the same scale, and the
    Holm-adjusted decision (non-inferior when the adjusted p is below alpha)."""
    tests = load("significance")["tests"]
    rows = []
    for prefix, experiment, level, family, key, label, mode in NONINF_ROWS:
        t = _test(tests, experiment, level, mode, family, key)
        if not t.get("confirmatory"):
            raise ValueError(f"{t['comparison']}: not a confirmatory contrast")
        margin = t["margin"]
        decision = t["p_adjusted"] < t["alpha"]
        if decision != bool(t["noninferior"]):
            raise ValueError(f"{t['comparison']}: adjusted p and the recorded decision disagree")
        rows.append({"label": f"{prefix} {label}, {MODE_LABEL[mode]}",
                     "ratio": t["effect_size"] / margin, "low": t["ci_low"] / margin,
                     "high": t["ci_high"] / margin, "noninferior": decision,
                     "differential": t["effect_size"], "margin": margin, "source": t["source"]})
    return rows


def ablation_rows() -> list:
    """The descriptive E14.d ablation at level T, pooled: the mean loss differential of the
    PSAO without memory minus the PSAO (positive when the memory helps) and its interval."""
    rows = []
    for r in load("e14")["levels"]["T"]["ablation"]:
        if r["family"] == "pooled":
            rows.append({"label": f"T3 Without memory, {MODE_LABEL[r['mode']]}",
                         "differential": r["mean_differential"],
                         "low": r["interval"][0], "high": r["interval"][1]})
    return rows


def noninferiority_figure(rows: list | None = None, ablation: list | None = None, *, text_pt: float = TEXT_PT):
    rows = rows or noninferiority_rows()
    ablation = ablation or ablation_rows()
    width = style(text_pt)
    fig = plt.figure(figsize=(width, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[len(rows), len(ablation) + 1.6])
    ax = fig.add_subplot(grid[0])
    interval_plot(ax, [r["label"] for r in rows], [r["ratio"] for r in rows],
                  [r["low"] for r in rows], [r["high"] for r in rows], reference=1.0)
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.0)
    ax.axvline(0.0, color="0.6", linewidth=0.5)
    colour = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0]
    for index, r in enumerate(rows):
        if not r["noninferior"]:
            ax.plot(r["ratio"], index, "o", markerfacecolor="white", markeredgecolor=colour, zorder=3)
    for index in range(1, len(rows)):
        if rows[index]["label"].split()[0] != rows[index - 1]["label"].split()[0] and not (
                rows[index]["label"].startswith("P") and rows[index - 1]["label"].startswith("P")):
            ax.axhline(index - 0.5, color="0.6", linewidth=0.5)
    ax.set_xlim(-40, 80)
    ax.set_xticks([-10, -1, 0, 1, 10], ["-10", "-1", "0", "1", "10"])
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)
    ax.set_xlabel("Mean loss differential / margin (symmetric log scale)")
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=colour, label="non-inferior"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=colour,
               label="not non-inferior"),
        Line2D([], [], linestyle="--", color=matplotlib.rcParams["axes.edgecolor"], linewidth=0.8,
               label="margin")], loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.0,
              borderaxespad=0.3, frameon=False)
    ax.text(0.01, 0.99, "(a)", transform=ax.transAxes, ha="left", va="top")
    ax_b = fig.add_subplot(grid[1])
    interval_plot(ax_b, [r["label"] for r in ablation], [r["differential"] for r in ablation],
                  [r["low"] for r in ablation], [r["high"] for r in ablation], reference=0.0)
    ax_b.set_xlim(0, 15)
    ax_b.grid(axis="x", linewidth=0.4, alpha=0.5)
    ax_b.set_xlabel("Mean loss differential, without memory minus PSAO\n(descriptive)")
    _panel_tag_top(ax_b, "(b)")
    return fig


def _panel_tag_top(ax, text):
    ax.text(0.99, 0.97, text, transform=ax.transAxes, ha="right", va="top")


# ------------------------------------------------------------ fitting time (former Table 6)

def _units_label(level: str, record: dict) -> str:
    count = len(record["levels"][level]["units"])
    noun = {"T": "worlds", "P": "cases", "C": "groups"}[level]
    return f"{level}, {count} {noun}"


def cost_rows() -> dict:
    """Mean fitting seconds per unit by level: the Kalman grey-box comparison (E12, full-v22)
    and the stronger comparators (E14, full-v23)."""
    e12, e14 = load("e12"), load("e14")
    levels = ("T", "P", "C")
    seconds12 = {lv: e12["levels"][lv]["fitting_seconds_per_group"] for lv in levels}
    seconds14 = {lv: e14["levels"][lv]["fitting_seconds_per_group"] for lv in levels}
    return {
        "kalman": {
            "groups": [_units_label(lv, e12) for lv in levels],
            "series": {
                "PSAO": [seconds12[lv]["assimilated_memory"] for lv in levels],
                "Kalman grey-box fit": [seconds12[lv]["kalman_greybox"] for lv in levels],
                "Kalman grey-box profile": [seconds12[lv]["kalman_greybox_profile"] for lv in levels],
            }},
        "stronger": {
            "groups": [_units_label(lv, e14) for lv in levels],
            "series": {
                "PSAO": [seconds14[lv]["assimilated_memory"] for lv in levels],
                "Seasonal Kalman grey-box": [seconds14[lv]["kalman_seasonal"] for lv in levels],
                "SARIMAX": [seconds14[lv]["sarimax"] for lv in levels],
                "Tuned LightGBM": [seconds14[lv]["lightgbm_tuned"] for lv in levels],
            }},
    }


def cost_figure(rows: dict | None = None, *, text_pt: float = TEXT_PT):
    rows = rows or cost_rows()
    width = style(text_pt)
    palette = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(width, 2.75), layout="constrained", sharey=True)
    matplotlib.rcParams["axes.prop_cycle"] = matplotlib.cycler(color=[palette[0], palette[1], palette[2]])
    grouped_bars(ax_a, rows["kalman"]["groups"], rows["kalman"]["series"])
    matplotlib.rcParams["axes.prop_cycle"] = matplotlib.cycler(
        color=[palette[0], palette[3], palette[4], palette[5]])
    grouped_bars(ax_b, rows["stronger"]["groups"], rows["stronger"]["series"])
    matplotlib.rcParams["axes.prop_cycle"] = matplotlib.cycler(color=palette)
    for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.set_yscale("log")
        ax.set_ylim(1, 3e4)
        # plain tick labels: the mathtext exponents of 10^n print below the 0.70 x body floor
        ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1000", "10000"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.set_axisbelow(True)
        ax.get_legend().remove()
        _panel_tag_top(ax, tag)
    ax_a.set_ylabel("Mean fitting time per unit (s)")
    handles, labels = ax_a.get_legend_handles_labels()
    more = [(h, lab) for h, lab in zip(*ax_b.get_legend_handles_labels()) if lab not in labels]
    fig.legend(handles + [h for h, _ in more], labels + [lab for _, lab in more],
               loc="outside lower center", ncol=3, frameon=False)
    return fig


# ------------------------------------------------- illustrative results (before performance)

def _kit():
    """The kit's ps_figures module, loaded by path under its own name."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ps_figures_kit", KIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _series(values) -> list:
    return [float("nan") if v is None else float(v) for v in values]


def _week_axis(ax, hours: int, *, start: int = 0) -> None:
    ax.set_xlim(start, hours)
    ax.set_xticks(list(range(start, hours + 1, 24)))
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)


def _signed(value: float) -> str:
    return f"{value:.1f}".replace("-", "−")


def representation_figure(record: dict | None = None, *, text_pt: float = TEXT_PT):
    """(a, b) the exact additive explanation of the day-ahead PSAO forecast over the median
    week of the toy world and of the campus group, each part drawn as its departure from its
    weekly mean (the mean in the legend); (c) the per-bin multiple coherence against the
    threshold of the reading rule."""
    record = record or load("representation")
    width = style(text_pt)
    palette = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    reference = matplotlib.rcParams["axes.edgecolor"]
    fig = plt.figure(figsize=(width, 6.1), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.0])
    units = {"T": "a.u.", "C": "kWh"}
    for index, (row, tag) in enumerate(zip(record["decomposition"], ("(a)", "(b)"))):
        ax = fig.add_subplot(grid[index])
        hours = row["output_hours"]
        total = None
        for colour, (name, values) in zip(palette, row["parts"].items()):
            values = _series(values)
            mean = sum(values) / len(values)
            ax.plot(hours, [v - mean for v in values], color=colour,
                    label=f"{name} ({_signed(mean)})")
            total = values if total is None else [t + v for t, v in zip(total, values)]
        mean = sum(total) / len(total)
        ax.plot(hours, [v - mean for v in total], color=reference, linewidth=1.4,
                label=f"Forecast ({_signed(mean)})")
        _week_axis(ax, len(hours))
        where = "Toy world" if row["level"] == "T" else f"Campus group {row['unit']}"
        ax.set_xlabel(f"{tag} {where}, hour from the first origin")
        ax.set_ylabel(f"Departure ({units[row['level']]})")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
                  handlelength=1.2, columnspacing=1.0, borderaxespad=0.1, borderpad=0.1)
    ax = fig.add_subplot(grid[2])
    thresholds = []
    for colour, row in zip(palette, record["coherence"]):
        ax.plot(row["periods_h"], _series(row["coherence"]), color=colour, marker="o", markersize=2.5,
                label=f"{row['label']}, mean {row['mean']:.2f}")
        thresholds.append(row["threshold"])
    for threshold in sorted(set(round(t, 6) for t in thresholds)):
        ax.axhline(threshold, color=reference, linestyle="--", linewidth=0.8)
    ax.plot([], [], color=reference, linestyle="--", linewidth=0.8, label=f"Threshold ({thresholds[0]:.3f})")
    ax.set_xscale("log")
    ax.set_xticks([12, 24, 48, 168, 672], ["12", "24", "48", "168", "672"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.set_xlabel("(c) Period (h)")
    ax.set_ylabel("Multiple coherence")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
    return fig


def profile_figure(record: dict | None = None, *, text_pt: float = TEXT_PT):
    """The profile log-likelihood of the Kalman grey-box time constant, relative to its
    maximum, on the toy world and on the campus group: its 95 % interval, the interval of the
    coherence reading rule and, on the toy world, the true time constant."""
    record = record or load("profile")
    width = style(text_pt)
    palette = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    reference = matplotlib.rcParams["axes.edgecolor"]
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.8), layout="constrained", sharey=True)
    floor = -12.0
    for ax, row, tag in zip(axes, record["rows"], ("(a)", "(b)")):
        ax.plot(row["taus"], _series(row["relative_loglik"]), color=palette[0])
        ax.axhline(-row["cut"] / 2, color=reference, linestyle="--", linewidth=0.8)
        low, high = row["interval"]
        ax.axvspan(low, high, color=palette[0], alpha=0.25, linewidth=0)
        rule = row["reading_rule"]
        if rule.get("ci"):
            ax.axvspan(*rule["ci"], facecolor="none", edgecolor=palette[1], hatch="////", linewidth=0.8)
            ax.axvline(rule["tau"], color=palette[1], linewidth=1.2)
        if row.get("truth_tau"):
            ax.axvline(row["truth_tau"], color=palette[2], linestyle=":", linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlim(0.5, 2000)
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(floor, 0.8)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        where = "Toy world" if row["level"] == "T" else f"Campus group {row['unit']}"
        ax.set_xlabel(f"{tag} {where}, time constant (h)")
    axes[0].set_ylabel("Relative profile log-likelihood")
    fig.legend(handles=[
        Line2D([], [], color=palette[0], label="Kalman grey-box profile"),
        matplotlib.patches.Patch(color=palette[0], alpha=0.25, linewidth=0, label="Its 95 % interval"),
        Line2D([], [], color=palette[1], linewidth=1.2, label="Reading rule estimate"),
        matplotlib.patches.Patch(facecolor="none", edgecolor=palette[1], hatch="////", linewidth=0.8,
                                 label="Its 95 % interval"),
        Line2D([], [], color=reference, linestyle="--", linewidth=0.8, label="95 % cut"),
        Line2D([], [], color=palette[2], linestyle=":", linewidth=1.2, label="True time constant")],
        loc="outside lower center", ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0)
    return fig


def forecasts_figure(record: dict | None = None, *, text_pt: float = TEXT_PT):
    """One week of day-ahead forecasts from seven consecutive test origins after the 168 h
    input window, on the toy world and on the campus group: the target, the PSAO with its
    empirical band and the three stronger comparators."""
    record = record or load("forecasts")
    kit = _kit()
    width = style(text_pt)
    reference = matplotlib.rcParams["axes.edgecolor"]
    fig, axes = plt.subplots(2, 1, figsize=(width, 4.3), layout="constrained")
    units = {"T": "a.u.", "C": "kWh"}
    for ax, row, tag in zip(axes, record["examples"], ("(a)", "(b)")):
        predictions = {name: _series(values) for name, values in row["predictions"].items()}
        band = row["band"]
        kit.forecast_plot(ax, row["input_hours"], _series(row["input"]), row["output_hours"],
                          _series(row["target"]), predictions,
                          bands={band["name"]: (_series(band["low"]), _series(band["high"]))})
        ax.get_legend().remove()
        for origin in range(24, len(row["output_hours"]), 24):
            ax.axvline(origin, color=reference, linestyle=":", linewidth=0.4, alpha=0.6)
        ax.set_xlim(row["input_hours"][0], len(row["output_hours"]))
        ax.set_xticks(list(range(row["input_hours"][0], len(row["output_hours"]) + 1, 24)))
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        # fixed tick steps, so the tick labels (and the cropped width) do not jump with the text size
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2 if row["level"] == "T" else 10))
        where = "Toy world" if row["level"] == "T" else f"Campus group {row['unit']}"
        ax.set_xlabel(f"{tag} {where}, hour from the first origin")
        ax.set_ylabel(f"Hourly energy ({units[row['level']]})")
    handles, labels = axes[0].get_legend_handles_labels()
    # the input window is the solid reference line the caption names; six entries fill two rows
    keep = [i for i, lab in enumerate(labels) if lab != "Input window"]
    handles, labels = [handles[i] for i in keep], [labels[i] for i in keep]
    psao = handles[labels.index("PSAO")]
    handles.append(matplotlib.patches.Patch(color=psao.get_color(), alpha=0.2, linewidth=0))
    labels.append("PSAO 90 % empirical band")
    axes[0].legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
                   handlelength=1.6, columnspacing=1.0, borderaxespad=0.1, borderpad=0.1)
    return fig


# --------------------------------------------------------------------------------- export

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


FIGURES = {
    "results-accuracy": (accuracy_figure, ("e10", "e12", "e14", "e1"),
                         "pooled NRMSE by level, arm and horizon (E1 full-v17, E10 and E12 full-v22, E14 full-v23)"),
    "results-noninferiority": (noninferiority_figure, ("significance", "e14"),
                               "Diebold-Mariano non-inferiority contrasts of E10, E12 and E14 "
                               "(significance_full.json) and the E14.d ablation (full-v23)"),
    "results-cost": (cost_figure, ("e12", "e14"),
                     "mean fitting seconds per unit of E12 (full-v22) and E14 (full-v23)"),
    "illustrative-representation": (representation_figure, ("representation", "e9", "e14"),
                                    "exact additive explanation of the day-ahead PSAO forecast over the median "
                                    "week (E14 full-v23) and per-bin multiple coherence against the reading-rule "
                                    "threshold (E9 full-v18), from Results/illustrative/representation.json"),
    "illustrative-profile": (profile_figure, ("profile", "e12"),
                             "Kalman grey-box profile log-likelihood of the time constant with its 95 % interval "
                             "and the reading-rule interval (E12 full-v22), from Results/illustrative/profile.json"),
    "illustrative-forecasts": (forecasts_figure, ("forecasts", "e14"),
                               "day-ahead forecasts of the median week after the 168 h input window, PSAO with its "
                               "empirical band and the three stronger comparators (E14 full-v23), from "
                               "Results/illustrative/forecasts.json"),
}


def main(only: list | None = None) -> None:
    """Draw every figure, or only the ids named in `only` (the command-line arguments)."""
    unknown = set(only or ()) - set(FIGURES)
    if unknown:
        raise SystemExit(f"unknown figure id(s): {', '.join(sorted(unknown))}")
    OUT.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    commit = _commit()
    for figure_id, (draw, inputs, what) in FIGURES.items():
        if only and figure_id not in only:
            continue
        fig, text_pt = fit_text(draw)
        saved = saved_width_in(fig)
        clipped = clipped_texts(fig)
        if clipped:
            raise RuntimeError(f"{figure_id}: text cut at the figure's edge: {clipped}")
        pdf = save_figure(fig, OUT / f"{figure_id}.pdf", png_preview=True)
        plt.close(fig)
        provenance = {
            "run": f"pi5rc-v18 at {commit}: {what}",
            "script": {"path": str(script.relative_to(REPO)), "sha256": _sha256(script)},
            "inputs": [{"path": f"pi5rc/Results/{SOURCES[name]}", "sha256": _sha256(RESULTS / SOURCES[name])}
                       for name in inputs],
            "figureKind": "plot",
            "printedWidthFraction": 1.0,
        }
        (OUT / f"{figure_id}.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print("wrote", pdf.relative_to(REPO), f"text {text_pt:.3f} pt, printed "
              f"{printed_tex(text_pt, saved, TEXT_WIDTH_PT):.3f} pt canonical, "
              f"{printed_tex(text_pt, saved, VENUE_TEXT_WIDTH_PT):.3f} pt venue")


if __name__ == "__main__":
    main(sys.argv[1:])
