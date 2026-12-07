"""The manuscript's result figures plot the run-record values, never hand-typed numbers."""
import importlib.util
import json
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.text  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "pi5rc" / "Results"


def _module():
    spec = importlib.util.spec_from_file_location("paper_figures", REPO / "scripts" / "paper_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(path):
    return json.loads((RESULTS / path).read_text())


@pytest.fixture(scope="module")
def figures():
    return _module()


def test_accuracy_bars_equal_the_record_values(figures):
    e10 = _record("full-v22/e10.json")
    e14 = _record("full-v23/e14.json")
    e1 = _record("full-v17/e1.json")
    rows = figures.accuracy_rows()
    t1 = dict((r[0], r[1:]) for r in rows["T"])
    c = dict((r[0], r[1:]) for r in rows["C"])
    assert t1["T1 PSAO"] == (e10["levels"]["T"]["nrmse"]["one_step"]["assimilated_memory"]["pooled"],
                             e10["levels"]["T"]["nrmse"]["day_ahead"]["assimilated_memory"]["pooled"])
    # the stronger untuned black box per horizon: the data-only MLP at one step, LightGBM day ahead
    assert t1["T1 Untuned black box"] == (e10["levels"]["T"]["nrmse"]["one_step"]["mlp_data_only_simple"]["pooled"],
                                          e10["levels"]["T"]["nrmse"]["day_ahead"]["lightgbm"]["pooled"])
    assert c["Tuned LightGBM"][1] == e14["levels"]["C"]["nrmse"]["day_ahead"]["lightgbm_tuned"]["pooled"]
    assert c["Open-loop 5R1C physics"] == (e1["scores"]["physics"]["pooled"],) * 2
    # the values the former main-text table printed
    assert [round(v, 2) for v in t1["T1 PSAO"]] == [10.70, 16.22]
    assert round(c["Open-loop 5R1C physics"][0], 2) == 80.21

    fig = figures.accuracy_figure(rows)
    ax_t = fig.get_axes()[0]
    one_step = ax_t.containers[0]
    assert [bar.get_width() for bar in one_step] == [r[1] for r in rows["T"]]
    day_ahead = fig.get_axes()[2].containers[1]
    assert [bar.get_width() for bar in day_ahead] == [r[2] for r in rows["C"]]


def test_noninferiority_points_are_the_differential_over_the_margin(figures):
    tests = _record("significance_full.json")["tests"]
    rows = figures.noninferiority_rows()
    by_label = {r["label"]: r for r in rows}
    kalman_c = [t for t in tests if t.get("experiment") == "E12" and t.get("level") == "C"
                and t.get("mode") == "one_step" and t.get("family") == "pooled"][0]
    row = by_label["C Kalman grey-box, 1 h"]
    assert row["ratio"] == kalman_c["effect_size"] / kalman_c["margin"]
    assert row["high"] == kalman_c["ci_high"] / kalman_c["margin"]
    assert row["noninferior"] is True
    assert by_label["T3 Tuned LightGBM, 24 h"]["noninferior"] is False
    assert len(rows) == 26  # 14 pooled contrasts at T and C, 12 per-house contrasts at P

    fig = figures.noninferiority_figure(rows)
    ax = fig.get_axes()[0]
    xs = ax.lines[0].get_xdata()
    assert list(xs) == [r["ratio"] for r in rows]


def test_ablation_and_cost_equal_the_record_values(figures):
    e12 = _record("full-v22/e12.json")
    e14 = _record("full-v23/e14.json")
    ablation = figures.ablation_rows()
    pooled = [r for r in e14["levels"]["T"]["ablation"] if r["family"] == "pooled"]
    assert [a["differential"] for a in ablation] == [r["mean_differential"] for r in pooled]

    cost = figures.cost_rows()
    assert cost["kalman"]["series"]["Kalman grey-box profile"][0] == \
        e12["levels"]["T"]["fitting_seconds_per_group"]["kalman_greybox_profile"]
    assert cost["stronger"]["series"]["Seasonal Kalman grey-box"][1] == \
        e14["levels"]["P"]["fitting_seconds_per_group"]["kalman_seasonal"]
    assert cost["kalman"]["groups"] == ["T, 24 worlds", "P, 4 cases", "C, 4 groups"]

    fig = figures.cost_figure(cost)
    heights = [bar.get_height() for bar in fig.get_axes()[1].containers[3]]
    assert heights == cost["stronger"]["series"]["Tuned LightGBM"]


def test_illustrative_figures_plot_the_illustrative_records(figures):
    """Every illustrative line is a value of Results/illustrative, itself checked against the runs."""
    forecasts = _record("illustrative/forecasts.json")
    fig = figures.forecasts_figure(forecasts)
    for ax, example in zip(fig.get_axes(), forecasts["examples"]):
        drawn = {line.get_label(): list(line.get_ydata()) for line in ax.lines if not line.get_label().startswith("_")}
        assert drawn["PSAO"] == example["predictions"]["PSAO"]
        assert drawn["Tuned LightGBM"] == example["predictions"]["Tuned LightGBM"]
        assert drawn["Target"] == example["target"]
        assert len(drawn["Input window"]) == 168 and len(drawn["Target"]) == 168
    assert {e["unit"] for e in forecasts["examples"]} == {"always-93311", "L"}

    profile = _record("illustrative/profile.json")
    fig = figures.profile_figure(profile)
    for ax, row in zip(fig.get_axes(), profile["rows"]):
        ys = [None if y != y else float(y) for y in ax.lines[0].get_ydata()]
        assert ys == row["relative_loglik"]
        assert max(v for v in ys if v is not None) == 0.0

    representation = _record("illustrative/representation.json")
    fig = figures.representation_figure(representation)
    axes = fig.get_axes()
    campus = representation["decomposition"][1]
    memory = campus["parts"]["Thermal memory"]
    mean = sum(memory) / len(memory)
    drawn = [line for line in axes[1].lines if line.get_label().startswith("Thermal memory")][0]
    assert list(drawn.get_ydata()) == [v - mean for v in memory]
    coherence = [line for line in axes[2].lines if line.get_label().startswith("Campus group L")][0]
    assert [None if y != y else float(y) for y in coherence.get_ydata()] == representation["coherence"][2]["coherence"]


@pytest.mark.parametrize("figure_id", ["results-accuracy", "results-noninferiority", "results-cost",
                                       "illustrative-representation", "illustrative-profile",
                                       "illustrative-forecasts"])
def test_text_prints_inside_the_canonical_and_venue_windows(figures, figure_id):
    """One text size, which prints within [0.70, 0.90] x 11 pt at the canonical 455.24 pt text
    width and at least 0.70 x 12 pt at the Energy and Buildings 390 pt text width; no text cut."""
    draw = figures.FIGURES[figure_id][0]
    fig, text_pt = figures.fit_text(draw)
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
    assert sizes and all(size == pytest.approx(text_pt, abs=1e-6) for size in sizes)
    saved = figures.saved_width_in(fig)
    canonical = figures.printed_tex(text_pt, saved, figures.TEXT_WIDTH_PT)
    venue = figures.printed_tex(text_pt, saved, figures.VENUE_TEXT_WIDTH_PT)
    assert 0.70 * 11 <= canonical <= 0.90 * 11
    assert venue >= 0.70 * 12
    assert figures.clipped_texts(fig) == []
