"""Independent probes of the campus v17 readings (verifier mwt78v4k-a-113u; odd/tasks/campus-v17.md S2, G1, G6, G7, G11)."""
import numpy as np
from scipy.stats import chi2
from pi5rc.fit_real import PARAMETER_ORDER
from pi5rc_Benchmark.experiment_e7 import _h7a_row
from pi5rc_Benchmark.experiment_e3 import verdict as v3
from pi5rc_Benchmark.experiment_e4 import verdict as v4
from pi5rc_Benchmark.diagnostics import physical_at_bound, fit_unidentifiable


def test_S2_gw_row_matches_an_independent_unconditional_gw():  # S2, G1
    d = np.random.default_rng(3).normal(-0.3, 1, 48)
    r = _h7a_row(d, gw=True, repetitions=200, seed=7)
    stat = 48 * d.mean() ** 2 / np.mean(d ** 2)
    assert r["test"] == "giacomini-white" and r["df"] == 1
    assert np.isclose(r["statistic"], stat) and np.isclose(r["p_value"], chi2.sf(stat, 1))
    assert set(_h7a_row(d, gw=False, repetitions=200, seed=7)) == {"interval", "mean_differential", "p_value", "statistic"}


def test_G11_e4_verdict_table():
    t = [v4(a, b, c, True, True, True) for a, b, c in [(1, 1, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (0, 0, 0)]]
    assert t == ["supported", "partially supported", "not supported", "not supported", "not supported"]
    assert v4(0, 1, 1, True, True) == "partially supported" and v4(1, 1, 1, False, True, True) == "inconclusive"


def test_G7_e3d_spanning():
    g = lambda p, lo, hi: {"p_value": p, "adjusted_p": p, "interval": [lo, hi]}
    assert v3(g(.3, -1, 1), {"A": g(.3, -1, 1)}, True, spanning_inconclusive=True) == "inconclusive"
    assert v3(g(.3, .1, 1), {"A": g(.3, .1, 1)}, True, spanning_inconclusive=True) == "not supported"
    assert v3(g(.3, -1, 1), {"A": g(.3, -1, 1)}, True) == "not supported"


def test_G6_physical_bound_rule():
    def fit(**kw):
        p = {n: 5.0 for n in PARAMETER_ORDER}
        p.update(kw)
        return {"success": True, "parameters": p, "bounds": [[1.0] * 11, [10.0] * 11]}
    assert physical_at_bound(fit(a=1.0, b=10.0)) == [] and physical_at_bound(fit(kappa=9.95)) == ["kappa"]
    assert physical_at_bound(fit(c_m=1.005)) == [] and physical_at_bound(fit(c_m=1.0000005)) == ["c_m"]
    assert fit_unidentifiable({**fit(), "success": False})
