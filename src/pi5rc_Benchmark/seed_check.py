"""Check that the physics fit does not depend on the seed (odd/tasks/physics-once.md, S3): the fits that the cache
shares across the draws are repeated with three seeds (cache off) and the largest relative spread of the fitted
parameters is reported per option set and group. The option sets are the distinct ones of the experiments: the default
fit on the primary schedule, the fit without the prior weight, the single-damping fit (groups A and C), the aggregate
fit, the strongest spectral weight, the nominal schedule (groups A and C) and a prior variant (groups S and L)."""

from __future__ import annotations

import numpy as np

from pi5rc.fit_real import fit_group  # the plain fit, never the cached one
from pi5rc.groups import FOUR_GROUPS

from .draws_exec import map_draws
from .experiment_e3 import aggregate_inputs
from .experiments import declared_inputs, draw_seeds
from .experiment_e8 import prior_variants

THRESHOLD = 0.01
VARIANTS = ("default", "no_prior", "single_damping", "aggregate", "eta_1", "nominal_schedule", "prior_tau_2.5h")


class SeedSensitive(RuntimeError):
    """The physics fit depends on the seed: the sharing of the fits between draws is withdrawn (protocol v10)."""


def relative_spread(thetas):
    stack = np.stack([np.asarray(t, float) for t in thetas])
    mean = np.abs(stack.mean(axis=0))
    spread = stack.max(axis=0) - stack.min(axis=0)
    return float(np.max(np.where(mean > 0, spread / np.where(mean > 0, mean, 1.0), spread)))


def _fit_variant(ctx, draw):
    campaign, fit_kwargs, seed, variant = ctx["campaign"], ctx["fit_kwargs"], draw["effective_seed"], draw["variant"]
    primary, nominal = ctx["primary"], ctx["nominal"]
    scheduled = ("A", "C")
    out = {}

    def one(group, inputs, **options):
        return fit_group(campaign.groups[group], campaign.outdoor, inputs["occupancy"][group], campaign.blocks,
                         auxiliary=inputs["auxiliary"][group], seed=seed, **{**fit_kwargs, **options})["theta"]

    if variant == "aggregate":
        series, occupancy, auxiliary = aggregate_inputs(campaign, primary)
        out["aggregate"] = fit_group(series, campaign.outdoor, occupancy, campaign.blocks, auxiliary=auxiliary, seed=seed,
                                     n_groups=1, **fit_kwargs)["theta"]
        return {variant: out}
    for group in FOUR_GROUPS:
        if variant == "default":
            out[group] = one(group, primary)
        elif variant == "no_prior":
            out[group] = one(group, primary, mu_grid=(0.0,))
        elif variant == "single_damping" and group in scheduled:
            out[group] = one(group, primary, single_damping=True)
        elif variant == "eta_1":
            out[group] = one(group, primary, eta=1.0)
        elif variant == "nominal_schedule" and group in scheduled:
            out[group] = one(group, nominal)
        elif variant == "prior_tau_2.5h" and group not in scheduled:
            out[group] = one(group, primary, prior=prior_variants()["tau_2.5h"])
    return {variant: out}


def physics_seed_sensitivity(campaign, calendar, *, seeds, repetitions, workers=1, fit_kwargs=None, count=3):
    seed_draws = draw_seeds(seeds, repetitions)[:count]
    jobs = [{**d, "variant": v} for v in VARIANTS for d in seed_draws]
    ctx = {"campaign": campaign, "fit_kwargs": dict(fit_kwargs or {}), "primary": declared_inputs(campaign, calendar, "alternative"),
           "nominal": declared_inputs(campaign, calendar, "nominal")}
    outs = map_draws(_fit_variant, ctx, jobs, workers)
    spread = {}
    for variant in VARIANTS:
        per_seed = [o[variant] for j, o in zip(jobs, outs) if j["variant"] == variant]
        spread[variant] = {g: relative_spread([p[g] for p in per_seed]) for g in per_seed[0]}
    worst = max(v for per in spread.values() for v in per.values())
    return {"seeds": [d["effective_seed"] for d in seed_draws], "max_relative_spread": spread, "max_over_all": worst,
            "threshold": THRESHOLD, "above_1_percent": bool(worst > THRESHOLD)}
