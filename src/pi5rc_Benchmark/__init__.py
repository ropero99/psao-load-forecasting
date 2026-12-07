"""Benchmark declarations of the proof of concept (protocol v08) and its entry point.

The protocol declares no hyperparameter search. Distribution remains unplaced:
no account, shard axis or launch is selected by this instrumentation.
"""

from .poc import run_arms as run_arms

__benchmark__ = {
    # One entry per arm, naming the sections of the proposal it exercises,
    # e.g.:
    #     "arms": {
    #         "baseline": {"sections": ["3.1"]},
    #         "proposed": {"sections": ["3.1", "3.4"]},
    #     }
    "arms": {
        "physics": {"sections": ["Experiment E1 (core) — one-step hourly forecast against black-box baselines", "Experiment E2 (core) — day-ahead multi-step forecast", "Experiment E3 (core) — ablation of the physics and the prior", "Experiment E7 (core) — the staged residual correction"]},
        "persistence": {"sections": ["Experiment E1 (core) — one-step hourly forecast against black-box baselines", "Experiment E2 (core) — day-ahead multi-step forecast", "Experiment E7 (core) — the staged residual correction"]},
        "lightgbm": {"sections": ["Experiment E1 (core) — one-step hourly forecast against black-box baselines", "Experiment E2 (core) — day-ahead multi-step forecast", "Experiment E7 (core) — the staged residual correction"]},
        "dlinear": {"sections": ["Experiment E1 (core) — one-step hourly forecast against black-box baselines", "Experiment E2 (core) — day-ahead multi-step forecast", "Experiment E7 (core) — the staged residual correction"]},
        "free_head": {"sections": ["Experiment E3 (core) — ablation of the physics and the prior"]},
        "no_prior": {"sections": ["Experiment E3 (core) — ablation of the physics and the prior"]},
        "aggregate": {"sections": ["Experiment E3 (core) — ablation of the physics and the prior"]},
        "single_damping": {"sections": ["Experiment E3 (core) — ablation of the physics and the prior"]},
        "schedule_perturbation": {"sections": ["Experiment E4 (core) — falsification: schedule perturbation and residual structure"]},
        "spectral_eta": {"sections": ["Experiment E6 (core) — ablation of the spectral term"]},
        "spectral_eta_zero": {"sections": ["Experiment E6 (core) — ablation of the spectral term"]},
        "hybrid": {"sections": ["Experiment E7 (core) — the staged residual correction"]},
        "blackbox": {"sections": ["Experiment E7 (core) — the staged residual correction"]},
    },
    # What a declared search has to say about itself before its chosen value
    # means anything, e.g.:
    #     "search": {
    #         "what": "the regularization weight",
    #         "requiredScale": {"epochs": 20, "seeds": 3},
    #         "role": "validation split",
    #         "tieRule": "smallest value within one standard error of the best",
    #     }
    #
    # One key is OPTIONAL and asked of nobody, and it is the one every
    # later reading hangs off: `record`, the path -- relative to the
    # product folder -- of the artefact this search writes, e.g.:
    #     "record": "Results/search-record.json"
    # Leave it out and `search.recordFound` answers `null` forever: a
    # ticked `@record` witness has nothing behind it, a leveled
    # `@record:level` one reaches no rung, and `probe` keeps answering
    # `search-first` because a declared `requiredScale` cannot be
    # satisfied by a record nothing was told to look for. The forge never
    # guesses the filename; you name it, and it only looks.
    #
    # A second key is likewise OPTIONAL: `currentWhen`, a
    # dotted path into the record's own file naming where it wrote down the
    # identity of the code that produced it, e.g.:
    #     "currentWhen": "evidence.sourcesDigest"
    # `distribution.currentWhen`'s own idiom, one level up from a shard.
    # Declare it and a found record only counts as evidence while the value
    # there still matches the code as it stands; a record left behind by
    # code this repository has moved past reads as unmeasured rather than as
    # a rung reached. Leave it out -- the default -- and a found record is
    # trusted on arrival alone, exactly as before this key existed. The
    # forge never guesses the field, the same way it never guesses which
    # measurements are poolable: you name it, and it only compares.
    "search": {},
    # Which functions render tables and figures, which produce conclusions,
    # and which way each measured dimension wins, e.g.:
    #     "report": {
    #         "renderers": ["tables.render"],
    #         "conclusions": ["tables.conclusion"],
    #         "figures": ["figures.curves"],
    #         "dimensions": {"accuracy": "higher", "seconds": "lower"},
    #     }
    "report": {
        "renderers": ["pi5rc_Benchmark.poc.report"],
        "conclusions": ["pi5rc_Benchmark.poc.conclusions"],
        "conclusionEntry": "poc.conclusions",
        "figures": [],
        "dimensions": {
            "nrmse_percent": "lower",
            "loss_data": "lower",
            "loss_physics": "lower",
            "loss_prior": "lower",
            "loss_spectral": "lower",
            "prior_share": "lower",
        },
        "components": {"terms": ["loss_data", "loss_physics", "loss_prior", "loss_spectral"], "share": "prior_share"},
        "record": "summary.json",
        "records": [
            "Results/toy/world.json",
            "Results/poc",
            "Results/metrics.json",
            "Results/significance.json",
            "Results/significance_poc.json",
            "Results/report.md",
            "Results/summary.json",
            "Results/timing.json",
            "Results/discussion.json",
        ],
    },
    # What a run split across shards has to say about itself: the axis a
    # shard is a subset of, and which measurements are poolable, measured
    # per environment, vary per run, or must agree identically across every
    # shard, e.g.:
    #     "distribution": {
    #         "axis": "seed",
    #         "poolable": ["accuracy"],
    #         "perEnvironment": [],
    #         "perRun": [],
    #         "identicalAcrossShards": ["datasetSize"],
    #     }
    #
    # One further key is OPTIONAL and asked of nobody: `currentWhen`, a
    # dotted path into a shard's own `shard.json` stamp naming where that
    # shard wrote down the identity of the code that produced it, e.g.:
    #     "currentWhen": "evidence.sourcesDigest"
    # Declare it and a returned shard only counts as evidence while the
    # value there still matches the code as it stands; a shard that arrived
    # from code this repository has moved past reads as unmeasured rather
    # than as a step reached. Leave it out -- the default -- and a shard is
    # trusted on arrival alone, exactly as before this key existed. The
    # forge never guesses the field, the same way it never guesses which
    # measurements are poolable: you name it, and it only compares.
    #
    # A second, sibling key is likewise OPTIONAL: `shardsRoot`, naming
    # where a split campaign's returned shards land, relative to this
    # repository's own root (an absolute path is honoured as given), e.g.:
    #     "shardsRoot": "campaign-001/shards"
    # Declare it once and every command that reads a position section --
    # not only the ones that carry their own `--shards` flag -- measures a
    # `@shard` witness against that same directory automatically; a `@shard`
    # item ticked on real evidence stays checkable everywhere, not only at
    # the one command that was told where to look for it. An explicit
    # `--shards <dir>`, where the command accepts one, still overrides this
    # for that single invocation. Leave it out -- the default -- and a
    # command with no `--shards` flag of its own reads a `@shard` witness as
    # unmeasured, exactly as before this key existed; the forge never
    # invents a directory a repository never named.
    "distribution": {},
    # The dotted module and function that actually pull the target's runtime
    # in — the same two values `generate-job --run-module`/`--run-function`
    # already require, so nothing new is asked for. `probe`'s harness
    # resolution and `introspect`'s liveness check both read this rather than
    # assuming a filename of the forge's own choosing, e.g.:
    #     "entry": {
    #         "module": "Example_Method_Benchmark.benchmark",
    #         "function": "run",
    #     }
    "entry": {"module": "pi5rc_Benchmark.poc", "function": "run_arms"},
}
