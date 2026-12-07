"""The same 200 seeded positive 5R1C configurations for findings and remedies."""

import random

from pi5rc.parameters import Parameters

SWEEP_SIZE = 200
SWEEP_BASE = 20261001 * 10000


def configuration_seed(index):
    return SWEEP_BASE + index


def configuration(index):
    rng = random.Random(configuration_seed(index))
    base = (0.7, 2.1, 1.8, 0.4, 0.3, 12.0, 3.0)
    values = [x * rng.uniform(0.8, 1.2) for x in base]
    p = Parameters(*values, ((0.0, 100.0),) * 5 + ((0.01, 1000.0), (0.0, 100.0)))
    return {
        "parameters": p,
        "load": -rng.uniform(1.0, 20.0),
        "cop": rng.uniform(2.0, 5.0),
        "alpha": rng.uniform(0.5, 5.0),
        "index": index,
    }


def sweep(size=SWEEP_SIZE):
    for index in range(size):
        yield configuration(index)
