"""Historical findings resolved by published revision r05.

Theorem status and rate classify the retained evidence, not an open defect.
Adoption is described in each remedy and detected through the existing markers.
"""

FINDINGS = [
    {
        "id": "cooling_sign",
        "document": "proposal",
        "kind": "ill-formed",
        "equations": ["14"],
        "remedy_equations": ["14"],
        "uses": ["\\Phi", "\\mathrm{COP}", "P"],
        "introduces": [],
        "adoption": {
            "absent": "\\frac{\\Phi^{(z)}_{HC,k}}{\\mathrm{COP}",
            "expect": ["\\frac{|\\Phi^{(z)}_{HC,k}|}{\\mathrm{COP}"],
        },
        "becomes_invariant": "cop_power",
        "status": "theorem",
        "rate": 1.0,
        "statement": "Before r05, with A3 cooling load below zero, positive COP and zero auxiliary power, Eq. (14) produced negative electrical power.",
        "remedy": "RESOLVED by revision research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r05.md: the magnitude-based readout was adopted in Eq. (14) and the live module. Evidence now lives in test_cop_power; test_finding_cooling_sign retains the archived formula and checks the live resolution.",
        "remedy_block": "$$ P^{(z)}_{elec,k} = \\frac{|\\Phi^{(z)}_{HC,k}|}{\\mathrm{COP}(T_{e,k},\\mathrm{PLR}^{(z)}_k)} + P^{(z)}_{aux,k} \\tag{14} $$",
    },
    {
        "id": "conductance_identifiability",
        "document": "proposal",
        "kind": "overstated-claim",
        "equations": ["1", "4", "6", "10", "11", "20"],
        "remedy_equations": [],
        "remedy_in_prose": True,
        "uses": ["H", "C", "\\Phi"],
        "introduces": [],
        "adoption": {
            "absent": "The single remaining scale is therefore fixed by the prior, not by the data. This is harmless for prediction and material for interpretation:",
            "expect": [
                "A second family survives even with that scale fixed:",
                "What the data support is therefore an effective aggregate conductance, not its decomposition"
            ],
        },
        "becomes_invariant": "simulator_a2_second_family",
        "status": "theorem",
        "rate": 1.0,
        "statement": "There are distinct positive conductance vectors at fixed C_m and kappa with identical full mass trajectories and electrical readouts for the supplied inputs.",
        "remedy": "RESOLVED by declaration in revision research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r05.md: A2 explicitly acknowledges the second invariance family and limits interpretation to effective aggregate conductance. No code change is demanded. Evidence lives in test_simulator_a2_second_family and test_finding_conductance_identifiability.",
    },
]
