"""
`engine.ore`: ORE as an engine (decision A-30). A run request with `engine: "ore"` is computed by
ORE itself, in-process, in the engine's result format.

    run.py          validate, run and fingerprint a run request for ORE
    inputs.py       ORE's inputs built in memory as data (`OreInputs`), and an `OREApp` run over them
    npv.py          ORE's NPV analytic
    market_risk.py  ORE's historical simulation VaR (`HISTSIM_VAR`)
    exposure.py     ORE's exposure simulation (`EXPOSURE`, `PFE`)

The parity tests' oracles (tests/support/ore_*.py) build on these modules. ORE sets process-wide
state, so the engine worker runs ORE in a child process (`engine.api.worker`).
"""
