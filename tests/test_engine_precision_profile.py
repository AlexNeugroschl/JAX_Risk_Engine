"""End-to-end profiles must change arithmetic, not just cast final outputs."""
import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engine.api.requests import PrecisionSchema, RunRequestSchema
from engine.precision import (
    ExecutionPolicy, InternalPrecision, Precision, StagePrecision, run_formats, strict_promotion,
)
from engine.pricing.config import (
    CALIBRATION_METHODS, CALIBRATION_STRATEGIES, EUROPEAN_ENGINES, JamshidianEngineConfig, LgmSwaptionEngineConfig,
    PricingConfig,
)
from engine.run import GreeksConfig, run
from engine.run.run_request import _run
from engine.solvers.roots import SOLVERS
from tests.support import portfolio as shared
from tests.support.process_memory import drop_compiled_programs
from tests.test_run_request import _request


@pytest.mark.parametrize("profile", ["float32", "float64"])
def test_profile_expands_and_round_trips(profile):
    policy = Precision(profile=profile)
    assert PrecisionSchema.model_validate({"profile": profile}).to_dataclass() == policy
    assert PrecisionSchema.from_dataclass(policy).to_dataclass() == policy
    for role in dataclasses.fields(policy.internal):
        assert getattr(policy.internal, role.name) == profile
    assert policy.simulation == StagePrecision(profile, profile, profile)


def test_profile_overrides_are_explicit_and_do_not_change_placement():
    policy = PrecisionSchema.model_validate({"profile": "float32", "internal": {"reductions": "float64"},
        "pricing": {"compute": "bfloat16"}}).to_dataclass()
    assert policy.pricing == StagePrecision("float32", "bfloat16", "float32")
    assert policy.internal.reductions == "float64"
    assert policy.internal.calibration == "float32"
    assert policy.execution == ExecutionPolicy()
    override = PrecisionSchema.model_validate({"profile": "float32", "by_trade": {
        "swap": {"compute": "bfloat16"}}}).to_dataclass().by_trade["swap"]
    assert override == StagePrecision("float32", "bfloat16", "float32")


#: The choice fields of the pricing configuration, each with the source of its choices. A new field
#: fails `test_the_engine_matrix_covers_every_engine_choice` until it is added here.
_LGM = LgmSwaptionEngineConfig(n_per_std=12, std_devs=4.0)  # the tests' small grid: the same code
LGM_CHOICES = {"calibration": CALIBRATION_METHODS, "strategy": CALIBRATION_STRATEGIES, "solver": SOLVERS}
JAMSHIDIAN = JamshidianEngineConfig(0.03, 0.01)


def _engine_matrix():
    """`{case id: PricingConfig}`: every European engine (Jamshidian under each solver), and every
    choice of the Bermudan and American LGM engine, each set on both and the rest at their defaults;
    a configuration that repeats another is not run twice."""
    default = PricingConfig(bermudan=_LGM, american=_LGM)
    configs = {"defaults": default}
    for european in EUROPEAN_ENGINES:
        if european == "Jamshidian":
            configs.update({f"Jamshidian-{s}": dataclasses.replace(
                default, european=european, jamshidian=dataclasses.replace(JAMSHIDIAN, solver=s)) for s in SOLVERS})
        else:
            configs[european] = dataclasses.replace(default, european=european)
    for name, choices in LGM_CHOICES.items():
        for choice in choices:
            engine = dataclasses.replace(_LGM, **{name: choice})
            configs[f"lgm-{name}-{choice}"] = dataclasses.replace(default, bermudan=engine, american=engine)
    unique = {}
    for case, config in configs.items():
        unique.setdefault(config, case)  # the first name of a configuration: "defaults" for the defaults
    return {case: config for config, case in unique.items()}


ENGINES = _engine_matrix()


#: One of each option kind of the shared portfolio, and short ones (I-101) as the same trades' short
#: positions: a European's and an American's (the Bermudan's and American's grid engine is one).
OPTIONS = ("european-payer", "european-receiver-otm-cash", "bermudan-payer-physical", "american-payer")
SHORT = ("european-payer", "american-payer")


def _option_trades(pricing):
    """Each option kind the engine reaches: European physical and cash settled, Bermudan, American,
    long and short. The Jamshidian European refuses a floating spread and cash settlement."""
    trades = shared.trades()
    options = [trades[n] for n in OPTIONS]
    options += [dataclasses.replace(trades[n], trade_id=f"{n}-short", long_short="Short") for n in SHORT]
    if pricing.european == "Jamshidian":
        options = [t for t in options if t.product != "european_swaption"
                   or (t.settlement == "Physical" and not t.floating_spread)]
    return tuple(options)


#: The engine matrix's fast cases: today's values, on every engine. They run each engine's pricing
#: code, calibration included, under the profile; the bump Greeks run the same code again on
#: shifted markets, and with the exposure cube, market risk and the AD Greeks they are slow.
#: With 64-bit mode on, the calibrated LGM's basket and solver choices are slow as well: the
#: defaults' case runs its calibration, and its fast cases with 64-bit mode off run the choices.
#: Measured 2026-12-09, both tests' fast cases: these ten ~16–19 s warm and ~42 s on an empty
#: compilation cache (CI's); all twelve ~22 s and ~58 s; with the bump Greeks too, 64-bit mode
#: off alone took ~32 s and ~70 s.
FAST_ANALYTICS = ("npv",)
SLOW_WITH_X64 = ("lgm-strategy-CoterminalATM", "lgm-solver-Bisection")
ANALYTICS = ("npv", "exposure", "market_risk", "calibration", "sensitivities")


def _matrix_params(slow_cases=()):
    """Each analytic but the calibration (which reads no pricing engine) on every engine of the
    matrix with its options, the Greeks by both methods; `slow_cases`' today's values slow too."""
    params = []
    for case, pricing in ENGINES.items():
        for analytic, method in (("npv", "Bump"), ("exposure", "Bump"), ("market_risk", "Bump"),
                                 ("sensitivities", "Bump"), ("sensitivities", "AD")):
            fast = analytic in FAST_ANALYTICS and case not in slow_cases
            label = analytic if analytic != "sensitivities" else f"{analytic}-{method}"
            params.append(pytest.param(analytic, method, pricing, id=f"{label}-{case}",
                                       marks=[] if fast else [pytest.mark.slow]))
    return params


def test_the_engine_matrix_covers_every_engine_choice():
    """A new engine, or a new choice of one, is in the matrix; a new choice field fails here
    until the matrix covers it."""
    choice_fields = lambda cls: {f.name for f in dataclasses.fields(cls) if f.type in (str, "str")}  # noqa: E731
    assert choice_fields(PricingConfig) == {"european"}
    assert choice_fields(LgmSwaptionEngineConfig) - {"reference_calibration_grid"} == set(LGM_CHOICES)
    assert choice_fields(JamshidianEngineConfig) == {"solver"}
    configs = list(ENGINES.values())
    assert set(SLOW_WITH_X64) <= set(ENGINES)
    assert {c.european for c in configs} == set(EUROPEAN_ENGINES)
    assert {c.jamshidian.solver for c in configs if c.jamshidian} == set(SOLVERS)
    for name, choices in LGM_CHOICES.items():
        for engine in ("bermudan", "american"):
            assert {getattr(getattr(c, engine), name) for c in configs} == set(choices), (engine, name)


@pytest.fixture
def _drop_compiled_programs_after_each_case(request):
    """Each slow engine case compiles programs of its own (its engine, options, analytic and
    64-bit mode), and a process kept them all: the file at `-n 4` on Linux grew four processes to
    the 23 GB WSL VM's limit, one killed at 6.9 GB (2026-12-09, I-27). Dropped after every slow
    case, as tests/conftest.py drops them after every module; not after the fast ones, which share
    their programs (dropped after each, their ten took 41 s warm instead of 16)."""
    yield
    if request.node.get_closest_marker("slow"):
        drop_compiled_programs()


def _fp32_request(analytic, method, pricing):
    """`_request`'s job for `analytic` under the float32 profile; on `pricing`'s engines, with the
    option trades they reach, when it is given."""
    request = _request((analytic,))
    config = dataclasses.replace(request.config, precision=Precision(profile="float32"))
    if pricing is not None:
        config = dataclasses.replace(config, pricing=pricing)
        held = {t.trade_id for t in request.portfolio}
        request = dataclasses.replace(request, portfolio=request.portfolio + tuple(
            t for t in _option_trades(pricing) if t.trade_id not in held))
    if method != "Bump":
        config = dataclasses.replace(config, sensitivity=GreeksConfig(method=method))
    return dataclasses.replace(request, config=config)


@pytest.mark.usefixtures("_drop_compiled_programs_after_each_case")
@pytest.mark.parametrize("analytic, method, pricing",
                         [pytest.param(a, "Bump", None, id=a) for a in ANALYTICS] + _matrix_params())
def test_fp32_analytics_run_without_float64_or_implicit_demotion(analytic, method, pricing):
    """Every analytic under the float32 profile, in a process with 64-bit mode on, as production
    runs it: the run turns it off for itself (`engine.precision.run_formats`), nothing in it asks
    for float64 by name, and the caller's mode is back after it; and on every pricing engine, with
    each option kind it reaches (`_matrix_params`)."""
    request = _fp32_request(analytic, method, pricing)
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64(True), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Explicitly requested dtype.*")
        result = run(request)
        assert jax.config.x64_enabled
    assert result.numerics["float64_enabled"] is False
    _assert_float32(result)


@pytest.mark.usefixtures("_drop_compiled_programs_after_each_case")
@pytest.mark.parametrize("analytic, method, pricing", _matrix_params(slow_cases=SLOW_WITH_X64))
def test_fp32_analytics_on_every_engine_with_x64_on(analytic, method, pricing):
    """The engine matrix's float32 kernels as a run that names float64 somewhere else computes them:
    64-bit mode on, under strict promotion, so a float64 value left in their arithmetic is an
    `ImplicitPromotionError`. With it off, as in the test above, no float64 value exists to be
    left: the Jamshidian European's terms, float64 in float32 runs until 2026-12-08, passed there
    and failed here."""
    request = _fp32_request(analytic, method, pricing)
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64(True), strict_promotion():
        result = _run(request)
    assert result.numerics["float64_enabled"] is True
    _assert_float32(result)


@pytest.mark.parametrize("policy, expected", [
    (Precision(profile="float32"), False),
    (Precision(profile="float32", pricing=StagePrecision("float32", "bfloat16", "float32")), False),
    (Precision(), True),
    (Precision.throughout("float32"), True),  # its internal roles stay float64
    (Precision(profile="float32", internal=InternalPrecision(*["float32"] * 5, output="float64")), True),
    (Precision(profile="float32", by_trade={"swap": StagePrecision("float32", "float32", "float64")}), True),
    (Precision(profile="float32", paired_fraction=0.5), True),
])
def test_a_run_has_64_bit_mode_off_exactly_when_no_setting_names_float64(policy, expected):
    assert policy.names_float64 is expected
    with jax.enable_x64(True):
        with run_formats(policy):
            assert jax.config.x64_enabled is expected
            assert jnp.arange(3.0).dtype == (jnp.float64 if expected else jnp.float32)
            with pytest.raises(ValueError, match="promotion"):
                jnp.ones(2, dtype=jnp.float32) + jnp.ones(2, dtype=jnp.int32)
        assert jax.config.x64_enabled


def test_a_float32_run_leaves_another_threads_64_bit_mode_alone():
    """A-22: the mode is the run's own thread's, so a float64 job beside it keeps its formats."""
    from concurrent.futures import ThreadPoolExecutor
    with jax.enable_x64(True), run_formats(Precision(profile="float32")), ThreadPoolExecutor(1) as pool:
        assert jnp.zeros(1).dtype == jnp.float32
        assert pool.submit(lambda: jnp.zeros(1).dtype).result() == jnp.float64


def _assert_float32(result):
    """Each of `result`'s figures is float32 (and finite where it is a value)."""
    if result.portfolio:
        assert result.portfolio.npv_cube.dtype == jnp.float32
        assert np.isfinite(result.portfolio.base_npv)
        if result.portfolio.exposure:
            assert result.portfolio.exposure.epe.dtype == jnp.float32
        if result.portfolio.greeks:
            assert all(v.dtype == np.float32 for g in result.portfolio.greeks.values() for v in g.values())
    if result.market_risk:
        assert result.market_risk.pnl.dtype == jnp.float32
        assert np.isfinite(result.market_risk.portfolio_pnl).all()
    if result.calibration:
        assert all(c.sigma.values.dtype == jnp.float32 for c in result.calibration.values())


def test_fp32_profile_allows_tpu_but_never_downgrades_fp64():
    from types import SimpleNamespace
    tpu = SimpleNamespace(platform="tpu", device_kind="TPU v6e")
    assert Precision(profile="float32").validate_execution(device=tpu) is tpu
    with pytest.raises(ValueError, match="float64 is unsupported on TPU"):
        Precision().validate_execution(device=tpu)
    with pytest.raises(ValueError, match="paired_reference=float64"):
        Precision(profile="float32", paired_fraction=0.5).validate_execution(device=tpu)
    # Unused FP64 declarations must not block an explicitly FP32 calibration-only job.
    from engine.precision import InternalPrecision
    policy = Precision(internal=InternalPrecision(calibration="float32", output="float32"))
    assert policy.validate_execution(stages=(), internal_roles=("calibration", "output"), device=tpu) is tpu


@pytest.mark.slow
def test_fp32_reference_prices_calibration_and_ad_greeks():
    from engine.run import GreeksConfig

    request = _request(("npv", "calibration", "sensitivities"))
    request = dataclasses.replace(request, config=dataclasses.replace(
        request.config, sensitivity=GreeksConfig(method="AD")))
    with jax.default_device(jax.devices("cpu")[0]):
        reference = run(request)
        low = run(dataclasses.replace(request, config=dataclasses.replace(
            request.config, precision=Precision(profile="float32"))))
    # A deterministic, well-conditioned swap/European/bond fixture. This is a
    # regression tolerance for FP32 rounding, not broad financial qualification.
    np.testing.assert_allclose(low.portfolio.base_npv_per_trade,
                               reference.portfolio.base_npv_per_trade, rtol=1e-4)
    for currency, calibration in reference.calibration.items():
        np.testing.assert_allclose(low.calibration[currency].sigma.values,
                                   calibration.sigma.values, rtol=1e-4)
    for index, greeks in reference.portfolio.greeks.items():
        for name, expected in greeks.items():
            # Theta subtracts today's and tomorrow's full valuations, so FP32
            # cancellation has a larger tolerance than the AD derivatives.
            tolerance = 5e-3 if name == "theta" else 1e-4
            bound = max(1e-3, tolerance * float(np.max(np.abs(expected))))
            np.testing.assert_allclose(low.portfolio.greeks[index][name], expected,
                                       rtol=0.0, atol=bound, err_msg=name)


def test_api_execution_is_separate_and_conflicts_are_refused():
    from tests.test_api_completeness import MARKET
    request = RunRequestSchema.model_validate({"market": MARKET, "analytics": ["npv"], "config": {
        "precision": {"profile": "float32"}, "execution": {"backend": "cpu"}}}).check()
    assert request.config.execution.backend == "cpu"
    assert request.config.precision.execution.backend == "cpu"
    from engine.run.run_request import portfolio_request
    assert portfolio_request(request).config.execution.backend == "cpu"
    with pytest.raises(ValueError, match="contradicts"):
        RunRequestSchema.model_validate({"market": MARKET, "analytics": ["npv"], "config": {
            "precision": {"execution": {"backend": "gpu"}}, "execution": {"backend": "cpu"}}}).check()


@pytest.mark.parametrize("extra", [{"simulation": None}, {"internal": 32}, {"by_trade": None}, {"by_trade": {"s": 32}}])
def test_invalid_profile_overrides_are_validation_errors(extra):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        PrecisionSchema.model_validate({"profile": "float32", **extra})


def test_fp32_kernel_compilation_has_no_fp64(monkeypatch):
    import re
    from jax._src import compiler
    request = _request(("exposure", "market_risk", "calibration", "sensitivities"))
    request = dataclasses.replace(request, config=dataclasses.replace(request.config,
                                   precision=Precision(profile="float32")))
    # Inspect loaded executables too: a persistent-cache hit contains the same
    # optimized HLO, and must not make this check depend on prior test order.
    original = compiler.compile_or_get_cached
    compiled, violations = [], []

    def inspect(*args, **kwargs):
        executable = original(*args, **kwargs)
        for module in executable.hlo_modules():
            compiled.append(module.name)
            # Fusion bodies as well as the entry computation: no value of any kind is float64.
            violations.extend((module.name, line) for line in module.to_string().splitlines()
                              if re.search(r"\bf64\[", line))
        return executable

    jax.clear_caches()
    monkeypatch.setattr(compiler, "compile_or_get_cached", inspect)
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64(True):
        result = run(request)
    assert compiled and any("bootstrap" in name for name in compiled)
    assert not violations, violations
    assert set(result.numerics["internal"].values()) == {"float32"}
    assert result.numerics["qualification"]["affects_execution"] is False


def test_api_preserves_fp32_pnl_artifact_and_resolved_numerics():
    from engine.api.results import run_result_document
    from tests.test_api_completeness import MARKET, MONTE_CARLO, SWAP
    schema = RunRequestSchema.model_validate({"market": MARKET, "analytics": ["market_risk"],
        "portfolio": [{"trade_type": "swap", "trade_id": "swap", **SWAP}],
        "config": {"precision": {"profile": "float32"}, "execution": {"backend": "cpu"},
        "market_risk": {"scenarios": {**MONTE_CARLO, "num_scenarios": 128}}}})
    request = schema.check()
    with jax.default_device(jax.devices("cpu")[0]):
        result = run(request)
        document, chunks = run_result_document(result, schema, "fp32", "/artifacts")
    assert document.market_risk.pnl.dtype == "float32"
    np.testing.assert_array_equal(np.frombuffer(b"".join(chunks["pnl"]), dtype="<f4").reshape(result.market_risk.pnl.shape),
                                  np.asarray(result.market_risk.pnl))
    assert document.numerics["profile"] == "float32"
