"""
Strict promotion inside every run (I-130, phase 1 of
docs/internal/planning/details/precision-enforcement.md; `engine.precision.enforcement`).

  * A run refuses an implicit float32/float64 mix, in a float64 run and in a float32 one (a
    float32 value meeting a NumPy float64 constant, which would compute in float64 unrounded),
    naming the operation, the formats and the source line.
  * Only inside the run (decision A-22): the process's mode, another thread's and the mode after
    the run, refused or not, are the library user's.
  * A program compiled outside a run under standard promotion is not reused inside one: JAX keys
    its programs on the mode, so the planted mix is traced again and refused.

The mixes are planted in the run's portfolio step (`engine.run.run_request._price_portfolio`),
after the analytic has computed, so the run is otherwise the real one.
"""
import dataclasses
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import engine.run.run_request as run_request
from engine.precision import InternalPrecision, Precision
from engine.run import JamshidianEngineConfig, PricingConfig, run
from tests.test_run_request import _config, _request


@pytest.fixture
def standard_process():
    """The process in JAX's default promotion, as a library user's would be (CI's strict job
    sets strict for the whole process)."""
    before = jax.config.jax_numpy_dtype_promotion
    jax.config.update("jax_numpy_dtype_promotion", "standard")
    yield
    jax.config.update("jax_numpy_dtype_promotion", before)


def _plant(monkeypatch, step):
    """Call `step(result)` inside the run, after its portfolio analytic."""
    original = run_request._price_portfolio

    def planted(request, execution):
        result = original(request, execution)
        step(result)
        return result
    monkeypatch.setattr(run_request, "_price_portfolio", planted)


def _float32(request, **settings):
    """`request` under the float32 profile; with `settings`, e.g. a float64 internal role, which
    keeps 64-bit mode on."""
    return dataclasses.replace(request, config=dataclasses.replace(
        request.config, precision=Precision(profile="float32", **settings)))


#: The float32 profile's internal roles but one, which a run without Greeks does not read: the run
#: names float64, so 64-bit mode stays on.
FLOAT64_GREEKS = dataclasses.replace(InternalPrecision.throughout("float32"), greeks="float64")


def _mix_float64_with_float32(result):
    values = jnp.asarray(result.base_npv_per_trade, dtype=jnp.float64)
    return values * jnp.ones((), dtype=jnp.float32)


def _widen_float32_unrounded(result):
    cube = jnp.asarray(result.npv_cube)
    assert cube.dtype == jnp.float32
    return cube * np.float64(1.0)      # a NumPy float64 constant is strongly typed


def _refusal(request):
    with pytest.raises(ValueError) as caught:
        run(request)
    return caught.value


class TestARunRefusesImplicitPromotion:
    def test_a_float32_float64_mix_in_a_float64_run(self, monkeypatch, standard_process):
        _plant(monkeypatch, _mix_float64_with_float32)
        refusal = _refusal(_request(("npv",)))
        assert type(refusal).__name__ == "ImplicitPromotionError"
        message = str(refusal)
        assert "jax.numpy.multiply at tests/test_precision_enforcement.py:" in message
        assert "_mix_float64_with_float32: return values * jnp.ones((), dtype=jnp.float32)" in message
        assert "mixes float32 and float64 by implicit promotion" in message
        assert jax.config.jax_numpy_dtype_promotion == "standard"

    def test_an_unrounded_widening_in_a_float32_run(self, monkeypatch, standard_process):
        _plant(monkeypatch, _widen_float32_unrounded)
        refusal = _refusal(_float32(_request(("npv",)), internal=FLOAT64_GREEKS))
        assert type(refusal).__name__ == "ImplicitPromotionError"
        assert "_widen_float32_unrounded: return cube * np.float64(1.0)" in str(refusal)
        assert "mixes float32 and float64" in str(refusal)

    def test_nothing_can_widen_a_run_that_names_no_float64(self, monkeypatch, standard_process):
        """The same step in a run with 64-bit mode off: the float64 constant is float32 there, so
        there is no mix to refuse and the value keeps its format."""
        seen = []
        _plant(monkeypatch, lambda result: seen.append(_widen_float32_unrounded(result).dtype))
        run(_float32(_request(("npv",))))
        assert seen == [jnp.float32]

    def test_the_mix_is_allowed_outside_a_run(self, standard_process):
        """The same operations in the user's own code: standard promotion, float64."""
        assert (jnp.ones(2, jnp.float64) * jnp.ones((), jnp.float32)).dtype == jnp.float64
        assert (jnp.ones(2, jnp.float32) * np.float64(1.0)).dtype == jnp.float64


def test_strict_only_inside_the_run_and_only_in_its_thread(monkeypatch, standard_process):
    """A-22: the run's mode is a per-job context. A thread the user runs while the job computes,
    and the process after the job, keep the process's mode and promote as before."""
    seen = {}

    def probe(result):
        seen["inside"] = str(jax.config.jax_numpy_dtype_promotion)

        def user_code():
            seen["thread"] = str(jax.config.jax_numpy_dtype_promotion)
            seen["thread_dtype"] = (jnp.ones(2, jnp.float32) + jnp.ones(2, jnp.float64)).dtype
        thread = threading.Thread(target=user_code)
        thread.start()
        thread.join()
    _plant(monkeypatch, probe)
    run(_request(("npv",)))
    assert seen == {"inside": "strict", "thread": "standard", "thread_dtype": jnp.float64}
    assert jax.config.jax_numpy_dtype_promotion == "standard"
    assert (jnp.ones(2, jnp.float32) + jnp.ones(2, jnp.float64)).dtype == jnp.float64


class TestTheLeaksThePhase0SurveyFound:
    """Each implicit promotion the survey of 2026-12-08 found (plan §4, phase 0), fixed at its
    kernel's entry. Strict explicitly here too, so each fails on the engine before the run's own
    context: the leak is the kernel's, not the context's."""

    def test_a_jamshidian_european_today_in_float32(self, standard_process):
        """`jamshidian_value` handed float64 terms to a float32 curve (today's values under the
        float32 profile; the strict cases of tests/test_precision.py keep today's values in
        float64, so they never reached it)."""
        jamshidian = PricingConfig(european="Jamshidian", jamshidian=JamshidianEngineConfig(0.03, 0.01))
        request = _request(("npv",), names=("european-payer",), config=_config(pricing=jamshidian))
        with jax.numpy_dtype_promotion("strict"):
            low = run(_float32(request, internal=FLOAT64_GREEKS))
        exact = run(request)
        np.testing.assert_allclose(low.portfolio.base_npv_per_trade, exact.portfolio.base_npv_per_trade, rtol=1e-4)


@jax.jit
def _planted_program(values):
    return values * jnp.ones((), dtype=jnp.float32)


def test_a_program_compiled_outside_a_run_is_traced_again_inside_one(monkeypatch, standard_process):
    """The cache guard (plan §4 phase 1, step 3): `_planted_program` is compiled under standard
    promotion first, then called inside a run with the same argument. If JAX reused the program,
    the mix would pass unrefused."""
    values = jnp.ones(3, dtype=jnp.float64)
    assert _planted_program(values).dtype == jnp.float64      # compiled outside: widened
    _plant(monkeypatch, lambda result: _planted_program(values))
    refusal = _refusal(_request(("npv",)))
    assert type(refusal).__name__ == "ImplicitPromotionError"
    assert "_planted_program: return values * jnp.ones((), dtype=jnp.float32)" in str(refusal)
    assert _planted_program(values).dtype == jnp.float64      # and still usable outside
