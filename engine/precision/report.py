"""
The precision report every result carries (docs/internal/planning/details/precision.md §9.5): what a
run's precision was, read from what it did, and how far its figures are from float64.

    PrecisionReport
      policy        Precision                      the policy as run
      trades        {trade id: StagePrecision}     each trade's resolved pricing stage
      realized      {array: format}                the format of every stored array, read from
                                                   the arrays: "shocks", "states", "market",
                                                   "values/<trade id>" (the names `Precision.store`
                                                   gives them; one entry for the whole market)
      products      {compute format: "native" | "emulated" | "mixed"}
                                                   every compute format whose matrix products
                                                   the run ran, and whether the device has units
                                                   for it or the engine emulated it
                                                   (`engine.precision.products`)
      devices       ("cpu:0 (cpu)", ...)           the devices holding the run's stored arrays
      backend       "cpu" | "gpu" | "tpu"          the JAX backend of the process that ran it
      jax_version   str
      paths, paired_paths                          the run's paths (or scenarios), and how many
                                                   of them were re-run at the reference format
      replicates, uncertainty_method               independent scrambles and the error method;
                                                   one scramble reports unavailable errors
      figures       {figure: MeanEstimate | QuantileEstimate}
                                                   with a paired sample (`paired_fraction`),
                                                   per figure: "netting_set/EPE",
                                                   "trades/<trade id>/PFE_95", "portfolio/VaR_99"
      tail          TailRepricing | None           with a repriced tail (`tail_fraction`, market
                                                   risk), what was revalued again and whether it
                                                   held the VaR/ES tail
      product_ranges {stage: {operand: {count: n}}}
                                                   with `ProductOptions.diagnostics="counts"`, how
                                                   many operand values each stage's products could
                                                   not hold (`engine.precision.diagnostics`); empty
                                                   without

`realized` and `devices` are read from the arrays, not the configuration, so the report says
what ran even if a cast point were wrong. Built in the process that ran the job, so an HTTP
job reports its worker's device, not the API's (I-12). Whether each figure's combination has
passed the acceptance standard (A-11) is not here but in the result's `warnings`, one for each
product and aggregate whose figures have no passing row of the evidence table under the run's
pricing settings (`engine.precision.evidence`, I-55, I-114).

Depends on JAX and NumPy only.
"""
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Tuple, Union

import jax

from engine.precision.estimate import MeanEstimate, QuantileEstimate
from engine.precision.formats import name_of
from engine.precision.policy import Precision, StagePrecision
from engine.precision.products import default_device, product_execution
from engine.precision.storage import Stored
from engine.precision.uncertainty import IntervalAvailability

Estimate = Union[MeanEstimate, QuantileEstimate]


@dataclass(frozen=True)
class TailRepricing:
    """A market-risk run's repriced tail (`Precision.tail_fraction`, decision A-28): its worst
    `scenarios` by the run's portfolio P&L, revalued again at the reference format.

    largest_change: the largest move of a repriced scenario's portfolio P&L, |reference - run|.
    margin: how far the best scenario left out lies above the VaR/ES tail's least extreme
        observation (the tail of the lowest quantile, after repricing); infinite when every
        scenario was repriced.
    covered: `margin > largest_change`: a scenario left out could have entered the tail only
        with an error larger than any the repricing measured. Without it the run warns.
    """
    scenarios: int
    largest_change: float
    margin: float
    covered: bool


@dataclass(frozen=True)
class PrecisionReport:
    """See the module docstring."""
    policy: Precision
    trades: Mapping[str, StagePrecision]
    realized: Mapping[str, str]
    devices: Tuple[str, ...]
    backend: str
    jax_version: str
    paths: int
    paired_paths: int = 0
    figures: Mapping[str, Estimate] = field(default_factory=dict)
    products: Mapping[str, str] = field(default_factory=dict)
    resolved_policy: Mapping[str, Any] = field(default_factory=dict)
    replicates: int = 1
    uncertainty_method: str = "unavailable"
    product_ranges: Mapping[str, Any] = field(default_factory=dict)
    tail: Optional[TailRepricing] = None
    #: Applies to every figure/entry, including zero empirical SEs and unpaired runs.
    #: Standard errors above remain raw variance diagnostics, never nominal bounds.
    interval: IntervalAvailability = field(default_factory=IntervalAvailability)
    qualification_scope: str = (
        "Precision acceptance is empirical evidence on the recorded markets, models, sampling designs and pricing "
        "settings, within measured path ceilings. It does not establish accuracy on arbitrary inputs or certify "
        "sampling convergence, discretization error or confidence coverage. Native/emulated product labels describe "
        "dispatch; per-operation hardware use requires device qualification artifacts.")

    @classmethod
    def of(cls, policy: Precision, trades: Iterable, realized: Mapping[str, str], arrays: Iterable,
           paths: int, paired_paths: int = 0, figures: Mapping[str, Estimate] = None,
           computed: Iterable = (), *, execution=None) -> "PrecisionReport":
        """The report of a run of `trades` (each with `trade_id` and `product`) under `policy`,
        whose stored `arrays` (plain or `Stored`) give the devices it ran on, and whose matrix
        products ran in the compute formats `computed` (on the first of those devices)."""
        arrays = list(arrays)
        device = _devices(arrays)[0]
        from engine.precision.execution import report_policy
        if execution is not None and (execution.policy != policy or execution.device.platform != device.platform):
            raise ValueError("precision report does not match the validated policy/backend")
        resolved = execution.report_policy() if execution is not None else report_policy(policy, device)
        products, executed = {}, []
        for item in computed:
            name, options = (item.compute, item.product) if hasattr(item, 'product') else (item, None)
            dispatch = product_execution(name, device, options=options)
            previous = products.setdefault(name, dispatch)
            if previous != dispatch:
                products[name] = 'mixed'
            if options is not None:
                descriptor = {'compute': name, 'accumulate': item.accumulate,
                              'options': options.description(name), 'dispatch': dispatch}
                if descriptor not in executed:
                    executed.append(descriptor)
        resolved['executed_products'] = executed
        return cls(policy=policy, trades={t.trade_id: policy.precision_for(t) for t in trades},
                   realized=dict(realized), devices=devices_of(arrays), backend=device.platform,
                   jax_version=jax.__version__, paths=paths, paired_paths=paired_paths, figures=dict(figures or {}),
                   products=products, resolved_policy=resolved)


def format_name(x) -> str:
    """The format a stored array (plain or `Stored`) is held in, read from its dtype."""
    return name_of(x.dtype)


def realized_format(arrays: Iterable) -> str:
    """The format of a class of stored arrays (the scenario market's); should they differ,
    every format found, joined with '+', so the report never hides a mixed class."""
    return "+".join(sorted({format_name(a) for a in arrays}))


def devices_of(arrays: Iterable) -> Tuple[str, ...]:
    """The devices holding `arrays`, as `"<platform>:<id> (<kind>)"`, or JAX's default device
    when there are none (a run with no paths computes on it)."""
    return tuple(f"{d.platform}:{d.id} ({d.device_kind})" for d in _devices(arrays))


def _devices(arrays: Iterable) -> list:
    """The devices holding `arrays`, in order, or JAX's default device when there are none."""
    found = set()
    for a in arrays:
        found.update((a.values if isinstance(a, Stored) else a).devices())
    return sorted(found or {default_device()}, key=lambda d: (d.platform, d.id))
