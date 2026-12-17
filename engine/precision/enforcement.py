"""
The JAX settings a run computes under, so that it computes only in the formats its precision
settings name (I-130; docs/internal/planning/details/precision-enforcement.md, phases 1 and 3):
strict promotion always, and 64-bit mode off when no setting names float64 (`run_formats`).

**Strict promotion.** JAX's default ("standard") promotion lets a float32 value meet a float64 one,
or a NumPy float64 constant, and quietly become float64: a "float32" figure then computed in float64
(before 2026-10-01 most of them did).
Inside `strict_promotion()` such a mix is an error, so a format changes only where the engine
converts on purpose (`engine.precision.storage`, a kernel's entry cast to its curves' type).
Python scalars stay weakly typed and take the other operand's type, as under standard promotion.

**64-bit mode.** `engine` turns it on for the process, since a float64 stage needs 64-bit types to
exist. A run none of whose settings names float64 turns it off: no float64 value can then exist on
the device, whether it came from an array created without a type, a helper that names float64 or
two Python scalars, none of which strict promotion sees.

`engine.run.run` runs each job inside both. They are JAX's thread-local configuration contexts, not
process settings (decision A-22): a library user's own JAX code, in another thread or after the
run, keeps the process's modes. JAX keys its compiled programs on them, so a program traced
outside a run is traced again inside one, and a mix is found.

A refusal is `ImplicitPromotionError`, a `TypePromotionError` (so a `ValueError`) naming the
operation, the formats it would have mixed and the source line: an engine defect to fix at the
kernel's entry, never a setting to relax.
"""
import contextlib
from contextlib import contextmanager
import os
import re
import sysconfig
import traceback

import jax
from jax.dtypes import TypePromotionError
import jaxlib
import numpy as np

#: Where JAX's, NumPy's and Python's own frames live: the source line named is the innermost one
#: outside them (the engine's own, also when it is installed in site-packages).
_LIBRARY_ROOTS = tuple(os.path.normcase(os.path.realpath(p)) + os.sep for p in {
    os.path.dirname(jax.__file__), os.path.dirname(jaxlib.__file__), os.path.dirname(np.__file__),
    sysconfig.get_paths()["stdlib"],
} if p)
#: jax.numpy frames between the source line and the operation (dispatch and promotion helpers).
_NOT_THE_OPERATION = {"op", "__call__", "promote_args", "promote_args_inexact", "promote_dtypes",
                      "promote_dtypes_inexact", "promote_dtypes_numeric", "check_arraylike", "deferring_binary_op",
                      "reraise_with_filtered_traceback", "cache_miss", "call_impl_cache_miss"}


class ImplicitPromotionError(TypePromotionError):
    """An operation inside a run would have changed a value's format by implicit promotion (see
    the module docstring)."""


@contextmanager
def run_formats(precision):
    """The JAX settings a run at `precision` (a `Precision`) computes under, in this thread only
    (see the module docstring)."""
    with strict_promotion(), contextlib.nullcontext() if precision.names_float64 else jax.enable_x64(False):
        yield


@contextmanager
def strict_promotion():
    """JAX's strict promotion for the block, in this thread only; a refusal raised as
    `ImplicitPromotionError` naming the operation and the source line."""
    try:
        with jax.numpy_dtype_promotion("strict"):
            yield
    except ImplicitPromotionError:
        raise
    except TypePromotionError as exc:
        raise ImplicitPromotionError(describe(exc)) from exc


def describe(exc: BaseException) -> str:
    """The refusal's message: the operation, the formats and the source line of `exc`."""
    frames = traceback.extract_tb(exc.__traceback__)
    inner = max((i for i, f in enumerate(frames) if not _library(f.filename)), default=None)
    named = sorted(set(re.findall(r"'([^']+)'", str(exc).split(" have no", 1)[0])))
    formats = " and ".join(named) if named else "two formats"
    if inner is None:
        where, operation = "a JAX operation", "an operation"
    else:
        frame = frames[inner]
        names = [f.name for f in frames[inner + 1:] if not f.name.startswith("_") and f.name not in _NOT_THE_OPERATION]
        operation = f"jax.numpy.{names[0]}" if names else "an operation"
        code = f": {frame.line.strip()}" if frame.line else ""
        where = f"{_relative(frame.filename)}:{frame.lineno} ({frame.name}{code})"
    return (f"{operation} at {where} mixes {formats} by implicit promotion. A run computes only in the formats "
            f"its precision settings name, so the engine refuses it rather than widen a value unasked; this is an "
            f"engine defect (I-130): the kernel must convert its inputs at its entry")


def _library(filename: str) -> bool:
    path = os.path.normcase(os.path.realpath(filename))
    return path.startswith(_LIBRARY_ROOTS) or path == _THIS_FILE or filename.startswith("<")


_THIS_FILE = os.path.normcase(os.path.realpath(__file__))


def _relative(filename: str) -> str:
    path = filename.replace("\\", "/")
    for root in ("/engine/", "/tests/", "/benchmarks/", "/demos/"):
        if root in path:
            return path[path.rindex(root) + 1:]
    return path
