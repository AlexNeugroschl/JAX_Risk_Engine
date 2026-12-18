"""
Whether a device's matrix products give each compute format's numbers (F-07;
docs/internal/planning/details/precision.md §8.3): every arithmetic a stage accepts (each compute format
with each accumulate format it allows) multiplied on the device, against the same product
emulated on the CPU, and against the exact product. Native dispatch follows device capability;
run this check to qualify the actual compiler/device, and after a JAX or driver upgrade:

    python -m tests.support.precision_devices [--platform gpu]

A format below float32 the device runs natively (`product_execution`) must equal the CPU's
emulation within the format's own rounding (`qualification_tolerance`): matrix units may sum
with less internal precision than float32, as an H100's FP8 units do (2.1e-4 of `|a| @ |b|`,
October 2026, against FP8's own 6%), or round a product format's operands themselves
(TensorFloat-32, bfloat16 passes; four unit roundoffs). float32, float64 and every emulated
format must equal it up to the sums' order. Until 2026-12-17 a native FP8 product was held to
float32's bar, which failed the H100's cuBLAS route in 39 of 84 cases. On an RTX 5060 (2026-10-10, jax 0.10.2) this check found
XLA's FP8 product 70% off for some shapes and its bfloat16 passes (`BF16_BF16_F32_X3`) a single
pass's error for some shapes (XLA's faults, not the card's: its Triton GEMM emitter for FP8, and a
matrix-vector product compiled without the algorithm; I-97). These are local compiler
failures, not reasons to emulate on every GPU. Run the native default and an explicit emitter
override in separate processes:

    python -m tests.support.precision_devices --platform gpu --gemm default
    python -m tests.support.precision_devices --platform gpu --gemm cublas

The explicit compensated profile pads GPU bfloat16-three-pass GEMV shapes into native GEMMs
to retain FP32 products; the basic profile leaves the compiler route unmodified. `--gemm cublas` and `JAX_RISK_EMULATE_PRODUCTS=bfloat16_3x` remain explicit
diagnostic settings; neither establishes native FP8 qualification. A default compiler
failure remains a failed qualification, never an automatic passing emulation.
TensorFloat-32 is within 4.5e-4 of emulation on this card (the device rounds operands within
its unit roundoff). The same card summed float32
operands asked for a float64 result in float32 (7.6e-7 off, 2026-10-11): the engine now
multiplies them as float64 values on float32's grid.

Exit status 1 when a format fails.
"""
import argparse
import itertools
import hashlib
import os
import re
import sys

from engine.api.worker import deterministic_kernels_environment  # noqa: E402  (no JAX)

# A process of its own on a GPU shared with others, run as the engine worker runs: no
# preallocation, deterministic kernels; its GEMM emitter the environment's (see the docstring).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.update(deterministic_kernels_environment(os.environ))

from pathlib import Path

# Include GEMV, odd dimensions, a shard boundary and batched products. Engine HLO capture
# below supplements these adversarial synthetic cases with the actual compiled workloads.
SHAPES = ((512, 64, 8), (512, 64, 1), (64, 64, 64), (16, 32, 16),
          (33, 13, 7), (1, 13, 7), (2, 33, 13, 7))


def fp8_lowering(hlo):
    """Recognize optimized FP8 products, independently of their numerical qualification.

    Triton evidence requires the *called computation* to contain FP8 operands and an FP32
    dot. An unrelated FP8 conversion or another Triton fusion is insufficient. This is
    lowering evidence; it does not prove the generated kernel's matrix instructions.
    """
    if 'custom_call_target="__cublas$lt$matmul$f8"' in hlo:
        return "cublas"
    for name, body in re.findall(r"^%([^\s(]+)[^\n]*\{\n(.*?)^\}", hlo, re.M | re.S):
        operands = set(re.findall(r"^\s*%(\S+)\s*=\s*f8(?:e4m3fn|e5m2)\[", body, re.M))
        dots = re.findall(r"=\s*f32\[[^\n]*?\s+dot\(%([^,\s]+),\s*%([^)\s]+)\)", body)
        if any(a in operands and b in operands for a, b in dots) and re.search(
                rf"fusion\([^\n]*calls=%{re.escape(name)}(?:,|\s)[^\n]*__triton", hlo):
            return "triton"
    return None


def fp8_instructions(paths, name, shared_format="e4m3"):
    """Inspect PTX emitted by this compilation, not an unrelated module or HLO label.

    Opaque library kernels remain unverified. A typed HLO or cuBLAS custom call
    is useful provenance but cannot establish what instructions actually ran.
    """
    expected = (["e4m3", "e5m2"] if shared_format == "e4m3" else ["e5m2", "e5m2"]) if name.startswith("float8_e5m2") else ["e4m3", "e4m3"]
    matches, other = [], []
    for path in sorted(paths):
        data = path.read_bytes()
        for instruction in re.findall(r"(?:wgmma|mma)\.[^;]*;", data.decode(errors="replace")):
            types = re.findall(r"\.(e4m3|e5m2|f16|bf16)(?=\.)", instruction)
            if sorted(types) == expected:
                matches.append({"file": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                                "instruction": " ".join(instruction.split())})
            else:
                other.append(" ".join(instruction.split()))
    return {"verified": bool(matches) and not other, "instructions": matches,
            "other_matrix_instructions": other,
            "scope": "PTX emitted for this operation; opaque library kernels require separate device evidence"}


def native_fp8_requirement(operations):
    """Every FP8 operation must pass numerically and have matching instruction evidence."""
    selected = [r for r in operations if r["format"].startswith("float8")]
    return bool(selected) and all(r["passes"] and r["dispatch"] == "native" and r["observed_fp8_gemm"]
        and r.get("native_fp8_instructions", {}).get("verified", False) for r in selected)


def qualification_tolerance(fmt, accumulate: str, execution: str) -> float:
    """How far, relative to `|a| @ |b|`, a device's product may be from the CPU's emulation of the
    same arithmetic (see the module docstring).

    Emulated, and in float32 or float64, the device multiplies the same values in the accumulate
    format, so only the sums' order differs: 64 of its unit roundoffs. Native below float32, the
    device's matrix units may also sum with less internal precision than float32 (an H100's FP8
    units, October 2026: 2.1e-4, where FP8 itself rounds by up to 6%) or round a product format's
    operands themselves (TensorFloat-32, the bfloat16 passes): the bound is the format's own
    rounding, one unit roundoff for a format with a dtype and four for a product format. A
    device fault is larger: XLA's Triton FP8 product on an RTX 5060 is 54-79% off (I-97)."""
    import numpy as np
    if execution != "native" or not fmt.below_float32:
        return 64 * float(np.finfo(accumulate).eps) / 2
    return (1 if fmt.product == "dtype" else 4) * 2. ** -(fmt.mantissa_bits + 1)


def normalized_error(actual, expected, scale):
    """Absolute-product normalization, including exact zero products and non-finite failures."""
    import numpy as np
    if not (np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))):
        return float("inf")
    difference = np.abs(actual - expected)
    ratio = np.full(difference.shape, np.inf)
    np.divide(difference, scale, out=ratio, where=scale > 0)
    ratio[(scale == 0) & (difference == 0)] = 0.
    return float(np.max(ratio))


def qualify(device, formats=None, out=None, *, roundings=("nearest", "stochastic"),
            patterns=("wide", "zero", "cancellation"), shapes=SHAPES, instruction_directory=None, profile="basic"):
    """Per-operation numerical and optimized-lowering evidence; never infer a hardware pass
    from device capability alone. Artifacts describe this runtime and device only."""
    import dataclasses
    import jax
    import numpy as np
    from engine.precision import FORMAT_NAMES, FORMATS, SHARED, Arithmetic, ProductOptions, matmul, product_execution
    from engine.precision.arithmetic import arithmetic_refusal
    from engine.precision.execution import validate_product
    from tests.support.precision_timing import execution_environment

    formats = FORMAT_NAMES if formats is None else formats
    if profile not in ("basic", "compensated"):
        raise ValueError("profile must be basic or compensated")
    arithmetics = [Arithmetic(name, accumulate, execution="allow_emulation",
                   product=ProductOptions.compensated(name) if profile == "compensated" else ProductOptions()) for name in formats for accumulate in ("float32", "float64")
                   if arithmetic_refusal(FORMATS[name], FORMATS[accumulate]) is None]
    cpu = jax.devices("cpu")[0]
    rows = []
    metadata = execution_environment()
    if out is not None:
        from demos.benchmark_reporting import atomic_json
        atomic_json(Path(out) / "qualification.json", {"schema_version": 1, "complete": False,
                    "passes": False, "device": device.device_kind, "environment": metadata, "operations": rows})
    for arithmetic in arithmetics:
        try:
            validate_product(arithmetic.compute, arithmetic.accumulate, arithmetic.execution, device=device, options=arithmetic.product)
        except ValueError as error:
            rows.append({"format": arithmetic.compute, "accumulate": arithmetic.accumulate,
                         "passes": False, "status": "unsupported", "error": str(error)})
            continue
        fmt, execution = FORMATS[arithmetic.compute], product_execution(arithmetic.compute, device, options=arithmetic.product)
        policies = roundings if fmt.below_float32 and fmt.product != "bfloat16_3x" else ("nearest",)
        for shape, shared, rounding, pattern in itertools.product(shapes, SHARED, policies, patterns):
            rng = np.random.default_rng(7)
            *batch, m, k, n = shape
            a = rng.standard_normal((*batch, m, k)) * np.logspace(-3, 3, m)[:, None]
            b = rng.standard_normal((*batch, k, n)) * np.logspace(3, -2, n)[None, :]
            if pattern == "zero":
                a.fill(0.)
            elif pattern == "cancellation":
                a[..., 1::2] = a[..., :2 * (k // 2):2]
                b[..., 1::2, :] = -b[..., :2 * (k // 2):2, :]
            if device.platform == "tpu":
                # TPU experiments must not invoke the rejected software FP64 grid.
                # Both the CPU reference and TPU see exactly these FP32 inputs.
                a, b = a.astype(np.float32), b.astype(np.float32)
            key = jax.random.PRNGKey(7) if rounding == "stochastic" else None
            policy = dataclasses.replace(arithmetic, rounding=rounding, key=key)
            program = jax.jit(lambda x, y, p: matmul(x, y, p, shared))
            previous = set(instruction_directory.rglob("*.ptx")) if instruction_directory else set()
            with jax.default_device(device):
                args = (jax.device_put(a, device), jax.device_put(b, device), policy)
                compiled = program.lower(*args).compile()
                actual = np.asarray(compiled(*args), np.float64)
                hlo = compiled.as_text()
            with jax.default_device(cpu):
                expected = np.asarray(program(a, b, policy), np.float64)
            scale = np.abs(a) @ np.abs(b)
            error = normalized_error(actual, expected, scale)
            tolerance = qualification_tolerance(fmt, arithmetic.accumulate, execution)
            lowering = fp8_lowering(hlo)
            artifact = f"operation-{len(rows):04d}.hlo.txt"
            if out is not None:
                Path(out, artifact).write_text(hlo, encoding="utf-8")
            rows.append({"format": fmt.name, "accumulate": arithmetic.accumulate, "rounding": rounding,
                         "product_options": dataclasses.asdict(arithmetic.product), "shape": list(shape), "shared": shared, "pattern": pattern, "dispatch": execution,
                         "observed_fp8_gemm": lowering is not None, "fp8_lowering": lowering,
                         "hlo": artifact if out is not None else None,
                         "device_emulation_error": error if np.isfinite(error) else None,
                         "device_exact_error": (lambda e: e if np.isfinite(e) else None)(
                             normalized_error(actual, a @ b, scale)),
                         "tolerance": float(tolerance), "passes": bool(np.isfinite(error) and error <= tolerance)})
            if instruction_directory is not None and fmt.name.startswith("float8"):
                current = set(instruction_directory.rglob("*.ptx"))
                rows[-1]["native_fp8_instructions"] = fp8_instructions(current - previous, fmt.name, arithmetic.product.shared_format)
        print(f"checked {arithmetic.compute}/{arithmetic.accumulate}", flush=True)
        if out is not None:
            atomic_json(Path(out) / "qualification.json", {"schema_version": 1, "complete": False,
                        "passes": False, "device": device.device_kind, "environment": metadata, "operations": rows})
    return {"schema_version": 1, "device": device.device_kind, "platform": device.platform,
            "compute_capability": getattr(device, "compute_capability", None),
            "environment": metadata, "profile": profile, "operations": rows, "complete": True,
            "passes": all(r["passes"] for r in rows),
            "native_scope": "optimized FP8 cuBLAS calls or Triton FP8 dots observed per operation; matrix instructions require device traces"}


def check(device) -> int:
    return sum(not row["passes"] for row in qualify(device)["operations"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.support.precision_devices",
                                     description="Check every compute format's product on a device.")
    parser.add_argument("--platform", default=None, help="gpu, tpu or cpu (default: JAX's default backend)")
    parser.add_argument("--formats", nargs="+", help="compute formats to check (default: every accepted format)")
    parser.add_argument("--out", type=Path, help="new output directory for JSON, optimized HLO and engine traces")
    parser.add_argument("--profile", choices=("basic", "compensated"), default="basic")
    parser.add_argument("--gemm", choices=("default", "cublas"),
                        help="explicit emitter override; omitted keeps the runtime/inherited settings")
    parser.add_argument("--expected-device", help="required device-kind substring, e.g. H100")
    parser.add_argument("--require-native-fp8", action="store_true",
                        help="require matching emitted FP8 instructions for every FP8 operation; HLO alone is insufficient")
    parser.add_argument("--engine-workloads", nargs="*", choices=("comparison_single", "comparison_portfolio", "american_swaptions"),
                        default=[])
    args = parser.parse_args(argv)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            parser.error("output directory must be empty")
        # Read before JAX opens the device; optimized engine HLO is retained beside traces.
        if args.engine_workloads or args.require_native_fp8:
            folder = 'compiler' if args.require_native_fp8 else 'engine-hlo'
            os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                + f" --xla_dump_to={args.out.resolve() / folder} --xla_dump_hlo_as_text=true"
                + (' --xla_gpu_dump_llvmir=true' if args.require_native_fp8 else '')).strip()
    elif args.engine_workloads or args.require_native_fp8:
        parser.error("--engine-workloads and --require-native-fp8 require --out")
    from engine.api.worker import gemm_environment
    os.environ.update(gemm_environment(args.gemm, os.environ))
    import jax
    from demos.benchmark_reporting import atomic_json
    from engine.precision import FORMATS
    if args.formats and any(f not in FORMATS for f in args.formats):
        parser.error("unknown compute format")
    device = jax.devices(args.platform)[0] if args.platform else jax.devices()[0]
    if jax.config.jax_disable_jit:
        parser.error("qualification requires JIT execution")
    if args.expected_device and args.expected_device.lower() not in device.device_kind.lower():
        parser.error(f"expected {args.expected_device}, got {device.device_kind}")
    result = (qualify(device, args.formats, args.out, instruction_directory=args.out.resolve() / 'compiler', profile=args.profile)
              if args.require_native_fp8 else qualify(device, args.formats, args.out, profile=args.profile))
    if args.require_native_fp8:
        result["native_requirement_passes"] = native_fp8_requirement(result["operations"])
        result["native_requirement_scope"] = "Every FP8 operation: numerical pass, native dispatch and matching emitted PTX. Opaque/missing/cached compiler output is unverified, not proof of emulation."
        result["passes"] &= result["native_requirement_passes"]
    if args.engine_workloads:
        from tests.support.precision_timing import _child
        result["engine_workloads"] = []
        with jax.default_device(device), jax.profiler.trace(str(args.out / "trace")):
            for campaign in args.engine_workloads:
                for name in args.formats or ("float16", "float8_e4m3fn", "float8_e5m2"):
                    timing = _child(campaign, name, 128, (1, 2, 3), None,
                                    snapshot_directory=str(args.out / campaign / name), cpu_inputs=True)
                    result["engine_workloads"].append({"campaign": campaign, "format": name, "timing": timing})
                    observed = timing["metadata"]["execution_devices"]
                    result["passes"] &= not timing["warm_compiles"] and bool(observed) and all(
                        d.startswith(device.platform + ":") for d in observed)
    if args.out is not None:
        atomic_json(args.out / "qualification.json", result)
    print(f"{len(result['operations'])} operations; {'PASS' if result['passes'] else 'FAILED'}", flush=True)
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
