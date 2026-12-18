"""An execution label must not substitute for numerical and native lowering evidence."""
import jax
import json
import numpy as np
import os
import pytest
import sys

from tests.support.precision_devices import fp8_instructions, fp8_lowering, native_fp8_requirement, normalized_error, qualify


TRITON_FP8 = '''%gemm (lhs: f8e4m3fn[3,4], rhs: f8e5m2[4,2]) -> f32[3,2] {
  %lhs = f8e4m3fn[3,4]{1,0} parameter(0)
  %rhs = f8e5m2[4,2]{1,0} parameter(1)
  ROOT %dot = f32[3,2]{1,0} dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
  ROOT %fusion = f32[3,2]{1,0} fusion(%a, %b), kind=kCustom, calls=%gemm, backend_config={"kind":"__triton_nested_gemm_fusion"}
'''


def test_native_lowering_accepts_triton_as_well_as_cublas():
    assert fp8_lowering(TRITON_FP8) == "triton"
    assert fp8_lowering('custom-call(), custom_call_target="__cublas$lt$matmul$f8"') == "cublas"


def test_native_gate_requires_instruction_evidence_for_every_operation(tmp_path):
    ptx=tmp_path/'kernel.ptx'
    ptx.write_text('mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {a}, {b}, {c}, {d};')
    evidence=fp8_instructions([ptx], 'float8_e5m2')
    assert evidence['verified']
    assert not fp8_instructions([ptx], 'float8_e4m3fn')['verified']
    row={'format':'float8_e5m2','passes':True,'dispatch':'native','observed_fp8_gemm':True,
         'native_fp8_instructions':evidence}
    assert native_fp8_requirement([row])
    # One successful shape used to qualify the entire format, hiding the others.
    for bad in ({'native_fp8_instructions':{}},{'passes':False},{'dispatch':'emulated'},
                {'observed_fp8_gemm':False}):
        assert not native_fp8_requirement([row,dict(row,**bad)])
    assert not native_fp8_requirement([])
    ptx.write_text('mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {a}, {b}, {c}, {d};')
    assert not fp8_instructions([ptx],'float8_e4m3fn')['verified']


@pytest.mark.parametrize('shape',[(512,64,1),(1,13,7),(1,13,1),(8,1,8),(1,1,1)])
def test_native_bfloat16_three_pass_vectors_keep_fp32_products(shape):
    if jax.default_backend() != 'gpu':
        pytest.skip('requires a native GPU backend')
    from engine.precision import Arithmetic,matmul,product_execution
    if product_execution('bfloat16_3x') != 'native':
        pytest.skip('requires native BF16 units without an emulation override')
    rng=np.random.default_rng(7);m,k,n=shape
    a=rng.normal(size=(m,k))*np.logspace(-3,3,m)[:,None]
    b=rng.normal(size=(k,n))*np.logspace(3,-2,n)[None,:]
    policy=Arithmetic.compensated('bfloat16_3x','float32', execution="allow_emulation")
    with jax.default_device(jax.devices('cpu')[0]):
        expected=np.asarray(jax.jit(lambda a,b:matmul(a,b,policy,'right'))(a,b))
    actual=np.asarray(jax.jit(lambda a,b:matmul(a,b,policy,'right'))(a,b))
    assert normalized_error(actual,expected,np.abs(a)@np.abs(b)) <= 4*2.**-17


@pytest.mark.parametrize('name',['float16','float16_1x','float8_e4m3fn','float8_e5m2',
                                'float8_e4m3fn_1x','float8_e5m2_1x'])
@pytest.mark.parametrize('rounding',['nearest','stochastic'])
def test_tpu_emulation_requests_float32_products_after_operand_quantization(name,rounding,monkeypatch):
    from types import SimpleNamespace
    from engine.precision import products,Arithmetic
    from engine.precision import ProductOptions
    monkeypatch.setattr(products,'default_device',lambda:SimpleNamespace(platform='tpu',device_kind='TPU v6 lite'))
    options = ProductOptions(implementation='emulated_fp32')
    assert products.product_execution(name, options=options)=='emulated'
    arithmetic=Arithmetic(name,'float32',rounding=rounding,
        key=jax.random.PRNGKey(7) if rounding=='stochastic' else None,execution="allow_emulation",product=options)
    program=jax.make_jaxpr(lambda a,b:products.matmul(a,b,arithmetic,'right'))(
        np.arange(12,dtype='float32').reshape(3,4),np.ones((4,2),dtype='float32'))
    dots=[eqn for eqn in program.eqns if eqn.primitive.name=='dot_general']
    assert dots and all(v.aval.dtype==np.dtype('float32') for dot in dots for v in dot.invars)
    # FP32 dot operands alone missed the real TPU failure: the compiler could
    # remove an earlier FP16 -> FP32 conversion. No low-dtype carrier may be
    # introduced anywhere in this emulated program, even before the dot.
    assert all(eqn.params['new_dtype']==np.dtype('float32')
               for eqn in program.eqns if eqn.primitive.name=='convert_element_type'
               and jax.numpy.issubdtype(eqn.params['new_dtype'],jax.numpy.floating))


@pytest.mark.parametrize('name',['float16','bfloat16','float8_e4m3fn','float8_e5m2','e5m2-shared'])
@pytest.mark.parametrize('stochastic',[False,True])
def test_wider_emulation_carriers_preserve_format_overflow_and_nonfinite_values(name,stochastic):
    from engine.precision.formats import format_of,shared_format
    from engine.precision.products import _quantize
    fmt=shared_format(format_of('float8_e5m2')) if name=='e5m2-shared' else format_of(name)
    with jax.default_device(jax.devices('cpu')[0]):
        # Scaling is deliberately saturated: these values cannot fit the target
        # even after its largest allowed downscale. E4M3FN must produce NaN,
        # while formats with infinities preserve the overflow's sign.
        x=jax.numpy.asarray([[np.inf,-np.inf,2.**160,-2.**160,np.nan,0.,-0.]],dtype=np.float64)
        uniforms=jax.numpy.full(x.shape,.25) if stochastic else None
        actual,_=jax.jit(lambda a:_quantize(a,fmt,-1,uniforms,carrier=jax.numpy.float32))(x)
        actual=np.asarray(actual)
    if fmt.dtype==jax.numpy.dtype(jax.numpy.float8_e4m3fn):
        assert np.all(np.isnan(actual[0,:4]))
    else:
        np.testing.assert_array_equal(actual[0,:4],[np.inf,-np.inf,np.inf,-np.inf])
    assert np.isnan(actual[0,4]) and actual[0,5]==actual[0,6]==0
    assert np.signbit(actual[0,6])


@pytest.mark.parametrize("hlo", [TRITON_FP8.replace("f8e5m2", "f16"),
    TRITON_FP8.replace("f32[3,2]{1,0} dot", "f16[3,2]{1,0} dot"),
    TRITON_FP8.replace("calls=%gemm,", "calls=%other,"), TRITON_FP8.replace("__triton", "__other")])
def test_unrelated_types_algorithms_and_fusions_are_not_native_fp8_evidence(hlo):
    assert fp8_lowering(hlo) is None


def test_worker_gemm_selection_preserves_determinism_and_other_flags():
    from engine.api.worker import gemm_environment
    env = {"XLA_FLAGS": "--xla_gpu_enable_triton_gemm=true --xla_gpu_exclude_nondeterministic_ops=true"}
    assert gemm_environment(None, env) == {}
    cublas = gemm_environment("cublas", env)["XLA_FLAGS"]
    assert cublas.count("--xla_gpu_enable_triton_gemm=") == 1
    assert "--xla_gpu_enable_triton_gemm=false" in cublas
    assert "--xla_gpu_exclude_nondeterministic_ops=true" in cublas
    assert "triton_gemm" not in gemm_environment("default", {"XLA_FLAGS": cublas})["XLA_FLAGS"]


def test_zero_and_nonfinite_products_cannot_silently_pass():
    zero = np.zeros((2, 3))
    assert normalized_error(zero, zero, zero) == 0.
    assert np.isinf(normalized_error(np.ones((2, 3)), zero, zero))
    assert np.isinf(normalized_error(np.full((2, 3), np.nan), zero, np.ones((2, 3))))


@pytest.mark.parametrize("name, accumulated, fault", [
    # The H100's cuBLAS FP8 route (October 2026): its matrix units sum FP8 products with less
    # internal precision than float32, far inside FP8's own rounding; XLA's Triton FP8 product
    # on an RTX 5060 is wrong (I-97).
    ("float8_e4m3fn", 0.00021493967482988404, 0.6),
    ("float8_e5m2", 0.00012385778109035277, 0.54),
])
def test_native_low_precision_is_held_to_its_own_rounding_not_float32s(name, accumulated, fault):
    from engine.precision import format_of
    from tests.support.precision_devices import qualification_tolerance
    fmt = format_of(name)
    tolerance = qualification_tolerance(fmt, "float32", "native")
    assert tolerance == 2. ** -(fmt.mantissa_bits + 1)
    assert accumulated <= tolerance < fault
    # Emulated, or in float32 itself, only the order of float32's sums may differ.
    assert qualification_tolerance(fmt, "float32", "emulated") == 32 * np.finfo(np.float32).eps
    assert qualification_tolerance(format_of("float32"), "float32", "native") == 32 * np.finfo(np.float32).eps
    # A product format rounds its own operands: four of its unit roundoffs (TensorFloat-32 is
    # 4.5e-4 off on an RTX 5060).
    assert qualification_tolerance(format_of("tensorfloat32"), "float32", "native") == 4 * 2. ** -11


def test_fp8_cpu_emulation_has_numerical_evidence_without_native_claims(tmp_path):
    result = qualify(jax.devices("cpu")[0], ("float8_e4m3fn",), tmp_path, profile="compensated",
                     shapes=((3, 4, 2),), patterns=("wide", "zero", "cancellation"))
    assert result["passes"]
    assert {r["rounding"] for r in result["operations"]} == {"nearest", "stochastic"}
    assert all(r["dispatch"] == "emulated" and not r["observed_fp8_gemm"] for r in result["operations"])
    assert all((tmp_path / r["hlo"]).is_file() for r in result["operations"])
    assert all(r["device_emulation_error"] == 0. for r in result["operations"])


@pytest.mark.slow
def test_device_cli_runs_single_pass_and_product_format_engine_controls(tmp_path, monkeypatch):
    from demos.benchmark_reporting import launch_worker
    out = tmp_path / "qualification"
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split()
             if not f.startswith("--xla_gpu_enable_triton_gemm=")]
    monkeypatch.setenv("XLA_FLAGS", " ".join([*flags, "--xla_gpu_enable_triton_gemm=true"]))
    script = """
from tests.support import precision_devices as p
original = p.qualify
def small(device, formats, out, **kwargs):
    return original(device, formats, out, shapes=((3, 4, 2),), patterns=("wide",), roundings=("nearest",), **kwargs)
p.qualify = small
raise SystemExit(p.main(["--platform", "cpu", "--formats", "float8_e4m3fn_1x", "bfloat16_3x",
    "--profile", "compensated", "--engine-workloads", "comparison_single", "--out", %r]))
""" % str(out)
    assert launch_worker([sys.executable, "-c", script], tmp_path / "process", 120.) == 0
    result = json.loads((out / "qualification.json").read_text())
    assert result["passes"] and result["complete"]
    assert result["profile"] == "compensated"
    assert "--xla_gpu_enable_triton_gemm=true" in result["environment"]["flags"]["XLA_FLAGS"].split()
    assert {r["timing"]["case"] for r in result["engine_workloads"]} == {
        "float8_e4m3fn_1x", "bfloat16_3x"}
    assert all(r["timing"]["warm_compiles"] == 0 for r in result["engine_workloads"])
