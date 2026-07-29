import argparse

import pytest
import torch
import triton

from .matmul_ampere_gluon import is_ampere_or_newer
from .matmul_ampere_gluon import matmul

# ---- benchmark shapes ----
BENCHMARK_SIZES  = [128 * i for i in range(2, 33)]          # 256 … 4096, step 128
BENCHMARK_SHAPES = [(s, s, s) for s in BENCHMARK_SIZES]

# ---- per-dtype tolerances ----
# fp16/bf16: accumulation is in fp32, tight tolerances are achievable.
# fp32: kernel internally uses bf16 mma (tf32 path broken in this Triton build),
#       so tolerance matches bf16 precision (~7 mantissa bits).
_TOLERANCES = {
    torch.float16:  dict(atol=1e-6, rtol=1e-6),
    torch.bfloat16: dict(atol=2e-6, rtol=2e-6),
    torch.float32:  dict(atol=1e-6, rtol=1e-6),
}

_BENCH_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
_DTYPE_IDS    = ["fp16", "bf16", "fp32"]


# ---------------------------------------------------------------------------
# pytest tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not is_ampere_or_newer(), reason="Requires NVIDIA Ampere-or-newer CUDA target")
@pytest.mark.parametrize("dtype", _BENCH_DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("M, N, K", [(128, 128, 128), (256, 256, 256)])
def test_ampere_matmul(M, N, K, dtype):
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)
    c = matmul(a, b)
    # # fp32 uses bf16 mma internally; compare against bf16 reference for a fair test.
    # if dtype == torch.float32:
    #     ref = torch.mm(a.to(torch.bfloat16), b.to(torch.bfloat16)).to(torch.float32)
    # else:
    ref = torch.mm(a, b)
    torch.testing.assert_close(c, ref, **_TOLERANCES[dtype])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _tflops(M, N, K, ms):
    return 2.0 * M * N * K * 1e-12 / (ms * 1e-3)


def _shape_name(M, N, K):
    return f"{M}x{N}x{K}"


def _dtype_name(dtype):
    return str(dtype).split(".")[-1]


def _assert_benchmark_shapes():
    assert BENCHMARK_SIZES == [128 * i for i in range(2, 33)]
    for M, N, K in BENCHMARK_SHAPES:
        assert M == N == K
        assert M % 128 == 0 and N % 128 == 0 and K % 128 == 0


def _make_inputs(M, N, K, dtype=torch.float16):
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)
    return a, b


def _measure_accuracy(a, b):
    """Run matmul(a,b) and compare against torch.matmul reference."""
    c   = matmul(a, b)
    ref = torch.matmul(a, b)           # same dtype as inputs
    diff = (c - ref).abs()
    rel  = diff / ref.abs().clamp_min(1e-6)
    tol  = _TOLERANCES.get(a.dtype, dict(atol=1e-2, rtol=1e-2))
    return {
        "max_abs":  diff.max().item(),
        "mean_abs": diff.mean().item(),
        "max_rel":  rel.max().item(),
        "allclose": torch.allclose(c, ref, **tol),
    }


def _print_markdown_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(str(item) for item in row) + " |")


# ---------------------------------------------------------------------------
# accuracy sweep
# ---------------------------------------------------------------------------

def run_accuracy_cases(shapes=((128, 128, 128), (256, 256, 256)),
                       dtypes=_BENCH_DTYPES):
    rows = []
    for dtype in dtypes:
        for M, N, K in shapes:
            a, b   = _make_inputs(M, N, K, dtype=dtype)
            result = _measure_accuracy(a, b)
            rows.append([
                _dtype_name(dtype),
                _shape_name(M, N, K),
                f"{result['max_abs']:.6g}",
                f"{result['mean_abs']:.6g}",
                f"{result['max_rel']:.6g}",
                result["allclose"],
            ])
    _print_markdown_table(
        ["dtype", "shape", "max_abs", "mean_abs", "max_rel", "allclose"], rows
    )


# ---------------------------------------------------------------------------
# performance benchmark
# ---------------------------------------------------------------------------

def run_benchmark(warmup=25, rep=100, check_correctness=True,
                  dtypes=_BENCH_DTYPES):
    _assert_benchmark_shapes()
    rows = []
    for dtype in dtypes:
        for M, N, K in BENCHMARK_SHAPES:
            a, b     = _make_inputs(M, N, K, dtype=dtype)
            accuracy = _measure_accuracy(a, b)
            if check_correctness and not accuracy["allclose"]:
                ref = torch.matmul(a, b)
                torch.testing.assert_close(matmul(a, b), ref, **_TOLERANCES[dtype])

            torch_ms  = triton.testing.do_bench(lambda: torch.matmul(a, b),
                                                warmup=warmup, rep=rep)
            gluon_ms  = triton.testing.do_bench(lambda: matmul(a, b),
                                                warmup=warmup, rep=rep)
            rows.append([
                _dtype_name(dtype),
                _shape_name(M, N, K),
                f"{torch_ms:.4f}",
                f"{gluon_ms:.4f}",
                f"{_tflops(M, N, K, torch_ms):.2f}",
                f"{_tflops(M, N, K, gluon_ms):.2f}",
                f"{torch_ms / gluon_ms:.3f}",
                f"{accuracy['max_abs']:.6g}",
                accuracy["allclose"],
            ])
    _print_markdown_table(
        ["dtype", "shape", "torch_ms", "gluon_ms",
         "torch_tflops", "gluon_tflops", "speedup", "max_abs", "allclose"],
        rows,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true",
                        help="benchmark square matmul shapes from 256 to 4096")
    parser.add_argument("--warmup",  type=int, default=25)
    parser.add_argument("--rep",     type=int, default=100)
    parser.add_argument("--no-check", action="store_true",
                        help="skip correctness check during benchmark")
    parser.add_argument("--dtype",
                        choices=["fp16", "bf16", "fp32", "all"], default="all",
                        help="dtype(s) to test (default: all)")
    args = parser.parse_args()

    dtype_map = {
        "fp16": [torch.float16],
        "bf16": [torch.bfloat16],
        "fp32": [torch.float32],
        "all":  _BENCH_DTYPES,
    }
    dtypes = dtype_map[args.dtype]

    if args.benchmark:
        run_benchmark(warmup=args.warmup, rep=args.rep,
                      check_correctness=not args.no_check, dtypes=dtypes)
    else:
        run_accuracy_cases(dtypes=dtypes)
