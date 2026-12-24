"""Hardware microarchitecture probe for adaptive GPU quantum chemistry routing.

Executes a ~10 ms DGEMM/SGEMM micro-benchmark on the active CUDA device to
measure the empirical FP64-to-FP32 throughput ratio and physical VRAM capacity,
and provides an isolated dual-subprocess Ozaki-I/II gain verifier so global
cuBLAS FP64 emulation is only activated when it delivers a verified empirical
speedup (>= 1.15x) on the active CUDA/cuBLAS runtime (preventing cuBLAS 13.1
Ozaki-I ADP medium-matrix slowdowns while automatically activating CUDA 13.4+
Ozaki-II CRT tensor-core acceleration).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class HardwareProfile:
    """Measured GPU microarchitecture and memory capabilities."""

    gpu_name: str
    compute_cap: float
    total_vram_gb: float
    free_vram_gb: float
    fp32_tflops: float
    fp64_tflops: float
    fp64_to_fp32_ratio: float
    enable_ozaki_ii: bool
    probe_wall_ms: float
    is_mock: bool = False
    low_native_fp64: Optional[bool] = None
    ozaki_emulated_tflops: Optional[float] = None
    ozaki_gain_ratio: Optional[float] = None

    @property
    def prefers_fp32_mixed_kernels(self) -> bool:
        """True on 1:32 / 1:64 consumer & inference GPUs regardless of cuBLAS Ozaki state."""
        if self.low_native_fp64 is not None:
            return bool(self.low_native_fp64)
        return bool(self.fp64_to_fp32_ratio < 0.15)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _mock_profile(
    gpu_name: str = "NVIDIA L4 (mock)",
    compute_cap: float = 8.9,
    total_vram_gb: float = 22.49,
    free_vram_gb: float = 21.80,
    fp32_tflops: float = 30.3,
    fp64_tflops: float = 0.47,
    ozaki_ratio_threshold: float = 0.15,
    enable_ozaki_ii: Optional[bool] = None,
    ozaki_emulated_tflops: Optional[float] = None,
    ozaki_gain_ratio: Optional[float] = None,
) -> HardwareProfile:
    ratio = fp64_tflops / max(fp32_tflops, 1e-9)
    low_fp64 = bool(ratio < ozaki_ratio_threshold)
    eff_ozaki = low_fp64 if enable_ozaki_ii is None else bool(enable_ozaki_ii)
    return HardwareProfile(
        gpu_name=gpu_name,
        compute_cap=compute_cap,
        total_vram_gb=total_vram_gb,
        free_vram_gb=free_vram_gb,
        fp32_tflops=fp32_tflops,
        fp64_tflops=fp64_tflops,
        fp64_to_fp32_ratio=round(ratio, 4),
        enable_ozaki_ii=eff_ozaki,
        probe_wall_ms=0.0,
        is_mock=True,
        low_native_fp64=low_fp64,
        ozaki_emulated_tflops=ozaki_emulated_tflops,
        ozaki_gain_ratio=ozaki_gain_ratio,
    )


def probe_gpu_hardware(
    matrix_dim: int = 1024,
    warmup_iters: int = 2,
    bench_iters: int = 5,
    ozaki_ratio_threshold: float = 0.15,
    mock_spec: Optional[Dict[str, Any]] = None,
) -> HardwareProfile:
    """Probe the active CUDA GPU via a lightweight DGEMM/SGEMM micro-benchmark.

    Args:
        matrix_dim: Square matrix dimension N for N x N GEMM micro-probe.
            N=1024 completes in ~5-15 ms on modern GPUs.
        warmup_iters: Warmup GEMM iterations before timing.
        bench_iters: Timed GEMM iterations per precision.
        ozaki_ratio_threshold: Identify 1:64 / 1:32 GPUs when FP64/FP32 ratio is
            below this threshold (1:2 datacenter GPUs yield ~0.40-0.55; 1:64 GPUs
            yield ~0.015-0.035).
        mock_spec: Optional dictionary of mock hardware attributes for CPU-only
            unit testing without a CUDA device.

    Returns:
        HardwareProfile with measured throughput ratio, VRAM, and Ozaki-II flag.
    """
    if mock_spec is not None:
        return _mock_profile(
            ozaki_ratio_threshold=ozaki_ratio_threshold,
            **mock_spec,
        )

    t0 = time.perf_counter()
    import cupy as cp  # Imported lazily so CPU-only tests do not require CuPy.

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    raw_name = props.get("name", b"Unknown GPU")
    gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
    compute_cap = float(f"{props['major']}.{props['minor']}")
    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    free_vram_gb = free_bytes / (1024.0 ** 3)
    total_vram_gb = total_bytes / (1024.0 ** 3)

    flops_per_gemm = 2.0 * (matrix_dim ** 3)

    # CRITICAL: Use deterministic non-degenerate Gaussian operands with full 23-bit / 52-bit
    # random mantissas rather than cp.ones()! Degenerate all-ones matrices have zero mantissa
    # bits, causing cuBLAS 13.1 Ozaki-I Dynamic Mantissa Control (ADP) to execute only 1 INT8
    # slice (~2.2 TFLOPS / 5.3x illusory speedup) instead of the 7-8 slices (~0.41 TFLOPS / 1.00x)
    # required on real quantum chemistry density and integral tensors.
    rng = cp.random.RandomState(42)
    a32 = rng.standard_normal((matrix_dim, matrix_dim)).astype(cp.float32)
    b32 = rng.standard_normal((matrix_dim, matrix_dim)).astype(cp.float32)
    for _ in range(warmup_iters):
        _ = a32 @ b32
    cp.cuda.Stream.null.synchronize()

    t_s0 = time.perf_counter()
    for _ in range(bench_iters):
        _ = a32 @ b32
    cp.cuda.Stream.null.synchronize()
    dt_fp32 = max(time.perf_counter() - t_s0, 1e-9)
    fp32_tflops = (flops_per_gemm * bench_iters) / (dt_fp32 * 1e12)

    del a32, b32

    rng64 = cp.random.RandomState(42)
    a64 = rng64.standard_normal((matrix_dim, matrix_dim)).astype(cp.float64)
    b64 = rng64.standard_normal((matrix_dim, matrix_dim)).astype(cp.float64)
    for _ in range(warmup_iters):
        _ = a64 @ b64
    cp.cuda.Stream.null.synchronize()

    t_d0 = time.perf_counter()
    for _ in range(bench_iters):
        _ = a64 @ b64
    cp.cuda.Stream.null.synchronize()
    dt_fp64 = max(time.perf_counter() - t_d0, 1e-9)
    fp64_tflops = (flops_per_gemm * bench_iters) / (dt_fp64 * 1e12)

    del a64, b64, rng, rng64
    cp.get_default_memory_pool().free_all_blocks()

    ratio = fp64_tflops / max(fp32_tflops, 1e-9)
    low_fp64 = bool(ratio < ozaki_ratio_threshold)
    probe_wall_ms = (time.perf_counter() - t0) * 1000.0

    return HardwareProfile(
        gpu_name=gpu_name,
        compute_cap=compute_cap,
        total_vram_gb=round(total_vram_gb, 3),
        free_vram_gb=round(free_vram_gb, 3),
        fp32_tflops=round(fp32_tflops, 3),
        fp64_tflops=round(fp64_tflops, 3),
        fp64_to_fp32_ratio=round(ratio, 4),
        enable_ozaki_ii=low_fp64,
        probe_wall_ms=round(probe_wall_ms, 2),
        is_mock=False,
        low_native_fp64=low_fp64,
    )


def evaluate_ozaki_gain_decision(
    native_profile: HardwareProfile,
    emulated_fp64_tflops: Optional[float],
    min_gain_ratio: float = 1.15,
    extra_probe_ms: float = 0.0,
) -> HardwareProfile:
    """Apply the empirical Ozaki-I/II speedup gate to a native HardwareProfile.

    Enables global cuBLAS FP64 emulation (``enable_ozaki_ii = True``) ONLY when:
      1. The GPU has low native FP64 throughput (``prefers_fp32_mixed_kernels``), AND
      2. Emulated cuBLAS DGEMM achieves at least ``min_gain_ratio`` (default 1.15x)
         higher throughput than native FP64 DGEMM at representative QC dimensions.

    Even when ``enable_ozaki_ii`` is gated to ``False`` (e.g., an L4 on cuBLAS 13.1
    where Ozaki-I yields ~1.00x at N=1536 and degrades medium-matrix DF-JK to ~0.60x-0.77x),
    ``low_native_fp64`` remains ``True`` so custom FP32/FP64 mixed-precision kernels
    (JoltQC 4-center Direct-JK and ``SparseMixedXCGradContext``) remain active.
    """
    low_fp64 = native_profile.prefers_fp32_mixed_kernels
    if not low_fp64 or emulated_fp64_tflops is None or emulated_fp64_tflops <= 0.0:
        return HardwareProfile(
            gpu_name=native_profile.gpu_name,
            compute_cap=native_profile.compute_cap,
            total_vram_gb=native_profile.total_vram_gb,
            free_vram_gb=native_profile.free_vram_gb,
            fp32_tflops=native_profile.fp32_tflops,
            fp64_tflops=native_profile.fp64_tflops,
            fp64_to_fp32_ratio=native_profile.fp64_to_fp32_ratio,
            enable_ozaki_ii=False,
            probe_wall_ms=round(native_profile.probe_wall_ms + extra_probe_ms, 2),
            is_mock=native_profile.is_mock,
            low_native_fp64=low_fp64,
            ozaki_emulated_tflops=emulated_fp64_tflops,
            ozaki_gain_ratio=(
                round(emulated_fp64_tflops / max(native_profile.fp64_tflops, 1e-9), 4)
                if emulated_fp64_tflops is not None
                else None
            ),
        )

    gain = emulated_fp64_tflops / max(native_profile.fp64_tflops, 1e-9)
    use_ozaki = bool(gain >= float(min_gain_ratio))
    return HardwareProfile(
        gpu_name=native_profile.gpu_name,
        compute_cap=native_profile.compute_cap,
        total_vram_gb=native_profile.total_vram_gb,
        free_vram_gb=native_profile.free_vram_gb,
        fp32_tflops=native_profile.fp32_tflops,
        fp64_tflops=native_profile.fp64_tflops,
        fp64_to_fp32_ratio=native_profile.fp64_to_fp32_ratio,
        enable_ozaki_ii=use_ozaki,
        probe_wall_ms=round(native_profile.probe_wall_ms + extra_probe_ms, 2),
        is_mock=native_profile.is_mock,
        low_native_fp64=low_fp64,
        ozaki_emulated_tflops=round(float(emulated_fp64_tflops), 3),
        ozaki_gain_ratio=round(float(gain), 4),
    )


def probe_gpu_hardware_with_ozaki_gate(
    project_root: Optional[str] = None,
    matrix_dim: int = 1536,
    min_gain_ratio: float = 1.15,
    ozaki_ratio_threshold: float = 0.15,
    mock_spec: Optional[Dict[str, Any]] = None,
) -> HardwareProfile:
    """Run isolated dual-subprocess native vs cuBLAS-emulated DGEMM probes before CuPy init.

    Must be called BEFORE ``import cupy`` in the parent process if the caller wants
    ``os.environ['CUBLAS_EMULATE_DOUBLE_PRECISION']`` configured according to the
    returned ``HardwareProfile.enable_ozaki_ii``.
    """
    if mock_spec is not None:
        emu_tflops = mock_spec.pop("ozaki_emulated_tflops", None)
        nat = _mock_profile(ozaki_ratio_threshold=ozaki_ratio_threshold, **mock_spec)
        if emu_tflops is not None:
            return evaluate_ozaki_gain_decision(nat, float(emu_tflops), min_gain_ratio=min_gain_ratio)
        return nat

    root_path = project_root or os.getcwd()
    probe_snippet = (
        f"import json, sys; sys.path.insert(0, {str(root_path)!r}); "
        "from src.solver.hardware_probe import probe_gpu_hardware; "
        f"print(json.dumps(probe_gpu_hardware(matrix_dim={int(matrix_dim)}, "
        f"ozaki_ratio_threshold={float(ozaki_ratio_threshold)}).to_dict()))"
    )

    # Subprocess 1: Pure native FP64 DGEMM + FP32 SGEMM probe (no cuBLAS emulation flags)
    nat_env = os.environ.copy()
    nat_env.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
    nat_env.pop("CUBLAS_EMULATION_STRATEGY", None)
    nat_out = subprocess.check_output(
        [sys.executable, "-c", probe_snippet],
        env=nat_env,
        text=True,
        timeout=60,
    ).strip().splitlines()[-1]
    nat_prof = HardwareProfile(**json.loads(nat_out))

    if not nat_prof.prefers_fp32_mixed_kernels:
        return evaluate_ozaki_gain_decision(nat_prof, None, min_gain_ratio=min_gain_ratio)

    # Subprocess 2: Emulated cuBLAS FP64 DGEMM probe at identical matrix_dim
    t_e0 = time.perf_counter()
    emu_env = nat_env.copy()
    emu_env["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
    emu_env["CUBLAS_EMULATION_STRATEGY"] = "eager"
    try:
        emu_out = subprocess.check_output(
            [sys.executable, "-c", probe_snippet],
            env=emu_env,
            text=True,
            timeout=60,
        ).strip().splitlines()[-1]
        emu_dict = json.loads(emu_out)
        emu_tflops = float(emu_dict["fp64_tflops"])
    except Exception:
        emu_tflops = None
    extra_ms = (time.perf_counter() - t_e0) * 1000.0

    return evaluate_ozaki_gain_decision(
        nat_prof,
        emulated_fp64_tflops=emu_tflops,
        min_gain_ratio=min_gain_ratio,
        extra_probe_ms=extra_ms,
    )

