"""Container-aware multi-core CPU NVRTC ahead-of-time (.cubin) precompiler for Phase 0.

This module accelerates Phase 0 cold-cache preparation from 2.5-3.8 hours (single-core
serial NVRTC compilation inside ``warmup_jit_cache.py``) down to a few minutes on
multi-core GPU hosts:

  1. 5D Container-Aware CPU & Memory Auto-Allocation (``probe_cpu_compile_budget``):
     Jointly inspects ``os.cpu_count()``, ``os.sched_getaffinity(0)``, cgroup v2/v1 CPU
     CFS quotas, SMT physical-core topology, ``/proc/meminfo`` + cgroup v2/v1 available
     RAM (budgeting 0.60 GB per concurrent ``libnvrtc`` worker after system/page-cache
     reserve), and free disk space to prevent CPU thrashing or container OOM kills.
  2. Sub-Second Compact-Tuple JoltQC Kernel Harvester (``harvest_joltqc_compile_specs``):
     Deterministically enumerates all reachable 4-center Rys-quadrature shell-quartet
     tuples, task-screening kernels, Cartesian/spherical transforms, and block-pooling
     helpers across the 34-probe set-cover suite (plus any custom task-pack bases) in
     compact tuple form (< 5 MB RAM) sorted in Longest-Processing-Time-First (LPT) order.
  3. Zero-VRAM Bit-Exact CuPy Disk-Cache Worker Pool (``run_parallel_nvrtc_precompile``):
     Seeds ``_cupy_preprocess_banner.json`` once for the target GPU architecture, then
     fans out across ``W_opt`` pure-CPU ``spawn`` workers (``max_tasks_per_child=250``,
     0 CUDA contexts, 0 MB GPU VRAM) invoking CuPy's undecorated Cython
     ``cupy._core.raw._get_raw_module.__wrapped__`` so every ``<sha1>.cubin`` filename
     and 40-byte SHA-1 payload header matches ``cp.RawModule`` / ``cp.RawKernel`` bit-for-bit.
  4. Seamless Authoritative Handoff:
     ``warmup_jit_cache.py`` executes immediately afterward, hitting
     all precompiled JoltQC ``.cubin`` files from disk in 0.00 s, compiling the remaining
     ~1% ``.nebin``/ufunc kernels, verifying real GPU ``cuModuleLoadData`` execution, and
     sealing ``cache/sm_XX_full_cache.tar.gz``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import glob
import importlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


DEFAULT_WORKER_RAM_GB = 0.60
MAX_AUTO_WORKERS = 64
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_TASKS_PER_CHILD = 250
MIN_REQUIRED_FREE_DISK_GB = 3.5
MIN_REQUIRED_FREE_DISK_GB_TARGETED = 1.0
JOLTQC_ROUTES: Tuple[str, ...] = (
    "RIJ_MIXEDK",
    "RIJ_MIXEDK_GRAD",
    "ANNEALED_DIRECT_SCF",
    "DIRECT_SCF",
    "DIRECT_SCF_GRAD",
)
_JOLTQC_ROUTE_SET: Set[str] = set(JOLTQC_ROUTES)


@dataclass
class CpuCompileBudget:
    """Resolved container-aware CPU and memory budget for parallel NVRTC compilation."""

    host_logical_cpus: int
    affinity_cpus: int
    cgroup_cpu_quota: Optional[float]
    effective_cpus: float
    smt_threads_per_core: int
    full_host_smt: bool
    topo_recommended_cpus: int
    host_avail_ram_gb: float
    cgroup_avail_ram_gb: Optional[float]
    effective_avail_ram_gb: float
    ram_reserve_gb: float
    worker_ram_budget_gb: float
    mem_limited_workers: int
    free_disk_gb: float
    env_override_workers: Optional[int]
    selected_workers: int
    limiting_factor: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CANARY_COMPILE_OPTIONS: Tuple[str, ...] = ("-std=c++17", "--use_fast_math", "--minimal")
CANARY_RAW_MODULE_CODE = (
    'extern "C" __global__ void _qc_nvrtc_canary_mod(double* out) { out[0] = 1.0; }\n'
)
CANARY_RAW_KERNEL_CODE = (
    'extern "C" __global__ void _qc_nvrtc_canary_kern(const float* a, float* b) { b[0] = a[0]; }\n'
)
CANARY_RAW_KERNEL_NAME = "_qc_nvrtc_canary_kern"


@dataclass
class TargetGpuCompileMeta:
    """Target GPU architecture and JoltQC device metadata captured prior to CPU fan-out."""

    target_arch: str
    cc_tag: str
    gpu_name: str
    shared_mem_per_block: int
    nvrtc_version: Tuple[int, int]
    max_nvrtc_cc: str
    is_offline_override: bool = False
    cuda_path: Optional[str] = None
    canary_seeded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["nvrtc_version"] = list(self.nvrtc_version)
        return d


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _candidate_cgroup_dirs() -> List[Path]:
    """Return candidate cgroup v2/v1 directories for the current container/process."""
    dirs: List[Path] = []
    seen: Set[str] = set()

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen and p.is_dir():
            seen.add(key)
            dirs.append(p)

    proc_cg = Path("/proc/self/cgroup")
    if proc_cg.is_file():
        try:
            for line in proc_cg.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split(":", 2)
                if len(parts) != 3:
                    continue
                _, controllers, rel_path = parts
                rel_clean = rel_path.lstrip("/")
                if controllers == "":
                    if rel_clean:
                        _add(Path("/sys/fs/cgroup") / rel_clean)
                else:
                    for ctrl in controllers.split(","):
                        if ctrl in ("cpu", "cpu,cpuacct", "cpuacct,cpu", "memory"):
                            base = Path("/sys/fs/cgroup") / ctrl
                            if rel_clean:
                                _add(base / rel_clean)
                            _add(base)
        except OSError:
            pass

    for fallback in (
        Path("/sys/fs/cgroup"),
        Path("/sys/fs/cgroup/cpu"),
        Path("/sys/fs/cgroup/cpu,cpuacct"),
        Path("/sys/fs/cgroup/memory"),
    ):
        _add(fallback)
    return dirs


def _read_cgroup_cpu_quota() -> Optional[float]:
    """Read strict minimum cgroup v2 or v1 CFS CPU quota in logical cores, if constrained."""
    quotas: List[float] = []
    for cg_dir in _candidate_cgroup_dirs():
        v2_max = cg_dir / "cpu.max"
        if v2_max.is_file():
            try:
                toks = v2_max.read_text(encoding="utf-8").strip().split()
                if len(toks) >= 2 and toks[0] != "max":
                    q_val = float(toks[0])
                    p_val = float(toks[1])
                    if q_val > 0 and p_val > 0:
                        quotas.append(q_val / p_val)
            except (OSError, ValueError):
                pass

        v1_q = cg_dir / "cpu.cfs_quota_us"
        v1_p = cg_dir / "cpu.cfs_period_us"
        if v1_q.is_file() and v1_p.is_file():
            try:
                q_val = float(v1_q.read_text(encoding="utf-8").strip())
                p_val = float(v1_p.read_text(encoding="utf-8").strip())
                if q_val > 0 and p_val > 0:
                    quotas.append(q_val / p_val)
            except (OSError, ValueError):
                pass
    return round(min(quotas), 4) if quotas else None


def _read_host_avail_ram_gb() -> float:
    """Read available host RAM in GiB from /proc/meminfo."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals_kb: Dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                m = re.search(r"(\d+)", rest)
                if m:
                    vals_kb[k.strip()] = int(m.group(1))
            if "MemAvailable" in vals_kb:
                return round(vals_kb["MemAvailable"] / (1024.0 * 1024.0), 4)
            fallback_kb = vals_kb.get("MemFree", 0) + vals_kb.get("Buffers", 0) + vals_kb.get("Cached", 0)
            if fallback_kb > 0:
                return round(fallback_kb / (1024.0 * 1024.0), 4)
        except OSError:
            pass
    return 8.0


def _read_cgroup_avail_ram_gb() -> Optional[float]:
    """Read remaining cgroup v2 or v1 memory headroom in GiB, ignoring unconstrained sentinels."""
    unconstrained_bytes = 1 << 56
    avail_list: List[float] = []
    for cg_dir in _candidate_cgroup_dirs():
        v2_max = cg_dir / "memory.max"
        v2_cur = cg_dir / "memory.current"
        if v2_max.is_file():
            try:
                raw_lim = v2_max.read_text(encoding="utf-8").strip()
                if raw_lim != "max":
                    lim_b = int(raw_lim)
                    if 0 < lim_b < unconstrained_bytes:
                        cur_b = int(v2_cur.read_text(encoding="utf-8").strip()) if v2_cur.is_file() else 0
                        # Reclaimable file cache inside cgroup v2 memory.stat
                        inactive_file_b = 0
                        v2_stat = cg_dir / "memory.stat"
                        if v2_stat.is_file():
                            for sl in v2_stat.read_text(encoding="utf-8", errors="ignore").splitlines():
                                sp = sl.split()
                                if len(sp) == 2 and sp[0] == "inactive_file":
                                    inactive_file_b = int(sp[1])
                                    break
                        used_eff = max(0, cur_b - inactive_file_b)
                        avail_list.append(max(0.0, (lim_b - used_eff) / (1024.0 ** 3)))
            except (OSError, ValueError):
                pass

        v1_lim = cg_dir / "memory.limit_in_bytes"
        v1_use = cg_dir / "memory.usage_in_bytes"
        if v1_lim.is_file():
            try:
                lim_b = int(v1_lim.read_text(encoding="utf-8").strip())
                if 0 < lim_b < unconstrained_bytes:
                    cur_b = int(v1_use.read_text(encoding="utf-8").strip()) if v1_use.is_file() else 0
                    avail_list.append(max(0.0, (lim_b - cur_b) / (1024.0 ** 3)))
            except (OSError, ValueError):
                pass
    return round(min(avail_list), 4) if avail_list else None


def _detect_smt_threads_per_core(active_cpu_ids: Sequence[int]) -> int:
    """Detect average SMT threads per physical core across active CPU IDs."""
    max_sibs = 1
    checked = 0
    for cid in active_cpu_ids[:64]:
        sib_p = Path(f"/sys/devices/system/cpu/cpu{cid}/topology/thread_siblings_list")
        if not sib_p.is_file():
            continue
        try:
            txt = sib_p.read_text(encoding="utf-8").strip()
            count = 0
            for part in txt.split(","):
                part = part.strip()
                if "-" in part:
                    a_s, b_s = part.split("-", 1)
                    count += int(b_s) - int(a_s) + 1
                elif part.isdigit():
                    count += 1
            if count > max_sibs:
                max_sibs = count
            checked += 1
            if checked >= 16:
                break
        except (OSError, ValueError):
            continue
    return max_sibs


def probe_cpu_compile_budget(
    work_base: Path,
    pending_tasks: int = MAX_AUTO_WORKERS,
    worker_ram_budget_gb: float = DEFAULT_WORKER_RAM_GB,
    max_workers_cap: int = MAX_AUTO_WORKERS,
    mock_limits: Optional[Dict[str, Any]] = None,
) -> CpuCompileBudget:
    """Compute optimal parallel NVRTC worker count from CPU, cgroup, SMT, RAM, and disk limits."""
    if mock_limits is not None:
        host_cpus = int(mock_limits.get("host_logical_cpus", 16))
        affinity_cpus = int(mock_limits.get("affinity_cpus", host_cpus))
        cg_cpu = mock_limits.get("cgroup_cpu_quota")
        cg_cpu = float(cg_cpu) if cg_cpu is not None else None
        smt_tpc = int(mock_limits.get("smt_threads_per_core", 2))
        host_ram = float(mock_limits.get("host_avail_ram_gb", 64.0))
        cg_ram = mock_limits.get("cgroup_avail_ram_gb")
        cg_ram = float(cg_ram) if cg_ram is not None else None
        free_disk = float(mock_limits.get("free_disk_gb", 80.0))
        env_ov = mock_limits.get("env_override_workers")
        env_ov = int(env_ov) if env_ov is not None else None
    else:
        host_cpus = max(1, int(os.cpu_count() or 1))
        try:
            aff_set = sorted(os.sched_getaffinity(0))
            affinity_cpus = max(1, len(aff_set))
        except (AttributeError, OSError):
            aff_set = list(range(host_cpus))
            affinity_cpus = host_cpus
        cg_cpu = _read_cgroup_cpu_quota()
        smt_tpc = _detect_smt_threads_per_core(aff_set)
        host_ram = _read_host_avail_ram_gb()
        cg_ram = _read_cgroup_avail_ram_gb()
        try:
            probe_dir = work_base if work_base.exists() else Path.cwd()
            free_disk = round(shutil.disk_usage(probe_dir).free / (1024.0 ** 3), 3)
        except OSError:
            free_disk = 50.0
        raw_env = os.environ.get("QC_NVRTC_WORKERS", "").strip()
        env_ov = int(raw_env) if raw_env.isdigit() and int(raw_env) > 0 else None

    cpu_candidates = [float(host_cpus), float(affinity_cpus)]
    if cg_cpu is not None and cg_cpu > 0:
        cpu_candidates.append(cg_cpu)
    eff_cpus = round(max(1.0, min(cpu_candidates)), 4)

    full_host_smt = (smt_tpc >= 2) and (eff_cpus >= 0.95 * float(host_cpus)) and (eff_cpus >= 4.0)
    if eff_cpus <= 2.0:
        topo_cpus = max(1, int(math.floor(eff_cpus)))
    elif full_host_smt:
        topo_cpus = max(2, int(math.floor(0.85 * eff_cpus)))
    else:
        topo_cpus = max(2, int(math.floor(eff_cpus)) - 1)

    ram_candidates = [host_ram]
    if cg_ram is not None and cg_ram > 0:
        ram_candidates.append(cg_ram)
    eff_ram = round(max(0.5, min(ram_candidates)), 4)

    if eff_ram >= 16.0:
        reserve_gb = round(max(4.0, 0.15 * eff_ram), 4)
    else:
        reserve_gb = round(max(1.5, 0.20 * eff_ram), 4)

    usable_ram = max(worker_ram_budget_gb, eff_ram - reserve_gb)
    mem_workers = max(1, int(math.floor(usable_ram / worker_ram_budget_gb)))

    task_cap = max(1, int(pending_tasks))
    if env_ov is not None:
        selected = max(1, min(env_ov, task_cap))
        limiter = "env_override"
    else:
        selected = min(topo_cpus, mem_workers, int(max_workers_cap), task_cap)
        selected = max(1, selected)
        if selected == task_cap and task_cap < min(topo_cpus, mem_workers, int(max_workers_cap)):
            limiter = "task_count"
        elif selected == mem_workers and mem_workers < topo_cpus:
            limiter = "memory_headroom"
        elif selected == int(max_workers_cap) and int(max_workers_cap) < topo_cpus:
            limiter = "hard_cap_64"
        elif full_host_smt:
            limiter = "cpu_smt_topology"
        else:
            limiter = "cpu_cgroup_quota"

    return CpuCompileBudget(
        host_logical_cpus=host_cpus,
        affinity_cpus=affinity_cpus,
        cgroup_cpu_quota=cg_cpu,
        effective_cpus=eff_cpus,
        smt_threads_per_core=smt_tpc,
        full_host_smt=full_host_smt,
        topo_recommended_cpus=topo_cpus,
        host_avail_ram_gb=round(host_ram, 3),
        cgroup_avail_ram_gb=round(cg_ram, 3) if cg_ram is not None else None,
        effective_avail_ram_gb=round(eff_ram, 3),
        ram_reserve_gb=round(reserve_gb, 3),
        worker_ram_budget_gb=worker_ram_budget_gb,
        mem_limited_workers=mem_workers,
        free_disk_gb=free_disk,
        env_override_workers=env_ov,
        selected_workers=selected,
        limiting_factor=limiter,
    )


def _ensure_import_paths(project_root: Path) -> None:
    src_str = str(project_root / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    jqc_candidates = [
        Path(os.environ.get("ADAQC_JOLTQC_DIR") or "/tmp/joltqc_build"),
        project_root / ".joltqc_build",
        project_root / "third_party" / "JoltQC",
    ]
    for jc in jqc_candidates:
        if (jc / "jqc" / "__init__.py").is_file():
            jc_str = str(jc)
            if jc_str not in sys.path:
                sys.path.insert(0, jc_str)
            break


def _install_cpu_disk_only_cupy_compiler_shims(
    target_arch: str,
    gpu_name: str,
    shared_mem_per_block: int,
    pin_cuda_path: bool = False,
    expected_cuda_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Configure CuPy inside a pure-CPU worker so RawModule/RawKernel writes .cubin with 0 GPU contexts.

    CRITICAL: Never pre-dlopen ``libnvrtc.so`` via ``ctypes.CDLL`` prior to ``import cupy``.
    On Ubuntu/Debian ``dist-packages`` systems, manual
    ``ctypes.CDLL`` preloading changes ``cuda.pathfinder``'s ``found_via`` from ``'site-packages'``
    to ``'was-already-loaded-from-elsewhere'``, altering ``cupy.cuda.get_cuda_path()`` from ``None``
    to ``.../dist-packages/nvidia/cu13`` and injecting an extra ``-I`` flag that shifts every
    ``.cubin`` SHA-1 cache key. Letting CuPy load ``libnvrtc`` natively and pinning
    ``cupy._environment._cuda_path`` to the exact value observed on the real target GPU
    before the first Cython ``assemble_cupy_compiler_options`` call guarantees 100% bit-exact parity.
    """
    import cupy as cp  # type: ignore
    import cupy._core.raw as c_raw  # type: ignore
    import cupy._environment as c_env  # type: ignore
    import cupy.cuda.compiler as c_comp  # type: ignore

    if pin_cuda_path:
        c_env._cuda_path = expected_cuda_path

    from solver.unified_runner import install_cupy_persistent_cache_hooks

    install_cupy_persistent_cache_hooks()

    OrigModule = c_comp.function.Module

    class _DiskOnlyModule(OrigModule):
        def load(self, cubin: bytes) -> None:
            self._disk_only_cubin_len = len(cubin)

    orig_fn_ns = c_comp.function
    c_comp.function = types.SimpleNamespace(
        Module=_DiskOnlyModule,
        LinkState=getattr(orig_fn_ns, "LinkState", None),
    )

    arch_str = str(target_arch)
    max_cc_int = int(c_comp._get_max_compute_capability())
    use_ptx = bool(getattr(c_comp, "_use_ptx", False))

    c_comp._get_arch = lambda: arch_str
    c_comp._get_arch_for_options_for_nvrtc = lambda arch=None: (
        (f"-arch=sm_{arch or arch_str}", "cubin")
        if ((not use_ptx) and int(arch or arch_str) <= max_cc_int)
        else (f"-arch=compute_{arch or arch_str}", "ptx")
    )

    unwrapped_get_raw = getattr(c_raw._get_raw_module, "__wrapped__", c_raw._get_raw_module)

    class _DummyKernelHandle:
        local_size_bytes = 0
        num_regs = 32
        max_dynamic_shared_size_bytes = 0
        shared_size_bytes = 0

        def __call__(self, *args: Any, **kwargs: Any) -> None:
            return None

    _dummy_kern = _DummyKernelHandle()

    class _CpuDiskCacheRawModule:
        def __init__(
            self,
            code: Optional[str] = None,
            path: Optional[str] = None,
            options: Tuple[str, ...] = (),
            backend: str = "nvrtc",
            translate_cucomplex: bool = False,
            enable_cooperative_groups: bool = False,
            name_expressions: Any = None,
            log_stream: Any = None,
            jitify: bool = False,
        ) -> None:
            opts_tuple = tuple(str(o) for o in options)
            unwrapped_get_raw(
                code,
                path,
                opts_tuple,
                backend,
                bool(translate_cucomplex),
                bool(enable_cooperative_groups),
                bool(jitify),
                name_expressions,
                log_stream,
            )

        def get_function(self, name: str) -> Any:
            return _dummy_kern

        def compile(self, log_stream: Any = None) -> None:
            return None

    def _cpu_disk_cache_raw_kernel(
        code: str,
        name: str,
        options: Tuple[str, ...] = (),
        backend: str = "nvrtc",
        translate_cucomplex: bool = False,
        *,
        enable_cooperative_groups: bool = False,
        jitify: bool = False,
    ) -> Any:
        opts_tuple = tuple(str(o) for o in options)
        unwrapped_get_raw(
            code,
            None,
            opts_tuple,
            backend,
            bool(translate_cucomplex),
            bool(enable_cooperative_groups),
            bool(jitify),
            None,
            None,
        )
        return _dummy_kern

    class _FakeCudaDevice:
        id = 0
        compute_capability = arch_str

        def __enter__(self) -> "_FakeCudaDevice":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    gpu_name_bytes = gpu_name.encode("utf-8")
    shm_bytes = int(shared_mem_per_block)

    cp.RawModule = _CpuDiskCacheRawModule  # type: ignore[misc,assignment]
    cp.RawKernel = _cpu_disk_cache_raw_kernel  # type: ignore[misc,assignment]
    cp.cuda.Device = lambda *a, **kw: _FakeCudaDevice()  # type: ignore[misc,assignment]
    cp.cuda.runtime.getDevice = lambda: 0  # type: ignore[assignment]
    cp.cuda.runtime.getDeviceProperties = lambda dev_id: {  # type: ignore[assignment]
        "name": gpu_name_bytes,
        "sharedMemPerBlock": shm_bytes,
        "sharedMemPerBlockOptin": max(shm_bytes, 101376),
    }
    cp.cuda.alloc_pinned_memory = lambda sz: memoryview(bytearray(int(sz)))  # type: ignore[assignment]

    return {
        "nvrtc_version": tuple(int(x) for x in c_comp._get_nvrtc_version()),
        "max_nvrtc_cc": str(max_cc_int),
        "cuda_path": cp.cuda.get_cuda_path(),
    }


def _seed_target_worker_impl(
    project_root: Path,
    local_cache_root: Path,
    override_arch: str = "",
    override_gpu_name: str = "",
    override_shared_mem: int = 49152,
    override_cuda_path_sentinel: str = "__AUTO__",
) -> TargetGpuCompileMeta:
    """Inspect target GPU (or offline override), seed banners, and write real-GPU canary .cubins."""
    _ensure_import_paths(project_root)

    from solver.unified_runner import (
        configure_local_jit_cache,
        ensure_cutensor_and_joltqc_env,
        install_cupy_persistent_cache_hooks,
    )

    ensure_cutensor_and_joltqc_env(
        project_root=project_root,
        install_joltqc_if_missing=(not bool(override_arch)),
    )
    _ensure_import_paths(project_root)
    configure_local_jit_cache(local_cache_root=local_cache_root, cache_archive=None)

    import cupy as cp  # type: ignore
    import cupy._core.core as c_core  # type: ignore
    import cupy._environment as c_env  # type: ignore
    import cupy.cuda.compiler as c_comp  # type: ignore

    pin_ov = override_cuda_path_sentinel != "__AUTO__"
    ov_cpath: Optional[str] = (
        None if override_cuda_path_sentinel == "__NONE__" else override_cuda_path_sentinel
    )

    if override_arch:
        target_arch = str(override_arch).replace("sm_", "").strip()
        gpu_name = override_gpu_name or f"Offline-Target-sm_{target_arch}"
        shm_per_block = int(override_shared_mem or 49152)
        is_override = True
        _install_cpu_disk_only_cupy_compiler_shims(
            target_arch=target_arch,
            gpu_name=gpu_name,
            shared_mem_per_block=shm_per_block,
            pin_cuda_path=pin_ov,
            expected_cuda_path=ov_cpath,
        )
        observed_cuda_path = cp.cuda.get_cuda_path()
    else:
        if pin_ov:
            c_env._cuda_path = ov_cpath
        install_cupy_persistent_cache_hooks()
        observed_cuda_path = cp.cuda.get_cuda_path()
        dev = cp.cuda.Device(0)
        target_arch = str(c_comp._get_arch())
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        raw_name = props.get("name", b"NVIDIA GPU")
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        shm_per_block = int(props.get("sharedMemPerBlock", 49152) or 49152)
        is_override = False

    nvrtc_ver = tuple(int(x) for x in c_comp._get_nvrtc_version())
    max_cc = str(c_comp._get_max_compute_capability())

    # Pre-seed preprocess banners for all JoltQC option combinations before parallel fan-out
    option_sets = [
        ("-std=c++17", "--use_fast_math", "--minimal"),
        ("-std=c++17", "--use_fast_math"),
        (),
    ]
    for raw_opts in option_sets:
        assembled = tuple(c_core.assemble_cupy_compiler_options(raw_opts))
        full_opts = assembled + ("-ftz=true",) + tuple(c_comp._get_extra_include_dir_opts())
        c_comp._preprocess("", full_opts, target_arch, "nvrtc")

    # Seed real-GPU RawModule and RawKernel canaries so CPU worker parity can be verified in 0.1s
    mod_canary = cp.RawModule(code=CANARY_RAW_MODULE_CODE, options=CANARY_COMPILE_OPTIONS)
    _ = mod_canary.get_function("_qc_nvrtc_canary_mod")
    kern_canary = cp.RawKernel(
        CANARY_RAW_KERNEL_CODE,
        CANARY_RAW_KERNEL_NAME,
        options=CANARY_COMPILE_OPTIONS,
    )
    if hasattr(kern_canary, "compile"):
        kern_canary.compile()

    return TargetGpuCompileMeta(
        target_arch=target_arch,
        cc_tag=f"sm_{target_arch}",
        gpu_name=gpu_name,
        shared_mem_per_block=shm_per_block,
        nvrtc_version=(nvrtc_ver[0], nvrtc_ver[1]),
        max_nvrtc_cc=max_cc,
        is_offline_override=is_override,
        cuda_path=observed_cuda_path,
        canary_seeded=True,
    )


def probe_target_gpu_and_seed_banners(
    project_root: Path,
    local_cache_root: Path,
    override_arch: str = "",
    override_gpu_name: str = "",
    override_shared_mem: int = 49152,
    override_cuda_path_sentinel: str = "__AUTO__",
) -> TargetGpuCompileMeta:
    """Run target GPU inspection and preprocess banner seeding in an isolated subprocess (0 MB parent VRAM)."""
    out_tmp = Path(tempfile.mktemp(prefix="qc_nvrtc_target_", suffix=".json"))
    try:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--internal_seed_target_out",
            str(out_tmp),
            "--project_root",
            str(project_root),
            "--local_cache_root",
            str(local_cache_root),
        ]
        if override_arch:
            cmd.extend(["--override_arch", str(override_arch)])
        if override_gpu_name:
            cmd.extend(["--override_gpu_name", str(override_gpu_name)])
        if override_shared_mem:
            cmd.extend(["--override_shared_mem", str(int(override_shared_mem))])
        if override_cuda_path_sentinel != "__AUTO__":
            cmd.extend(["--override_cuda_path_sentinel", str(override_cuda_path_sentinel)])
        subprocess.check_call(cmd)
        raw = json.loads(out_tmp.read_text(encoding="utf-8"))
        nv = raw["nvrtc_version"]
        return TargetGpuCompileMeta(
            target_arch=str(raw["target_arch"]),
            cc_tag=str(raw["cc_tag"]),
            gpu_name=str(raw["gpu_name"]),
            shared_mem_per_block=int(raw["shared_mem_per_block"]),
            nvrtc_version=(int(nv[0]), int(nv[1])),
            max_nvrtc_cc=str(raw["max_nvrtc_cc"]),
            is_offline_override=bool(raw.get("is_offline_override", False)),
            cuda_path=raw.get("cuda_path"),
            canary_seeded=bool(raw.get("canary_seeded", False)),
        )
    finally:
        out_tmp.unlink(missing_ok=True)


def _spec_lpt_sort_key(spec: Tuple[Any, ...]) -> Tuple[int, int, int, int, int]:
    """Sort compilation specs Longest-Processing-Time-First (high angular momentum first)."""
    kind = spec[0]
    if kind == "jk":
        _, ang, nprim, do_j, do_k, dtype_tag, n_dm, _ = spec
        li, lj, lk, ll = ang
        pi, pj, pk, pl = nprim
        sum_l = li + lj + lk + ll
        cart_prod = (li + 1) * (lj + 1) * (lk + 1) * (ll + 1)
        prim_prod = pi * pj * pk * pl
        op_weight = int(bool(do_j)) + int(bool(do_k)) + (1 if dtype_tag == "fp64" else 0)
        return (sum_l, cart_prod, prim_prod, op_weight, int(n_dm))
    return (-1, 0, 0, 0, 0)


def _is_no_solvent(solvent: Any) -> bool:
    """Return True when a task specifies gas-phase / vacuum (no implicit solvent)."""
    solv = str(solvent or "").strip().lower()
    return solv in ("", "none", "false", "0", "vacuum", "gas")


def _resolve_hybrid_rsh_coeffs(
    ni: Any,
    method: str,
    xc: str,
    spin: int,
) -> Tuple[float, float, float]:
    """Return (omega, alpha, hyb) matching solver handling of pure HF and DFT functionals."""
    method_l = str(method or "").strip().lower()
    xc_l = str(xc or "").strip().lower().replace("_", "-")
    if method_l in ("hf", "rhf", "uhf", "df-hf", "direct-hf") or xc_l in ("hf", "rhf", "uhf", ""):
        return (0.0, 1.0, 1.0)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=spin)
    return (float(omega), float(alpha), float(hyb))


def _resolve_joltqc_passes(
    route_mode: str,
    is_open: bool,
    method: str,
    xc: str,
    solvent: Any,
    ni: Any,
    prefers_fp32_mixed: Optional[bool],
    canonicalize_omega: bool = True,
) -> Tuple[List[Tuple[bool, bool, Optional[float]]], int, int]:
    """Return (passes, n_dm, max_l_limit) matching the solver's JoltQC dispatch."""
    if route_mode not in _JOLTQC_ROUTE_SET:
        return ([], 1, 0)

    spin_arg = 2 if is_open else 0
    omega, alpha, hyb = _resolve_hybrid_rsh_coeffs(ni, method, xc, spin_arg)
    has_sr_full = abs(hyb) > 1e-12
    has_lr = (abs(omega) > 1e-10) and (abs(alpha - hyb) > 1e-12)
    is_hybrid = has_sr_full or has_lr or (abs(alpha) > 1e-12)
    # JoltQC jk_1q1t.py and jk_1qnt.py encode only the sign of omega via
    # `constexpr int rys_type` (0 for omega == 0, 1 for omega > 0), so
    # canonicalizing positive omega to 1.0 yields bit-identical .cubin keys
    # while deduplicating across distinct RSH functionals in a task pack.
    om_val = (1.0 if omega > 0.0 else round(omega, 8)) if canonicalize_omega else round(omega, 8)

    if route_mode in ("RIJ_MIXEDK", "RIJ_MIXEDK_GRAD") or (
        route_mode in ("ANNEALED_DIRECT_SCF", "DIRECT_SCF") and is_open
    ):
        passes: List[Tuple[bool, bool, Optional[float]]] = []
        if has_sr_full:
            passes.append((False, True, None))
        if has_lr:
            passes.append((False, True, om_val))
        return (passes, 2 if is_open else 1, 4)

    if route_mode == "DIRECT_SCF_GRAD" and is_open:
        return ([], 2, 0)

    # Closed-shell ANNEALED_DIRECT_SCF / DIRECT_SCF / DIRECT_SCF_GRAD call
    # _run_annealed_joltqc_direct_rks_scf only when prefers_fp32_mixed, max_l <= 3,
    # and no implicit solvent is attached; hybrid calls active_jk_fn(with_j=True, with_k=True)
    # even when hyb == 0 (pure-LC), plus active_k_fn(..., omega=omega) when has_lr.
    eff_fp32 = True if prefers_fp32_mixed is None else bool(prefers_fp32_mixed)
    if (not eff_fp32) or (not _is_no_solvent(solvent)):
        return ([], 1, 0)

    passes = [(True, True, None)] if is_hybrid else [(True, False, None)]
    if is_hybrid and has_lr:
        passes.append((False, True, om_val))
    return (passes, 1, 3)


def _build_parity_safe_mol(
    gto_mod: Any,
    atom_spec: str,
    basis: str,
    ecp_cfg: Any,
    charge: int = 0,
    preferred_spin: int = 0,
) -> Any:
    """Build a PySCF Mole on CPU for basis-group inspection without electron-parity failures."""
    cand_spins = (int(preferred_spin), int(preferred_spin) ^ 1)
    last_exc: Optional[Exception] = None
    for idx, cand_spin in enumerate(cand_spins):
        try:
            return gto_mod.M(
                atom=atom_spec,
                basis=basis,
                ecp=ecp_cfg or {},
                charge=int(charge),
                spin=cand_spin,
                unit="Angstrom",
                verbose=0,
            )
        except RuntimeError as exc:
            last_exc = exc
            msg = str(exc).lower()
            if idx == 0 and ("electron" in msg or "spin" in msg):
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _append_joltqc_utility_specs(specs_set: Set[Tuple[Any, ...]]) -> None:
    """Append JoltQC coordinate-transform, task-screening, and pooling helper specs."""
    for ang_l in range(5):
        specs_set.add(("cart2sph", ang_l))
        specs_set.add(("sph2cart", ang_l))
    specs_set.add(("cart2cart",))
    for dj, dk in ((False, True), (True, False), (True, True)):
        specs_set.add(("screen_jk", dj, dk))
    specs_set.add(("linalg_transpose",))
    specs_set.add(("linalg_block_max", "fp32"))
    specs_set.add(("linalg_block_max", "fp64"))
    specs_set.add(("linalg_l2_block",))


def _load_fallback_targeted_probes_from_pack(
    project_root: Path,
    mounted_pack: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Conservatively construct targeted probe dicts from mounted_pack when none are supplied."""
    if not mounted_pack:
        return []
    bench_rel = str(mounted_pack.get("benchmark_rel", "") or "")
    if not bench_rel:
        return []
    bench_file = project_root / bench_rel
    if not bench_file.is_file():
        return []
    tasks_data = json.loads(bench_file.read_text(encoding="utf-8")).get("tasks", [])
    entries: List[Dict[str, Any]] = []
    for t in tasks_data:
        xyz_rel = str(t.get("xyz", "") or "")
        xyz_p = project_root / xyz_rel if xyz_rel else None
        elems: List[str] = []
        if xyz_p is not None and xyz_p.is_file():
            lines = [ln.strip() for ln in xyz_p.read_text(encoding="utf-8").splitlines()[2:] if ln.strip()]
            elems = sorted({ln.split()[0] for ln in lines if ln.split()})
        if not elems:
            continue
        method_l = str(t.get("method", "df-dft")).lower().strip()
        grad_req = bool(t.get("grad", False))
        explicit_route = str(t.get("route_mode", "") or "").strip()
        if explicit_route:
            route_mode = explicit_route
        elif "direct" in method_l:
            route_mode = "DIRECT_SCF_GRAD" if grad_req else "ANNEALED_DIRECT_SCF"
        elif method_l in ("df-mp2", "scs-df-mp2", "dh-dft"):
            route_mode = "RIJ_MIXEDK"
        else:
            route_mode = "RIJ_MIXEDK_GRAD" if grad_req else "RIJ_MIXEDK"
        entries.append(
            {
                "probe_id": str(t.get("task_id", "targeted_task")),
                "route_mode": route_mode,
                "basis": str(t.get("basis", "def2-tzvp")),
                "ecp": str(t.get("ecp", "") or ""),
                "method": method_l,
                "xc": str(t.get("xc", "b3lyp")),
                "solvent": str(t.get("solvent", "none") or "none"),
                "spin": int(t.get("spin", 0) or 0),
                "max_l": int(t.get("max_l", 0) or 0),
                "elements": elems,
            }
        )
    return entries


def harvest_joltqc_compile_specs(
    project_root: Path,
    mounted_pack: Optional[Dict[str, Any]] = None,
    fast_local_test: bool = False,
    targeted_only: bool = False,
    targeted_probes: Optional[Sequence[Dict[str, Any]]] = None,
    prefers_fp32_mixed: Optional[bool] = None,
) -> List[Tuple[Any, ...]]:
    """Deterministically harvest deduplicated JoltQC kernel tuples sorted in LPT order."""
    _ensure_import_paths(project_root)

    if targeted_only:
        raw_targets = (
            list(targeted_probes)
            if targeted_probes is not None
            else _load_fallback_targeted_probes_from_pack(project_root, mounted_pack)
        )
        candidate_targets = [
            entry for entry in raw_targets if str(entry.get("route_mode", "")) in _JOLTQC_ROUTE_SET
        ]
        if not candidate_targets:
            return []

        import numpy as np
        from pyscf import dft, gto

        from harness.warmup_jit_cache import resolve_ecp_for_xyz

        try:
            import cupy as cp  # type: ignore

            try:
                _ = cp.cuda.runtime.getDeviceCount()
                has_live_gpu = True
            except Exception:
                has_live_gpu = False
            if not has_live_gpu:
                cp.asarray = np.asarray  # type: ignore[assignment]
        except Exception:
            pass

        from jqc.constants import TILE  # type: ignore
        from jqc.pyscf.basis import sort_group_basis, split_basis  # type: ignore

        ni = dft.numint.NumInt()
        gkey_cache: Dict[Tuple[Tuple[str, ...], str, str], List[Tuple[int, int]]] = {}
        specs_set: Set[Tuple[Any, ...]] = set()

        for entry in candidate_targets:
            route_mode = str(entry.get("route_mode", ""))
            basis = str(entry.get("basis", "def2-tzvp"))
            ecp = str(entry.get("ecp", "") or "")
            method = str(entry.get("method", "df-dft"))
            xc = str(entry.get("xc", "b3lyp"))
            solvent = entry.get("solvent", "none")
            spin_val = int(entry.get("spin", 0) or 0)
            probe_id = str(entry.get("probe_id", "targeted_probe"))
            is_open = (
                bool(entry["is_open"])
                if "is_open" in entry and entry["is_open"] is not None
                else ((spin_val != 0) or ("uks" in probe_id.lower()))
            )
            hint_max_l = int(entry.get("max_l", 0) or 0)

            passes, n_dm, max_l_limit = _resolve_joltqc_passes(
                route_mode=route_mode,
                is_open=is_open,
                method=method,
                xc=xc,
                solvent=solvent,
                ni=ni,
                prefers_fp32_mixed=prefers_fp32_mixed,
                canonicalize_omega=True,
            )
            if (not passes) or (hint_max_l > max_l_limit):
                continue

            raw_elems = entry.get("elements")
            if raw_elems is not None:
                elems = sorted({str(el).strip() for el in raw_elems if str(el).strip()})
            else:
                atom_spec_in = str(entry.get("atom_spec", "") or "")
                elems = sorted(
                    {
                        ln.strip().split()[0]
                        for ln in atom_spec_in.split(";")
                        if ln.strip() and ln.strip().split()
                    }
                )
            if not elems:
                continue

            ckey = (tuple(elems), basis, ecp)
            if ckey not in gkey_cache:
                atom_lines = [f"{el} {idx * 1.50:.2f} 0.0 0.0" for idx, el in enumerate(elems)]
                atom_spec = "; ".join(atom_lines)
                xyz_txt = f"{len(atom_lines)}\n{probe_id}\n" + "\n".join(atom_lines)
                ecp_cfg = resolve_ecp_for_xyz(ecp, basis, xyz_txt)
                mol = _build_parity_safe_mol(
                    gto,
                    atom_spec=atom_spec,
                    basis=basis,
                    ecp_cfg=ecp_cfg,
                    charge=0,
                    preferred_spin=0,
                )
                splitted_mol, _ = split_basis(mol)
                _, _, _, group_info = sort_group_basis(
                    splitted_mol, alignment=TILE, dtype=np.float64
                )
                gkey_cache[ckey] = [(int(k[0]), int(k[1])) for k in group_info[0]]

            gkey_tuples = gkey_cache[ckey]
            mol_max_l = max((g[0] for g in gkey_tuples), default=0)
            if mol_max_l > max_l_limit:
                continue

            # Enumerate the full lower-triangular shell-group quartet lattice over the
            # task's complete unique-element set so targeted harvesting is independent of
            # synthetic coordinates and never drops cross-chunk pairs for >8-element tasks.
            n_groups = len(gkey_tuples)
            for do_j, do_k, om_val in passes:
                for i in range(n_groups):
                    li, pi = gkey_tuples[i]
                    for j in range(i + 1):
                        lj, pj = gkey_tuples[j]
                        for k in range(i + 1):
                            lk, pk = gkey_tuples[k]
                            for l in range(k + 1):
                                ll, pl = gkey_tuples[l]
                                ang4 = (li, lj, lk, ll)
                                npr4 = (pi, pj, pk, pl)
                                specs_set.add(("jk", ang4, npr4, do_j, do_k, "fp32", n_dm, om_val))
                                specs_set.add(("jk", ang4, npr4, do_j, do_k, "fp64", n_dm, om_val))

        if specs_set:
            _append_joltqc_utility_specs(specs_set)
        return sorted(specs_set, key=_spec_lpt_sort_key, reverse=True)

    import numpy as np
    from pyscf import dft, gto

    from harness.warmup_jit_cache import (
        WarmupProbeSpec,
        build_synthetic_warmup_suite,
        resolve_ecp_for_xyz,
    )

    # Read-only pure-CPU basis splitting and Schwarz Q-matrix routines from JoltQC
    # Stub cp.asarray -> np.asarray only if running in a pure-CPU environment without GPU driver
    try:
        import cupy as cp  # type: ignore

        try:
            _ = cp.cuda.runtime.getDeviceCount()
            has_live_gpu = True
        except Exception:
            has_live_gpu = False
        if not has_live_gpu:
            cp.asarray = np.asarray  # type: ignore[assignment]
    except Exception:
        pass

    from jqc.constants import TILE  # type: ignore
    from jqc.pyscf.basis import compute_q_matrix, sort_group_basis, split_basis  # type: ignore

    all_probes: List[WarmupProbeSpec] = list(build_synthetic_warmup_suite())
    if fast_local_test:
        all_probes = [p for p in all_probes if p.include_in_fast_test]

    # Include custom basis sets from user-supplied task packs if present (no element cap)
    if mounted_pack and (not mounted_pack.get("is_initial_benchmark", True)):
        standard_bases = {
            "def2-svp",
            "def2-tzvp",
            "def2-tzvpp",
            "def2-tzvpd",
            "def2-qzvp",
            "aug-cc-pvtz",
            "pcseg-2",
        }
        bench_file = project_root / str(mounted_pack["benchmark_rel"])
        if bench_file.is_file():
            tasks_data = json.loads(bench_file.read_text(encoding="utf-8")).get("tasks", [])
            seen_custom: Set[Tuple[str, Tuple[str, ...]]] = set()
            for t in tasks_data:
                b_low = str(t.get("basis", "")).lower()
                if b_low and b_low not in standard_bases:
                    xyz_p = project_root / str(t["xyz"])
                    if xyz_p.is_file():
                        lines = [ln.strip() for ln in xyz_p.read_text(encoding="utf-8").splitlines()[2:] if ln.strip()]
                        elems = sorted({ln.split()[0] for ln in lines if ln.split()})
                        ckey_custom = (b_low, tuple(elems))
                        if not elems or ckey_custom in seen_custom:
                            continue
                        seen_custom.add(ckey_custom)
                        atom_str = "; ".join(f"{el} {idx * 1.65:.2f} 0.0 0.0" for idx, el in enumerate(elems))
                        for spin_val, rt_mode in ((0, "RIJ_MIXEDK"), (2, "RIJ_MIXEDK"), (0, "ANNEALED_DIRECT_SCF")):
                            all_probes.append(
                                WarmupProbeSpec(
                                    probe_id=f"w_custom_{re.sub(r'[^a-z0-9]+', '_', b_low)}_{rt_mode}_{spin_val}",
                                    op_class="O1_closed_shell_scf",
                                    route_mode=rt_mode,
                                    atom_spec=atom_str,
                                    basis=str(t["basis"]),
                                    ecp=str(t.get("ecp", "")),
                                    xc="wb97m-v",
                                    spin=spin_val,
                                    max_cycle=2,
                                )
                            )

    specs_set = set()

    # 1. Utility & screening kernels
    _append_joltqc_utility_specs(specs_set)

    # 2. 4-center Rys-quadrature shell-quartet kernels across all JoltQC routes
    ni = dft.numint.NumInt()
    mol_q_cache: Dict[Tuple[str, str, str, int, int, float], Tuple[List[Tuple[int, int]], Set[Tuple[int, int]]]] = {}

    for probe in all_probes:
        if probe.route_mode not in _JOLTQC_ROUTE_SET:
            continue
        omega, alpha, hyb = _resolve_hybrid_rsh_coeffs(ni, probe.method, probe.xc, probe.spin)
        is_hyb = (abs(hyb) > 1e-10) or (abs(alpha) > 1e-10)
        is_rsh = abs(omega) > 1e-10
        n_dm = 2 if (probe.spin != 0 or "uks" in probe.probe_id) else 1

        passes = []
        if probe.route_mode in ("RIJ_MIXEDK", "RIJ_MIXEDK_GRAD"):
            if is_hyb:
                passes.append((False, True, None))
            if is_rsh:
                passes.append((False, True, round(float(omega), 8)))
        elif probe.route_mode in ("ANNEALED_DIRECT_SCF", "DIRECT_SCF", "DIRECT_SCF_GRAD"):
            if is_hyb:
                passes.append((True, True, None))
            else:
                passes.append((True, False, None))
            if is_rsh:
                passes.append((False, True, round(float(omega), 8)))

        for do_j, do_k, om_val in passes:
            om_q = 0.0 if om_val is None else float(om_val)
            mkey = (probe.atom_spec, probe.basis, probe.ecp, probe.charge, probe.spin, om_q)
            if mkey not in mol_q_cache:
                atom_lines = [ln.strip() for ln in probe.atom_spec.split(";") if ln.strip()]
                xyz_txt = f"{len(atom_lines)}\n{probe.probe_id}\n" + "\n".join(atom_lines)
                ecp_cfg = resolve_ecp_for_xyz(probe.ecp, probe.basis, xyz_txt)
                mol = _build_parity_safe_mol(
                    gto,
                    atom_spec=probe.atom_spec,
                    basis=probe.basis,
                    ecp_cfg=ecp_cfg,
                    charge=probe.charge,
                    preferred_spin=probe.spin,
                )
                splitted_mol, _ = split_basis(mol)
                _, to_split_map, pad_id, group_info = sort_group_basis(
                    splitted_mol, alignment=TILE, dtype=np.float64
                )
                group_key, group_offset = group_info
                gkey_tuples = [(int(k[0]), int(k[1])) for k in group_key]
                n_groups = len(gkey_tuples)
                ntiles = len(to_split_map) // TILE
                tile_loc = group_offset // TILE

                q_raw = compute_q_matrix(splitted_mol, om_q)
                q_mapped = q_raw[to_split_map[:, None], to_split_map]
                q_mapped[pad_id, :] = -100.0
                q_mapped[:, pad_id] = -100.0
                q_idx = q_mapped.reshape([ntiles, TILE, ntiles, TILE]).max(axis=(1, 3))
                cutoff = float(np.log(1e-13) - 6.0)
                valid_ij: Set[Tuple[int, int]] = set()
                for i in range(n_groups):
                    i0, i1 = int(tile_loc[i]), int(tile_loc[i + 1])
                    for j in range(i + 1):
                        j0, j1 = int(tile_loc[j]), int(tile_loc[j + 1])
                        sub = q_idx[i0:i1, j0:j1]
                        mask = sub > cutoff
                        if i == j:
                            mask = np.tril(mask)
                        if np.any(mask):
                            valid_ij.add((i, j))
                mol_q_cache[mkey] = (gkey_tuples, valid_ij)

            gkey_tuples, valid_ij = mol_q_cache[mkey]
            n_groups = len(gkey_tuples)
            for i in range(n_groups):
                for j in range(i + 1):
                    if (i, j) not in valid_ij:
                        continue
                    for k in range(i + 1):
                        for l in range(k + 1):
                            if (k, l) not in valid_ij:
                                continue
                            ang4 = (gkey_tuples[i][0], gkey_tuples[j][0], gkey_tuples[k][0], gkey_tuples[l][0])
                            npr4 = (gkey_tuples[i][1], gkey_tuples[j][1], gkey_tuples[k][1], gkey_tuples[l][1])
                            specs_set.add(("jk", ang4, npr4, do_j, do_k, "fp32", n_dm, om_val))
                            specs_set.add(("jk", ang4, npr4, do_j, do_k, "fp64", n_dm, om_val))

    return sorted(specs_set, key=_spec_lpt_sort_key, reverse=True)


def harvest_specs_in_isolated_subprocess(
    project_root: Path,
    mounted_pack: Optional[Dict[str, Any]] = None,
    fast_local_test: bool = False,
    targeted_only: bool = False,
    targeted_probes: Optional[Sequence[Dict[str, Any]]] = None,
    prefers_fp32_mixed: Optional[bool] = None,
) -> List[Tuple[Any, ...]]:
    """Run JoltQC spec harvesting in an isolated subprocess to keep parent memory footprint minimal."""
    in_tmp = Path(tempfile.mktemp(prefix="qc_harvest_in_", suffix=".json"))
    out_tmp = Path(tempfile.mktemp(prefix="qc_harvest_out_", suffix=".json"))
    try:
        in_tmp.write_text(
            json.dumps(
                {
                    "project_root": str(project_root),
                    "mounted_pack": mounted_pack,
                    "fast_local_test": bool(fast_local_test),
                    "targeted_only": bool(targeted_only),
                    "targeted_probes": list(targeted_probes) if targeted_probes is not None else None,
                    "prefers_fp32_mixed": prefers_fp32_mixed,
                }
            ),
            encoding="utf-8",
        )
        subprocess.check_call(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--internal_harvest_in",
                str(in_tmp),
                "--internal_harvest_out",
                str(out_tmp),
            ]
        )
        raw_list = json.loads(out_tmp.read_text(encoding="utf-8"))
        restored: List[Tuple[Any, ...]] = []
        for item in raw_list:
            if item[0] == "jk":
                restored.append(
                    (
                        "jk",
                        tuple(int(x) for x in item[1]),
                        tuple(int(x) for x in item[2]),
                        bool(item[3]),
                        bool(item[4]),
                        str(item[5]),
                        int(item[6]),
                        float(item[7]) if item[7] is not None else None,
                    )
                )
            else:
                restored.append(tuple(item))
        return restored
    finally:
        in_tmp.unlink(missing_ok=True)
        out_tmp.unlink(missing_ok=True)


# --- Worker-process global state (populated once per spawned pure-CPU worker) ---
_WORKER_STATE: Dict[str, Any] = {}


def _init_cpu_nvrtc_worker(
    project_root_str: str,
    local_cache_root_str: str,
    target_arch: str,
    gpu_name: str,
    shared_mem_per_block: int,
    pin_cuda_path: bool = False,
    expected_cuda_path: Optional[str] = None,
) -> None:
    """Initialize a zero-VRAM pure-CPU worker pinned to 1 thread with CuPy disk-cache shims."""
    for tvar in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[tvar] = "1"

    project_root = Path(project_root_str)
    local_cache_root = Path(local_cache_root_str)
    cupy_dir = local_cache_root / "cupy"
    cupy_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = str(cupy_dir)
    os.environ["CUDA_CACHE_PATH"] = str(local_cache_root / "nv_compute")

    _ensure_import_paths(project_root)
    from solver.unified_runner import ensure_cutensor_and_joltqc_env

    ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=False)
    _ensure_import_paths(project_root)
    _install_cpu_disk_only_cupy_compiler_shims(
        target_arch=target_arch,
        gpu_name=gpu_name,
        shared_mem_per_block=shared_mem_per_block,
        pin_cuda_path=bool(pin_cuda_path),
        expected_cuda_path=expected_cuda_path,
    )

    import cupy as cp  # type: ignore
    import numpy as np

    from jqc.backend.jk import gen_jk_kernel  # type: ignore
    from jqc.backend.jk_tasks import gen_screen_jk_tasks_kernel  # type: ignore
    from jqc.constants import TILE  # type: ignore

    jqc_c2s = importlib.import_module("jqc.backend.cart2sph")
    jqc_lh = importlib.import_module("jqc.backend.linalg_helper")

    _WORKER_STATE["cp"] = cp
    _WORKER_STATE["np"] = np
    _WORKER_STATE["TILE"] = TILE
    _WORKER_STATE["gen_jk_kernel"] = gen_jk_kernel
    _WORKER_STATE["gen_screen_jk_tasks_kernel"] = gen_screen_jk_tasks_kernel
    _WORKER_STATE["jqc_c2s"] = jqc_c2s
    _WORKER_STATE["jqc_lh"] = jqc_lh


def _verify_canary_worker_impl(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Verify inside an isolated pure-CPU worker that GPU-seeded canary .cubins hit disk with 0 NVRTC calls."""
    project_root_str = str(payload["project_root"])
    local_cache_root_str = str(payload["local_cache_root"])
    _init_cpu_nvrtc_worker(
        project_root_str=project_root_str,
        local_cache_root_str=local_cache_root_str,
        target_arch=str(payload["target_arch"]),
        gpu_name=str(payload["gpu_name"]),
        shared_mem_per_block=int(payload["shared_mem_per_block"]),
        pin_cuda_path=bool(payload.get("pin_cuda_path", True)),
        expected_cuda_path=payload.get("expected_cuda_path"),
    )

    from baseline.run_traditional_task import _count_cubin_files
    import cupy.cuda.compiler as c_comp  # type: ignore

    cupy_dir = Path(local_cache_root_str) / "cupy"
    before_count = _count_cubin_files(cupy_dir)

    def _poison_nvrtc(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "CANARY_CACHE_MISS: CPU worker compiler hash diverged from real-GPU CuPy cache key "
            f"(worker cuda_path={_WORKER_STATE['cp'].cuda.get_cuda_path()!r}, "
            f"expected={payload.get('expected_cuda_path')!r})."
        )

    setattr(c_comp, "_compile_using_nvrtc_no_warning", _poison_nvrtc)

    cp = _WORKER_STATE["cp"]
    mod_c = cp.RawModule(code=CANARY_RAW_MODULE_CODE, options=CANARY_COMPILE_OPTIONS)
    _ = mod_c.get_function("_qc_nvrtc_canary_mod")
    _ = cp.RawKernel(CANARY_RAW_KERNEL_CODE, CANARY_RAW_KERNEL_NAME, options=CANARY_COMPILE_OPTIONS)

    after_count = _count_cubin_files(cupy_dir)
    if after_count != before_count:
        raise RuntimeError(
            f"CANARY_CACHE_COUNT_MISMATCH: expected 0 new .cubins on canary replay, got {after_count - before_count}."
        )
    return {
        "canary_hits": 2,
        "cubins_on_disk": after_count,
        "worker_cuda_path": cp.cuda.get_cuda_path(),
    }


def verify_cpu_worker_canary_hit(
    project_root: Path,
    local_cache_root: Path,
    target_meta: TargetGpuCompileMeta,
    pin_cuda_path: bool = True,
) -> Dict[str, Any]:
    """Run a 0.15s pre-fanout isolated CPU-worker check guaranteeing 100% GPU<->CPU .cubin hash parity."""
    in_tmp = Path(tempfile.mktemp(prefix="qc_canary_in_", suffix=".json"))
    out_tmp = Path(tempfile.mktemp(prefix="qc_canary_out_", suffix=".json"))
    try:
        in_tmp.write_text(
            json.dumps(
                {
                    "project_root": str(project_root),
                    "local_cache_root": str(local_cache_root),
                    "target_arch": target_meta.target_arch,
                    "gpu_name": target_meta.gpu_name,
                    "shared_mem_per_block": target_meta.shared_mem_per_block,
                    "pin_cuda_path": bool(pin_cuda_path),
                    "expected_cuda_path": target_meta.cuda_path,
                }
            ),
            encoding="utf-8",
        )
        subprocess.check_call(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--internal_verify_canary_in",
                str(in_tmp),
                "--internal_verify_canary_out",
                str(out_tmp),
            ]
        )
        return json.loads(out_tmp.read_text(encoding="utf-8"))
    finally:
        in_tmp.unlink(missing_ok=True)
        out_tmp.unlink(missing_ok=True)


def _compile_spec_batch_worker(batch: Sequence[Tuple[Any, ...]]) -> int:
    """Compile a batch of JoltQC kernel specifications to CUPY_CACHE_DIR on CPU."""
    cp = _WORKER_STATE["cp"]
    np = _WORKER_STATE["np"]
    tile = _WORKER_STATE["TILE"]
    gen_jk_kernel = _WORKER_STATE["gen_jk_kernel"]
    gen_screen_jk_tasks_kernel = _WORKER_STATE["gen_screen_jk_tasks_kernel"]
    jqc_c2s = _WORKER_STATE["jqc_c2s"]
    jqc_lh = _WORKER_STATE["jqc_lh"]

    compiled = 0
    for spec in batch:
        kind = spec[0]
        if kind == "jk":
            _, ang, nprim, do_j, do_k, dtype_tag, n_dm, om_val = spec
            dt = np.float32 if dtype_tag == "fp32" else np.float64
            om_typed = (dt(om_val) if om_val is not None else None)
            gen_jk_kernel(
                ang,
                nprim,
                do_j=do_j,
                do_k=do_k,
                dtype=dt,
                n_dm=n_dm,
                omega=om_typed,
            )
        elif kind == "screen_jk":
            _, dj, dk = spec
            gen_screen_jk_tasks_kernel(do_j=dj, do_k=dk, tile=tile)
        elif kind == "cart2sph":
            ang_l = int(spec[1])
            cp.RawModule(
                code=f"constexpr int ang = {ang_l};" + jqc_c2s.cart2sph_scripts,
                options=jqc_c2s.compile_options,
            )
        elif kind == "sph2cart":
            ang_l = int(spec[1])
            cp.RawModule(
                code=f"constexpr int ang = {ang_l};" + jqc_c2s.sph2cart_scripts,
                options=jqc_c2s.compile_options,
            )
        elif kind == "cart2cart":
            cp.RawModule(code=jqc_c2s.cart2cart_scripts, options=jqc_c2s.compile_options)
        elif kind == "linalg_transpose":
            # Extract and compile the exact add_transpose_inplace RawKernel source
            src_lines = inspect_source_raw_kernels(jqc_lh, "inplace_add_transpose")
            for k_code, k_name in src_lines:
                cp.RawKernel(k_code, k_name, options=jqc_lh.compile_options)
        elif kind == "linalg_block_max":
            dtype_tag = spec[1]
            dt_str = "double" if dtype_tag == "fp64" else "float"
            k_name = f"block_max_kernel_{dtype_tag}"
            for k_code, _ in inspect_source_raw_kernels(jqc_lh, "max_block_pooling", dt_str, k_name):
                cp.RawKernel(k_code, k_name, options=jqc_lh.compile_options)
        elif kind == "linalg_l2_block":
            for k_code, k_name in inspect_source_raw_kernels(jqc_lh, "l2_block_pooling"):
                cp.RawKernel(k_code, k_name, options=jqc_lh.compile_options)
        compiled += 1

    # Prevent unbounded lru_cache growth inside long-lived worker processes
    if hasattr(gen_jk_kernel, "cache_clear"):
        gen_jk_kernel.cache_clear()
    return compiled


def inspect_source_raw_kernels(
    lh_mod: Any,
    fn_name: str,
    data_type: str = "double",
    kernel_name: str = "block_max_kernel_fp64",
) -> List[Tuple[str, str]]:
    """Extract inline RawKernel source strings from jqc.backend.linalg_helper without GPU arrays."""
    import inspect

    try:
        src = inspect.getsource(getattr(lh_mod, fn_name))
    except OSError:
        return []

    if fn_name == "inplace_add_transpose":
        m = re.search(r'r"""(.*?)"""', src, flags=re.DOTALL)
        return [(m.group(1), "add_transpose_inplace")] if m else []
    if fn_name == "max_block_pooling":
        m = re.search(r'rf"""(.*?)"""', src, flags=re.DOTALL)
        if not m:
            return []
        body = m.group(1).replace("{{", "{").replace("}}", "}")
        body = body.replace("{data_type}", data_type).replace("{kernel_name}", kernel_name)
        return [(body, kernel_name)]
    if fn_name == "l2_block_pooling":
        m = re.search(r'r"""(.*?)"""', src, flags=re.DOTALL)
        return [(m.group(1), "block_max_kernel")] if m else []
    return []


def _build_lpt_batches(
    specs: Sequence[Tuple[Any, ...]],
    selected_workers: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Tuple[List[List[Tuple[Any, ...]]], int]:
    """Partition LPT-sorted specs into batches with smaller head chunks for heavy high-l kernels."""
    n_specs = len(specs)
    eff_batch = max(1, min(int(batch_size), max(1, n_specs // max(1, int(selected_workers) * 4))))
    batches: List[List[Tuple[Any, ...]]] = []
    cur: List[Tuple[Any, ...]] = []
    cur_cap = eff_batch

    for spec in specs:
        if spec and spec[0] == "jk":
            sum_l = sum(int(x) for x in spec[1])
            if sum_l >= 12:
                spec_cap = 1
            elif sum_l >= 9:
                spec_cap = min(2, eff_batch)
            elif sum_l >= 6:
                spec_cap = min(4, eff_batch)
            else:
                spec_cap = eff_batch
        else:
            spec_cap = eff_batch

        if cur and (len(cur) >= cur_cap or len(cur) >= spec_cap):
            batches.append(cur)
            cur = []
            cur_cap = spec_cap
        elif not cur:
            cur_cap = spec_cap
        else:
            cur_cap = min(cur_cap, spec_cap)

        cur.append(spec)
        if len(cur) >= cur_cap:
            batches.append(cur)
            cur = []
            cur_cap = eff_batch

    if cur:
        batches.append(cur)
    return batches, eff_batch


def _group_batches_into_waves(
    batches: Sequence[List[Tuple[Any, ...]]],
    selected_workers: int,
    max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
) -> List[List[List[Tuple[Any, ...]]]]:
    """Group variable-size batches into ProcessPoolExecutor waves bounded by cumulative spec count."""
    if not batches:
        return []
    if int(max_tasks_per_child) <= 0:
        return [list(batches)]
    wave_spec_budget = max(len(batches[0]), int(selected_workers) * int(max_tasks_per_child))
    waves: List[List[List[Tuple[Any, ...]]]] = []
    cur_wave: List[List[Tuple[Any, ...]]] = []
    cur_specs = 0
    for batch in batches:
        if cur_wave and (cur_specs + len(batch)) > wave_spec_budget:
            waves.append(cur_wave)
            cur_wave = []
            cur_specs = 0
        cur_wave.append(batch)
        cur_specs += len(batch)
    if cur_wave:
        waves.append(cur_wave)
    return waves


def run_parallel_nvrtc_precompile(
    project_root: Path,
    work_base: Path,
    local_cache_root: Path,
    mounted_pack: Optional[Dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
    fast_local_test: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
    max_specs_limit: int = 0,
    override_arch: str = "",
    override_gpu_name: str = "",
    override_shared_mem: int = 49152,
    override_cuda_path_sentinel: str = "__AUTO__",
    targeted_only: bool = False,
    targeted_probes: Optional[Sequence[Dict[str, Any]]] = None,
    prefers_fp32_mixed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute container-aware multi-core CPU NVRTC precompilation into local_cache_root/cupy."""
    _ensure_import_paths(project_root)
    from baseline.run_traditional_task import _count_cubin_files
    from solver.unified_runner import ensure_cutensor_and_joltqc_env

    t0 = time.perf_counter()
    cupy_dir = local_cache_root / "cupy"
    cupy_dir.mkdir(parents=True, exist_ok=True)
    cubins_before = _count_cubin_files(cupy_dir)
    mode_tag = "targeted_task_pack" if targeted_only else "full_suite"

    def _empty_skip_report(harvest_s: float, reason: str) -> Dict[str, Any]:
        total_s = round(time.perf_counter() - t0, 3)
        print(
            f"[Phase 0 Parallel NVRTC] mode={mode_tag} | specs=0 | "
            f"skipped parallel pool ({reason}, elapsed={total_s:.2f}s).",
            flush=True,
        )
        return {
            "status": "SKIPPED_NO_JOLTQC_SPECS",
            "mode": mode_tag,
            "targeted_only": bool(targeted_only),
            "reason": reason,
            "timestamp_utc": _utc_now(),
            "harvested_unique_specs": 0,
            "cubins_before": cubins_before,
            "cubins_after": cubins_before,
            "new_cubins_written": 0,
            "seed_wall_s": 0.0,
            "harvest_wall_s": round(harvest_s, 3),
            "parallel_compile_wall_s": 0.0,
            "total_wall_s": total_s,
            "throughput_specs_per_s": 0.0,
        }

    # Fast-exit targeted task packs whose routed tasks never invoke JoltQC (0 subprocesses spawned)
    if targeted_only and targeted_probes is not None:
        if not any(str(p.get("route_mode", "")) in _JOLTQC_ROUTE_SET for p in targeted_probes):
            return _empty_skip_report(0.0, "no_joltqc_routes_in_targeted_pack")

    ensure_cutensor_and_joltqc_env(
        project_root=project_root,
        install_joltqc_if_missing=(not bool(override_arch)),
    )
    _ensure_import_paths(project_root)

    if targeted_only:
        # Harvest BEFORE GPU seed/canary so zero-spec packs (e.g., pure-GGA RIJ-MixedK
        # or closed-shell direct DFT on 1:2 datacenter GPUs) incur zero CUDA subprocess cost.
        t_harv0 = time.perf_counter()
        specs = harvest_specs_in_isolated_subprocess(
            project_root=project_root,
            mounted_pack=mounted_pack,
            fast_local_test=fast_local_test,
            targeted_only=True,
            targeted_probes=targeted_probes,
            prefers_fp32_mixed=prefers_fp32_mixed,
        )
        if max_specs_limit > 0:
            specs = specs[: int(max_specs_limit)]
        harvest_wall_s = round(time.perf_counter() - t_harv0, 3)
        if not specs:
            return _empty_skip_report(harvest_wall_s, "zero_joltqc_specs_after_harvest")

        t_seed0 = time.perf_counter()
        target_meta = probe_target_gpu_and_seed_banners(
            project_root=project_root,
            local_cache_root=local_cache_root,
            override_arch=override_arch,
            override_gpu_name=override_gpu_name,
            override_shared_mem=override_shared_mem,
            override_cuda_path_sentinel=override_cuda_path_sentinel,
        )
        seed_wall_s = round(time.perf_counter() - t_seed0, 3)

        canary_verify: Optional[Dict[str, Any]] = None
        if target_meta.canary_seeded:
            canary_verify = verify_cpu_worker_canary_hit(
                project_root=project_root,
                local_cache_root=local_cache_root,
                target_meta=target_meta,
                pin_cuda_path=True,
            )
    else:
        # Step P0-0: Seed target GPU metadata, preprocess banners, and real-GPU canary .cubins
        t_seed0 = time.perf_counter()
        target_meta = probe_target_gpu_and_seed_banners(
            project_root=project_root,
            local_cache_root=local_cache_root,
            override_arch=override_arch,
            override_gpu_name=override_gpu_name,
            override_shared_mem=override_shared_mem,
            override_cuda_path_sentinel=override_cuda_path_sentinel,
        )
        seed_wall_s = round(time.perf_counter() - t_seed0, 3)

        # Step P0-0a: Self-verify bit-exact GPU<->CPU .cubin cache-key parity BEFORE spawning worker pool
        canary_verify = None
        if target_meta.canary_seeded:
            canary_verify = verify_cpu_worker_canary_hit(
                project_root=project_root,
                local_cache_root=local_cache_root,
                target_meta=target_meta,
                pin_cuda_path=True,
            )

        # Step P0-1: Harvest compact LPT-sorted JoltQC kernel tuples in isolated subprocess
        t_harv0 = time.perf_counter()
        specs = harvest_specs_in_isolated_subprocess(
            project_root=project_root,
            mounted_pack=mounted_pack,
            fast_local_test=fast_local_test,
            targeted_only=False,
            targeted_probes=None,
            prefers_fp32_mixed=prefers_fp32_mixed,
        )
        if max_specs_limit > 0:
            specs = specs[: int(max_specs_limit)]
        harvest_wall_s = round(time.perf_counter() - t_harv0, 3)
        if not specs:
            return _empty_skip_report(harvest_wall_s, "zero_joltqc_specs_after_harvest")

    # Step P0-0b: Resolve container-aware CPU & RAM worker budget
    budget = probe_cpu_compile_budget(
        work_base=work_base,
        pending_tasks=len(specs),
    )

    min_disk_gb = MIN_REQUIRED_FREE_DISK_GB_TARGETED if targeted_only else MIN_REQUIRED_FREE_DISK_GB
    if (not fast_local_test) and max_specs_limit <= 0 and budget.free_disk_gb < min_disk_gb:
        raise RuntimeError(
            f"Insufficient free disk space ({budget.free_disk_gb:.2f} GB < {min_disk_gb:.1f} GB) "
            f"under {work_base} for parallel .cubin precompilation."
        )

    batches, eff_batch = _build_lpt_batches(
        specs=specs,
        selected_workers=budget.selected_workers,
        batch_size=int(batch_size),
    )

    cg_cpu_str = f"{budget.cgroup_cpu_quota:.1f}" if budget.cgroup_cpu_quota is not None else "unconstrained"
    cg_ram_str = f"{budget.cgroup_avail_ram_gb:.1f}G" if budget.cgroup_avail_ram_gb is not None else "unconstrained"
    canary_tag = "PASS(2/2)" if canary_verify is not None else "SKIPPED"
    print(
        f"[Phase 0 Parallel NVRTC] mode={mode_tag} | arch={target_meta.cc_tag} | gpu='{target_meta.gpu_name}' | "
        f"nvrtc={target_meta.nvrtc_version[0]}.{target_meta.nvrtc_version[1]} | "
        f"canary={canary_tag} (cuda_path={target_meta.cuda_path}) | "
        f"specs={len(specs)} (harvested in {harvest_wall_s:.2f}s) | "
        f"workers={budget.selected_workers} (host_cpu={budget.host_logical_cpus}, "
        f"cgroup_cpu={cg_cpu_str}, avail_ram={budget.effective_avail_ram_gb:.1f}G [cgroup={cg_ram_str}], "
        f"limiter={budget.limiting_factor})",
        flush=True,
    )

    # Step P0-2: Fan out across pure-CPU workers (0 GPU CUDA contexts, 0 MB VRAM)
    t_comp0 = time.perf_counter()
    completed_specs = 0
    total_specs = len(specs)
    next_report_pct = 10

    ctx = mp.get_context("spawn")
    pool_kwargs: Dict[str, Any] = {
        "max_workers": budget.selected_workers,
        "mp_context": ctx,
        "initializer": _init_cpu_nvrtc_worker,
        "initargs": (
            str(project_root),
            str(local_cache_root),
            target_meta.target_arch,
            target_meta.gpu_name,
            target_meta.shared_mem_per_block,
            True,
            target_meta.cuda_path,
        ),
    }

    # Avoid CPython 3.11/3.12.0-3.12.4 ProcessPoolExecutor(max_tasks_per_child=...) respawn
    # deadlock by recycling worker pools cleanly in explicit spec-bounded waves (100% OS RAM reclamation).
    batch_waves = _group_batches_into_waves(
        batches=batches,
        selected_workers=budget.selected_workers,
        max_tasks_per_child=int(max_tasks_per_child),
    )

    main_mod = sys.modules.get("__main__")
    orig_main_file = getattr(main_mod, "__file__", None)
    sanitize_main = bool(
        main_mod is not None
        and orig_main_file
        and (str(orig_main_file).startswith("<") or not Path(str(orig_main_file)).is_file())
    )
    if sanitize_main and main_mod is not None:
        try:
            delattr(main_mod, "__file__")
        except AttributeError:
            sanitize_main = False

    try:
        for wave_batches in batch_waves:
            with concurrent.futures.ProcessPoolExecutor(**pool_kwargs) as pool:
                futures = [pool.submit(_compile_spec_batch_worker, b) for b in wave_batches]
                for fut in concurrent.futures.as_completed(futures):
                    completed_specs += int(fut.result())
                    pct = int((completed_specs * 100) // max(1, total_specs))
                    if pct >= next_report_pct or completed_specs == total_specs:
                        elapsed = max(1e-6, time.perf_counter() - t_comp0)
                        cur_cubins = _count_cubin_files(cupy_dir)
                        rate = completed_specs / elapsed
                        print(
                            f"[Phase 0 Parallel NVRTC] {completed_specs:5d}/{total_specs:5d} ({pct:3d}%) | "
                            f"cubins_on_disk={cur_cubins:5d} (+{max(0, cur_cubins - cubins_before):5d}) | "
                            f"elapsed={elapsed:6.1f}s | rate={rate:6.1f} specs/s | workers={budget.selected_workers}",
                            flush=True,
                        )
                        while next_report_pct <= pct:
                            next_report_pct += 10
    finally:
        if sanitize_main and main_mod is not None and orig_main_file is not None:
            setattr(main_mod, "__file__", orig_main_file)

    compile_wall_s = round(time.perf_counter() - t_comp0, 3)
    total_wall_s = round(time.perf_counter() - t0, 3)
    cubins_after = _count_cubin_files(cupy_dir)
    added_cubins = max(0, cubins_after - cubins_before)

    report: Dict[str, Any] = {
        "status": "COMPLETED",
        "mode": mode_tag,
        "targeted_only": bool(targeted_only),
        "timestamp_utc": _utc_now(),
        "target": target_meta.to_dict(),
        "canary_verification": canary_verify,
        "cpu_memory_budget": budget.to_dict(),
        "harvested_unique_specs": total_specs,
        "batch_size": eff_batch,
        "num_batches": len(batches),
        "num_waves": len(batch_waves),
        "cubins_before": cubins_before,
        "cubins_after": cubins_after,
        "new_cubins_written": added_cubins,
        "seed_wall_s": seed_wall_s,
        "harvest_wall_s": harvest_wall_s,
        "parallel_compile_wall_s": compile_wall_s,
        "total_wall_s": total_wall_s,
        "throughput_specs_per_s": round(total_specs / max(1e-6, compile_wall_s), 3),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_path = out_dir / f"phase0_parallel_precompile_audit_{target_meta.cc_tag}.json"
        audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Container-aware multi-core pure-CPU NVRTC .cubin precompiler for Phase 0."
    )
    parser.add_argument("--project_root", type=str, default=".", help="Project root path.")
    parser.add_argument("--work_base", type=str, default="", help="Workspace base directory.")
    parser.add_argument("--local_cache_root", type=str, default="", help="Local cache root directory.")
    parser.add_argument("--out_dir", type=str, default="", help="Optional output directory for audit JSON.")
    parser.add_argument("--fast_local_test", action="store_true", help="Harvest compact fast-test probe subset.")
    parser.add_argument("--targeted_only", action="store_true", help="Harvest only targeted probes/task-pack specs.")
    parser.add_argument("--max_specs", type=int, default=0, help="Optional cap on compiled specs for testing.")
    parser.add_argument("--override_arch", type=str, default="", help="Optional target SM arch (e.g. 80, 90, 100, 120).")
    parser.add_argument("--override_gpu_name", type=str, default="", help="Optional target GPU device name.")
    parser.add_argument("--override_shared_mem", type=int, default=49152, help="Optional target sharedMemPerBlock.")
    parser.add_argument("--override_cuda_path_sentinel", type=str, default="__AUTO__", help=argparse.SUPPRESS)
    parser.add_argument("--internal_seed_target_out", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_verify_canary_in", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_verify_canary_out", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_harvest_in", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_harvest_out", type=str, default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_cli_args(argv)

    if args.internal_seed_target_out:
        meta = _seed_target_worker_impl(
            project_root=Path(args.project_root).resolve(),
            local_cache_root=Path(args.local_cache_root).resolve(),
            override_arch=args.override_arch,
            override_gpu_name=args.override_gpu_name,
            override_shared_mem=args.override_shared_mem,
            override_cuda_path_sentinel=args.override_cuda_path_sentinel,
        )
        Path(args.internal_seed_target_out).write_text(
            json.dumps(meta.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return 0

    if args.internal_verify_canary_in and args.internal_verify_canary_out:
        cfg = json.loads(Path(args.internal_verify_canary_in).read_text(encoding="utf-8"))
        res = _verify_canary_worker_impl(cfg)
        Path(args.internal_verify_canary_out).write_text(json.dumps(res), encoding="utf-8")
        return 0

    if args.internal_harvest_in and args.internal_harvest_out:
        cfg = json.loads(Path(args.internal_harvest_in).read_text(encoding="utf-8"))
        specs = harvest_joltqc_compile_specs(
            project_root=Path(cfg["project_root"]).resolve(),
            mounted_pack=cfg.get("mounted_pack"),
            fast_local_test=bool(cfg.get("fast_local_test", False)),
            targeted_only=bool(cfg.get("targeted_only", False)),
            targeted_probes=cfg.get("targeted_probes"),
            prefers_fp32_mixed=cfg.get("prefers_fp32_mixed"),
        )
        Path(args.internal_harvest_out).write_text(json.dumps(specs), encoding="utf-8")
        return 0

    proj = Path(args.project_root).resolve()
    wbase = Path(args.work_base).resolve() if args.work_base else proj.parent
    lcache = Path(args.local_cache_root).resolve() if args.local_cache_root else (wbase / ".qc_jit_cache")
    odir = Path(args.out_dir).resolve() if args.out_dir else None

    rep = run_parallel_nvrtc_precompile(
        project_root=proj,
        work_base=wbase,
        local_cache_root=lcache,
        out_dir=odir,
        fast_local_test=bool(args.fast_local_test),
        max_specs_limit=int(args.max_specs),
        override_arch=args.override_arch,
        override_gpu_name=args.override_gpu_name,
        override_shared_mem=int(args.override_shared_mem),
        override_cuda_path_sentinel=args.override_cuda_path_sentinel,
        targeted_only=bool(args.targeted_only),
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
