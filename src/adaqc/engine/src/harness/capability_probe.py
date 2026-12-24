"""Capability-based hardware admission probes (``src/harness/capability_probe.py``).

Measures what the hardware can actually do before a run starts. The module is loaded by
``src/harness/task_pack_runner.py`` by file path (it must import before ``pip install``
runs, so it depends on the standard library only; CuPy is imported lazily inside the
isolated GPU probe subprocess).

The checks are split in two:

* Host check (before pip, about 3 s): VRAM capacity from nvidia-smi, effective container
  RAM, effective vCPU, free workspace disk and single-core responsiveness.
* GPU check (after dependency install, before Phase 0, about 10 s, isolated subprocess):
  pinned host-to-device bandwidth is the only hard check; FP32/FP64 GEMM throughput,
  device-memory bandwidth, pinned device-to-host bandwidth, power draw and clocks are
  recorded and compared against reference values for the same GPU model.

The GPU model never gates admission: ``identify_gpu`` only names the hardware (exact
nvidia-smi name, family, form factor, hw_id) so results stay traceable.
Every hard check can be overridden individually (``--gate_override ram,cpu``), and
``--force_slow_host`` / ``QC_FORCE_SLOW_HOST=1`` overrides all checks; every verdict and
override is recorded. ``HostRamSampler`` records the peak host RAM of the compute phase.

All probes accept mock inputs so the decision logic can be tested without a GPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

GATE_VERSION = "1.0"
REFERENCE_SCHEMA = "adaqc_capability_reference"
REFERENCE_FILE_NAME = "capability_reference.json"
ANOMALY_RATIO = 0.80
GIB = float(1024 ** 3)

# Minimum (fail) and recommended (warn) values.
CHECK_SPECS: Dict[str, Dict[str, Any]] = {
    "vram": {"metric": "vram_gb", "unit": "GB", "direction": "min", "fail": 12.0, "warn": None, "gate": "host"},
    "ram": {"metric": "effective_ram_gib", "unit": "GiB", "direction": "min", "fail": 24.0, "warn": 48.0, "gate": "host"},
    "vcpu": {"metric": "effective_vcpu", "unit": "vCPU", "direction": "min", "fail": 8.0, "warn": 12.0, "gate": "host"},
    "disk": {"metric": "disk_free_gb", "unit": "GB", "direction": "min", "fail": 40.0, "warn": 70.0, "gate": "host"},
    "cpu": {"metric": "single_core_loop_s", "unit": "s", "direction": "max", "fail": 1.80, "warn": 1.25, "gate": "host"},
    "pcie": {"metric": "h2d_pinned_gbps", "unit": "GB/s", "direction": "min", "fail": 3.0, "warn": 10.0, "gate": "gpu"},
}
HOST_CHECKS: Tuple[str, ...] = ("vram", "ram", "vcpu", "disk", "cpu")
GPU_CHECKS: Tuple[str, ...] = ("pcie",)

# Metrics compared against the reference (same probe method as the reference).
REFERENCE_METRICS: Tuple[str, ...] = ("fp32_tflops", "fp64_tflops", "total_vram_gb")

_FAMILY_NEEDLES: Tuple[str, ...] = (
    "rtx5090", "rtx4090", "rtx3090", "b200", "h200", "h100", "a100", "l40s", "l40", "l4",
)
_DATACENTER_FAMILIES = {"a100", "h100", "h200", "b200"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Identity (naming only, never admission)
# ---------------------------------------------------------------------------


def identify_gpu(gpu_name: str, vram_mb: float) -> Dict[str, Any]:
    """Name the GPU: exact nvidia-smi name, family, form factor and hw_id.

    SXM datacenter parts carry no suffix (for example a100_80gb); PCIe and NVL parts get
    one (a100pcie_80gb, h100nvl_94gb).
    """
    name = str(gpu_name or "").strip()
    lname = name.lower()
    raw_slug = re.sub(r"[^a-z0-9]+", "", lname.replace("nvidia", "").replace("geforce", ""))
    family = next((f for f in _FAMILY_NEEDLES if f in raw_slug), raw_slug or "gpu")
    if family in _DATACENTER_FAMILIES:
        if "pcie" in lname:
            form_factor = "pcie"
        elif "nvl" in lname:
            form_factor = "nvl"
        else:
            form_factor = "sxm"
    else:
        form_factor = "standard"
    slug = family + (form_factor if form_factor in ("pcie", "nvl") else "")
    vram_gb = max(1, int(round(float(vram_mb or 0.0) / 1024.0)))
    return {
        "gpu_name": name,
        "family": family,
        "form_factor": form_factor,
        "slug": slug,
        "vram_gb": vram_gb,
        "hw_id": f"{slug}_{vram_gb}gb",
    }


# ---------------------------------------------------------------------------
# Host probes
# ---------------------------------------------------------------------------


def _cgroup_dirs(kind: str) -> List[Path]:
    candidates: List[Path] = []
    proc_cg = Path("/proc/self/cgroup")
    text = _read_text(proc_cg) if proc_cg.is_file() else None
    for ln in (text or "").splitlines():
        parts = ln.split(":", 2)
        if len(parts) == 3:
            ctrl, rel = parts[1], parts[2].strip().lstrip("/")
            if rel:
                if not ctrl:
                    candidates.append(Path("/sys/fs/cgroup") / rel)
                else:
                    for sub in ctrl.split(","):
                        candidates.append(Path("/sys/fs/cgroup") / sub / rel)
    if kind == "memory":
        candidates.extend([Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory")])
    else:
        candidates.extend([Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct")])
    out: List[Path] = []
    seen: Set[str] = set()
    for d in candidates:
        if str(d) not in seen and d.is_dir():
            seen.add(str(d))
            out.append(d)
    return out


def detect_cgroup_ram_limit_gib() -> Optional[float]:
    """Strictest container cgroup v2/v1 memory limit in GiB, or None if unconstrained."""
    limits: List[float] = []
    for d in _cgroup_dirs("memory"):
        for fname in ("memory.max", "memory.limit_in_bytes"):
            raw = (_read_text(d / fname) or "").strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < (1 << 50):
                    limits.append(val / GIB)
    return round(min(limits), 2) if limits else None


def detect_cgroup_cpu_quota() -> Optional[float]:
    """Strictest container cgroup v2/v1 CPU quota in vCPUs, or None if unconstrained."""
    quotas: List[float] = []
    for d in _cgroup_dirs("cpu"):
        toks = (_read_text(d / "cpu.max") or "").strip().split()
        if len(toks) >= 2 and toks[0].isdigit() and toks[1].isdigit():
            q, per = int(toks[0]), int(toks[1])
            if q > 0 and per > 0:
                quotas.append(q / float(per))
        q1, p1 = _read_text(d / "cpu.cfs_quota_us"), _read_text(d / "cpu.cfs_period_us")
        try:
            if q1 is not None and p1 is not None:
                q, per = int(q1.strip()), int(p1.strip())
                if q > 0 and per > 0:
                    quotas.append(q / float(per))
        except ValueError:
            pass
    return round(min(quotas), 2) if quotas else None


def detect_affinity_vcpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return int(os.cpu_count() or 1)


def _meminfo_gib() -> Tuple[float, Optional[float]]:
    total = 0.0
    avail: Optional[float] = None
    for ln in (_read_text(Path("/proc/meminfo")) or "").splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[1].isdigit():
            if parts[0] == "MemTotal:":
                total = int(parts[1]) * 1024.0 / GIB
            elif parts[0] == "MemAvailable:":
                avail = int(parts[1]) * 1024.0 / GIB
    return round(total, 2), (round(avail, 2) if avail is not None else None)


def _cpu_model_and_mhz() -> Tuple[str, Optional[float], Optional[float]]:
    model = ""
    mhz: List[float] = []
    for ln in (_read_text(Path("/proc/cpuinfo")) or "").splitlines():
        if ln.startswith("model name") and ":" in ln and not model:
            model = ln.split(":", 1)[1].strip()
        elif ln.startswith("cpu MHz") and ":" in ln:
            try:
                mhz.append(float(ln.split(":", 1)[1].strip()))
            except ValueError:
                pass
    mean_mhz = round(statistics.fmean(mhz), 1) if mhz else None
    max_mhz = round(max(mhz), 1) if mhz else None
    return (model or platform.processor() or "unknown"), mean_mhz, max_mhz


def benchmark_single_core_loop(iterations: int = 20_000_000) -> float:
    """Single-core Python integer loop wall time (20 million iterations)."""
    t0 = time.perf_counter()
    _ = sum(i * i for i in range(int(iterations)))
    return round(time.perf_counter() - t0, 3)


def _loop_worker(iterations: int) -> float:
    t0 = time.perf_counter()
    _ = sum(i * i for i in range(int(iterations)))
    return time.perf_counter() - t0


def benchmark_multi_core(n_workers: int, iterations: int = 4_000_000) -> Dict[str, Any]:
    """Aggregate integer-loop throughput across n_workers processes (record only)."""
    n = max(1, min(64, int(n_workers)))
    # This module is loaded by file path, so workers must inherit it through fork; it runs
    # before any thread or CUDA context exists in the parent (host check).
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:
        ctx = None
    t0 = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as pool:
            per_worker = list(pool.map(_loop_worker, [iterations] * n))
    except Exception as exc:  # record only; never blocks admission
        return {"workers": n, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    wall = max(time.perf_counter() - t0, 1e-9)
    single_rate = iterations / max(min(per_worker), 1e-9)
    total_rate = n * iterations / wall
    return {
        "workers": n,
        "iterations_per_worker": iterations,
        "wall_s": round(wall, 3),
        "aggregate_mops": round(total_rate / 1e6, 2),
        "scaling_vs_single_worker": round(total_rate / max(single_rate, 1e-9), 2),
    }


def probe_host_capability(work_base: Path, mock: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Measure host capability: single-core and multi-core speed, effective RAM and vCPU, disk."""
    if mock is not None:
        host: Dict[str, Any] = {
            "single_core_loop_s": float(mock.get("single_core_loop_s", 1.0)),
            "python_version": str(mock.get("python_version", platform.python_version())),
            "affinity_vcpu": int(mock.get("affinity_vcpu", 32)),
            "cgroup_vcpu_quota": mock.get("cgroup_vcpu_quota"),
            "host_ram_gib": float(mock.get("host_ram_gib", 256.0)),
            "mem_available_gib": mock.get("mem_available_gib"),
            "cgroup_ram_limit_gib": mock.get("cgroup_ram_limit_gib"),
            "disk_free_gb": float(mock.get("disk_free_gb", 200.0)),
            "cpu_model": str(mock.get("cpu_model", "mock")),
            "cpu_mean_mhz": mock.get("cpu_mean_mhz"),
            "cpu_max_mhz": mock.get("cpu_max_mhz"),
            "multi_core": mock.get("multi_core", {"mock": True}),
            "is_mock": True,
        }
    else:
        loop_s = benchmark_single_core_loop()
        total_gib, avail_gib = _meminfo_gib()
        model, mean_mhz, max_mhz = _cpu_model_and_mhz()
        aff = detect_affinity_vcpus()
        cg_cpu = detect_cgroup_cpu_quota()
        try:
            disk_gb = round(shutil.disk_usage(str(work_base)).free / 1e9, 2)
        except OSError:
            disk_gb = 0.0
        eff_cpu_now = min(float(aff), cg_cpu) if cg_cpu is not None else float(aff)
        host = {
            "single_core_loop_s": loop_s,
            "python_version": platform.python_version(),
            "affinity_vcpu": aff,
            "cgroup_vcpu_quota": cg_cpu,
            "host_ram_gib": total_gib,
            "mem_available_gib": avail_gib,
            "cgroup_ram_limit_gib": detect_cgroup_ram_limit_gib(),
            "disk_free_gb": disk_gb,
            "cpu_model": model,
            "cpu_mean_mhz": mean_mhz,
            "cpu_max_mhz": max_mhz,
            "multi_core": benchmark_multi_core(int(eff_cpu_now)),
            "is_mock": False,
        }
    cg_cpu = host["cgroup_vcpu_quota"]
    cg_ram = host["cgroup_ram_limit_gib"]
    eff_vcpu = float(min(float(host["affinity_vcpu"]), float(cg_cpu))) if cg_cpu is not None else float(host["affinity_vcpu"])
    eff_ram = float(min(float(host["host_ram_gib"]), float(cg_ram))) if cg_ram is not None else float(host["host_ram_gib"])
    host["effective_vcpu"] = round(eff_vcpu, 2)
    host["effective_ram_gib"] = round(eff_ram, 2)
    return host


# ---------------------------------------------------------------------------
# GPU probes (isolated subprocess)
# ---------------------------------------------------------------------------


class _NvidiaSmiSampler:
    """Poll power draw and clocks while the GPU probe runs (record only)."""

    FIELDS = ("power.draw", "clocks.sm", "clocks.mem", "temperature.gpu")

    def __init__(self, interval_s: float = 0.3) -> None:
        self.interval_s = interval_s
        self.samples: List[List[Optional[float]]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

    def _poll(self) -> None:
        q = ",".join(self.FIELDS)
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip().splitlines()[0]
                vals: List[Optional[float]] = []
                for tok in out.split(","):
                    try:
                        vals.append(float(tok.strip()))
                    except ValueError:
                        vals.append(None)
                self.samples.append(vals)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {str(exc)[:120]}"
                return
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_NvidiaSmiSampler":
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n_samples": len(self.samples), "interval_s": self.interval_s}
        for idx, field in enumerate(self.FIELDS):
            col = [s[idx] for s in self.samples if len(s) > idx and s[idx] is not None]
            key = field.replace(".", "_")
            out[f"{key}_max"] = round(max(col), 1) if col else None
            out[f"{key}_mean"] = round(statistics.fmean(col), 1) if col else None
        if self.error:
            out["error"] = self.error
        return out


def _nvidia_smi_static() -> Dict[str, Any]:
    fields = (
        "name,memory.total,power.limit,power.default_limit,power.max_limit,"
        "pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,driver_version"
    )
    keys = fields.split(",")
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True, timeout=10
        ).strip().splitlines()[0]
        vals = [x.strip() for x in line.split(",")]
        return {k.replace(".", "_"): (vals[i] if i < len(vals) else None) for i, k in enumerate(keys)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _bandwidth_probes(cp: Any, np_mod: Any, free_bytes: int) -> Dict[str, Any]:
    """Device-memory copy bandwidth and pinned H2D/D2H bandwidth in GB/s (1e9 bytes)."""
    out: Dict[str, Any] = {}
    sync = cp.cuda.Stream.null.synchronize
    nbytes = int(min(1 << 30, max(64 << 20, int(free_bytes * 0.10))))
    n = nbytes // 8
    a = cp.ones(n, dtype=cp.float64)
    b = cp.empty_like(a)
    cp.copyto(b, a)
    sync()
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        cp.copyto(b, a)
    sync()
    dt = max(time.perf_counter() - t0, 1e-9)
    out["device_copy_gbps"] = round(2.0 * n * 8 * iters / dt / 1e9, 1)
    out["device_copy_bytes"] = n * 8
    del a, b

    nh = int(min(512 << 20, nbytes)) // 8
    mem = cp.cuda.alloc_pinned_memory(nh * 8)
    host = np_mod.frombuffer(mem, dtype=np_mod.float64, count=nh)
    host[:] = 1.0
    dev = cp.empty(nh, dtype=cp.float64)
    dev.set(host)
    sync()
    iters_h = 8
    t0 = time.perf_counter()
    for _ in range(iters_h):
        dev.set(host)
    sync()
    dt = max(time.perf_counter() - t0, 1e-9)
    out["h2d_pinned_gbps"] = round(nh * 8 * iters_h / dt / 1e9, 2)
    dev.get(out=host)
    sync()
    t0 = time.perf_counter()
    for _ in range(iters_h):
        dev.get(out=host)
    sync()
    dt = max(time.perf_counter() - t0, 1e-9)
    out["d2h_pinned_gbps"] = round(nh * 8 * iters_h / dt / 1e9, 2)
    out["pinned_transfer_bytes"] = nh * 8
    del dev, host, mem
    return out


def probe_gpu_capability(project_root: Path, mock: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Measure GPU capability. Run it in an isolated subprocess (parent keeps 0 MB VRAM)."""
    if mock is not None:
        return {
            "gpu_name": str(mock.get("gpu_name", "mock GPU")),
            "compute_cap": mock.get("compute_cap"),
            "total_vram_gb": float(mock.get("total_vram_gb", 79.3)),
            "free_vram_gb": float(mock.get("free_vram_gb", 78.5)),
            "fp32_tflops": mock.get("fp32_tflops"),
            "fp64_tflops": mock.get("fp64_tflops"),
            "fp32_tflops_large": mock.get("fp32_tflops_large"),
            "fp64_tflops_large": mock.get("fp64_tflops_large"),
            "device_copy_gbps": mock.get("device_copy_gbps"),
            "h2d_pinned_gbps": mock.get("h2d_pinned_gbps"),
            "d2h_pinned_gbps": mock.get("d2h_pinned_gbps"),
            "power": mock.get("power", {}),
            "nvidia_smi": mock.get("nvidia_smi", {}),
            "is_mock": True,
        }

    src = str(Path(project_root) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np_mod
    import cupy as cp
    from solver.hardware_probe import probe_gpu_hardware

    t0 = time.perf_counter()
    res: Dict[str, Any] = {"is_mock": False, "nvidia_smi": _nvidia_smi_static()}
    with _NvidiaSmiSampler() as sampler:
        ref = probe_gpu_hardware(matrix_dim=1024)
        large = probe_gpu_hardware(matrix_dim=4096, warmup_iters=1, bench_iters=3)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        try:
            res.update(_bandwidth_probes(cp, np_mod, int(free_b)))
        except Exception as exc:
            res["bandwidth_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    res.update(
        {
            "gpu_name": ref.gpu_name,
            "compute_cap": ref.compute_cap,
            "total_vram_gb": round(total_b / GIB, 3),
            "free_vram_gb": round(free_b / GIB, 3),
            "fp32_tflops": ref.fp32_tflops,
            "fp64_tflops": ref.fp64_tflops,
            "gemm_reference_matrix_dim": 1024,
            "fp32_tflops_large": large.fp32_tflops,
            "fp64_tflops_large": large.fp64_tflops,
            "gemm_large_matrix_dim": 4096,
            "power": sampler.summary(),
            "probe_wall_s": round(time.perf_counter() - t0, 2),
        }
    )
    return res


# ---------------------------------------------------------------------------
# Admission decisions
# ---------------------------------------------------------------------------


def parse_gate_overrides(spec: str) -> Set[str]:
    """Parse a comma-separated override list such as 'ram,cpu'; unknown names raise."""
    names = {tok.strip().lower() for tok in str(spec or "").split(",") if tok.strip()}
    unknown = sorted(names - set(CHECK_SPECS))
    if unknown:
        raise ValueError(f"Unknown --gate_override check(s) {unknown}; valid: {sorted(CHECK_SPECS)}")
    return names


def evaluate_checks(
    measured: Dict[str, Any],
    check_names: Sequence[str],
    overrides: Iterable[str] = (),
    override_all: bool = False,
) -> Dict[str, Any]:
    """Apply the hard/warn thresholds; record measured value, thresholds, verdict and override."""
    ov = set(overrides)
    checks: List[Dict[str, Any]] = []
    failures: List[str] = []
    warnings: List[str] = []
    overridden_failures: List[str] = []
    for name in check_names:
        spec = CHECK_SPECS[name]
        val = measured.get(spec["metric"])
        is_override = bool(override_all or name in ov)
        entry: Dict[str, Any] = {
            "check": name,
            "metric": spec["metric"],
            "unit": spec["unit"],
            "direction": spec["direction"],
            "measured": val,
            "fail_threshold": spec["fail"],
            "warn_threshold": spec["warn"],
            "override_requested": is_override,
            "overridden": False,
        }
        if val is None:
            entry["verdict"] = "UNMEASURED"
            warnings.append(f"{name}: {spec['metric']} could not be measured")
        else:
            v = float(val)
            if spec["direction"] == "min":
                bad = v < spec["fail"]
                weak = spec["warn"] is not None and v < spec["warn"]
                rel = "<"
            else:
                bad = v > spec["fail"]
                weak = spec["warn"] is not None and v > spec["warn"]
                rel = ">"
            if bad:
                msg = f"{name}: {spec['metric']}={v:g} {spec['unit']} {rel} hard limit {spec['fail']:g}"
                if is_override:
                    entry["verdict"] = "OVERRIDDEN"
                    entry["overridden"] = True
                    overridden_failures.append(msg)
                else:
                    entry["verdict"] = "FAIL"
                    failures.append(msg)
            elif weak:
                entry["verdict"] = "WARN"
                warnings.append(f"{name}: {spec['metric']}={v:g} {spec['unit']} {rel} target {spec['warn']:g}")
            else:
                entry["verdict"] = "PASS"
        checks.append(entry)
    if failures:
        status = "FAIL"
    elif overridden_failures:
        status = "OVERRIDDEN"
    elif warnings:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "gate_version": GATE_VERSION,
        "status": status,
        "checks": checks,
        "failures": failures,
        "overridden_failures": overridden_failures,
        "warnings": warnings,
        "override_all": bool(override_all),
        "overrides": sorted(ov),
    }


def vram_scaled_ram_floor_gib(vram_gb: float) -> float:
    """RAM floor scaled to the VRAM, recorded for comparison only."""
    if vram_gb > 128.0:
        return 250.0
    if vram_gb > 48.0:
        return max(160.0, 2.0 * vram_gb)
    return 2.5 * vram_gb


# ---------------------------------------------------------------------------
# Health reference
# ---------------------------------------------------------------------------


def default_reference_path() -> Path:
    return Path(__file__).resolve().parent / REFERENCE_FILE_NAME


def load_capability_reference(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path is not None else default_reference_path()
    if not p.is_file():
        return {"schema": REFERENCE_SCHEMA, "references": {}, "missing_file": p.name}
    return json.loads(p.read_text(encoding="utf-8"))


def compare_with_reference(
    hw_id: str, measured: Dict[str, Any], reference: Dict[str, Any], ratio: float = ANOMALY_RATIO
) -> Dict[str, Any]:
    """Flag a capability_anomaly when a measured value falls below ratio x reference median."""
    ref = (reference.get("references") or {}).get(hw_id)
    if not ref:
        return {"status": "no_reference", "hw_id": hw_id, "anomalies": [], "ratios": {}}
    ratios: Dict[str, Optional[float]] = {}
    anomalies: List[str] = []
    for key in REFERENCE_METRICS:
        r_val = ref.get(key)
        m_val = measured.get(key)
        if r_val is None or m_val is None or float(r_val) <= 0.0:
            ratios[key] = None
            continue
        q = round(float(m_val) / float(r_val), 4)
        ratios[key] = q
        if q < ratio:
            anomalies.append(f"{key}={float(m_val):g} is {100.0 * q:.0f}% of the {hw_id} reference {float(r_val):g}")
    return {
        "status": "capability_anomaly" if anomalies else "consistent",
        "hw_id": hw_id,
        "ratio_threshold": ratio,
        "ratios": ratios,
        "anomalies": anomalies,
        "reference_n_samples": ref.get("n_samples"),
    }


def build_capability_reference(results_root: Path, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Median hardware_profile per hw_id over results/**/env.json (read only)."""
    results_root = Path(results_root)
    base = Path(repo_root) if repo_root is not None else results_root.parent
    groups: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for env_path in sorted(results_root.rglob("env.json")):
        try:
            env = json.loads(env_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        hp = env.get("hardware_profile") if isinstance(env, dict) else None
        if not isinstance(hp, dict) or hp.get("is_mock") or hp.get("fp64_tflops") is None:
            continue
        hw_id = str(env.get("hw_id") or env_path.parent.parent.name)
        try:
            rel = env_path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            rel = env_path.name
        groups.setdefault(hw_id, []).append((rel, hp))
    refs: Dict[str, Any] = {}
    for hw_id, items in sorted(groups.items()):
        entry: Dict[str, Any] = {
            "gpu_name": items[0][1].get("gpu_name"),
            "compute_cap": items[0][1].get("compute_cap"),
            "n_samples": len(items),
        }
        for key in REFERENCE_METRICS:
            vals = [float(hp[key]) for _, hp in items if hp.get(key) is not None]
            entry[key] = round(statistics.median(vals), 4) if vals else None
        refs[hw_id] = entry
    return {
        "schema": REFERENCE_SCHEMA,
        "generated_utc": _utc_now(),
        "method": "median of hardware_profile from solver.hardware_probe.probe_gpu_hardware(matrix_dim=1024) per hw_id",
        "source": "hardware_profile blocks of results/**/env.json",
        "anomaly_ratio": ANOMALY_RATIO,
        "metrics": list(REFERENCE_METRICS),
        "references": refs,
    }


# ---------------------------------------------------------------------------
# Peak host RAM sampler (compute phase)
# ---------------------------------------------------------------------------


_WORKER_FLAG = "--single_worker_json"
_WORKER_RE = re.compile(r"in_(.+)\.json$")


class HostRamSampler:
    """Sample the host RAM of the compute process tree, with per-task attribution.

    Every interval the RSS of all descendants of root_pid is summed (/proc/<pid>/statm);
    unified_runner worker subprocesses are recognized by their --single_worker_json
    argument (artifacts/in_<task_id>.json) and their subtree RSS is kept per task. On stop
    the cgroup peak (v2 memory.peak, v1 memory.max_usage_in_bytes) and getrusage SELF and
    CHILDREN maxima are added. Failures are recorded, never raised.
    """

    def __init__(
        self,
        interval_s: float = 2.0,
        root_pid: Optional[int] = None,
        proc_root: Path = Path("/proc"),
        cgroup_root: Path = Path("/sys/fs/cgroup"),
    ) -> None:
        self.interval_s = float(interval_s)
        self.root_pid = int(root_pid if root_pid is not None else os.getpid())
        self.proc_root = Path(proc_root)
        self.cgroup_root = Path(cgroup_root)
        try:
            self.page_size = int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, ValueError, OSError):
            self.page_size = 4096
        self.tree_peak_bytes = 0
        self.cgroup_current_peak_bytes = 0
        self.per_task_peak_bytes: Dict[str, int] = {}
        self.n_samples = 0
        self.errors: List[str] = []
        self.started_utc: Optional[str] = None
        self.stopped_utc: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _proc_table(self) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, List[str]]]:
        ppid: Dict[int, int] = {}
        rss: Dict[int, int] = {}
        cmd: Dict[int, List[str]] = {}
        try:
            entries = [e for e in os.listdir(self.proc_root) if e.isdigit()]
        except OSError:
            return ppid, rss, cmd
        for e in entries:
            pid = int(e)
            d = self.proc_root / e
            stat = _read_text(d / "stat")
            statm = _read_text(d / "statm")
            if not stat or not statm:
                continue
            try:
                ppid[pid] = int(stat.rsplit(")", 1)[1].split()[1])
                rss[pid] = int(statm.split()[1]) * self.page_size
            except (IndexError, ValueError):
                continue
            raw_cmd = _read_text(d / "cmdline") or ""
            if _WORKER_FLAG in raw_cmd:
                cmd[pid] = [tok for tok in raw_cmd.split("\x00") if tok]
        return ppid, rss, cmd

    @staticmethod
    def _subtree(root: int, children: Dict[int, List[int]]) -> List[int]:
        out: List[int] = []
        stack = [root]
        while stack:
            p = stack.pop()
            out.append(p)
            stack.extend(children.get(p, []))
        return out

    def _read_cgroup_bytes(self, names: Sequence[str]) -> Optional[int]:
        for name in names:
            raw = (_read_text(self.cgroup_root / name) or "").strip()
            if raw.isdigit():
                return int(raw)
        return None

    def sample_once(self) -> None:
        ppid, rss, cmd = self._proc_table()
        children: Dict[int, List[int]] = {}
        for pid, parent in ppid.items():
            children.setdefault(parent, []).append(pid)
        tree = self._subtree(self.root_pid, children)
        total = sum(rss.get(p, 0) for p in tree)
        self.tree_peak_bytes = max(self.tree_peak_bytes, total)
        tree_set = set(tree)
        for pid, toks in cmd.items():
            if pid not in tree_set:
                continue
            try:
                path = toks[toks.index(_WORKER_FLAG) + 1]
            except (ValueError, IndexError):
                continue
            m = _WORKER_RE.search(Path(path).name)
            if not m:
                continue
            sub = sum(rss.get(p, 0) for p in self._subtree(pid, children))
            tid = m.group(1)
            self.per_task_peak_bytes[tid] = max(self.per_task_peak_bytes.get(tid, 0), sub)
        cur = self._read_cgroup_bytes(("memory.current", "memory/memory.usage_in_bytes"))
        if cur is not None:
            self.cgroup_current_peak_bytes = max(self.cgroup_current_peak_bytes, cur)
        self.n_samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception as exc:
                if len(self.errors) < 5:
                    self.errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
            self._stop.wait(self.interval_s)

    def start(self) -> "HostRamSampler":
        self.started_utc = _utc_now()
        self._thread = threading.Thread(target=self._loop, name="adaqc_host_ram_sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(10.0, 3 * self.interval_s))
        try:
            self.sample_once()
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
        self.stopped_utc = _utc_now()
        return self.result()

    def result(self) -> Dict[str, Any]:
        ru_self: Optional[int] = None
        ru_children: Optional[int] = None
        try:
            import resource

            # Linux reports ru_maxrss in KiB; CHILDREN is the largest waited-for descendant.
            ru_self = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            ru_children = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
        except Exception as exc:
            self.errors.append(f"getrusage: {type(exc).__name__}")
        cg_peak = self._read_cgroup_bytes(("memory.peak", "memory/memory.max_usage_in_bytes"))

        def gib(b: Optional[int]) -> Optional[float]:
            return round(b / GIB, 3) if b is not None else None

        candidates = [b for b in (self.tree_peak_bytes, ru_self, ru_children) if b]
        return {
            "peak_host_ram_gib": gib(max(candidates)) if candidates else None,
            "process_tree_rss_peak_gib": gib(self.tree_peak_bytes),
            "rusage_self_maxrss_gib": gib(ru_self),
            "rusage_children_maxrss_gib": gib(ru_children),
            "cgroup_memory_current_peak_gib": gib(self.cgroup_current_peak_bytes or None),
            "cgroup_memory_peak_gib": gib(cg_peak),
            "cgroup_memory_peak_scope": "container lifetime, includes page cache",
            "per_task_peak_rss_gib": {k: gib(v) for k, v in sorted(self.per_task_peak_bytes.items())},
            "sample_interval_s": self.interval_s,
            "n_samples": self.n_samples,
            "started_utc": self.started_utc,
            "stopped_utc": self.stopped_utc,
            "method": "max of sampled process-tree RSS and getrusage SELF/CHILDREN maxrss",
            "errors": list(self.errors),
        }


def merge_host_ram_usage(out_dir: Path, run_result: Dict[str, Any], run_label: str = "") -> Dict[str, Any]:
    """Persist per-run results and the latest per-task peaks in out_dir/host_ram_usage.json."""
    path = Path(out_dir) / "host_ram_usage.json"
    data: Dict[str, Any] = {"schema": "adaqc_host_ram_usage", "runs": [], "per_task_peak_rss_gib": {}}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    run = dict(run_result)
    run["run_label"] = run_label
    data.setdefault("runs", []).append(run)
    per_task = data.setdefault("per_task_peak_rss_gib", {})
    per_task.update({k: v for k, v in (run_result.get("per_task_peak_rss_gib") or {}).items() if v is not None})
    peaks = [r.get("peak_host_ram_gib") for r in data["runs"] if r.get("peak_host_ram_gib") is not None]
    data["max_peak_host_ram_gib"] = max(peaks) if peaks else None
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data


def annotate_summary_csv(csv_path: Path, per_task_gib: Dict[str, Any], column: str = "peak_host_rss_gib") -> int:
    """Add (or refresh) a per-task peak host RSS column; returns the number of annotated rows."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "task_id" not in fields:
        return 0
    if column not in fields:
        fields.append(column)
    n = 0
    for row in rows:
        val = per_task_gib.get(str(row.get("task_id")))
        row[column] = "" if val is None else f"{float(val):.3f}"
        n += int(val is not None)
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(csv_path)
    return n


# ---------------------------------------------------------------------------
# CLI: isolated GPU probe worker and reference builder
# ---------------------------------------------------------------------------


def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AdaQC hardware checks.")
    ap.add_argument("--gpu_probe_out", type=str, default="", help="Run the GPU probe and write JSON here.")
    ap.add_argument("--project_root", type=str, default="", help="Project root (for solver.hardware_probe).")
    ap.add_argument("--build_reference", action="store_true", help="Build capability_reference.json from results/.")
    ap.add_argument("--results_root", type=str, default="", help="results/ directory for --build_reference.")
    ap.add_argument("--out", type=str, default="", help="Output path for --build_reference.")
    args = ap.parse_args(argv)

    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
    if args.gpu_probe_out:
        out = Path(args.gpu_probe_out)
        try:
            res = probe_gpu_capability(root)
        except Exception as exc:
            res = {"probe_error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        out.write_text(json.dumps(res, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return 0
    if args.build_reference:
        results_root = Path(args.results_root).resolve() if args.results_root else root / "results"
        ref = build_capability_reference(results_root, repo_root=root)
        out = Path(args.out) if args.out else default_reference_path()
        out.write_bytes((json.dumps(ref, indent=2, ensure_ascii=True) + "\n").encode("utf-8"))
        summary = {k: {m: v.get(m) for m in REFERENCE_METRICS} for k, v in ref["references"].items()}
        print(json.dumps(summary, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(_main())
