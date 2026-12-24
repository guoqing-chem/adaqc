#!/usr/bin/env python3
"""
Stock Traditional FP64 GPU4PySCF Baseline Runner (`src/baseline/run_traditional_task.py`).

Provides two execution modes:
  1. Single-task worker mode (`--single_task_json`):
     Runs exactly one quantum chemistry task in a fresh, isolated Python/CUDA process using
     unmodified native FP64 `GPU4PySCF` (Ozaki emulation explicitly unset, zero mixed-precision
     kernel patching). Overlap matrix conditioning (`cond_s`) is evaluated before starting the
     compute/power window, and all persistent disk writes (`.grad.npy`, `.hess.json`, `.log`)
     occur after stopping the GPU timer and 100 ms `pynvml` power integrator.
  2. Batch harness mode (`--benchmark`):
     Runs a one-time CuPy/CUDA JIT warmup probe into a shared `CUPY_CACHE_DIR`, iterates over
     pending tasks (verified for both JSONL status and persisted derivative artifacts), spawns
     an isolated subprocess per task (`os.setsid` / process-group timeout & CUDA OOM isolation),
     and atomically updates `results.jsonl`, `summary.csv`, and `env.json`.
"""

from __future__ import annotations

import argparse
import functools
import gc
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _THIS_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from baseline.task_records import (
    is_record_artifacts_complete,
    parse_pyscf_log_text,
    write_summary_csv,
)

HARTREE_TO_KCAL = 627.5094740631
CM1_TO_HARTREE = 1.0 / 219474.63136320

DOUBLE_HYBRID_SPECS = {
    "b2plyp": {"scf_xc": "0.53*HF + 0.47*B88, 0.73*LYP", "pt2_c": 0.27},
    "pbe0-dh": {"scf_xc": "0.5*HF + 0.5*PBE, 0.875*PBE", "pt2_c": 0.125},
    "b2gp-plyp": {"scf_xc": "0.65*HF + 0.35*B88, 0.64*LYP", "pt2_c": 0.36},
}

VV10_FUNCTIONALS = {"wb97m-v", "wb97x-v", "b97m-v", "wb97m_v", "wb97x_v", "b97m_v"}

HEAVY_ELEMENTS_GT36 = {
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
}

_FALLBACK_H2O_XYZ = (
    "O   0.000000   0.000000   0.117300\n"
    "H   0.000000   0.757200  -0.469200\n"
    "H   0.000000  -0.757200  -0.469200"
)


class PowerMonitor:
    """Background 100 ms NVML power sampler separating steady-state compute energy from JIT compile windows."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.10) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        # Each sample is (timestamp_s, watts, is_jit_compiling)
        self._samples: List[Tuple[float, float, bool]] = []
        self._in_jit: bool = False
        self._running: bool = False
        self._nvml = None
        self._handle = None
        self.available = False

    def start(self) -> "PowerMonitor":
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml = pynvml
            self.available = True
            with self._lock:
                self._in_jit = False
                self._running = True
                self._samples = [(time.perf_counter(), self._read_watts(), False)]
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            self.available = False
            self._running = False
        return self

    def _read_watts(self) -> float:
        return float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0

    def mark_jit_state(self, is_compiling: bool) -> None:
        """Record exact boundary samples when CuPy NVRTC/NVCC compilation starts or stops."""
        if not self.available:
            return
        flag = bool(is_compiling)
        with self._lock:
            if not self._running or flag == self._in_jit:
                return
            try:
                now = time.perf_counter()
                w = self._read_watts()
                # Close the previous segment at exact transition boundary, then open the new segment
                self._samples.append((now, w, self._in_jit))
                self._samples.append((now, w, flag))
            except Exception:
                pass
            self._in_jit = flag

    def _loop(self) -> None:
        while not self._stop_evt.wait(self.interval_s):
            try:
                with self._lock:
                    if not self._running:
                        break
                    self._samples.append((time.perf_counter(), self._read_watts(), self._in_jit))
            except Exception:
                break

    def stop(self) -> Dict[str, Any]:
        if not self.available:
            return {
                "nvml_available": False,
                "avg_power_w": None,
                "peak_power_w": None,
                "energy_joules": None,
                "energy_kwh": None,
                "energy_jit_joules": None,
                "energy_total_wall_joules": None,
                "avg_power_total_wall_w": None,
            }
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            try:
                self._samples.append((time.perf_counter(), self._read_watts(), self._in_jit))
            except Exception:
                pass
            self._running = False
            samples = list(self._samples)
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

        energy_steady_j = 0.0
        energy_jit_j = 0.0
        span_steady_t = 0.0
        span_jit_t = 0.0
        for idx in range(1, len(samples)):
            t0, p0, c0 = samples[idx - 1]
            t1, p1, c1 = samples[idx]
            dt = max(0.0, t1 - t0)
            de = 0.5 * (p0 + p1) * dt
            if c0 and c1:
                energy_jit_j += de
                span_jit_t += dt
            else:
                energy_steady_j += de
                span_steady_t += dt

        energy_total_wall_j = energy_steady_j + energy_jit_j
        span_total_t = span_steady_t + span_jit_t
        all_watts = [p for _, p, _ in samples]
        steady_watts = [p for _, p, c in samples if not c]
        if span_steady_t > 1e-6:
            avg_steady_w = round(energy_steady_j / span_steady_t, 2)
        elif steady_watts:
            avg_steady_w = round(steady_watts[0], 2)
        elif span_total_t > 1e-6:
            avg_steady_w = round(energy_total_wall_j / span_total_t, 2)
        else:
            avg_steady_w = round(all_watts[0], 2) if all_watts else None

        avg_wall_w = (
            round(energy_total_wall_j / span_total_t, 2)
            if span_total_t > 1e-6
            else (round(all_watts[0], 2) if all_watts else None)
        )
        peak_w = round(max(steady_watts), 2) if steady_watts else (round(max(all_watts), 2) if all_watts else None)
        return {
            "nvml_available": True,
            "avg_power_w": avg_steady_w,
            "peak_power_w": peak_w,
            "energy_joules": round(energy_steady_j, 3),
            "energy_kwh": round(energy_steady_j / 3.6e6, 7),
            "energy_jit_joules": round(energy_jit_j, 3),
            "energy_total_wall_joules": round(energy_total_wall_j, 3),
            "avg_power_total_wall_w": avg_wall_w,
        }


class _NvrtcCompileTimer:
    """Non-intrusively measures wall-clock seconds spent inside genuine CuPy NVRTC / NVCC compilations.

    Hooks all 4 CuPy cache-miss compiler entry points (``_compile_using_nvrtc_no_warning``,
    ``compile_using_nvrtc``, ``compile_using_nvcc``, ``compile_using_hipcc``), ignores empty
    ``preprocess.cu`` banner probes, supports cooperative nesting across modules, and notifies
    an optional ``on_state_change(compiling: bool)`` callback (e.g. ``PowerMonitor.mark_jit_state``).
    """

    _cache_miss_only: bool = True
    _cooperative_nesting: bool = True
    _HOOK_ATTRS: Tuple[str, ...] = (
        "_compile_using_nvrtc_no_warning",
        "compile_using_nvrtc",
        "compile_using_nvcc",
        "compile_using_hipcc",
    )

    def __init__(
        self,
        enabled: bool = True,
        on_state_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.on_state_change = on_state_change
        self.total_compile_s = 0.0
        self.compile_calls = 0
        self._c_comp: Any = None
        self._registered: bool = False

    def _notify_state(self, is_compiling: bool) -> None:
        cb = self.on_state_change
        if callable(cb):
            try:
                cb(bool(is_compiling))
            except Exception:
                pass

    @classmethod
    def _ensure_installed(cls, c_comp: Any) -> None:
        if getattr(c_comp, "_adaqc_nvrtc_hooks", False):
            return
        origs: List[Tuple[str, Any]] = []
        setattr(c_comp, "_adaqc_nvrtc_active_timers", [])
        setattr(c_comp, "_adaqc_nvrtc_depth", 0)
        for attr_name in cls._HOOK_ATTRS:
            fn = getattr(c_comp, attr_name, None)
            if not callable(fn):
                continue

            def _make_wrap(orig: Any) -> Any:
                @functools.wraps(orig)
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    src_arg = args[0] if len(args) > 0 else kwargs.get("source", None)
                    fname_arg = args[3] if len(args) > 3 else kwargs.get("filename", "")
                    is_empty_preprocess = (
                        (isinstance(src_arg, str) and len(src_arg.strip()) == 0)
                        or str(fname_arg) == "preprocess.cu"
                    )
                    depth = int(getattr(c_comp, "_adaqc_nvrtc_depth", 0))
                    is_outer = (depth == 0) and (not is_empty_preprocess)
                    setattr(c_comp, "_adaqc_nvrtc_depth", depth + 1)
                    active_snapshot: List[Any] = []
                    t0 = 0.0
                    if is_outer:
                        active_snapshot = list(getattr(c_comp, "_adaqc_nvrtc_active_timers", ()))
                        for t_obj in active_snapshot:
                            t_obj._notify_state(True)
                        t0 = time.perf_counter()
                    try:
                        return orig(*args, **kwargs)
                    finally:
                        cur_depth = int(getattr(c_comp, "_adaqc_nvrtc_depth", 1))
                        setattr(c_comp, "_adaqc_nvrtc_depth", max(0, cur_depth - 1))
                        if is_outer:
                            dt = max(0.0, time.perf_counter() - t0)
                            seen_ids = set()
                            for t_obj in active_snapshot:
                                tid = id(t_obj)
                                if tid in seen_ids:
                                    continue
                                seen_ids.add(tid)
                                t_obj.total_compile_s += dt
                                t_obj.compile_calls += 1
                                t_obj._notify_state(False)

                _wrapped._nvrtc_timed_wrap = True  # type: ignore[attr-defined]
                _wrapped._nvrtc_timed_wrap_nested = True  # type: ignore[attr-defined]
                return _wrapped

            setattr(c_comp, attr_name, _make_wrap(fn))
            origs.append((attr_name, fn))
        setattr(c_comp, "_adaqc_nvrtc_origs", origs)
        setattr(c_comp, "_adaqc_nvrtc_hooks", True)

    @classmethod
    def _uninstall_if_idle(cls, c_comp: Any) -> None:
        timers = getattr(c_comp, "_adaqc_nvrtc_active_timers", None)
        if timers:
            return
        origs = getattr(c_comp, "_adaqc_nvrtc_origs", None) or []
        for attr_name, orig_fn in reversed(origs):
            try:
                setattr(c_comp, attr_name, orig_fn)
            except Exception:
                pass
        try:
            setattr(c_comp, "_adaqc_nvrtc_origs", [])
            setattr(c_comp, "_adaqc_nvrtc_hooks", False)
            setattr(c_comp, "_adaqc_nvrtc_depth", 0)
        except Exception:
            pass

    def __enter__(self) -> "_NvrtcCompileTimer":
        if not self.enabled:
            return self
        try:
            import cupy.cuda.compiler as c_comp  # type: ignore

            self._ensure_installed(c_comp)
            timers = getattr(c_comp, "_adaqc_nvrtc_active_timers", None)
            if isinstance(timers, list):
                timers.append(self)
                self._c_comp = c_comp
                self._registered = True
        except Exception:
            self._c_comp = None
            self._registered = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._registered and self._c_comp is not None:
            try:
                timers = getattr(self._c_comp, "_adaqc_nvrtc_active_timers", None)
                if isinstance(timers, list) and self in timers:
                    timers.remove(self)
                self._uninstall_if_idle(self._c_comp)
            except Exception:
                pass
        self._registered = False
        self._c_comp = None
        return False


def _count_cubin_files(cache_dir: Optional[Path]) -> int:
    if cache_dir is None or not cache_dir.is_dir():
        return 0
    try:
        return sum(1 for p in cache_dir.iterdir() if p.is_file() and p.suffix == ".cubin")
    except Exception:
        return 0


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    tokens = ("outofmemory", "out of memory", "cudaerrormemoryallocation", "std::bad_alloc", "memory allocation failed")
    return any(tok in text for tok in tokens)


def _to_numpy_fp64(arr: Any) -> np.ndarray:
    if hasattr(arr, "get"):
        return np.asarray(arr.get(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _resolve_ecp_arg(ecp_flag: str, basis: str, xyz_path: Path) -> Any:
    if not ecp_flag:
        return None
    low = ecp_flag.lower()
    if low in ("def2-ecp", "auto", "true", "1") or low.startswith("def2-"):
        ecp_name = basis.lower() if basis.lower() in ("def2-svp", "def2-tzvp", "def2-tzvpp", "def2-qzvp") else "def2-tzvp"
        lines = [ln.strip() for ln in xyz_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        natoms = int(lines[0])
        heavy = sorted({ln.split()[0].capitalize() for ln in lines[2 : 2 + natoms] if ln.split()[0].capitalize() in HEAVY_ELEMENTS_GT36})
        return {sym: ecp_name for sym in heavy} if heavy else None
    return ecp_flag


def _resolve_auxbasis(mol: Any, mp2fit: bool = False) -> Any:
    from pyscf import df

    try:
        aux = df.addons.make_auxbasis(mol, mp2fit=mp2fit)
        _ = df.addons.make_auxmol(mol, auxbasis=aux)
        return aux
    except Exception:
        return "weigend"


def _query_gpu_device() -> Tuple[str, float, int]:
    import cupy as cp

    dev = cp.cuda.Device()
    cc_str = str(dev.compute_capability)
    cc_val = float(f"{cc_str[:-1]}.{cc_str[-1]}") if len(cc_str) >= 2 else float(cc_str)
    if cc_val < 8.0:
        raise RuntimeError(f"Unsupported GPU compute capability sm_{cc_str}; requires Ampere sm_80 or newer.")
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    raw_name = props["name"]
    gpu_name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
    return gpu_name, cc_val, int(dev.id)


def _query_software_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"pyscf_version": "", "gpu4pyscf_version": "", "cupy_version": ""}
    try:
        import pyscf  # type: ignore

        versions["pyscf_version"] = str(getattr(pyscf, "__version__", ""))
    except Exception:
        pass
    try:
        import gpu4pyscf  # type: ignore

        versions["gpu4pyscf_version"] = str(getattr(gpu4pyscf, "__version__", ""))
    except Exception:
        pass
    try:
        import cupy  # type: ignore

        versions["cupy_version"] = str(getattr(cupy, "__version__", ""))
    except Exception:
        pass
    return versions


def _run_stock_dfmp2(
    mf: Any,
    mol: Any,
    ri_aux: Any,
    scs: bool = False,
    frozen_core: Any = False,
) -> float:
    from gpu4pyscf.mp import dfmp2 as gpu_dfmp2

    n_frozen = 0
    if frozen_core is True or str(frozen_core).strip().lower() in ("true", "auto", "chemcore"):
        from pyscf.data import elements

        n_frozen = max(0, int(elements.chemcore(mol)))
    elif frozen_core not in (None, False, 0) and str(frozen_core).strip().lower() not in ("", "0", "false", "none"):
        n_frozen = max(0, int(frozen_core))
    frozen_arg: Any = int(n_frozen) if n_frozen > 0 else None

    init_sig = inspect.signature(gpu_dfmp2.DFMP2.__init__)
    init_kwargs: Dict[str, Any] = {}
    if "frozen" in init_sig.parameters and frozen_arg is not None:
        init_kwargs["frozen"] = frozen_arg
    if "auxbasis" in init_sig.parameters:
        pt = gpu_dfmp2.DFMP2(mf, auxbasis=ri_aux, **init_kwargs)
    else:
        from gpu4pyscf import df as gpu_df

        pt = gpu_dfmp2.DFMP2(mf, **init_kwargs)
        pt.with_df = gpu_df.DF(mol, auxbasis=ri_aux)

    if frozen_arg is not None and "frozen" not in init_kwargs and hasattr(pt, "frozen"):
        pt.frozen = frozen_arg
    if hasattr(pt, "with_t2"):
        pt.with_t2 = False
    kern_sig = inspect.signature(pt.kernel)
    res = pt.kernel(with_t2=False) if "with_t2" in kern_sig.parameters else pt.kernel()
    e_corr = float(pt.e_corr) if getattr(pt, "e_corr", None) is not None else float(res[0] if isinstance(res, tuple) else res)
    if scs:
        e_os = float(getattr(pt, "e_corr_os", np.nan))
        e_ss = float(getattr(pt, "e_corr_ss", np.nan))
        if np.isfinite(e_os) and np.isfinite(e_ss):
            e_corr = 1.2 * e_os + (1.0 / 3.0) * e_ss
    return e_corr


def execute_jit_warmup_probe(project_root: Path) -> Dict[str, Any]:
    """Run a tiny H2O wB97M-V/def2-SVP DF-DFT + gradient warmup to populate CUPY_CACHE_DIR."""
    os.environ.pop("CUBLAS_EMULATION_STRATEGY", None)
    gpu_name, cc_val, _ = _query_gpu_device()
    sw = _query_software_versions()

    import cupy as cp
    from pyscf import dft, gto

    h2o_xyz = project_root / "benchmarks" / "molecules" / "h2o.xyz"
    atom_spec: Any = str(h2o_xyz) if h2o_xyz.is_file() else _FALLBACK_H2O_XYZ

    t0 = time.perf_counter()
    mol = gto.M(atom=atom_spec, basis="def2-svp", charge=0, spin=0, verbose=0)
    mf = dft.RKS(mol, xc="wb97m-v")
    mf.grids.level = 1
    if hasattr(mf, "nlc") and not mf.nlc:
        mf.nlc = "vv10"
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-7
    mf.max_cycle = 30
    mf = mf.density_fit(auxbasis=_resolve_auxbasis(mol, mp2fit=False)).to_gpu()
    _ = float(mf.kernel())
    _ = _to_numpy_fp64(mf.nuc_grad_method().kernel())
    cp.cuda.Stream.null.synchronize()
    warmup_s = round(time.perf_counter() - t0, 4)

    return {
        "gpu_name": gpu_name,
        "compute_cap": cc_val,
        "pyscf_version": sw["pyscf_version"],
        "gpu4pyscf_version": sw["gpu4pyscf_version"],
        "cupy_version": sw["cupy_version"],
        "cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR", ""),
        "warmup_wall_s": warmup_s,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _run_warmup_subprocess(project_root: Path, env: Dict[str, str], artifacts_dir: Path) -> Dict[str, Any]:
    warmup_out = artifacts_dir / "warmup_env.json"
    if warmup_out.exists():
        warmup_out.unlink()
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--project_root",
        str(project_root),
        "--warmup_probe",
        "--single_out_json",
        str(warmup_out),
    ]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if proc.returncode != 0 or not warmup_out.is_file():
        raise RuntimeError(f"JIT warmup probe failed (code={proc.returncode}): {(proc.stdout or '')[-400:]}")
    info = json.loads(warmup_out.read_text(encoding="utf-8"))
    warmup_out.unlink(missing_ok=True)
    return info


def execute_single_traditional_task(
    task: Dict[str, Any],
    project_root: Path,
    hw_id: str,
    artifacts_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Execute a single benchmark task in pure stock FP64 GPU4PySCF mode."""
    # Strictly disable Ozaki tensor-core emulation for pure stock FP64 baseline
    os.environ.pop("CUBLAS_EMULATION_STRATEGY", None)

    gpu_name, cc_val, dev_id = _query_gpu_device()
    sw = _query_software_versions()
    import cupy as cp
    from pyscf import dft, gto, scf
    from pyscf.hessian import thermo

    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    tid = str(task["task_id"])
    scratch_logs_dir = artifacts_dir / "logs"
    scratch_logs_dir.mkdir(parents=True, exist_ok=True)
    local_log_path = scratch_logs_dir / f"{tid}.log"

    record: Dict[str, Any] = {
        "task_id": tid,
        "mol_id": task["mol_id"],
        "domain": task["domain"],
        "op_class": task["op_class"],
        "scale_tier": task["scale_tier"],
        "hw_id": hw_id,
        "gpu_name": gpu_name,
        "compute_cap": cc_val,
        "solver_mode": "traditional_baseline",
        "record_origin": "measured_fresh_traditional",
        "pyscf_version": sw["pyscf_version"],
        "gpu4pyscf_version": sw["gpu4pyscf_version"],
        "method": task["method"],
        "xc": task["xc"],
        "basis": task["basis"],
        "solvent": task["solvent"],
        "charge": int(task["charge"]),
        "spin": int(task["spin"]),
        "ecp": task.get("ecp", ""),
        "grad_requested": bool(task["grad"]),
        "hess_requested": bool(task["hessian"]),
        "status": "ERROR",
        "error_msg": "",
        "natoms": int(task["natoms"]),
        "nao": int(task["nao"]),
        "max_l": int(task["max_l"]),
        "max_nprim": int(task["max_nprim"]),
        "cond_s": None,
        "min_eig_s": None,
        "scf_converged": False,
        "scf_cycles": 0,
        "e_scf_eh": None,
        "e_corr_eh": 0.0,
        "e_tot_eh": None,
        "t_total_s": None,
        "t_jit_compile_s": 0.0,
        "nvrtc_compile_calls": 0,
        "t_steady_s": None,
        "t_scf_s": None,
        "t_mp2_s": None,
        "t_grad_s": None,
        "t_hess_s": None,
        "t_init_log_s": None,
        "t_jk_log_s": None,
        "t_vxc_log_s": None,
        "t_eigh_log_s": None,
        "new_cubins_compiled": 0,
        "peak_mem_gb": None,
        "grad_file": None,
        "grad_rms_eh_bohr": None,
        "grad_max_eh_bohr": None,
        "hess_file": None,
        "n_imag": None,
        "lowest_freq_cm1": None,
        "zpe_eh": None,
        "nvml_available": False,
        "avg_power_w": None,
        "peak_power_w": None,
        "energy_joules": None,
        "energy_kwh": None,
        "energy_jit_joules": None,
        "energy_total_wall_joules": None,
        "avg_power_total_wall_w": None,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # --- Pre-Compute Stage (Isolated OUTSIDE GPU compute timer and PowerMonitor) ---
    xyz_path = project_root / task["xyz"]
    ecp_arg = _resolve_ecp_arg(task.get("ecp", ""), task["basis"], xyz_path)
    mol = gto.M(
        atom=str(xyz_path),
        basis=task["basis"],
        ecp=ecp_arg,
        charge=int(task["charge"]),
        spin=int(task["spin"]),
        verbose=4,
        output=str(local_log_path),
    )

    # Evaluate overlap conditioning in native FP64 on GPU (< 5 ms) before timing compute
    ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    ovlp_gpu = cp.asarray(ovlp, dtype=cp.float64)
    s_eigs_gpu = cp.linalg.eigvalsh(ovlp_gpu)
    s_eigs = s_eigs_gpu.get()
    record["min_eig_s"] = float(s_eigs[0])
    record["cond_s"] = float(s_eigs[-1] / max(s_eigs[0], 1e-300))
    del ovlp, ovlp_gpu, s_eigs_gpu, s_eigs
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()

    cache_env = os.environ.get("CUPY_CACHE_DIR", "").strip()
    cupy_cache_dir = Path(cache_env) if cache_env else None
    cubin_before = _count_cubin_files(cupy_cache_dir)

    free_b0, total_b = cp.cuda.Device(dev_id).mem_info
    base_used_b = total_b - free_b0
    peak_used_b = 0

    def _sample_vram() -> None:
        nonlocal peak_used_b
        fb, tb = cp.cuda.Device(dev_id).mem_info
        used_now = max(0, (tb - fb) - base_used_b)
        pool_tot = cp.get_default_memory_pool().total_bytes()
        peak_used_b = max(peak_used_b, used_now, pool_tot)

    g_arr: Optional[np.ndarray] = None
    h_cpu: Optional[np.ndarray] = None
    t_compute_wall = 0.0
    pwr: Dict[str, Any] = {
        "nvml_available": False,
        "avg_power_w": None,
        "peak_power_w": None,
        "energy_joules": None,
        "energy_kwh": None,
        "energy_jit_joules": None,
        "energy_total_wall_joules": None,
        "avg_power_total_wall_w": None,
    }

    # --- Active GPU Compute & Power Integration Window ---
    pm = PowerMonitor(device_index=dev_id, interval_s=0.10)
    with _NvrtcCompileTimer(enabled=True, on_state_change=pm.mark_jit_state) as nvrtc_timer:
        pm.start()
        t_wall0 = time.perf_counter()
        try:
            m_low = task["method"].lower()
            xc_low = task["xc"].lower().replace("_", "-")
            is_open = int(task["spin"]) != 0

            if m_low == "dh-dft":
                if xc_low not in DOUBLE_HYBRID_SPECS:
                    raise ValueError(f"Unsupported double-hybrid functional: {xc_low}")
                scf_xc = DOUBLE_HYBRID_SPECS[xc_low]["scf_xc"]
                is_hf = False
                use_df = True
            elif m_low in ("df-mp2", "scs-df-mp2"):
                scf_xc = "hf"
                is_hf = True
                use_df = True
            else:
                scf_xc = xc_low
                is_hf = xc_low == "hf"
                use_df = m_low != "direct-dft"

            if is_hf:
                mf = scf.UHF(mol) if is_open else scf.RHF(mol)
            else:
                mf = dft.UKS(mol, xc=scf_xc) if is_open else dft.RKS(mol, xc=scf_xc)
                mf.grids.level = int(task.get("grids_level", 3))
                if scf_xc in VV10_FUNCTIONALS:
                    if hasattr(mf, "nlc") and not mf.nlc:
                        mf.nlc = "vv10"
                    mf.nlcgrids.level = 1

            mf.conv_tol = float(task.get("conv_tol", 1e-9))
            mf.max_cycle = int(task.get("max_cycle", 100))

            if use_df:
                jk_aux = _resolve_auxbasis(mol, mp2fit=False)
                mf = mf.density_fit(auxbasis=jk_aux)

            solv = task["solvent"].lower()
            if solv == "ief-pcm":
                mf = mf.PCM()
                mf.with_solvent.method = "IEF-PCM"
                mf.with_solvent.eps = 78.3553
            elif solv == "smd":
                mf = mf.SMD()
                mf.with_solvent.solvent = "water"
            elif solv != "none":
                raise ValueError(f"Unsupported solvent model: {solv}")

            mf = mf.to_gpu()

            cp.cuda.Stream.null.synchronize()
            j_s0 = nvrtc_timer.total_compile_s
            t_s0 = time.perf_counter()
            e_scf = float(mf.kernel())
            cp.cuda.Stream.null.synchronize()
            t_scf_raw = time.perf_counter() - t_s0
            t_scf = max(0.0, t_scf_raw - max(0.0, nvrtc_timer.total_compile_s - j_s0))
            _sample_vram()

            record["t_scf_s"] = round(t_scf, 6)
            record["e_scf_eh"] = e_scf
            record["scf_converged"] = bool(getattr(mf, "converged", False))
            record["scf_cycles"] = int(getattr(mf, "cycles", 0) or 0)

            if not record["scf_converged"]:
                record["status"] = "SCF_NOT_CONVERGED"
                record["error_msg"] = f"SCF failed to converge within {mf.max_cycle} cycles."
            else:
                e_tot = e_scf
                if m_low in ("df-mp2", "scs-df-mp2", "dh-dft"):
                    ri_aux = _resolve_auxbasis(mol, mp2fit=True)
                    cp.cuda.Stream.null.synchronize()
                    j_m0 = nvrtc_timer.total_compile_s
                    t_m0 = time.perf_counter()
                    raw_corr = _run_stock_dfmp2(
                        mf,
                        mol,
                        ri_aux=ri_aux,
                        scs=(m_low == "scs-df-mp2"),
                        frozen_core=task.get("frozen_core", False),
                    )
                    cp.cuda.Stream.null.synchronize()
                    t_mp2_raw = time.perf_counter() - t_m0
                    record["t_mp2_s"] = round(max(0.0, t_mp2_raw - max(0.0, nvrtc_timer.total_compile_s - j_m0)), 6)
                    _sample_vram()
                    scale_c = DOUBLE_HYBRID_SPECS[xc_low]["pt2_c"] if m_low == "dh-dft" else 1.0
                    e_corr = float(scale_c * raw_corr)
                    record["e_corr_eh"] = e_corr
                    e_tot = float(e_scf + e_corr)

                record["e_tot_eh"] = e_tot

                if bool(task["grad"]):
                    cp.cuda.Stream.null.synchronize()
                    j_g0 = nvrtc_timer.total_compile_s
                    t_g0 = time.perf_counter()
                    g_obj = mf.nuc_grad_method()
                    g_arr = _to_numpy_fp64(g_obj.kernel())
                    cp.cuda.Stream.null.synchronize()
                    t_grad_raw = time.perf_counter() - t_g0
                    record["t_grad_s"] = round(max(0.0, t_grad_raw - max(0.0, nvrtc_timer.total_compile_s - j_g0)), 6)
                    _sample_vram()

                if bool(task["hessian"]):
                    cp.cuda.Stream.null.synchronize()
                    j_h0 = nvrtc_timer.total_compile_s
                    t_h0 = time.perf_counter()
                    h_obj = mf.Hessian()
                    h_cpu = _to_numpy_fp64(h_obj.kernel())
                    cp.cuda.Stream.null.synchronize()
                    t_hess_raw = time.perf_counter() - t_h0
                    record["t_hess_s"] = round(max(0.0, t_hess_raw - max(0.0, nvrtc_timer.total_compile_s - j_h0)), 6)
                    _sample_vram()

                record["status"] = "CONVERGED"

        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                pm.stop()
                raise
            if _is_oom_error(exc):
                record["status"] = "OOM"
                record["error_msg"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            else:
                record["status"] = "ERROR"
                record["error_msg"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                traceback.print_exc()
        finally:
            try:
                cp.cuda.Stream.null.synchronize()
            except Exception:
                pass
            t_compute_wall = round(time.perf_counter() - t_wall0, 6)
            pwr = pm.stop()

    # --- Post-Compute Stage (CPU Thermo, Persistent Disk Writes, Log Breakdown) ---
    record.update(pwr)
    if peak_used_b > 0:
        record["peak_mem_gb"] = round(float(peak_used_b) / (1024.0 ** 3), 4)

    cubin_after = _count_cubin_files(cupy_cache_dir)
    cubin_delta = max(0, cubin_after - cubin_before)
    record["new_cubins_compiled"] = cubin_delta
    record["nvrtc_compile_calls"] = int(nvrtc_timer.compile_calls)
    t_jit = round(float(nvrtc_timer.total_compile_s), 6) if (cubin_delta > 0 or nvrtc_timer.compile_calls > 0) else 0.0
    record["t_jit_compile_s"] = t_jit

    record["t_total_s"] = t_compute_wall
    t_stage_sum = round(
        sum(float(record.get(k) or 0.0) for k in ("t_scf_s", "t_mp2_s", "t_grad_s", "t_hess_s")),
        6,
    )
    if record["status"] == "CONVERGED" and t_stage_sum > 0.0:
        # Per-stage timers (t_scf_s, t_mp2_s, t_grad_s, t_hess_s) already exclude their exact stage JIT time.
        record["t_steady_s"] = t_stage_sum
    else:
        record["t_steady_s"] = round(max(0.0, t_compute_wall - t_jit), 6)

    if g_arr is not None and record["status"] == "CONVERGED":
        grads_out_dir = out_dir / "grads"
        grads_out_dir.mkdir(parents=True, exist_ok=True)
        grad_dest = grads_out_dir / f"{tid}.grad.npy"
        tmp_grad = grads_out_dir / f"{tid}.tmp.grad.npy"
        np.save(tmp_grad, g_arr)
        tmp_grad.replace(grad_dest)
        record["grad_file"] = f"grads/{tid}.grad.npy"
        record["grad_rms_eh_bohr"] = float(np.sqrt(np.mean(g_arr * g_arr)))
        record["grad_max_eh_bohr"] = float(np.max(np.abs(g_arr)))

    if h_cpu is not None and record["status"] == "CONVERGED":
        ha = thermo.harmonic_analysis(mol, h_cpu)
        freqs: List[float] = []
        for val in np.asarray(ha["freq_wavenumber"]).ravel():
            if np.iscomplexobj(val) or isinstance(val, (complex, np.complexfloating)):
                freqs.append(-float(abs(val.imag)) if abs(val.imag) > 1e-6 else float(val.real))
            else:
                freqs.append(float(val))
        freqs.sort()
        record["n_imag"] = int(sum(1 for f in freqs if f < -10.0))
        record["lowest_freq_cm1"] = round(freqs[0], 4) if freqs else None
        zpe_eh = 0.5 * sum(f * CM1_TO_HARTREE for f in freqs if f > 0.0)
        record["zpe_eh"] = float(zpe_eh)

        hess_out_dir = out_dir / "hessians"
        hess_out_dir.mkdir(parents=True, exist_ok=True)
        hess_dest = hess_out_dir / f"{tid}.hess.json"
        tmp_hess = hess_out_dir / f"{tid}.hess.json.tmp"
        tmp_hess.write_text(
            json.dumps(
                {
                    "task_id": tid,
                    "n_imag": record["n_imag"],
                    "lowest_freq_cm1": record["lowest_freq_cm1"],
                    "zpe_eh": zpe_eh,
                    "freqs_cm1": [round(f, 4) for f in freqs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_hess.replace(hess_dest)
        record["hess_file"] = f"hessians/{tid}.hess.json"

    try:
        if getattr(mol, "stdout", None) not in (sys.stdout, sys.stderr, None):
            mol.stdout.flush()
            mol.stdout.close()
    except Exception:
        pass

    if local_log_path.is_file():
        log_text = local_log_path.read_text(encoding="utf-8", errors="ignore")
        record.update(parse_pyscf_log_text(log_text))
        logs_out_dir = out_dir / "logs"
        logs_out_dir.mkdir(parents=True, exist_ok=True)
        log_dest = logs_out_dir / f"{tid}.log"
        tmp_log = logs_out_dir / f"{tid}.log.tmp"
        shutil.copyfile(local_log_path, tmp_log)
        tmp_log.replace(log_dest)

    gc.collect()
    return record


def _default_timeout_for_task(
    nao: int, method: str, basis: str, task: Optional[Dict[str, Any]] = None
) -> int:
    """Subprocess wall-clock budget for one stock baseline task, in seconds.

    A task may carry an explicit integer timeout_s, and QC_BASELINE_TIMEOUT_S overrides
    every task. Without either, the size-bucket rules below apply; they suit molecules of up
    to about 5,500 basis functions, and larger tasks should set timeout_s.
    """
    override = 0
    if task is not None:
        try:
            override = int(task.get("timeout_s") or 0)
        except (TypeError, ValueError):
            override = 0
    if override <= 0:
        try:
            override = int(os.environ.get("QC_BASELINE_TIMEOUT_S", "").strip() or 0)
        except ValueError:
            override = 0
    if override > 0:
        return override
    if method == "direct-dft" and nao >= 2200:
        return 3600
    if "qzvp" in basis and nao >= 2000:
        return 3000
    if nao >= 3000:
        return 2700
    if nao >= 1500:
        return 2100
    return 1200


def _write_dedup_jsonl(records_by_id: Dict[str, Dict[str, Any]], ordered_ids: List[str], jsonl_path: Path) -> None:
    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as handle:
        for tid in ordered_ids:
            if tid in records_by_id:
                handle.write(json.dumps(records_by_id[tid], ensure_ascii=True) + "\n")
    tmp_jsonl.replace(jsonl_path)


def _merge_live_env_json(out_dir: Path, live_info: Dict[str, Any]) -> None:
    env_path = out_dir / "env.json"
    merged: Dict[str, Any] = {}
    if env_path.is_file():
        try:
            merged = json.loads(env_path.read_text(encoding="utf-8"))
        except Exception:
            merged = {}
    merged["live_runtime_env"] = live_info
    merged["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp_env = env_path.with_suffix(".json.tmp")
    tmp_env.write_text(json.dumps(merged, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_env.replace(env_path)


def run_batch_harness(
    project_root: Path,
    benchmark_json: Path,
    hw_id: str,
    out_dir: Path,
    resume: bool = True,
    max_tasks: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
    skip_warmup: bool = False,
) -> None:
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard arguments: shard_idx={shard_idx}, num_shards={num_shards}")

    manifest = json.loads(benchmark_json.read_text(encoding="utf-8"))
    tasks: List[Dict[str, Any]] = manifest["tasks"]
    tasks_by_id: Dict[str, Dict[str, Any]] = {t["task_id"]: t for t in tasks}
    ordered_ids = [t["task_id"] for t in tasks]

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = Path(os.environ.get("ADAQC_SCRATCH") or "/tmp") / f"adaqc_stock_{hw_id}_scratch"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    cupy_cache_dir = Path(os.environ.get("ADAQC_STOCK_KERNELS") or f"/tmp/cupy_jit_cache_{hw_id}")
    cupy_cache_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "results.jsonl"
    csv_path = out_dir / "summary.csv"

    records_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    tid = str(rec["task_id"])
                    if tid in tasks_by_id and is_record_artifacts_complete(rec, tasks_by_id[tid], out_dir):
                        records_by_id[tid] = rec

    pending = [t for t in tasks if t["task_id"] not in records_by_id]
    # Sort pending tasks from smallest NAO to largest NAO so fast tasks finish first
    pending.sort(key=lambda item: (int(item["nao"]), str(item["task_id"])))
    if num_shards > 1:
        pending = [t for i, t in enumerate(pending) if (i % num_shards) == shard_idx]
    if max_tasks > 0:
        pending = pending[:max_tasks]

    print(
        f"[TraditionalHarness] hw_id={hw_id} | benchmark_total={len(tasks)} | "
        f"already_done={len(records_by_id)} | shard={shard_idx}/{num_shards} | pending={len(pending)}",
        flush=True,
    )

    env = os.environ.copy()
    env.pop("CUBLAS_EMULATION_STRATEGY", None)
    env["CUPY_CACHE_DIR"] = str(cupy_cache_dir)

    if pending and not skip_warmup:
        print(f"[TraditionalHarness] Running one-time JIT warmup probe (CUPY_CACHE_DIR={cupy_cache_dir})...", flush=True)
        warmup_info = _run_warmup_subprocess(project_root=project_root, env=env, artifacts_dir=artifacts_dir)
        _merge_live_env_json(out_dir=out_dir, live_info=warmup_info)
        print(
            f"[TraditionalHarness] Warmup ready in {warmup_info['warmup_wall_s']}s | "
            f"gpu={warmup_info['gpu_name']} | gpu4pyscf={warmup_info['gpu4pyscf_version']}",
            flush=True,
        )

    for idx, task in enumerate(pending, 1):
        tid = task["task_id"]
        nao = int(task["nao"])
        timeout_s = _default_timeout_for_task(nao=nao, method=task["method"], basis=task["basis"], task=task)
        tmp_in = artifacts_dir / f"in_{tid}.json"
        tmp_out = artifacts_dir / f"out_{tid}.json"
        tmp_in.write_text(json.dumps(task), encoding="utf-8")
        if tmp_out.exists():
            tmp_out.unlink()

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--project_root",
            str(project_root),
            "--hw_id",
            hw_id,
            "--out_dir",
            str(out_dir),
            "--single_task_json",
            str(tmp_in),
            "--single_out_json",
            str(tmp_out),
            "--artifacts_dir",
            str(artifacts_dir),
        ]

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            preexec_fn=os.setsid,
        )
        try:
            stdout_text, _ = proc.communicate(timeout=timeout_s)
            ret = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            stdout_text, _ = proc.communicate()
            ret = -9
            dt = round(time.perf_counter() - t0, 3)
            rec = {
                "task_id": tid,
                "mol_id": task["mol_id"],
                "domain": task["domain"],
                "op_class": task["op_class"],
                "scale_tier": task["scale_tier"],
                "hw_id": hw_id,
                "gpu_name": "",
                "compute_cap": None,
                "solver_mode": "traditional_baseline",
                "record_origin": "measured_fresh_traditional",
                "method": task["method"],
                "xc": task["xc"],
                "basis": task["basis"],
                "solvent": task["solvent"],
                "charge": int(task["charge"]),
                "spin": int(task["spin"]),
                "grad_requested": bool(task["grad"]),
                "hess_requested": bool(task["hessian"]),
                "status": "TIMEOUT",
                "error_msg": f"Exceeded subprocess wall-clock timeout of {timeout_s}s.",
                "natoms": int(task["natoms"]),
                "nao": nao,
                "max_l": int(task["max_l"]),
                "t_total_s": dt,
                "t_jit_compile_s": 0.0,
                "t_steady_s": dt,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        else:
            if tmp_out.is_file():
                rec = json.loads(tmp_out.read_text(encoding="utf-8"))
            else:
                dt = round(time.perf_counter() - t0, 3)
                low_out = (stdout_text or "").lower()
                is_oom = ret in (-9, 137) or "out of memory" in low_out or "outofmemory" in low_out
                rec = {
                    "task_id": tid,
                    "mol_id": task["mol_id"],
                    "domain": task["domain"],
                    "op_class": task["op_class"],
                    "scale_tier": task["scale_tier"],
                    "hw_id": hw_id,
                    "gpu_name": "",
                    "compute_cap": None,
                    "solver_mode": "traditional_baseline",
                    "record_origin": "measured_fresh_traditional",
                    "method": task["method"],
                    "xc": task["xc"],
                    "basis": task["basis"],
                    "solvent": task["solvent"],
                    "charge": int(task["charge"]),
                    "spin": int(task["spin"]),
                    "grad_requested": bool(task["grad"]),
                    "hess_requested": bool(task["hessian"]),
                    "status": "OOM" if is_oom else "CRASH",
                    "error_msg": f"Subprocess exited with code {ret}. Tail: {(stdout_text or '')[-240:].strip()}",
                    "natoms": int(task["natoms"]),
                    "nao": nao,
                    "max_l": int(task["max_l"]),
                    "t_total_s": dt,
                    "t_jit_compile_s": 0.0,
                    "t_steady_s": dt,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }

        if tmp_in.exists():
            tmp_in.unlink()
        if tmp_out.exists():
            tmp_out.unlink()

        records_by_id[tid] = rec
        _write_dedup_jsonl(records_by_id, ordered_ids, jsonl_path)
        write_summary_csv(records_by_id, ordered_ids, csv_path)

        print(
            f"[{idx:3d}/{len(pending):3d}] {tid:52s} | nao={nao:4d} | "
            f"status={rec['status']:16s} | steady={str(rec.get('t_steady_s')):>8s}s | "
            f"mem={str(rec.get('peak_mem_gb')):>6s}G",
            flush=True,
        )

    print(
        f"[TraditionalHarness] Completed run. Total recorded: {len(records_by_id)}/{len(tasks)} -> {csv_path}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stock FP64 GPU4PySCF traditional baseline runner.")
    parser.add_argument("--project_root", type=str, required=True, help="Project root directory.")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="benchmarks/initial_benchmark/initial_benchmark.json",
        help="Relative path to benchmark manifest JSON.",
    )
    parser.add_argument("--hw_id", type=str, default="l4_24gb", help="Hardware identifier.")
    parser.add_argument("--out_dir", type=str, default="", help="Output directory override.")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing results.jsonl.")
    parser.add_argument("--max_tasks", type=int, default=0, help="Optional cap on number of tasks to execute.")
    parser.add_argument("--shard_idx", type=int, default=0, help="Zero-based shard index.")
    parser.add_argument("--num_shards", type=int, default=1, help="Total shard count.")
    parser.add_argument("--skip_warmup", action="store_true", default=False, help="Skip one-time JIT warmup probe.")
    parser.add_argument("--warmup_probe", action="store_true", default=False, help="Internal worker flag: run warmup probe.")
    parser.add_argument("--single_task_json", type=str, default="", help="Internal worker flag: single task JSON path.")
    parser.add_argument("--single_out_json", type=str, default="", help="Internal worker flag: single output JSON path.")
    parser.add_argument("--artifacts_dir", type=str, default="/tmp/trad_artifacts", help="Scratch artifacts directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    if args.warmup_probe:
        info = execute_jit_warmup_probe(project_root=root)
        Path(args.single_out_json).write_text(json.dumps(info, ensure_ascii=True), encoding="utf-8")
        return

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (root / "results" / "initial_benchmark" / args.hw_id / "traditional_baseline")
    if args.single_task_json:
        task_obj = json.loads(Path(args.single_task_json).read_text(encoding="utf-8"))
        res = execute_single_traditional_task(
            task=task_obj,
            project_root=root,
            hw_id=args.hw_id,
            artifacts_dir=Path(args.artifacts_dir),
            out_dir=out_dir,
        )
        Path(args.single_out_json).write_text(json.dumps(res, ensure_ascii=True), encoding="utf-8")
        return

    run_batch_harness(
        project_root=root,
        benchmark_json=root / args.benchmark,
        hw_id=args.hw_id,
        out_dir=out_dir,
        resume=bool(args.resume),
        max_tasks=int(args.max_tasks),
        shard_idx=int(args.shard_idx),
        num_shards=int(args.num_shards),
        skip_warmup=bool(args.skip_warmup),
    )


if __name__ == "__main__":
    main()
