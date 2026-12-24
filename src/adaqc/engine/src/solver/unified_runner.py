#!/usr/bin/env python3
"""Unified Adaptive GPU Quantum Chemistry Solver Runner (`src/solver/unified_runner.py`).

Runs all AdaQC calculation routes behind a single schema-aligned, fault-isolated entry point:

  1. Environment & Precompiled Cache Bootstrapping:
     - Enforces system-level ``libcutensor.so`` activation (preventing silent fallback
       to memory-duplicating ``cupy.einsum``) and isolated editable ``--no-deps``
       staging of JoltQC from ``third_party/JoltQC``.
     - Restores ``cache/sm_<cc>_full_cache.tar.gz`` into local NVMe scratch so
       warm steady-state runs achieve ``t_jit_compile_s == 0.0``.
  2. Dual-Subprocess Full-53-Bit Hardware Probe & Universal Reaction Pre-Scanner:
     - Measures live GPU FP64/FP32 ratio, physical free VRAM, and full-mantissa
       cuBLAS Ozaki gain before CuPy initialization.
     - Locks all 27 R1-R5 stoichiometric reaction components to consistent exchange
       operator equivalence families (``RI_K``, ``RIJ_DIRECT_K``, ``DIRECT_4C_K``)
       and unified per-component Ozaki policies.
  3. Eight-Operator (O1-O8) Subprocess-Isolated Execution & Auto-Fallback:
     - Spawns each task in an isolated ``os.setsid`` subprocess with per-task
       size-aware Ozaki environment flags (``N_AO >= 1,200``, O5 MP2/DH-DFT
       ``N_AO >= 150``, and O8 ``ChunkedStreamingDF``), pre-timer native FP64
       ``cond(S)`` diagnostics, active-window 100 ms ``pynvml`` Joule integration,
       nested-safe ``_NvrtcCompileTimer`` steady-state separation, and post-timer
       ``.grad.npy`` / ``.hess.json`` / ``.log`` persistence.
     - Supports dry-run routing audits, multi-cell NAO/preset filtering, and
       conflict-free multi-shard parallel execution + atomic consolidation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import functools
import gc
import glob
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _THIS_DIR.parent
_PROJECT_DIR = _SRC_DIR.parent
for _cand_p in (str(_PROJECT_DIR), str(_SRC_DIR)):
    if _cand_p not in sys.path:
        sys.path.insert(0, _cand_p)

for _mge_alias in ("solver.mixed_grad_engine", "src.solver.mixed_grad_engine"):
    _mge_loaded = sys.modules.get(_mge_alias)
    if _mge_loaded is not None:
        _timer_cls = getattr(_mge_loaded, "_NvrtcCompileTimer", None)
        if not getattr(_timer_cls, "_cooperative_nesting", False):
            importlib.reload(_mge_loaded)

from baseline.task_records import (
    _major_minor,
    is_record_artifacts_complete,
    parse_pyscf_log_text,
    write_summary_csv,
)
from baseline.run_traditional_task import (
    CM1_TO_HARTREE,
    DOUBLE_HYBRID_SPECS,
    HARTREE_TO_KCAL,
    VV10_FUNCTIONALS,
    PowerMonitor,
    _count_cubin_files,
    _is_oom_error,
    _resolve_auxbasis,
    _resolve_ecp_arg,
    _run_stock_dfmp2,
    _to_numpy_fp64,
)
from solver.extreme_basis_guard import (
    DIFFUSE_BASIS_TOKENS,
    HIGH_L_BASIS_TOKENS,
    attach_chunked_streaming_df,
)
from solver.hardware_probe import (
    HardwareProfile,
    probe_gpu_hardware,
    probe_gpu_hardware_with_ozaki_gate,
)
from solver.mixed_grad_engine import (
    _NvrtcCompileTimer,
    _run_annealed_joltqc_direct_rks_scf,
    run_adaptive_scf_and_gradient,
)
from solver.mp2_qzvp_accel import _resolve_frozen_core_count, run_accelerated_dfmp2
from solver.progress_logger import (
    TaskProgressLogger,
    format_reaction_summary_line,
    geometric_mean,
)
from solver.reaction_consistency import (
    ConsistencyPlanReport,
    ROUTE_EXCHANGE_FAMILY,
    ReactionConsistencyPlanner,
    evaluate_reaction_errors,
    load_reaction_definitions,
)
from solver.rks_rij_mixedk import (
    RKSRIJMixedKConfig,
    configure_large_ao_diis_offload,
    run_rks_rij_mixedk_scf,
)
from solver.input_physics_gate import InputGateReport, evaluate_mole
from solver.scf_convergence_controller import (
    ScfControlResult,
    attach_implicit_solvent,
    finalize_gpu_solvent,
    run_controlled_scf,
)
from solver.router import (
    RouteDecision,
    _choose_direct_j_tier,
    _is_oom_or_df_assertion_failure,
    compute_adaptive_timeout_s,
    estimate_peak_vram_gb,
    select_j_backend,
    select_task_ozaki_flag,
)
from solver.uks_rij_mixedk import UKSRIJMixedKConfig, run_uks_with_convergence_guard


SOLVER_VERSION = "1.0"

# Fast 8-task smoke suite (1 task per calculation class O1-O8).
SMOKE_8_IDS: Tuple[str, ...] = (
    "rxn_hcn_df_dft_wb97m_v_def2_tzvpp",               # O1: N_AO < 120 passthrough
    "tm_fe_h2o_6_hs_df_dft_wb97m_v_def2_tzvp",         # O2: Open-shell UKS + RSH + VV10
    "rad_allyl_df_dft_b3lyp_def2_tzvpd_grad",          # O3: Open-shell UKS analytic gradient
    "rxn_sn2_cl_ch3cl_ts_df_dft_b3lyp_def2_tzvp_hess", # O4: Transition-state IN_MEMORY_DF_HESS
    "conf_aladp_c7eq_dh_dft_b2plyp_def2_tzvp",         # O5: Fifth-rung double-hybrid 2D-DGEMM
    "drug_paracetamol_direct_dft_b3lyp_def2_tzvp",     # O6: 4-stage annealed Direct-DFT
    "h2o_df_dft_b3lyp_def2_svp_iefpcm",                # O7: Implicit solvent (IEF-PCM)
    "aspirin_df_dft_wb97m_v_aug_cc_pvtz",              # O8: Diffuse aug-cc-pVTZ RSH
)

# 12-task smoke suite for GPUs with fast native FP64 (A100).
A100_SMOKE_12_IDS: Tuple[str, ...] = (
    "h2o_df_dft_wb97m_v_def2_tzvp",                    # 1. O1: Tiny passthrough (43 AO)
    "ion_benzoic_acid_df_dft_wb97m_v_def2_tzvpd",      # 2. O1: Medium RSH+VV10 DF-RKS (393 AO)
    "scale_water_064_df_dft_b3lyp_def2_svp",           # 3. O1: Large 3D cluster (1,536 AO)
    "rad_dpph_frag_df_dft_wb97m_v_aug_cc_pvtz",        # 4. O2: Open-shell UKS + diffuse (920 AO)
    "tm_fe4s4_sch3_4_ox2m_hs_df_dft_pbe0_def2_tzvp",   # 5. O2: High-spin [Fe4S4]2- 3-tier rescue (672 AO)
    "drug_diclofenac_df_dft_wb97m_v_def2_tzvp_grad",   # 6. O3: Closed-shell RSH+VV10 grad (667 AO)
    "tm_mn_h2o_6_hs_df_dft_wb97m_v_def2_tzvp_grad",    # 7. O3: Open-shell TM UKS grad (303 AO)
    "rxn_da_butadiene_ethylene_ts_df_dft_b3lyp_def2_tzvp_hess",  # 8. O4: Analytic Hessian TS (246 AO)
    "sp2d_pyrene_df_mp2_hf_def2_tzvp",                 # 9. O5: Narrow-gap DF-MP2 bypass check (573 AO)
    "conf_aladp_c7eq_dh_dft_b2plyp_def2_tzvp",         # 10. O5: Double-hybrid B2PLYP bypass check (382 AO)
    "drug_paracetamol_direct_dft_b3lyp_def2_tzvp",     # 11. O6: 4-center Direct-DFT (395 AO)
    "tm_ferrocene_df_dft_b3lyp_def2_qzvp",             # 12. O8: High-l def2-QZVP g-shell DF (954 AO)
)

PRESET_TASK_MAP: Dict[str, Tuple[str, ...]] = {
    "smoke_8": SMOKE_8_IDS,
    "a100_smoke_12": A100_SMOKE_12_IDS,
}

# Heavy Boss tasks (> ~45-60 min on 72W L4) isolated into Tier 4 pods when --exclude_heavy_bosses is set.
HEAVY_BOSS_TASK_IDS: Tuple[str, ...] = (
    "tm_pd_pph3_2_cl2_df_dft_b3lyp_def2_qzvp",
    "drug_penicillin_g_df_dft_wb97m_v_aug_cc_pvtz",
    "scale_water_128_df_dft_wb97m_v_def2_tzvp",
    "scale_water_128_df_dft_b3lyp_def2_tzvp",
    "scale_polyala_24_radcat_df_dft_b3lyp_def2_tzvp",
    "scale_polyala_24_df_dft_wb97m_v_def2_tzvp",
    "scale_polyala_24_df_dft_b3lyp_def2_tzvp",
    "supra_cpp10_c60_df_dft_wb97m_v_def2_tzvp",
    "scale_valinomycin_df_dft_wb97m_v_def2_tzvpp",
    "tm_p450_compound_i_doublet_df_dft_wb97m_v_def2_tzvp_grad",
)

_KEEP_CUTENSOR_CDLLS: List[Any] = []


def resolve_project_root(explicit_root: Optional[str] = None) -> Path:
    """Resolve the AdaQC root folder: explicit argument, QC_PROJECT_ROOT, working folder, then package folder."""
    candidates: List[Path] = []
    if explicit_root and str(explicit_root).strip():
        candidates.append(Path(str(explicit_root).strip()).resolve())
    env_root = os.environ.get("QC_PROJECT_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(_PROJECT_DIR.resolve())

    for cand in candidates:
        if (cand / "benchmarks" / "initial_benchmark" / "initial_benchmark.json").is_file():
            return cand
    raise FileNotFoundError(
        "Could not resolve the AdaQC root folder containing benchmarks/initial_benchmark/initial_benchmark.json."
    )


def _find_cutensor_so_files() -> List[str]:
    patterns = [
        "/usr/local/lib/python*/dist-packages/**/libcutensor.so*",
        "/usr/lib/**/libcutensor.so*",
        str(Path(sys.prefix) / "lib" / "python*" / "site-packages" / "**" / "libcutensor.so*"),
    ]
    found: List[str] = []
    for pat in patterns:
        found.extend(glob.glob(pat, recursive=True))
    return sorted(set(found))


def _find_nvidia_cuda_lib_dirs() -> List[str]:
    """Return NVIDIA CUDA shared-library directories with Python wheel libs strictly ahead of system /usr/local/cuda.

    Sorting ``/usr/local/cuda/lib64`` alphabetically ahead of ``/usr/local/lib/.../nvidia/cuda_nvrtc/lib``
    causes child subprocesses that inherit ``LD_LIBRARY_PATH`` to load the container's older system
    ``libnvrtc.so`` (e.g., 13.0) while parent/Phase 0 processes load the pip wheel's newer ``libnvrtc.so``
    (e.g., 13.4), silently invalidating 100% of CuPy `.cubin` hashes across Phase 0 -> Phase 1.
    """
    wheel_patterns = [
        str(Path(sys.prefix) / "lib" / "python*" / "site-packages" / "nvidia" / "**" / "lib"),
        "/usr/local/lib/python*/dist-packages/nvidia/**/lib",
    ]
    wheel_dirs: List[str] = []
    for pat in wheel_patterns:
        for d in glob.glob(pat, recursive=True):
            if os.path.isdir(d):
                wheel_dirs.append(d)
    ordered = sorted(set(wheel_dirs))
    if os.path.isdir("/usr/local/cuda/lib64") and "/usr/local/cuda/lib64" not in ordered:
        ordered.append("/usr/local/cuda/lib64")
    return ordered


def ensure_cutensor_and_joltqc_env(
    project_root: Path,
    install_joltqc_if_missing: bool = True,
) -> Dict[str, Any]:
    """Ensure libcutensor.so is bound system-wide and JoltQC is staged in /tmp/joltqc_build."""
    ct_so_files = _find_cutensor_so_files()
    if ct_so_files:
        ct_dirs = sorted({str(Path(p).parent) for p in ct_so_files})
        nv_dirs = _find_nvidia_cuda_lib_dirs()
        all_lib_dirs = ct_dirs + nv_dirs
        old_ld = os.environ.get("LD_LIBRARY_PATH", "")
        ld_parts = [p for p in (all_lib_dirs + ([old_ld] if old_ld else [])) if p]
        os.environ["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld_parts))

        try:
            sys_lib_dir = Path("/usr/lib/x86_64-linux-gnu")
            system_files_allowed = not os.environ.get("ADAQC_NO_INSTALL")
            if system_files_allowed and sys_lib_dir.is_dir() and os.access(str(sys_lib_dir), os.W_OK):
                for so_path in ct_so_files:
                    dst = sys_lib_dir / Path(so_path).name
                    if not dst.exists():
                        os.symlink(so_path, dst)
            ld_conf = Path("/etc/ld.so.conf.d/zz_cutensor_adaqc.conf")
            if system_files_allowed and os.access("/etc/ld.so.conf.d", os.W_OK) and not ld_conf.is_file():
                ld_conf.write_text("\n".join(all_lib_dirs) + "\n", encoding="utf-8")
                subprocess.call(["ldconfig"])
        except Exception:
            pass

        if not _KEEP_CUTENSOR_CDLLS:
            for nv_d in nv_dirs + ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"]:
                for lt_cand in sorted(glob.glob(os.path.join(nv_d, "libcublasLt.so*"))):
                    try:
                        _KEEP_CUTENSOR_CDLLS.append(ctypes.CDLL(lt_cand, mode=ctypes.RTLD_GLOBAL))
                        break
                    except Exception:
                        continue
            for so_path in sorted(ct_so_files, key=len):
                bname = Path(so_path).name
                if bname.startswith("libcutensor.so") and "Mg" not in bname:
                    try:
                        _KEEP_CUTENSOR_CDLLS.append(ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL))
                        break
                    except Exception:
                        continue
            for so_path in sorted(ct_so_files, key=len):
                bname = Path(so_path).name
                if bname.startswith("libcutensorMg.so"):
                    try:
                        _KEEP_CUTENSOR_CDLLS.append(ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL))
                        break
                    except Exception:
                        continue

    joltqc_src = project_root / "third_party" / "JoltQC"
    joltqc_build = Path(os.environ.get("ADAQC_JOLTQC_DIR") or "/tmp/joltqc_build")
    joltqc_ready = False
    if (joltqc_build / "jqc" / "__init__.py").is_file():
        if str(joltqc_build) not in sys.path:
            sys.path.insert(0, str(joltqc_build))
        joltqc_ready = True
    elif install_joltqc_if_missing and joltqc_src.is_dir():
        stage_tmp = Path(f"/tmp/joltqc_build_stage_{os.getpid()}")
        if stage_tmp.exists():
            shutil.rmtree(stage_tmp, ignore_errors=True)
        shutil.copytree(
            joltqc_src,
            stage_tmp,
            ignore=shutil.ignore_patterns(".git", "benchmarks", "examples", "__pycache__", "*.pyc"),
        )
        for py_path in glob.glob(str(stage_tmp / "jqc" / "**" / "*.py"), recursive=True):
            src_txt = Path(py_path).read_text(encoding="utf-8")
            new_txt, n_rep = re.subn(r"\bexc\[:,\s*0\]", "(exc[:, 0] if exc.ndim > 1 else exc)", src_txt)
            if n_rep > 0:
                Path(py_path).write_text(new_txt, encoding="utf-8")
        if not (joltqc_build / "jqc" / "__init__.py").is_file():
            try:
                if joltqc_build.exists():
                    shutil.rmtree(joltqc_build, ignore_errors=True)
                os.replace(str(stage_tmp), str(joltqc_build))
            except OSError:
                shutil.rmtree(stage_tmp, ignore_errors=True)
        else:
            shutil.rmtree(stage_tmp, ignore_errors=True)
        subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(joltqc_build)]
        )
        if str(joltqc_build) not in sys.path:
            sys.path.insert(0, str(joltqc_build))
        importlib.invalidate_caches()
        joltqc_ready = (joltqc_build / "jqc" / "__init__.py").is_file()

    return {
        "cutensor_so_found": bool(ct_so_files),
        "cutensor_so_count": len(ct_so_files),
        "joltqc_staged": joltqc_ready,
    }


_PREPROCESS_BANNER_RAM_CACHE: Dict[str, Dict[str, str]] = {}
_NE_CAPTURE_TLS = threading.local()


def _peek_archive_manifest(archive_path: Path) -> Dict[str, Any]:
    """Read cache_manifest.json from the head of a precompiled .tar.gz in < 5 ms."""
    if not archive_path.is_file():
        return {}
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            first = tf.next()
            if first is not None and first.name.endswith("cache_manifest.json"):
                fobj = tf.extractfile(first)
                if fobj is not None:
                    return json.loads(fobj.read().decode("utf-8"))
    except Exception:
        pass
    return {}


def install_cupy_persistent_cache_hooks(enable_cutensor_routine_accel: bool = True) -> bool:
    """Persist CuPy empty-file compiler version banners and name_expressions C++ symbol mappings on disk.

    Upstream CuPy 14.x keeps ``_empty_file_preprocess_cache`` only in process RAM (spawning 7 external
    ``nvcc --ptx`` processes totaling ~6.4 s on empty ``""`` files during the first CUB Hessian reduction
    of every new subprocess) and skips reading disk ``.cubin`` files whenever ``name_expressions`` is
    non-empty because the lowered symbol dictionary ``mapping`` is not serialized. This idempotent runtime
    hook persists both artifacts inside ``CUPY_CACHE_DIR`` and enables ``cuTENSOR`` for ``cupy.einsum``.
    """
    try:
        import cupy as cp  # type: ignore
        import cupy.cuda.compiler as c_comp  # type: ignore
    except Exception:
        return False

    if enable_cutensor_routine_accel and _find_cutensor_so_files():
        try:
            acc_mod = getattr(getattr(cp, "_core", None), "_accelerator", None) or getattr(cp, "_core", None)
            set_rt = getattr(acc_mod, "set_routine_accelerators", None)
            get_rt = getattr(acc_mod, "get_routine_accelerators", None)
            if callable(set_rt):
                cur_rt = list(get_rt()) if callable(get_rt) else []
                if "cutensor" not in cur_rt and 2 not in cur_rt:
                    set_rt(["cub", "cutensor"])
        except Exception:
            pass

    if getattr(c_comp, "_adaqc_persistent_hooks", False):
        return True

    def _get_active_cache_dir(explicit_dir: Optional[str] = None) -> Path:
        if explicit_dir:
            return Path(explicit_dir)
        get_cdir = getattr(c_comp, "get_cache_dir", None)
        if callable(get_cdir):
            return Path(get_cdir())
        return Path(os.environ.get("CUPY_CACHE_DIR", os.path.expanduser("~/.cupy/kernel_cache")))

    def _load_banner_map(cdir: Path) -> Dict[str, str]:
        ckey = str(cdir)
        if ckey in _PREPROCESS_BANNER_RAM_CACHE:
            return _PREPROCESS_BANNER_RAM_CACHE[ckey]
        bfile = cdir / "_cupy_preprocess_banner.json"
        bmap: Dict[str, str] = {}
        if bfile.is_file():
            try:
                raw = json.loads(bfile.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    bmap = {str(k): str(v) for k, v in raw.items()}
            except Exception:
                bmap = {}
        _PREPROCESS_BANNER_RAM_CACHE[ckey] = bmap
        return bmap

    def _save_banner_map(cdir: Path, bmap: Dict[str, str]) -> None:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            bfile = cdir / "_cupy_preprocess_banner.json"
            with tempfile.NamedTemporaryFile("w", dir=str(cdir), delete=False, encoding="utf-8") as tf:
                json.dump(bmap, tf, indent=2, sort_keys=True)
                tmp_name = tf.name
            os.replace(tmp_name, str(bfile))
        except Exception:
            pass

    orig_preprocess = getattr(c_comp, "_preprocess", None)
    if callable(orig_preprocess):

        @functools.wraps(orig_preprocess)
        def _persistent_preprocess(source: str, options: Any, arch: Any, backend: str) -> Any:
            if source != "":
                return orig_preprocess(source, options, arch, backend)
            cdir = _get_active_cache_dir(None)
            nvrtc_ver = c_comp._get_nvrtc_version() if hasattr(c_comp, "_get_nvrtc_version") else ()
            bmap = _load_banner_map(cdir)
            opts_str = " ".join(str(o) for o in options)
            exact_key = f"{backend}|{arch}|{nvrtc_ver}|{opts_str}"
            if exact_key in bmap:
                return bmap[exact_key]
            banner_key = f"{backend}|{arch}|{nvrtc_ver}|__empty_banner__"
            if banner_key in bmap:
                return bmap[banner_key]
            res = orig_preprocess(source, options, arch, backend)
            if isinstance(res, str):
                bmap[exact_key] = res
                bmap[banner_key] = res
                _save_banner_map(cdir, bmap)
            return res

        setattr(c_comp, "_preprocess", _persistent_preprocess)

    orig_nvrtc_nowarn = getattr(c_comp, "_compile_using_nvrtc_no_warning", None)
    if callable(orig_nvrtc_nowarn):

        @functools.wraps(orig_nvrtc_nowarn)
        def _capturing_nvrtc_nowarn(*args: Any, **kwargs: Any) -> Any:
            out = orig_nvrtc_nowarn(*args, **kwargs)
            stack = getattr(_NE_CAPTURE_TLS, "stack", None)
            if stack and isinstance(out, tuple) and len(out) == 2:
                stack[-1].append(out)
            return out

        setattr(c_comp, "_compile_using_nvrtc_no_warning", _capturing_nvrtc_nowarn)

    orig_compile_cuda = getattr(c_comp, "_compile_with_cache_cuda", None)
    if callable(orig_compile_cuda) and hasattr(c_comp, "function"):

        @functools.wraps(orig_compile_cuda)
        def _persistent_compile_with_cache_cuda(
            source: str,
            options: Any,
            arch: Any,
            cache_dir: Optional[str],
            extra_source: Any = None,
            backend: str = "nvrtc",
            enable_cooperative_groups: bool = False,
            name_expressions: Any = None,
            log_stream: Any = None,
            cache_in_memory: bool = False,
            jitify: bool = False,
            to_ltoir: bool = False,
        ) -> Any:
            is_rdc = (
                bool(c_comp._is_cudadevrt_needed(options))
                if hasattr(c_comp, "_is_cudadevrt_needed")
                else False
            )
            if (
                (not name_expressions)
                or cache_in_memory
                or to_ltoir
                or backend != "nvrtc"
                or enable_cooperative_groups
                or is_rdc
            ):
                return orig_compile_cuda(
                    source,
                    options,
                    arch,
                    cache_dir,
                    extra_source,
                    backend,
                    enable_cooperative_groups,
                    name_expressions,
                    log_stream,
                    cache_in_memory,
                    jitify,
                    to_ltoir,
                )

            cdir = _get_active_cache_dir(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            eff_arch = arch if arch is not None else (c_comp._get_arch() if hasattr(c_comp, "_get_arch") else "89")
            nvrtc_ver = c_comp._get_nvrtc_version() if hasattr(c_comp, "_get_nvrtc_version") else ()
            ckey = c_comp._get_cupy_cache_key() if hasattr(c_comp, "_get_cupy_cache_key") else ""
            ne_tuple = tuple(str(x) for x in name_expressions)
            digest_payload = repr(
                (
                    str(eff_arch),
                    tuple(str(o) for o in options),
                    nvrtc_ver,
                    source,
                    extra_source,
                    ckey,
                    bool(jitify),
                    ne_tuple,
                )
            ).encode("utf-8")
            ne_digest = hashlib.sha256(digest_payload).hexdigest()[:40]
            ne_bin_path = cdir / f"ne_{ne_digest}.nebin"
            ne_map_path = cdir / f"ne_{ne_digest}.mapping.json"

            if ne_bin_path.is_file() and ne_map_path.is_file():
                try:
                    raw = ne_bin_path.read_bytes()
                    if len(raw) >= 40:
                        expect_h = raw[:40]
                        payload_b = raw[40:]
                        actual_h = hashlib.sha1(payload_b).hexdigest().encode("ascii")
                        if expect_h == actual_h:
                            mapping = json.loads(ne_map_path.read_text(encoding="utf-8"))
                            mod = c_comp.function.Module()
                            if hasattr(mod, "_set_mapping") and isinstance(mapping, dict):
                                mod._set_mapping(mapping)
                            mod.load(payload_b)
                            return mod
                except Exception:
                    pass

            if not hasattr(_NE_CAPTURE_TLS, "stack"):
                _NE_CAPTURE_TLS.stack = []
            bucket: List[Tuple[Any, Any]] = []
            _NE_CAPTURE_TLS.stack.append(bucket)
            try:
                mod = orig_compile_cuda(
                    source,
                    options,
                    arch,
                    str(cdir),
                    extra_source,
                    backend,
                    enable_cooperative_groups,
                    name_expressions,
                    log_stream,
                    cache_in_memory,
                    jitify,
                    to_ltoir,
                )
            finally:
                _NE_CAPTURE_TLS.stack.pop()

            if bucket:
                ptx_b, mapping_obj = bucket[-1]
                if isinstance(ptx_b, bytes) and isinstance(mapping_obj, dict):
                    try:
                        h_ascii = hashlib.sha1(ptx_b).hexdigest().encode("ascii")
                        with tempfile.NamedTemporaryFile(dir=str(cdir), delete=False) as tf_b:
                            tf_b.write(h_ascii)
                            tf_b.write(ptx_b)
                            tmp_b = tf_b.name
                        os.replace(tmp_b, str(ne_bin_path))
                        with tempfile.NamedTemporaryFile("w", dir=str(cdir), delete=False, encoding="utf-8") as tf_m:
                            json.dump(mapping_obj, tf_m, sort_keys=True)
                            tmp_m = tf_m.name
                        os.replace(tmp_m, str(ne_map_path))
                    except Exception:
                        pass
            return mod

        setattr(c_comp, "_compile_with_cache_cuda", _persistent_compile_with_cache_cuda)

    setattr(c_comp, "_adaqc_persistent_hooks", True)
    return True


def _hash_small_file(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return ""


def _write_archive_baseline_marker(local_cache_root: Path, cupy_dir: Path, cache_archive: Path) -> None:
    baseline_files = sorted(
        p.name
        for pat in ("*.cubin", "*.nebin", "*.mapping.json")
        for p in cupy_dir.glob(pat)
        if p.is_file()
    )
    payload = {
        "cache_archive": str(cache_archive),
        "baseline_files": baseline_files,
        "banner_sha256": _hash_small_file(cupy_dir / "_cupy_preprocess_banner.json"),
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        (local_cache_root / ".archive_baseline_files.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def configure_local_jit_cache(
    local_cache_root: Path,
    cache_archive: Optional[Path] = None,
    force_clean_extract: bool = False,
) -> Dict[str, Any]:
    """Configure CUPY_CACHE_DIR & CUDA_CACHE_PATH and optionally unpack a precompiled archive."""
    if force_clean_extract and local_cache_root.exists():
        shutil.rmtree(local_cache_root)

    cupy_dir = local_cache_root / "cupy"
    nv_dir = local_cache_root / "nv_compute"
    xdg_dir = local_cache_root / "xdg_cache"
    for d in (cupy_dir, nv_dir, xdg_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["CUPY_CACHE_DIR"] = str(cupy_dir)
    os.environ["CUDA_CACHE_PATH"] = str(nv_dir)
    os.environ["CUDA_CACHE_MAXSIZE"] = "2147483648"
    os.environ["XDG_CACHE_HOME"] = str(xdg_dir)

    marker = local_cache_root / ".archive_extracted"
    baseline_marker = local_cache_root / ".archive_baseline_files.json"
    extracted_from = ""
    need_extract = False
    if cache_archive is not None and cache_archive.is_file():
        if force_clean_extract or (not marker.is_file()):
            need_extract = True
        elif not (cupy_dir / "_cupy_preprocess_banner.json").is_file():
            head_manifest = _peek_archive_manifest(cache_archive)
            if head_manifest.get("preprocess_and_mapping_sealed"):
                need_extract = True

    if need_extract and cache_archive is not None:
        with tarfile.open(cache_archive, "r:gz") as tf:
            tf.extractall(local_cache_root)
        # Normalize any nested .cubin / sidecar files outside cupy/ directly into cupy/
        for pattern in ("*.cubin", "*.nebin", "*.mapping.json", "_cupy_preprocess_banner.json"):
            for p in list(local_cache_root.rglob(pattern)):
                if p.parent != cupy_dir:
                    dst = cupy_dir / p.name
                    if not dst.exists():
                        shutil.copy2(p, dst)
        _PREPROCESS_BANNER_RAM_CACHE.pop(str(cupy_dir), None)
        marker.write_text(str(cache_archive), encoding="utf-8")
        _write_archive_baseline_marker(local_cache_root, cupy_dir, cache_archive)
        extracted_from = str(cache_archive)
    elif cache_archive is not None and cache_archive.is_file() and (not baseline_marker.is_file()):
        # Backfill baseline marker from existing archive member names without re-extracting
        try:
            arc_names: List[str] = []
            with tarfile.open(cache_archive, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        bn = Path(m.name).name
                        if bn.endswith((".cubin", ".nebin", ".mapping.json")):
                            arc_names.append(bn)
            payload = {
                "cache_archive": str(cache_archive),
                "baseline_files": sorted(set(arc_names)),
                "banner_sha256": "",
                "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            baseline_marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except Exception:
            pass

    if "cupy" in sys.modules:
        install_cupy_persistent_cache_hooks()

    cubin_count = _count_cubin_files(cupy_dir)
    return {
        "local_cache_root": str(local_cache_root),
        "cupy_cache_dir": str(cupy_dir),
        "cuda_cache_path": str(nv_dir),
        "extracted_from": extracted_from,
        "cubin_count": cubin_count,
    }


def kernel_archive_enabled() -> bool:
    """Whether kernels are also copied into a .tar.gz archive (off unless ADAQC_KERNEL_ARCHIVE=1).

    Compiled kernels are always kept in the kernel folder. The archive is a second copy for
    computers whose disk is erased after a run; writing it is slow with many kernels.
    """
    return os.environ.get("ADAQC_KERNEL_ARCHIVE", "").strip().lower() in ("1", "true", "yes", "on")


def persist_incremental_cubins_to_archive(
    local_cache_root: Path,
    cache_archive: Path,
) -> Dict[str, Any]:
    """Incrementally merge newly compiled .cubin / .nebin / .mapping.json artifacts into cache_archive.

    Any runtime kernel cache misses compiled into local ephemeral storage
    (/tmp) during benchmark or validation runs are non-destructively merged back into the persistent
    architecture archive via atomic temporary staging + os.replace, so no compiled kernel is lost.
    Does nothing unless the archive is switched on (see kernel_archive_enabled).
    """
    import io

    if not kernel_archive_enabled():
        return {
            "updated": False,
            "cache_archive": str(cache_archive),
            "new_cubins_added": 0,
            "new_sidecars_added": 0,
            "total_cubins": _count_cubin_files(local_cache_root / "cupy"),
            "reason": "archive_disabled",
        }

    cupy_dir = local_cache_root / "cupy"
    if not cupy_dir.is_dir():
        return {
            "updated": False,
            "cache_archive": str(cache_archive),
            "new_cubins_added": 0,
            "new_sidecars_added": 0,
            "total_cubins": 0,
            "reason": "cupy_dir_missing",
        }

    local_files: Dict[str, Path] = {}
    for pat in ("*.cubin", "*.nebin", "*.mapping.json"):
        for p in cupy_dir.glob(pat):
            if p.is_file():
                local_files[p.name] = p

    banner_path = cupy_dir / "_cupy_preprocess_banner.json"
    cur_banner_sha = _hash_small_file(banner_path)

    baseline_marker = local_cache_root / ".archive_baseline_files.json"
    baseline_set: Optional[set[str]] = None
    prev_banner_sha = ""
    if baseline_marker.is_file():
        try:
            bdata = json.loads(baseline_marker.read_text(encoding="utf-8"))
            if str(bdata.get("cache_archive", "")) == str(cache_archive):
                baseline_set = set(str(x) for x in bdata.get("baseline_files", []))
                prev_banner_sha = str(bdata.get("banner_sha256", ""))
        except Exception:
            baseline_set = None

    archive_exists = cache_archive.is_file()
    if baseline_set is not None and archive_exists:
        missing_names = sorted(name for name in local_files if name not in baseline_set)
        new_cubins_fast = [n for n in missing_names if n.endswith(".cubin")]
        new_sidecars_fast = [n for n in missing_names if not n.endswith(".cubin")]
        banner_changed_fast = bool(cur_banner_sha and cur_banner_sha != prev_banner_sha)
        if not new_cubins_fast and not new_sidecars_fast and not banner_changed_fast:
            total_now = sum(1 for n in local_files if n.endswith(".cubin"))
            return {
                "updated": False,
                "cache_archive": str(cache_archive),
                "new_cubins_added": 0,
                "new_sidecars_added": 0,
                "total_cubins": total_now,
                "reason": "already_in_sync",
            }

    # Inspect existing archive members to perform an exact non-destructive union
    existing_basenames: set[str] = set()
    existing_manifest: Dict[str, Any] = {}
    existing_banner_map: Dict[str, str] = {}
    if archive_exists:
        with tarfile.open(cache_archive, "r:gz") as tf_in:
            for member in tf_in.getmembers():
                if not member.isfile():
                    continue
                bname = Path(member.name).name
                if bname == "cache_manifest.json":
                    fobj = tf_in.extractfile(member)
                    if fobj is not None:
                        try:
                            existing_manifest = json.loads(fobj.read().decode("utf-8"))
                        except Exception:
                            existing_manifest = {}
                elif bname == "_cupy_preprocess_banner.json":
                    fobj = tf_in.extractfile(member)
                    if fobj is not None:
                        try:
                            raw_b = json.loads(fobj.read().decode("utf-8"))
                            if isinstance(raw_b, dict):
                                existing_banner_map.update({str(k): str(v) for k, v in raw_b.items()})
                        except Exception:
                            pass
                elif bname.endswith((".cubin", ".nebin", ".mapping.json")):
                    existing_basenames.add(bname)

    local_banner_map: Dict[str, str] = {}
    if banner_path.is_file():
        try:
            raw_lb = json.loads(banner_path.read_text(encoding="utf-8"))
            if isinstance(raw_lb, dict):
                local_banner_map = {str(k): str(v) for k, v in raw_lb.items()}
        except Exception:
            local_banner_map = {}

    merged_banner_map = dict(existing_banner_map)
    merged_banner_map.update(local_banner_map)
    banner_grew = len(merged_banner_map) > len(existing_banner_map) or any(
        existing_banner_map.get(k) != v for k, v in merged_banner_map.items()
    )

    to_add_names = sorted(name for name in local_files if name not in existing_basenames)
    new_cubins = [n for n in to_add_names if n.endswith(".cubin")]
    new_sidecars = [n for n in to_add_names if not n.endswith(".cubin")]

    if archive_exists and (not new_cubins) and (not new_sidecars) and (not banner_grew):
        _write_archive_baseline_marker(local_cache_root, cupy_dir, cache_archive)
        return {
            "updated": False,
            "cache_archive": str(cache_archive),
            "new_cubins_added": 0,
            "new_sidecars_added": 0,
            "total_cubins": sum(1 for n in existing_basenames if n.endswith(".cubin")),
            "reason": "verified_no_delta",
        }

    total_cubins_after = sum(1 for n in (existing_basenames | set(local_files.keys())) if n.endswith(".cubin"))
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    updated_manifest = dict(existing_manifest)
    updated_manifest.update(
        {
            "solver_version": SOLVER_VERSION,
            "preprocess_and_mapping_sealed": True,
            "total_cubins": total_cubins_after,
            "last_incremental_cubins_added": len(new_cubins),
            "last_incremental_sidecars_added": len(new_sidecars),
            "last_incremental_seal_utc": now_utc,
        }
    )

    cache_archive.parent.mkdir(parents=True, exist_ok=True)
    local_stage_tar = Path(f"/tmp/incremental_cubin_seal_{os.getpid()}_{int(time.time() * 1000)}.tar.gz")
    dest_tmp_tar = cache_archive.parent / f".{cache_archive.name}.tmp.{os.getpid()}"
    try:
        with tarfile.open(local_stage_tar, "w:gz", compresslevel=1) as tf_out:
            manifest_bytes = (json.dumps(updated_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            ti_m = tarfile.TarInfo(name="cache_manifest.json")
            ti_m.size = len(manifest_bytes)
            ti_m.mtime = int(time.time())
            tf_out.addfile(ti_m, io.BytesIO(manifest_bytes))

            if merged_banner_map:
                banner_bytes = (json.dumps(merged_banner_map, indent=2, sort_keys=True) + "\n").encode("utf-8")
                ti_b = tarfile.TarInfo(name="cupy/_cupy_preprocess_banner.json")
                ti_b.size = len(banner_bytes)
                ti_b.mtime = int(time.time())
                tf_out.addfile(ti_b, io.BytesIO(banner_bytes))

            seen_arcnames: set[str] = {"cache_manifest.json", "cupy/_cupy_preprocess_banner.json"}
            if archive_exists:
                with tarfile.open(cache_archive, "r:gz") as tf_in:
                    for member in tf_in:
                        if not member.isfile():
                            continue
                        bname = Path(member.name).name
                        if bname in ("cache_manifest.json", "_cupy_preprocess_banner.json"):
                            continue
                        norm_name = (
                            f"cupy/{bname}"
                            if bname.endswith((".cubin", ".nebin", ".mapping.json"))
                            else member.name
                        )
                        if norm_name in seen_arcnames:
                            continue
                        fobj = tf_in.extractfile(member)
                        if fobj is not None:
                            ti_copy = tarfile.TarInfo(name=norm_name)
                            ti_copy.size = member.size
                            ti_copy.mtime = member.mtime
                            ti_copy.mode = member.mode or 0o644
                            tf_out.addfile(ti_copy, fobj)
                            seen_arcnames.add(norm_name)

            for name in to_add_names:
                arcname = f"cupy/{name}"
                if arcname not in seen_arcnames:
                    tf_out.add(str(local_files[name]), arcname=arcname)
                    seen_arcnames.add(arcname)

        shutil.copy2(local_stage_tar, dest_tmp_tar)
        os.replace(str(dest_tmp_tar), str(cache_archive))
    finally:
        local_stage_tar.unlink(missing_ok=True)
        dest_tmp_tar.unlink(missing_ok=True)

    if merged_banner_map:
        try:
            banner_path.write_text(json.dumps(merged_banner_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except Exception:
            pass
    _write_archive_baseline_marker(local_cache_root, cupy_dir, cache_archive)
    size_mb = round(cache_archive.stat().st_size / (1024.0 * 1024.0), 3)
    print(
        f"[IncrementalCacheSync] Updated {cache_archive} | +{len(new_cubins)} cubins, "
        f"+{len(new_sidecars)} sidecars | total_cubins={total_cubins_after} | size={size_mb} MB",
        flush=True,
    )
    return {
        "updated": True,
        "cache_archive": str(cache_archive),
        "new_cubins_added": len(new_cubins),
        "new_cubin_names": new_cubins,
        "new_sidecars_added": len(new_sidecars),
        "total_cubins": total_cubins_after,
        "archive_size_mb": size_mb,
    }




def _detect_runtime_capabilities(allow_cpu_fallback: bool = False) -> Dict[str, Any]:
    """Inspect active GPU/CPU runtime, software versions, and in-process cuTENSOR status."""
    import pyscf

    info: Dict[str, Any] = {
        "has_gpu": False,
        "gpu_name": "CPU-Fallback-Harness",
        "compute_cap": 0.0,
        "device_id": 0,
        "pyscf_version": str(getattr(pyscf, "__version__", "")),
        "gpu4pyscf_version": "",
        "cupy_version": "",
        "cutensor_active": False,
    }
    try:
        import cupy as cp
        import gpu4pyscf
        import gpu4pyscf.lib.cutensor as g4p_ct

        dev = cp.cuda.Device()
        cc_str = str(dev.compute_capability)
        cc_val = float(f"{cc_str[:-1]}.{cc_str[-1]}") if len(cc_str) >= 2 else float(cc_str)
        if cc_val < 8.0 and not allow_cpu_fallback:
            raise RuntimeError(f"Unsupported GPU compute capability sm_{cc_str}; requires Ampere sm_80 or newer.")
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        raw_name = props.get("name", b"Unknown GPU")
        gpu_name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)

        info["has_gpu"] = True
        info["gpu_name"] = gpu_name
        info["compute_cap"] = cc_val
        info["device_id"] = int(dev.id)
        info["gpu4pyscf_version"] = str(getattr(gpu4pyscf, "__version__", ""))
        info["cupy_version"] = str(getattr(cp, "__version__", ""))
        info["cutensor_active"] = bool(
            (getattr(g4p_ct, "cutensor", None) is not None)
            and (getattr(g4p_ct, "contract_engine", None) is None)
        )
    except Exception:
        if not allow_cpu_fallback:
            raise
    return info


def _compact_gate_record(report: InputGateReport) -> Dict[str, Any]:
    """Compact input-check summary persisted with every task record."""
    xh = report.metrics.get("xh", {}) if isinstance(report.metrics, dict) else {}
    return {
        "gate_version": report.gate_version,
        "status": report.status,
        "n_error": report.n_error,
        "n_warn": report.n_warn,
        "n_info": report.n_info,
        "overridden": report.overridden,
        "codes": sorted({f.code for f in report.findings if f.level in ("ERROR", "WARN")}),
        "xh_median_dev_a": xh.get("median_dev_a"),
    }


def _apply_scf_control(
    record: Dict[str, Any],
    fields: Dict[str, Any],
    used_rescue: bool,
    guard_strategy: str,
) -> None:
    """Copy controller diagnostics into a task record; guard fields change only when a rescue ran."""
    record.update(fields or {})
    if used_rescue:
        record["used_convergence_guard"] = True
        record["guard_strategy"] = guard_strategy


def _controlled_scf(mf: Any, task: Dict[str, Any], route_tag: str, enable_rescue: Optional[bool] = None) -> ScfControlResult:
    """Run an SCF object under the unified convergence controller (rescue armed when max_cycle >= 15)."""
    rescue = (int(task.get("max_cycle", 100)) >= 15) if enable_rescue is None else bool(enable_rescue)
    return run_controlled_scf(mf, enable_rescue=rescue, task_spec=task, route_tag=route_tag)


def _build_mean_field(
    mol: Any,
    task: Dict[str, Any],
    use_df: bool,
    has_gpu: bool,
    auxbasis_override: Optional[Any] = None,
    free_vram_gb: Optional[float] = None,
    reserved_vram_gb: float = 0.0,
    force_gpu_df_memory: bool = False,
    plan_sink: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, str, bool]:
    """Construct an RKS/UKS/RHF/UHF object with auxiliary basis and implicit solvent attached.

    The solvent plan (model, dielectric constant, dense or low-memory PCM storage) is merged
    into ``plan_sink`` when given.
    """
    from pyscf import dft, scf

    m_low = str(task["method"]).lower()
    xc_low = str(task["xc"]).lower().replace("_", "-")
    is_open = int(task["spin"]) != 0

    if m_low == "dh-dft":
        if xc_low not in DOUBLE_HYBRID_SPECS:
            raise ValueError(f"Unsupported double-hybrid functional: {xc_low}")
        scf_xc = DOUBLE_HYBRID_SPECS[xc_low]["scf_xc"]
        is_hf = False
    elif m_low in ("df-mp2", "scs-df-mp2"):
        scf_xc = "hf"
        is_hf = True
    else:
        scf_xc = xc_low
        is_hf = xc_low == "hf"

    if is_hf:
        mf: Any = scf.UHF(mol) if is_open else scf.RHF(mol)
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
        jk_aux = auxbasis_override if auxbasis_override is not None else _resolve_auxbasis(mol, mp2fit=False)
        mf = mf.density_fit(auxbasis=jk_aux)

    mf = attach_implicit_solvent(mf, task)

    if has_gpu:
        mf = mf.to_gpu()
        if force_gpu_df_memory and getattr(mf, "with_df", None) is not None and hasattr(mf.with_df, "use_gpu_memory"):
            mf.with_df.use_gpu_memory = True
        eff_free_gb = float(free_vram_gb) if free_vram_gb is not None else float(task.get("_free_vram_gb_hint", 24.0))
        solvent_plan = finalize_gpu_solvent(mf, task, eff_free_gb)
        if plan_sink is not None and solvent_plan:
            plan_sink.update(solvent_plan)
        configure_large_ao_diis_offload(
            mf,
            free_vram_gb=eff_free_gb,
            spin=int(task["spin"]),
            reserved_vram_gb=float(reserved_vram_gb),
        )

    return mf, scf_xc, is_open


def _run_cpu_dfmp2_exact(
    mf: Any,
    scs: bool = False,
    frozen_core: Any = False,
) -> Tuple[float, float, float]:
    """CPU PySCF DF-MP2 fallback for testing without a GPU."""
    from pyscf import mp

    n_frozen = _resolve_frozen_core_count(mf.mol, frozen=frozen_core)
    frozen_arg: Any = int(n_frozen) if n_frozen > 0 else None
    pt = mp.MP2(mf, frozen=frozen_arg).density_fit(auxbasis=_resolve_auxbasis(mf.mol, mp2fit=True))
    e_corr, t2 = pt.kernel()
    # Decompose OS / SS when t2 is available
    e_os = float("nan")
    e_ss = float("nan")
    if t2 is not None:
        mo_e = np.asarray(mf.mo_energy)
        mo_o = np.asarray(mf.mo_occ)
        occ_idx = np.flatnonzero(mo_o > 0)
        if n_frozen > 0:
            occ_idx = occ_idx[n_frozen:]
        e_occ = mo_e[occ_idx]
        e_vir = mo_e[mo_o == 0]
        denom = (e_occ[:, None, None, None] + e_occ[None, :, None, None]) - (
            e_vir[None, None, :, None] + e_vir[None, None, None, :]
        )
        g = t2 * denom
        e_os = float(np.sum(g * t2))
        e_ss = float(np.sum(g * (t2 - t2.swapaxes(2, 3))))
        if scs:
            e_corr = 1.2 * e_os + (1.0 / 3.0) * e_ss
    return float(e_corr), e_os, e_ss


def execute_single_unified_task(
    task: Dict[str, Any],
    decision: RouteDecision,
    hw_profile: HardwareProfile,
    project_root: Path,
    hw_id: str,
    artifacts_dir: Path,
    out_dir: Path,
    allow_cpu_fallback: bool = False,
) -> Dict[str, Any]:
    """Execute one benchmark task in an isolated worker process under the unified adaptive solver."""
    ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=True)

    # Enforce per-task Ozaki environment state (already set before spawn by batch harness).
    if decision.enable_ozaki_ii:
        os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
        os.environ["CUBLAS_EMULATION_STRATEGY"] = "eager"
    else:
        os.environ.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
        os.environ.pop("CUBLAS_EMULATION_STRATEGY", None)

    rt = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)
    has_gpu = bool(rt["has_gpu"])
    dev_id = int(rt["device_id"])

    from pyscf import gto
    from pyscf.hessian import thermo

    cp = None
    if has_gpu:
        import cupy as _cp

        cp = _cp
        install_cupy_persistent_cache_hooks()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    task = dict(task)
    task["_free_vram_gb_hint"] = float(hw_profile.free_vram_gb)
    tid = str(task["task_id"])
    route_mode = str(decision.route_mode)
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
        "gpu_name": rt["gpu_name"] if has_gpu else hw_profile.gpu_name,
        "compute_cap": rt["compute_cap"] if has_gpu else hw_profile.compute_cap,
        "solver_mode": "adaptive_accelerated",
        "solver_version": SOLVER_VERSION,
        "record_origin": "measured_fresh_adaptive",
        "pyscf_version": rt["pyscf_version"],
        "gpu4pyscf_version": rt["gpu4pyscf_version"],
        "cupy_version": rt["cupy_version"],
        "cutensor_active": bool(rt["cutensor_active"]),
        "ozaki_active": bool(decision.enable_ozaki_ii),
        "initial_route_mode": route_mode,
        "route_mode": route_mode,
        "exchange_family": decision.exchange_family,
        "k_backend": "stock_df",
        "storage_tier": None,
        "oom_fallback_triggered": False,
        "used_convergence_guard": False,
        "guard_strategy": "none",
        "s_squared": None,
        "d1_dot_fp32_calls": 0,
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

    # Input check: physical plausibility (milliseconds, outside every timer).
    gate_report = evaluate_mole(mol, task)
    record["input_gate"] = _compact_gate_record(gate_report)
    if gate_report.blocking:
        record["status"] = "ERROR"
        record["error_msg"] = f"InputPhysicsGateError: {gate_report.error_summary()[:300]}"
        record["t_steady_s"] = 0.0
        print(f"[Input check] {tid}: blocked ({record['error_msg']}); set QC_FORCE_INPUT_GATE=1 to override.", flush=True)
        try:
            if getattr(mol, "stdout", None) not in (sys.stdout, sys.stderr, None):
                mol.stdout.close()
        except Exception:
            pass
        return record

    ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    if has_gpu and cp is not None:
        ovlp_gpu = cp.asarray(ovlp, dtype=cp.float64)
        s_eigs = cp.linalg.eigvalsh(ovlp_gpu).get()
        del ovlp_gpu
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        cp.cuda.Stream.null.synchronize()
    else:
        s_eigs = np.linalg.eigvalsh(ovlp)
    record["min_eig_s"] = float(s_eigs[0])
    record["cond_s"] = float(s_eigs[-1] / max(s_eigs[0], 1e-300))
    del ovlp, s_eigs

    cache_env = os.environ.get("CUPY_CACHE_DIR", "").strip()
    cupy_cache_dir = Path(cache_env) if cache_env else None
    cubin_before = _count_cubin_files(cupy_cache_dir)

    base_used_b = 0
    if has_gpu and cp is not None:
        free_b0, total_b0 = cp.cuda.Device(dev_id).mem_info
        base_used_b = total_b0 - free_b0
    peak_used_gb = 0.0

    def _sync_gpu() -> None:
        if has_gpu and cp is not None:
            cp.cuda.Stream.null.synchronize()

    def _sample_vram(reported_gb: Optional[float] = None) -> None:
        nonlocal peak_used_gb
        if reported_gb is not None and reported_gb > 0:
            peak_used_gb = max(peak_used_gb, float(reported_gb))
        if has_gpu and cp is not None:
            fb, tb = cp.cuda.Device(dev_id).mem_info
            used_now = max(0, (tb - fb) - base_used_b)
            pool_tot = cp.get_default_memory_pool().total_bytes()
            peak_used_gb = max(peak_used_gb, float(max(used_now, pool_tot)) / (1024.0 ** 3))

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
    with _NvrtcCompileTimer(
        enabled=has_gpu,
        on_state_change=(pm.mark_jit_state if has_gpu else None),
    ) as nvrtc_timer:
        if has_gpu:
            pm.start()
        t_wall0 = time.perf_counter()
        try:
            m_low = str(task["method"]).lower()
            xc_low = str(task["xc"]).lower().replace("_", "-")
            is_open = int(task["spin"]) != 0
            max_l = int(task["max_l"])

            # Branch A: Analytic Nuclear Gradient routes (O3 + O6 grad)
            if bool(task["grad"]) and route_mode != "DIRECT_PASSTHROUGH":
                j_a0 = nvrtc_timer.total_compile_s
                grad_res = run_adaptive_scf_and_gradient(
                    mol=mol,
                    task_spec=task,
                    hw_profile=hw_profile,
                    force_route=route_mode,
                    use_gpu=has_gpu,
                    allow_oom_fallback=True,
                )
                # Cooperative-nesting _NvrtcCompileTimer guarantees grad_res already deducted its exact
                # per-stage JIT; reconcile any residual gap as a belt-and-suspenders guard against leakage.
                outer_jit_a = max(0.0, nvrtc_timer.total_compile_s - j_a0)
                inner_jit_a = max(0.0, float(getattr(grad_res, "t_jit_compile_s", 0.0) or 0.0))
                rem_jit_a = max(0.0, outer_jit_a - inner_jit_a)
                t_scf_a = float(grad_res.t_scf_s)
                t_grad_a = float(grad_res.t_grad_s)
                if rem_jit_a > 1e-4:
                    # Deduct any residual uncredited compile time proportionally across stages
                    stage_tot_a = max(1e-9, t_scf_a + t_grad_a)
                    t_scf_a = max(0.0, t_scf_a - rem_jit_a * (t_scf_a / stage_tot_a))
                    t_grad_a = max(0.0, t_grad_a - rem_jit_a * (t_grad_a / stage_tot_a))
                _sample_vram(grad_res.peak_vram_gb)
                record["route_mode"] = grad_res.grad_route
                record["exchange_family"] = ROUTE_EXCHANGE_FAMILY.get(grad_res.grad_route, record["exchange_family"])
                record["k_backend"] = grad_res.k_backend_scf
                record["scf_converged"] = bool(grad_res.converged)
                record["scf_cycles"] = int(grad_res.scf_cycles)
                record["e_scf_eh"] = float(grad_res.e_tot_ha)
                record["e_tot_eh"] = float(grad_res.e_tot_ha)
                record["t_scf_s"] = round(t_scf_a, 6)
                record["t_grad_s"] = round(t_grad_a, 6)
                record["s_squared"] = grad_res.s_squared
                record["used_convergence_guard"] = bool(grad_res.used_convergence_guard)
                record["guard_strategy"] = grad_res.guard_strategy
                record.update(getattr(grad_res, "scf_control", None) or {})
                record["d1_dot_fp32_calls"] = int(grad_res.d1_dot_fp32_calls)
                record["oom_fallback_triggered"] = bool(grad_res.oom_fallback_triggered)
                if not grad_res.converged:
                    record["status"] = "SCF_NOT_CONVERGED"
                    record["error_msg"] = "SCF failed to converge in adaptive nuclear gradient engine."
                else:
                    g_arr = grad_res.forces_eh_bohr
                    record["status"] = "CONVERGED"

            # Branch B: Tiny-molecule zero-overhead native passthrough (N_AO < 120)
            elif route_mode in ("DIRECT_PASSTHROUGH", "DIRECT_PASSTHROUGH_GRAD"):
                use_df = m_low != "direct-dft"
                mf, _, _ = _build_mean_field(plan_sink=record, mol=mol, task=task, use_df=use_df, has_gpu=has_gpu)
                record["k_backend"] = "passthrough_df" if use_df else "passthrough_direct"
                _sync_gpu()
                j_s0 = nvrtc_timer.total_compile_s
                ts0 = time.perf_counter()
                e_scf = float(mf.kernel())
                _sync_gpu()
                record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                record["e_scf_eh"] = e_scf
                record["scf_converged"] = bool(getattr(mf, "converged", False))
                record["scf_cycles"] = int(getattr(mf, "cycles", 0) or 0)
                if is_open:
                    try:
                        record["s_squared"] = round(float(mf.spin_square()[0]), 6)
                    except Exception:
                        pass
                _sample_vram()

                if not record["scf_converged"]:
                    record["status"] = "SCF_NOT_CONVERGED"
                    record["error_msg"] = f"SCF failed to converge within {mf.max_cycle} cycles."
                else:
                    e_tot = e_scf
                    if m_low in ("df-mp2", "scs-df-mp2", "dh-dft"):
                        ri_aux = _resolve_auxbasis(mol, mp2fit=True)
                        _sync_gpu()
                        j_m0 = nvrtc_timer.total_compile_s
                        tm0 = time.perf_counter()
                        if has_gpu:
                            raw_corr = _run_stock_dfmp2(
                                mf,
                                mol,
                                ri_aux=ri_aux,
                                scs=(m_low == "scs-df-mp2"),
                                frozen_core=task.get("frozen_core", False),
                            )
                        else:
                            raw_corr, _, _ = _run_cpu_dfmp2_exact(
                                mf,
                                scs=(m_low == "scs-df-mp2"),
                                frozen_core=task.get("frozen_core", False),
                            )
                        _sync_gpu()
                        record["t_mp2_s"] = round(max(0.0, (time.perf_counter() - tm0) - max(0.0, nvrtc_timer.total_compile_s - j_m0)), 6)
                        _sample_vram()
                        scale_c = DOUBLE_HYBRID_SPECS[xc_low]["pt2_c"] if m_low == "dh-dft" else 1.0
                        record["e_corr_eh"] = float(scale_c * raw_corr)
                        e_tot = float(e_scf + record["e_corr_eh"])
                    record["e_tot_eh"] = e_tot

                    if bool(task["grad"]):
                        _sync_gpu()
                        j_g0 = nvrtc_timer.total_compile_s
                        tg0 = time.perf_counter()
                        g_arr = _to_numpy_fp64(mf.nuc_grad_method().kernel())
                        _sync_gpu()
                        record["t_grad_s"] = round(max(0.0, (time.perf_counter() - tg0) - max(0.0, nvrtc_timer.total_compile_s - j_g0)), 6)
                        _sample_vram()

                    if bool(task["hessian"]):
                        _sync_gpu()
                        j_h0 = nvrtc_timer.total_compile_s
                        th0 = time.perf_counter()
                        h_cpu = _to_numpy_fp64(mf.Hessian().kernel())
                        _sync_gpu()
                        record["t_hess_s"] = round(max(0.0, (time.perf_counter() - th0) - max(0.0, nvrtc_timer.total_compile_s - j_h0)), 6)
                        _sample_vram()

                    record["status"] = "CONVERGED"

            # Branch C: O5 Post-HF DF-MP2 and Fifth-Rung Double-Hybrid (B2PLYP, PBE0-DH, B2GP-PLYP)
            elif route_mode == "ACCELERATED_DFMP2":
                scf_pred_gb = estimate_peak_vram_gb(
                    nao=int(task["nao"]),
                    method="df-dft",
                    spin=int(task["spin"]),
                    xc=xc_low,
                    solvent=task.get("solvent"),
                    active_pair_fraction=float(task.get("pair_frac_lt6a", 1.0)),
                    natoms=int(task["natoms"]),
                )
                eff_sparse_nao = 1500 if hw_profile.prefers_fp32_mixed_kernels else 2200
                is_large_sparse_scf = (
                    int(task["nao"]) >= eff_sparse_nao
                    and float(task.get("pair_frac_lt6a", 1.0)) < 0.35
                )
                mf, _, _ = _build_mean_field(plan_sink=record, mol=mol, task=task, use_df=True, has_gpu=has_gpu)
                if (scf_pred_gb > decision.vram_budget_gb or is_large_sparse_scf) and max_l <= 3 and not is_open:
                    j_s0 = nvrtc_timer.total_compile_s
                    rks_res = run_rks_rij_mixedk_scf(
                        mf,
                        config=RKSRIJMixedKConfig(
                            enable_soscf_fallback=(int(task.get("max_cycle", 100)) >= 15),
                            free_vram_gb_hint=hw_profile.free_vram_gb,
                        ),
                    )
                    e_scf = float(rks_res.e_tot_ha)
                    record["t_scf_s"] = round(max(0.0, float(rks_res.t_steady_s) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                    record["scf_converged"] = bool(rks_res.converged)
                    record["scf_cycles"] = int(rks_res.n_cycles)
                    record["k_backend"] = rks_res.k_backend
                    _sample_vram(rks_res.peak_vram_gb)
                    _apply_scf_control(record, rks_res.scf_control, rks_res.used_soscf_fallback, rks_res.guard_strategy)
                else:
                    _sync_gpu()
                    j_s0 = nvrtc_timer.total_compile_s
                    ts0 = time.perf_counter()
                    scf_ctl = _controlled_scf(mf, task, "ACCELERATED_DFMP2")
                    e_scf = float(scf_ctl.e_tot_ha)
                    _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                    _sync_gpu()
                    record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                    record["scf_converged"] = bool(scf_ctl.converged)
                    record["scf_cycles"] = int(scf_ctl.n_cycles)
                    record["k_backend"] = "in_memory_df_scf"
                    _sample_vram()

                record["e_scf_eh"] = e_scf
                if not record["scf_converged"]:
                    record["status"] = "SCF_NOT_CONVERGED"
                    record["error_msg"] = "Reference SCF failed to converge prior to DF-MP2."
                else:
                    # Release JK-fit 3-center buffer before building MP2 RI-fit tensor!
                    if getattr(mf, "with_df", None) is not None and hasattr(mf.with_df, "reset"):
                        try:
                            mf.with_df.reset()
                        except Exception:
                            pass
                    if has_gpu and cp is not None:
                        cp.get_default_memory_pool().free_all_blocks()

                    ri_aux = _resolve_auxbasis(mol, mp2fit=True)
                    if has_gpu:
                        # Always use memory-safe 2D-blocked contraction on 1:64/1:32 or <=48 GB GPUs;
                        # on >=80 GB 1:2 GPUs, run_accelerated_dfmp2 checks VRAM and falls back to
                        # out-of-core FP64 2D-DGEMM automatically if stock DFMP2 exceeds VRAM!
                        force_2d = (
                            "2d_dgemm_ozaki"
                            if (hw_profile.prefers_fp32_mixed_kernels or hw_profile.total_vram_gb < 48.0)
                            else None
                        )
                        mp2_prof = HardwareProfile(
                            gpu_name=hw_profile.gpu_name,
                            compute_cap=hw_profile.compute_cap,
                            total_vram_gb=hw_profile.total_vram_gb,
                            free_vram_gb=hw_profile.free_vram_gb,
                            fp32_tflops=hw_profile.fp32_tflops,
                            fp64_tflops=hw_profile.fp64_tflops,
                            fp64_to_fp32_ratio=hw_profile.fp64_to_fp32_ratio,
                            enable_ozaki_ii=bool(decision.enable_ozaki_ii),
                            probe_wall_ms=hw_profile.probe_wall_ms,
                            is_mock=hw_profile.is_mock,
                            low_native_fp64=hw_profile.low_native_fp64,
                            ozaki_emulated_tflops=hw_profile.ozaki_emulated_tflops,
                            ozaki_gain_ratio=hw_profile.ozaki_gain_ratio,
                        )
                        j_m0 = nvrtc_timer.total_compile_s
                        mp2_res = run_accelerated_dfmp2(
                            mf=mf,
                            mol=mol,
                            ri_aux=ri_aux,
                            profile=mp2_prof,
                            scs=(m_low == "scs-df-mp2"),
                            force_backend=force_2d,
                            frozen_core=task.get("frozen_core", False),
                        )
                        raw_corr = float(mp2_res.e_corr)
                        record["t_mp2_s"] = round(max(0.0, float(mp2_res.t_total_s) - max(0.0, nvrtc_timer.total_compile_s - j_m0)), 6)
                        record["k_backend"] = f"{record['k_backend']}+{mp2_res.backend}"
                        _sample_vram(mp2_res.peak_vram_gb)
                    else:
                        tm0 = time.perf_counter()
                        raw_corr, _, _ = _run_cpu_dfmp2_exact(
                            mf,
                            scs=(m_low == "scs-df-mp2"),
                            frozen_core=task.get("frozen_core", False),
                        )
                        record["t_mp2_s"] = round(time.perf_counter() - tm0, 6)
                        record["k_backend"] = f"{record['k_backend']}+cpu_dfmp2"

                    scale_c = DOUBLE_HYBRID_SPECS[xc_low]["pt2_c"] if m_low == "dh-dft" else 1.0
                    record["e_corr_eh"] = float(scale_c * raw_corr)
                    record["e_tot_eh"] = float(e_scf + record["e_corr_eh"])
                    record["status"] = "CONVERGED"

            # Branch D: O4 Analytic Hessian (native-grid IN_MEMORY_DF + FP64 CPHF Hessian)
            elif route_mode == "IN_MEMORY_DF_HESS":
                mf, _, _ = _build_mean_field(plan_sink=record, mol=mol, task=task, use_df=True, has_gpu=has_gpu)
                record["k_backend"] = "in_memory_df_hess"
                _sync_gpu()
                j_s0 = nvrtc_timer.total_compile_s
                ts0 = time.perf_counter()
                scf_ctl = _controlled_scf(mf, task, "IN_MEMORY_DF_HESS", enable_rescue=True)
                e_scf = float(scf_ctl.e_tot_ha)
                _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                _sync_gpu()
                record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                record["e_scf_eh"] = e_scf
                record["e_tot_eh"] = e_scf
                record["scf_converged"] = bool(scf_ctl.converged)
                record["scf_cycles"] = int(scf_ctl.n_cycles)
                _sample_vram()

                if not record["scf_converged"]:
                    record["status"] = "SCF_NOT_CONVERGED"
                    record["error_msg"] = "SCF failed to converge prior to analytic Hessian."
                else:
                    _sync_gpu()
                    j_h0 = nvrtc_timer.total_compile_s
                    th0 = time.perf_counter()
                    h_cpu = _to_numpy_fp64(mf.Hessian().kernel())
                    _sync_gpu()
                    record["t_hess_s"] = round(max(0.0, (time.perf_counter() - th0) - max(0.0, nvrtc_timer.total_compile_s - j_h0)), 6)
                    _sample_vram()
                    record["status"] = "CONVERGED"

            # Branch E: O6 Explicit 4-Center Direct-DFT single-point
            elif route_mode in ("ANNEALED_DIRECT_SCF", "DIRECT_SCF"):
                mf, _, _ = _build_mean_field(plan_sink=record, mol=mol, task=task, use_df=False, has_gpu=has_gpu)
                _sync_gpu()
                j_s0 = nvrtc_timer.total_compile_s
                ts0 = time.perf_counter()
                if (
                    has_gpu
                    and (not is_open)
                    and hw_profile.prefers_fp32_mixed_kernels
                    and max_l <= 3
                    and getattr(mf, "with_solvent", None) is None
                ):
                    e_scf, conv, n_cyc, k_back, _, scf_ctl = _run_annealed_joltqc_direct_rks_scf(
                        mf,
                        enable_rescue=int(task.get("max_cycle", 100)) >= 15,
                        task_spec=task,
                        return_control=True,
                    )
                    _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                elif is_open:
                    uks_res = run_uks_with_convergence_guard(
                        mf,
                        config=UKSRIJMixedKConfig(
                            route_mode="uks_rij_mixedk",
                            enable_convergence_guard=(int(task.get("max_cycle", 100)) >= 15),
                        ),
                        task_spec=task,
                        free_vram_gb=hw_profile.free_vram_gb,
                    )
                    e_scf = float(uks_res.e_tot_ha)
                    conv = bool(uks_res.converged)
                    n_cyc = int(uks_res.n_cycles)
                    k_back = uks_res.k_backend
                    record["s_squared"] = uks_res.s_squared
                    record.update(uks_res.scf_control)
                    record["used_convergence_guard"] = bool(uks_res.used_convergence_guard)
                    record["guard_strategy"] = uks_res.guard_strategy
                    _sample_vram(uks_res.peak_vram_gb)
                else:
                    k_back = "native_direct_4c_scf"
                    scf_ctl = _controlled_scf(mf, task, "DIRECT_SCF")
                    e_scf = float(scf_ctl.e_tot_ha)
                    conv = bool(scf_ctl.converged)
                    n_cyc = int(scf_ctl.n_cycles)
                    _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                _sync_gpu()
                record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                record["k_backend"] = k_back
                record["e_scf_eh"] = e_scf
                record["e_tot_eh"] = e_scf
                record["scf_converged"] = conv
                record["scf_cycles"] = n_cyc
                _sample_vram()
                record["status"] = "CONVERGED" if conv else "SCF_NOT_CONVERGED"
                if not conv:
                    record["error_msg"] = "Direct-SCF failed to converge."

            # Branch F: O8 4-Tier ChunkedStreamingDF Guard
            elif route_mode in ("CHUNKED_STREAMING_DF", "STREAMING_DF"):
                mf, _, _ = _build_mean_field(plan_sink=record, mol=mol, task=task, use_df=False, has_gpu=has_gpu)
                engine = attach_chunked_streaming_df(
                    mf,
                    hw_profile=hw_profile,
                    eig_cutoff=1e-10,
                    max_chunk_vram_gb=1.8,
                    use_gpu=has_gpu,
                )
                record["storage_tier"] = engine.storage_plan.storage_tier
                record["k_backend"] = f"chunked_df_{engine.storage_plan.storage_tier}"
                try:
                    _sync_gpu()
                    j_s0 = nvrtc_timer.total_compile_s
                    ts0 = time.perf_counter()
                    if is_open:
                        uks_res = run_uks_with_convergence_guard(
                            mf,
                            config=UKSRIJMixedKConfig(
                                route_mode="in_memory_df_uks",
                                enable_convergence_guard=(int(task.get("max_cycle", 100)) >= 15),
                            ),
                            task_spec=task,
                            free_vram_gb=hw_profile.free_vram_gb,
                        )
                        e_scf = float(uks_res.e_tot_ha)
                        conv = bool(uks_res.converged)
                        n_cyc = int(uks_res.n_cycles)
                        record["s_squared"] = uks_res.s_squared
                        record.update(uks_res.scf_control)
                        record["used_convergence_guard"] = bool(uks_res.used_convergence_guard)
                        record["guard_strategy"] = uks_res.guard_strategy
                        _sample_vram(uks_res.peak_vram_gb)
                    else:
                        scf_ctl = _controlled_scf(mf, task, "CHUNKED_STREAMING_DF")
                        e_scf = float(scf_ctl.e_tot_ha)
                        conv = bool(scf_ctl.converged)
                        n_cyc = int(scf_ctl.n_cycles)
                        _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                    _sync_gpu()
                    record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                    record["e_scf_eh"] = e_scf
                    record["e_tot_eh"] = e_scf
                    record["scf_converged"] = conv
                    record["scf_cycles"] = n_cyc
                    _sample_vram()
                    record["status"] = "CONVERGED" if conv else "SCF_NOT_CONVERGED"
                    if not conv:
                        record["error_msg"] = "ChunkedStreamingDF SCF failed to converge."
                finally:
                    engine.close()

            # Branch G: Closed-Shell & Open-Shell RIJ-MixedK (O1 / O2 / O7 wall-breaking pathway)
            elif route_mode == "RIJ_MIXEDK":
                def _exec_rij_mixedk_once(mf_curr: Any, solv_guard_tag: str = "") -> None:
                    j_s0 = nvrtc_timer.total_compile_s
                    if is_open:
                        uks_res = run_uks_with_convergence_guard(
                            mf_curr,
                            config=UKSRIJMixedKConfig(
                                route_mode="uks_rij_mixedk",
                                enable_convergence_guard=(int(task.get("max_cycle", 100)) >= 15),
                            ),
                            task_spec=task,
                            free_vram_gb=hw_profile.free_vram_gb,
                        )
                        record["t_scf_s"] = round(max(0.0, float(uks_res.t_steady_s) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                        record["e_scf_eh"] = float(uks_res.e_tot_ha)
                        record["e_tot_eh"] = float(uks_res.e_tot_ha)
                        record["scf_converged"] = bool(uks_res.converged)
                        record["scf_cycles"] = int(uks_res.n_cycles)
                        record["k_backend"] = uks_res.k_backend
                        record["joltqc_error"] = uks_res.joltqc_error
                        record["s_squared"] = uks_res.s_squared
                        record.update(uks_res.scf_control)
                        record["used_convergence_guard"] = bool(uks_res.used_convergence_guard or bool(solv_guard_tag))
                        record["guard_strategy"] = (
                            f"{uks_res.guard_strategy}+{solv_guard_tag}"
                            if (solv_guard_tag and uks_res.guard_strategy and uks_res.guard_strategy != "none")
                            else (solv_guard_tag or uks_res.guard_strategy)
                        )
                        _sample_vram(uks_res.peak_vram_gb)
                    else:
                        rks_res = run_rks_rij_mixedk_scf(
                            mf_curr,
                            config=RKSRIJMixedKConfig(
                                enable_soscf_fallback=(int(task.get("max_cycle", 100)) >= 15),
                                free_vram_gb_hint=hw_profile.free_vram_gb,
                            ),
                        )
                        record["t_scf_s"] = round(max(0.0, float(rks_res.t_steady_s) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                        record["e_scf_eh"] = float(rks_res.e_tot_ha)
                        record["e_tot_eh"] = float(rks_res.e_tot_ha)
                        record["scf_converged"] = bool(rks_res.converged)
                        record["scf_cycles"] = int(rks_res.n_cycles)
                        record["k_backend"] = rks_res.k_backend
                        record["joltqc_error"] = rks_res.joltqc_error
                        base_guard = rks_res.guard_strategy if rks_res.used_soscf_fallback else "none"
                        record.update(rks_res.scf_control)
                        record["used_convergence_guard"] = bool(rks_res.used_soscf_fallback or bool(solv_guard_tag))
                        record["guard_strategy"] = (
                            f"{base_guard}+{solv_guard_tag}"
                            if (solv_guard_tag and base_guard != "none")
                            else (solv_guard_tag or base_guard)
                        )
                        _sample_vram(rks_res.peak_vram_gb)

                def _append_guard(base: str, tag: str) -> str:
                    if not tag:
                        return base or "none"
                    if not base or base == "none":
                        return tag
                    return f"{base}+{tag}"

                def _purge_gpu_pools() -> None:
                    gc.collect()
                    if has_gpu and cp is not None:
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                            cp.get_default_pinned_memory_pool().free_all_blocks()
                            cp.cuda.Stream.null.synchronize()
                        except Exception:
                            pass

                mol_max_l = max((int(mol.bas_angular(i)) for i in range(mol.nbas)), default=0)
                eff_max_l = max(max_l, mol_max_l)
                solv_str = str(task.get("solvent", "none") or "none").lower().strip()
                has_solv = solv_str not in ("", "none")
                prefers_fp32 = bool(
                    getattr(hw_profile, "prefers_fp32_mixed_kernels", hw_profile.fp64_to_fp32_ratio < 0.15)
                )
                j_override = task.get("j_backend")
                j_tier, j_aux, j_peak_gb, j_reason = select_j_backend(
                    mol=mol,
                    free_vram_gb=hw_profile.free_vram_gb,
                    prefers_fp32_mixed=prefers_fp32,
                    is_open=is_open,
                    max_l=eff_max_l,
                    has_solvent=has_solv,
                    grad_requested=False,
                    override=j_override,
                )
                if j_tier != "jkfit" or j_override is not None:
                    print(f"[J-Guard] {task['task_id']}: tier={j_tier} | {j_reason}", flush=True)

                mf: Any = None

                def _run_j_tier(
                    tier: str,
                    aux_obj: Any,
                    peak_est_gb: float,
                    extra_tag: str = "",
                    force_leb19: bool = False,
                ) -> None:
                    nonlocal mf
                    tier_tag = ""
                    if tier == "weigend":
                        tier_tag = "j_guard_weigend"
                    elif tier == "direct_j_engine":
                        tier_tag = "j_guard_direct_j"
                    elif tier == "direct_joltqc_jk":
                        tier_tag = "j_guard_direct_joltqc_jk"
                    combined_tag = extra_tag
                    if tier_tag:
                        combined_tag = f"{combined_tag}+{tier_tag}" if combined_tag else tier_tag

                    use_df_curr = aux_obj is not None
                    mf_curr, _, _ = _build_mean_field(
                        plan_sink=record,
                        mol=mol,
                        task=task,
                        use_df=use_df_curr,
                        has_gpu=has_gpu,
                        auxbasis_override=aux_obj if use_df_curr else None,
                        free_vram_gb=hw_profile.free_vram_gb,
                        reserved_vram_gb=peak_est_gb if use_df_curr else 0.0,
                    )
                    mf = mf_curr
                    if force_leb19 and getattr(mf_curr, "with_solvent", None) is not None:
                        mf_curr.with_solvent.lebedev_order = 19
                        if hasattr(mf_curr.with_solvent, "sasa_ng"):
                            mf_curr.with_solvent.sasa_ng = 302

                    try:
                        if tier == "direct_joltqc_jk" and has_gpu:
                            _sync_gpu()
                            j_s0 = nvrtc_timer.total_compile_s
                            ts0 = time.perf_counter()
                            e_scf, conv, n_cyc, k_back, jqc_err, scf_ctl = _run_annealed_joltqc_direct_rks_scf(
                                mf_curr,
                                enable_rescue=int(task.get("max_cycle", 100)) >= 15,
                                task_spec=task,
                                return_control=True,
                            )
                            record.update(scf_ctl.record_fields())
                            base_g = scf_ctl.guard_strategy if scf_ctl.used_rescue else "none"
                            _sync_gpu()
                            record["route_mode"] = "ANNEALED_DIRECT_SCF"
                            record["exchange_family"] = ROUTE_EXCHANGE_FAMILY.get("ANNEALED_DIRECT_SCF", "DIRECT_4C_K")
                            record["t_scf_s"] = round(
                                max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)),
                                6,
                            )
                            record["k_backend"] = k_back
                            record["joltqc_error"] = jqc_err
                            record["e_scf_eh"] = e_scf
                            record["e_tot_eh"] = e_scf
                            record["scf_converged"] = conv
                            record["scf_cycles"] = n_cyc
                            merged_g = _append_guard(base_g, combined_tag)
                            record["used_convergence_guard"] = bool(merged_g != "none")
                            record["guard_strategy"] = merged_g
                            _sample_vram()
                        else:
                            _exec_rij_mixedk_once(mf_curr, solv_guard_tag=combined_tag)
                            if not use_df_curr:
                                record["route_mode"] = "DIRECT_SCF"
                                record["exchange_family"] = ROUTE_EXCHANGE_FAMILY.get("DIRECT_SCF", "DIRECT_4C_K")
                    finally:
                        mf_curr = None

                def _release_mf() -> None:
                    nonlocal mf
                    if mf is not None:
                        try:
                            if getattr(mf, "with_df", None) is not None:
                                mf.with_df.reset()
                        except Exception:
                            pass
                        try:
                            if getattr(mf, "grids", None) is not None and hasattr(mf.grids, "reset"):
                                mf.grids.reset()
                        except Exception:
                            pass
                        mf = None
                    _purge_gpu_pools()

                need_retry = False
                try:
                    _run_j_tier(j_tier, j_aux, j_peak_gb)
                except BaseException as exc_oom:
                    if isinstance(exc_oom, (KeyboardInterrupt, SystemExit)) or (not _is_oom_error(exc_oom)):
                        raise
                    if (not has_solv) and (j_tier not in ("jkfit", "weigend")):
                        raise
                    need_retry = True

                if need_retry:
                    _release_mf()
                    recovered = False
                    tried_leb19 = False
                    if has_solv:
                        tried_leb19 = True
                        try:
                            _run_j_tier(
                                j_tier,
                                j_aux,
                                j_peak_gb,
                                extra_tag="solvent_cavity_lebedev19_guard",
                                force_leb19=True,
                            )
                            recovered = True
                        except BaseException as exc_oom2:
                            if isinstance(exc_oom2, (KeyboardInterrupt, SystemExit)) or (not _is_oom_error(exc_oom2)):
                                raise
                            if j_tier not in ("jkfit", "weigend"):
                                raise
                    if not recovered:
                        _release_mf()
                        direct_tier = _choose_direct_j_tier(
                            prefers_fp32_mixed=prefers_fp32,
                            is_open=is_open,
                            max_l=eff_max_l,
                            has_solvent=has_solv,
                        )
                        print(
                            f"[J-Guard] Runtime OOM on RIJ_MIXEDK ({j_tier}); "
                            f"purging VRAM and retrying on L3 {direct_tier}.",
                            flush=True,
                        )
                        record["oom_fallback_triggered"] = True
                        _run_j_tier(
                            direct_tier,
                            None,
                            0.0,
                            extra_tag="solvent_cavity_lebedev19_guard" if tried_leb19 else "",
                            force_leb19=tried_leb19,
                        )
                record["status"] = "CONVERGED" if record["scf_converged"] else "SCF_NOT_CONVERGED"
                if not record["scf_converged"]:
                    record["error_msg"] = "RIJ-MixedK SCF failed to converge."

            # Branch H: Standard In-VRAM 3-Center GPU DF (O1 / O2 / O7 / in-capacity O8)
            elif route_mode == "IN_MEMORY_DF":
                mol_max_l_h = max((int(mol.bas_angular(i)) for i in range(mol.nbas)), default=0)
                eff_max_l_h = max(max_l, mol_max_l_h)
                basis_l_h = str(task.get("basis", "")).lower().strip()
                is_qzvp_or_diff_h = any(tok in basis_l_h for tok in HIGH_L_BASIS_TOKENS) or any(
                    tok in basis_l_h for tok in DIFFUSE_BASIS_TOKENS
                )
                force_gpu_df_h = bool(has_gpu and eff_max_l_h <= 3 and (not is_qzvp_or_diff_h))
                mf, _, _ = _build_mean_field(
                    plan_sink=record,
                    mol=mol,
                    task=task,
                    use_df=True,
                    has_gpu=has_gpu,
                    free_vram_gb=hw_profile.free_vram_gb,
                    force_gpu_df_memory=force_gpu_df_h,
                )
                if is_open:
                    j_s0 = nvrtc_timer.total_compile_s
                    uks_res = run_uks_with_convergence_guard(
                        mf,
                        config=UKSRIJMixedKConfig(
                            route_mode="in_memory_df_uks",
                            enable_convergence_guard=(int(task.get("max_cycle", 100)) >= 15),
                        ),
                        task_spec=task,
                        free_vram_gb=hw_profile.free_vram_gb,
                    )
                    record["t_scf_s"] = round(max(0.0, float(uks_res.t_steady_s) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                    record["e_scf_eh"] = float(uks_res.e_tot_ha)
                    record["e_tot_eh"] = float(uks_res.e_tot_ha)
                    record["scf_converged"] = bool(uks_res.converged)
                    record["scf_cycles"] = int(uks_res.n_cycles)
                    record["k_backend"] = uks_res.k_backend
                    record["s_squared"] = uks_res.s_squared
                    record.update(uks_res.scf_control)
                    record["used_convergence_guard"] = bool(uks_res.used_convergence_guard)
                    record["guard_strategy"] = uks_res.guard_strategy
                    _sample_vram(uks_res.peak_vram_gb)
                else:
                    record["k_backend"] = "in_memory_df_rks"
                    _sync_gpu()
                    j_s0 = nvrtc_timer.total_compile_s
                    ts0 = time.perf_counter()
                    scf_ctl = _controlled_scf(mf, task, "IN_MEMORY_DF")
                    e_scf = float(scf_ctl.e_tot_ha)
                    _apply_scf_control(record, scf_ctl.record_fields(), scf_ctl.used_rescue, scf_ctl.guard_strategy)
                    _sync_gpu()
                    record["t_scf_s"] = round(max(0.0, (time.perf_counter() - ts0) - max(0.0, nvrtc_timer.total_compile_s - j_s0)), 6)
                    record["e_scf_eh"] = e_scf
                    record["e_tot_eh"] = e_scf
                    record["scf_converged"] = bool(scf_ctl.converged)
                    record["scf_cycles"] = int(scf_ctl.n_cycles)
                    _sample_vram()
                record["status"] = "CONVERGED" if record["scf_converged"] else "SCF_NOT_CONVERGED"
                if not record["scf_converged"]:
                    record["error_msg"] = "In-memory DF SCF failed to converge."

            else:
                raise ValueError(f"Unsupported unified route_mode: {route_mode}")

        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                if has_gpu:
                    pm.stop()
                raise
            if _is_oom_error(exc):
                record["status"] = "OOM"
                record["error_msg"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            else:
                record["status"] = "ERROR"
                tb_loc = ""
                if isinstance(exc, AssertionError):
                    tb_frames = traceback.extract_tb(exc.__traceback__)
                    if tb_frames:
                        last_f = tb_frames[-1]
                        tb_loc = f" [{Path(last_f.filename).name}:{last_f.lineno}]"
                record["error_msg"] = f"{type(exc).__name__}{tb_loc}: {str(exc)[:300]}"
                traceback.print_exc()
        finally:
            try:
                _sync_gpu()
            except Exception:
                pass
            t_compute_wall = round(time.perf_counter() - t_wall0, 6)
            pwr = pm.stop() if has_gpu else pwr

    # --- Post-Compute Stage (CPU Thermo, Persistent Disk Writes, Log Breakdown) ---
    record.update(pwr)
    if peak_used_gb > 0.0:
        record["peak_mem_gb"] = round(float(peak_used_gb), 4)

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
        # All per-stage timers across Branches A-H already exclude their exact stage JIT time.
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


def _load_baseline_map(project_root: Path, hw_id: str) -> Dict[str, Dict[str, Any]]:
    base_jsonl = project_root / "results" / "initial_benchmark" / hw_id / "traditional_baseline" / "results.jsonl"
    if not base_jsonl.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for line in base_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["task_id"])] = rec
    return out


def _verify_baseline_env_parity(project_root: Path, hw_id: str, live_rt: Dict[str, Any]) -> Dict[str, Any]:
    """Verify PySCF & GPU4PySCF major.minor parity against traditional_baseline/env.json."""
    base_env_path = project_root / "results" / "initial_benchmark" / hw_id / "traditional_baseline" / "env.json"
    if not base_env_path.is_file():
        return {"baseline_env_found": False, "parity_ok": True}

    base_env = json.loads(base_env_path.read_text(encoding="utf-8"))
    ref_block = base_env.get("live_runtime_env") or base_env
    ref_pyscf = _major_minor(ref_block.get("pyscf_version"))
    ref_g4p = _major_minor(ref_block.get("gpu4pyscf_version"))
    cur_pyscf = _major_minor(live_rt.get("pyscf_version"))
    cur_g4p = _major_minor(live_rt.get("gpu4pyscf_version"))

    pyscf_ok = (ref_pyscf is None or cur_pyscf is None or ref_pyscf == cur_pyscf)
    g4p_ok = (ref_g4p is None or cur_g4p is None or ref_g4p == cur_g4p)
    return {
        "baseline_env_found": True,
        "parity_ok": bool(pyscf_ok and g4p_ok),
        "baseline_pyscf": ref_block.get("pyscf_version"),
        "live_pyscf": live_rt.get("pyscf_version"),
        "baseline_gpu4pyscf": ref_block.get("gpu4pyscf_version"),
        "live_gpu4pyscf": live_rt.get("gpu4pyscf_version"),
    }


def _write_dedup_jsonl(records_by_id: Dict[str, Dict[str, Any]], ordered_ids: Sequence[str], jsonl_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as handle:
        for tid in ordered_ids:
            if tid in records_by_id:
                handle.write(json.dumps(records_by_id[tid], ensure_ascii=True) + "\n")
    tmp_jsonl.replace(jsonl_path)


def _load_existing_records(
    out_dir: Path,
    tasks_by_id: Dict[str, Dict[str, Any]],
    include_shards: bool = True,
) -> Dict[str, Dict[str, Any]]:
    records_by_id: Dict[str, Dict[str, Any]] = {}
    candidates: List[Path] = []
    main_jsonl = out_dir / "results.jsonl"
    if main_jsonl.is_file():
        candidates.append(main_jsonl)
    if include_shards:
        candidates.extend(sorted(out_dir.glob("results.shard_*.jsonl")))

    for fp in candidates:
        with fp.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                tid = str(rec["task_id"])
                if tid in tasks_by_id and is_record_artifacts_complete(rec, tasks_by_id[tid], out_dir):
                    # Prefer current SOLVER_VERSION and CONVERGED records when merging shards
                    prev = records_by_id.get(tid)
                    if prev is None:
                        records_by_id[tid] = rec
                    else:
                        rec_cur_ver = str(rec.get("solver_version", "")) == SOLVER_VERSION
                        prev_cur_ver = str(prev.get("solver_version", "")) == SOLVER_VERSION
                        if rec_cur_ver and not prev_cur_ver:
                            records_by_id[tid] = rec
                        elif rec_cur_ver == prev_cur_ver:
                            if rec.get("status") == "CONVERGED" or prev.get("status") != "CONVERGED":
                                records_by_id[tid] = rec
    return records_by_id


def execute_dry_run_audit(
    project_root: Path,
    hw_profile: HardwareProfile,
    hw_id: str = "l4_24gb",
    benchmark_rel: str = "benchmarks/initial_benchmark/initial_benchmark.json",
    reactions_rel: str = "benchmarks/reactions/reaction_definitions.json",
    out_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Perform a zero-compute audit of task routing, failure coverage and reaction consistency."""
    manifest = json.loads((project_root / benchmark_rel).read_text(encoding="utf-8"))
    tasks: List[Dict[str, Any]] = manifest["tasks"]
    reactions = load_reaction_definitions(project_root / reactions_rel)
    base_map = _load_baseline_map(project_root, hw_id=hw_id)

    planner = ReactionConsistencyPlanner(reactions)
    plan = planner.plan_batch(tasks, hw_profile=hw_profile)

    route_counts = Counter(d.route_mode for d in plan.locked_decisions.values())
    exch_counts = Counter(d.exchange_family for d in plan.locked_decisions.values())
    ozaki_count = sum(1 for d in plan.locked_decisions.values() if d.enable_ozaki_ii)

    by_op_routes: Dict[str, Dict[str, int]] = {}
    failure_coverage: Dict[str, List[Dict[str, Any]]] = {
        "OOM": [],
        "TIMEOUT": [],
        "SCF_NOT_CONVERGED": [],
        "ERROR": [],
    }
    for t in tasks:
        tid = str(t["task_id"])
        op = str(t["op_class"])
        dec = plan.locked_decisions[tid]
        by_op_routes.setdefault(op, Counter())
        by_op_routes[op][dec.route_mode] += 1

        bst = str(base_map.get(tid, {}).get("status", "UNKNOWN"))
        if bst in failure_coverage:
            failure_coverage[bst].append(
                {
                    "task_id": tid,
                    "op_class": op,
                    "nao": int(t["nao"]),
                    "assigned_route": dec.route_mode,
                    "ozaki_active": dec.enable_ozaki_ii,
                    "predicted_vram_gb": dec.predicted_vram_gb,
                    "timeout_s": dec.timeout_s,
                }
            )

    report = {
        "solver_version": SOLVER_VERSION,
        "hw_id": hw_id,
        "hardware_profile": hw_profile.to_dict(),
        "total_tasks": len(tasks),
        "route_distribution": dict(sorted(route_counts.items())),
        "exchange_family_distribution": dict(sorted(exch_counts.items())),
        "ozaki_enabled_tasks": ozaki_count,
        "operator_route_matrix": {k: dict(sorted(v.items())) for k, v in sorted(by_op_routes.items())},
        "reaction_consistency_summary": plan.to_summary_dict(),
        "baseline_failure_interception": {
            k: {"count": len(v), "tasks": v} for k, v in failure_coverage.items()
        },
        "decisions_by_task_id": {tid: dec.to_dict() for tid, dec in plan.locked_decisions.items()},
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def consolidate_and_audit_results(
    project_root: Path,
    hw_id: str,
    out_dir: Path,
    benchmark_rel: str = "benchmarks/initial_benchmark/initial_benchmark.json",
    reactions_rel: str = "benchmarks/reactions/reaction_definitions.json",
    tol_kcal: float = 0.03,
) -> Dict[str, Any]:
    """Atomically merge shard/main JSONL records into results.jsonl, summary.csv, and reaction_audit.json."""
    manifest = json.loads((project_root / benchmark_rel).read_text(encoding="utf-8"))
    tasks: List[Dict[str, Any]] = manifest["tasks"]
    tasks_by_id = {str(t["task_id"]): t for t in tasks}
    ordered_ids = [str(t["task_id"]) for t in tasks]
    reactions = load_reaction_definitions(project_root / reactions_rel)
    base_map = _load_baseline_map(project_root, hw_id=hw_id)

    records_by_id = _load_existing_records(out_dir=out_dir, tasks_by_id=tasks_by_id, include_shards=True)
    _write_dedup_jsonl(records_by_id, ordered_ids, out_dir / "results.jsonl")
    write_summary_csv(records_by_id, ordered_ids, out_dir / "summary.csv")

    test_energies = {
        tid: float(r["e_tot_eh"])
        for tid, r in records_by_id.items()
        if r.get("status") == "CONVERGED" and r.get("e_tot_eh") is not None
    }
    ref_energies = {
        tid: float(r["e_tot_eh"])
        for tid, r in base_map.items()
        if r.get("status") == "CONVERGED" and r.get("e_tot_eh") is not None
    }
    rxn_audit = evaluate_reaction_errors(reactions, test_energies, ref_energies, tol_kcal=tol_kcal)

    # Compute per-operator speedup & accuracy metrics
    op_stats: Dict[str, Dict[str, Any]] = {}
    all_speedups: List[float] = []
    same_ham_errs_kcal: List[float] = []
    max_jit_s = 0.0
    rescued_total = 0

    for op in sorted({str(t["op_class"]) for t in tasks}):
        op_tids = [str(t["task_id"]) for t in tasks if str(t["op_class"]) == op]
        op_done = [records_by_id[tid] for tid in op_tids if tid in records_by_id]
        op_conv = [r for r in op_done if r.get("status") == "CONVERGED"]
        op_spds: List[float] = []
        op_resc = 0
        for r in op_conv:
            tid = str(r["task_id"])
            max_jit_s = max(max_jit_s, float(r.get("t_jit_compile_s") or 0.0))
            brec = base_map.get(tid, {})
            bst = brec.get("status")
            if bst in ("OOM", "TIMEOUT", "SCF_NOT_CONVERGED", "ERROR", "CRASH"):
                op_resc += 1
                rescued_total += 1
            elif bst == "CONVERGED":
                bt = brec.get("t_steady_s")
                at = r.get("t_steady_s")
                if bt and at and float(bt) > 0 and float(at) > 0:
                    spd = float(bt) / float(at)
                    op_spds.append(spd)
                    all_speedups.append(spd)
                if r.get("exchange_family") == "RI_K" and brec.get("e_tot_eh") is not None and r.get("e_tot_eh") is not None:
                    same_ham_errs_kcal.append(abs(float(r["e_tot_eh"]) - float(brec["e_tot_eh"])) * HARTREE_TO_KCAL)

        gmean_op = geometric_mean(op_spds)
        op_stats[op] = {
            "total_in_benchmark": len(op_tids),
            "recorded": len(op_done),
            "converged": len(op_conv),
            "rescued_baseline_failures": op_resc,
            "paired_speedup_count": len(op_spds),
            "geomean_steady_speedup": round(gmean_op, 4) if gmean_op is not None else None,
        }

    gmean_all = geometric_mean(all_speedups)
    audit_payload = {
        "solver_version": SOLVER_VERSION,
        "hw_id": hw_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_benchmark_tasks": len(tasks),
        "total_recorded": len(records_by_id),
        "total_converged": sum(1 for r in records_by_id.values() if r.get("status") == "CONVERGED"),
        "total_rescued_baseline_failures": rescued_total,
        "max_t_jit_compile_s": round(max_jit_s, 6),
        "max_same_hamiltonian_abs_de_kcal": round(max(same_ham_errs_kcal), 6) if same_ham_errs_kcal else 0.0,
        "overall_geomean_steady_speedup": round(gmean_all, 4) if gmean_all is not None else None,
        "operator_class_summary": op_stats,
        "reaction_energy_audit": rxn_audit,
    }
    rxn_out = out_dir / "reaction_audit.json"
    tmp_rxn = rxn_out.with_suffix(".json.tmp")
    tmp_rxn.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp_rxn.replace(rxn_out)
    return audit_payload


def run_unified_batch_harness(
    project_root: Path,
    hw_id: str,
    out_dir: Path,
    benchmark_rel: str = "benchmarks/initial_benchmark/initial_benchmark.json",
    reactions_rel: str = "benchmarks/reactions/reaction_definitions.json",
    cache_archive: Optional[Path] = None,
    local_cache_root: Optional[Path] = None,
    resume: bool = True,
    force_rerun: bool = False,
    max_tasks: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
    preset: str = "",
    task_ids_csv: str = "",
    min_nao: int = 0,
    max_nao: int = 0,
    exclude_heavy_bosses: bool = False,
    only_heavy_bosses: bool = False,
    hw_profile: Optional[HardwareProfile] = None,
    mock_hw_spec: Optional[Dict[str, Any]] = None,
    allow_cpu_fallback: bool = False,
) -> Dict[str, Any]:
    """Run the unified adaptive batch harness with subprocess fault isolation."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard arguments: shard_idx={shard_idx}, num_shards={num_shards}")

    env_boot = ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=True)

    eff_cache_root = local_cache_root or Path(f"/tmp/jit_cache_{hw_id}")
    if cache_archive is None:
        default_arc = project_root / "cache" / "sm_89_full_cache.tar.gz"
        if "l4" in hw_id.lower() or "4090" in hw_id.lower():
            if default_arc.is_file():
                cache_archive = default_arc
    cache_info = configure_local_jit_cache(local_cache_root=eff_cache_root, cache_archive=cache_archive)

    if hw_profile is None:
        if mock_hw_spec is not None:
            if "fp64_to_fp32_ratio" in mock_hw_spec and "probe_wall_ms" in mock_hw_spec:
                hw_profile = HardwareProfile(**dict(mock_hw_spec))
            else:
                hw_profile = probe_gpu_hardware(mock_spec=dict(mock_hw_spec))
        else:
            try:
                hw_profile = probe_gpu_hardware_with_ozaki_gate(
                    project_root=str(project_root),
                    matrix_dim=1536,
                    min_gain_ratio=1.15,
                )
            except Exception:
                if not allow_cpu_fallback:
                    raise
                hw_profile = probe_gpu_hardware(
                    mock_spec={"gpu_name": "CPU-Fallback-Harness", "enable_ozaki_ii": False}
                )

    manifest = json.loads((project_root / benchmark_rel).read_text(encoding="utf-8"))
    all_tasks: List[Dict[str, Any]] = manifest["tasks"]
    tasks_by_id = {str(t["task_id"]): t for t in all_tasks}
    ordered_ids = [str(t["task_id"]) for t in all_tasks]
    reactions = load_reaction_definitions(project_root / reactions_rel)
    base_map = _load_baseline_map(project_root, hw_id=hw_id)

    planner = ReactionConsistencyPlanner(reactions)
    plan: ConsistencyPlanReport = planner.plan_batch(all_tasks, hw_profile=hw_profile)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "routing_plan.json").write_text(
        json.dumps(
            {
                "solver_version": SOLVER_VERSION,
                "hardware_profile": hw_profile.to_dict(),
                "cache_info": cache_info,
                "reaction_plan": plan.to_summary_dict(),
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # Persist env.json and check major.minor version parity against traditional_baseline
    rt_probe = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)
    parity = _verify_baseline_env_parity(project_root, hw_id=hw_id, live_rt=rt_probe)
    if rt_probe["has_gpu"] and not parity["parity_ok"]:
        raise RuntimeError(f"Solver major.minor version mismatch against traditional_baseline/env.json: {parity}")

    env_json_path = out_dir / "env.json"
    env_payload = {
        "solver_mode": "adaptive_accelerated",
        "solver_version": SOLVER_VERSION,
        "hw_id": hw_id,
        "hardware_profile": hw_profile.to_dict(),
        "runtime_capabilities": rt_probe,
        "environment_bootstrap": env_boot,
        "jit_cache": cache_info,
        "baseline_version_parity": parity,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    env_json_path.write_text(json.dumps(env_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    # Determine target task filter subset
    selected_tasks = list(all_tasks)
    if preset:
        if preset not in PRESET_TASK_MAP:
            raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(PRESET_TASK_MAP.keys())}")
        wanted = set(PRESET_TASK_MAP[preset])
        selected_tasks = [t for t in selected_tasks if t["task_id"] in wanted]
    if task_ids_csv.strip():
        wanted_csv = {s.strip() for s in task_ids_csv.split(",") if s.strip()}
        selected_tasks = [t for t in selected_tasks if t["task_id"] in wanted_csv]
    if min_nao > 0:
        selected_tasks = [t for t in selected_tasks if int(t["nao"]) >= min_nao]
    if max_nao > 0:
        selected_tasks = [t for t in selected_tasks if int(t["nao"]) <= max_nao]
    if exclude_heavy_bosses:
        boss_set = set(HEAVY_BOSS_TASK_IDS)
        selected_tasks = [t for t in selected_tasks if t["task_id"] not in boss_set]
    if only_heavy_bosses:
        boss_set = set(HEAVY_BOSS_TASK_IDS)
        selected_tasks = [t for t in selected_tasks if t["task_id"] in boss_set]

    records_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and not force_rerun:
        records_by_id = _load_existing_records(out_dir=out_dir, tasks_by_id=tasks_by_id, include_shards=True)

    # Slice by deterministic sorted selected_tasks BEFORE filtering out records_by_id so
    # sequential or concurrent shards never shift modulo indices as earlier shards finish!
    selected_sorted = sorted(selected_tasks, key=lambda item: (int(item["nao"]), str(item["task_id"])))
    if num_shards > 1:
        selected_sorted = [t for i, t in enumerate(selected_sorted) if (i % num_shards) == shard_idx]
    def _is_converged_current_version(tid_key: str) -> bool:
        rec_existing = records_by_id.get(tid_key)
        if rec_existing is None:
            return False
        return (
            rec_existing.get("status") == "CONVERGED"
            and str(rec_existing.get("solver_version", "")) == SOLVER_VERSION
        )

    pending = [
        t
        for t in selected_sorted
        if force_rerun or (not _is_converged_current_version(str(t["task_id"])))
    ]
    if max_tasks > 0:
        pending = pending[:max_tasks]

    shard_jsonl_path = (
        (out_dir / f"results.shard_{shard_idx}_of_{num_shards}.jsonl")
        if num_shards > 1
        else (out_dir / "results.jsonl")
    )
    shard_records: Dict[str, Dict[str, Any]] = dict(records_by_id) if num_shards == 1 else {}
    if num_shards > 1 and resume and not force_rerun and shard_jsonl_path.is_file():
        for line in shard_jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                shard_records[str(r["task_id"])] = r

    artifacts_dir = Path(os.environ.get("ADAQC_SCRATCH") or "/tmp") / f"adaqc_{hw_id}_s{shard_idx}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    already_done_count = sum(1 for tid_k in records_by_id if _is_converged_current_version(tid_k))
    stage_title = f"ADAQC ({hw_id}" + (f" [{preset}]" if preset else "") + ")"
    logger = TaskProgressLogger(stage_label=stage_title, total_tasks=max(len(pending), 1))
    print(
        f"[AdaQC {SOLVER_VERSION}] hw_id={hw_id} | gpu={hw_profile.gpu_name} | "
        f"selected={len(selected_tasks)}/{len(all_tasks)} | already_done={already_done_count} | "
        f"shard={shard_idx}/{num_shards} | pending={len(pending)} | cubins={cache_info['cubin_count']}",
        flush=True,
    )

    queue: List[Dict[str, Any]] = list(pending)
    executed_idx = 0

    while queue:
        task = queue.pop(0)
        executed_idx += 1
        tid = str(task["task_id"])
        nao = int(task["nao"])
        dec = plan.locked_decisions[tid]

        final_rec: Optional[Dict[str, Any]] = None
        final_route_used = dec.route_mode

        for attempt_idx, try_route in enumerate(dec.fallback_chain):
            try_timeout_s = (
                compute_adaptive_timeout_s(task, try_route, hw_profile=hw_profile)
                if attempt_idx > 0
                else dec.timeout_s
            )
            try_ozaki = (
                select_task_ozaki_flag(task, hw_profile, try_route)
                if attempt_idx > 0
                else dec.enable_ozaki_ii
            )
            try_dec = RouteDecision(
                task_id=dec.task_id,
                route_mode=try_route,
                fallback_chain=dec.fallback_chain[attempt_idx:],
                enable_ozaki_ii=try_ozaki,
                predicted_vram_gb=dec.predicted_vram_gb,
                vram_budget_gb=dec.vram_budget_gb,
                active_pair_fraction=dec.active_pair_fraction,
                geometric_sparsity=dec.geometric_sparsity,
                rationale=dec.rationale,
                exchange_family=ROUTE_EXCHANGE_FAMILY.get(try_route, dec.exchange_family),
                timeout_s=try_timeout_s,
            )

            tmp_in = artifacts_dir / f"in_{tid}.json"
            tmp_out = artifacts_dir / f"out_{tid}.json"
            tmp_in.write_text(
                json.dumps(
                    {
                        "task": task,
                        "decision": try_dec.to_dict(),
                        "hw_profile": hw_profile.to_dict(),
                    }
                ),
                encoding="utf-8",
            )
            if tmp_out.exists():
                tmp_out.unlink()

            child_env = os.environ.copy()
            if try_dec.enable_ozaki_ii:
                child_env["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
                child_env["CUBLAS_EMULATION_STRATEGY"] = "eager"
            else:
                child_env.pop("CUBLAS_EMULATE_DOUBLE_PRECISION", None)
                child_env.pop("CUBLAS_EMULATION_STRATEGY", None)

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
                "--single_worker_json",
                str(tmp_in),
                "--single_out_json",
                str(tmp_out),
                "--artifacts_dir",
                str(artifacts_dir),
            ]
            if allow_cpu_fallback:
                cmd.append("--allow_cpu_fallback")

            t0 = time.perf_counter()
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=child_env,
                preexec_fn=os.setsid,
            )
            timed_out = False
            try:
                stdout_text, _ = proc.communicate(timeout=try_dec.timeout_s)
                ret = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                stdout_text, _ = proc.communicate()
                ret = -9

            dt_wall = round(time.perf_counter() - t0, 3)
            tmp_in.unlink(missing_ok=True)

            if timed_out:
                final_rec = {
                    "task_id": tid,
                    "mol_id": task["mol_id"],
                    "domain": task["domain"],
                    "op_class": task["op_class"],
                    "scale_tier": task["scale_tier"],
                    "hw_id": hw_id,
                    "gpu_name": hw_profile.gpu_name,
                    "compute_cap": hw_profile.compute_cap,
                    "solver_mode": "adaptive_accelerated",
                    "solver_version": SOLVER_VERSION,
                    "record_origin": "measured_fresh_adaptive",
                    "route_mode": try_route,
                    "exchange_family": try_dec.exchange_family,
                    "ozaki_active": try_dec.enable_ozaki_ii,
                    "method": task["method"],
                    "xc": task["xc"],
                    "basis": task["basis"],
                    "solvent": task["solvent"],
                    "charge": int(task["charge"]),
                    "spin": int(task["spin"]),
                    "grad_requested": bool(task["grad"]),
                    "hess_requested": bool(task["hessian"]),
                    "status": "TIMEOUT",
                    "error_msg": f"Exceeded adaptive subprocess timeout of {try_dec.timeout_s}s.",
                    "natoms": int(task["natoms"]),
                    "nao": nao,
                    "max_l": int(task["max_l"]),
                    "t_total_s": dt_wall,
                    "t_jit_compile_s": 0.0,
                    "t_steady_s": dt_wall,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                tmp_out.unlink(missing_ok=True)
                break

            if tmp_out.is_file():
                rec = json.loads(tmp_out.read_text(encoding="utf-8"))
                tmp_out.unlink(missing_ok=True)
            else:
                is_oom = _is_oom_or_df_assertion_failure(ret, "", stdout_text or "")
                rec = {
                    "task_id": tid,
                    "mol_id": task["mol_id"],
                    "domain": task["domain"],
                    "op_class": task["op_class"],
                    "scale_tier": task["scale_tier"],
                    "hw_id": hw_id,
                    "gpu_name": hw_profile.gpu_name,
                    "compute_cap": hw_profile.compute_cap,
                    "solver_mode": "adaptive_accelerated",
                    "solver_version": SOLVER_VERSION,
                    "record_origin": "measured_fresh_adaptive",
                    "route_mode": try_route,
                    "exchange_family": try_dec.exchange_family,
                    "ozaki_active": try_dec.enable_ozaki_ii,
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
                    "t_total_s": dt_wall,
                    "t_jit_compile_s": 0.0,
                    "t_steady_s": dt_wall,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }

            if attempt_idx > 0:
                rec["oom_fallback_triggered"] = True
                rec["initial_route_mode"] = dec.route_mode

            final_rec = rec
            final_route_used = str(rec.get("route_mode", try_route))

            if rec.get("status") == "CONVERGED":
                break

            can_retry_oom = (
                attempt_idx + 1 < len(dec.fallback_chain)
                and (
                    rec.get("status") == "OOM"
                    or _is_oom_or_df_assertion_failure(ret, str(rec.get("error_msg", "")), stdout_text or "")
                )
            )
            if not can_retry_oom:
                break

        assert final_rec is not None
        records_by_id[tid] = final_rec
        shard_records[tid] = final_rec
        _write_dedup_jsonl(shard_records, ordered_ids, shard_jsonl_path)
        if num_shards == 1:
            write_summary_csv(records_by_id, ordered_ids, out_dir / "summary.csv")

        # Propagate any exchange-family-changing runtime fallback to coupled reaction siblings!
        if final_route_used != dec.route_mode:
            requeued = planner.propagate_runtime_fallback(
                plan=plan,
                failed_task_id=tid,
                new_route_mode=final_route_used,
                tasks_by_id=tasks_by_id,
            )
            for sib_id in requeued:
                if sib_id in records_by_id and all(q["task_id"] != sib_id for q in queue):
                    queue.append(tasks_by_id[sib_id])
                    logger.total_tasks += 1

        brec = base_map.get(tid, {})
        bst = brec.get("status")
        de_kcal: Optional[float] = None
        spd: Optional[float] = None
        if final_rec.get("status") == "CONVERGED" and bst == "CONVERGED":
            if brec.get("e_tot_eh") is not None and final_rec.get("e_tot_eh") is not None:
                de_kcal = (float(final_rec["e_tot_eh"]) - float(brec["e_tot_eh"])) * HARTREE_TO_KCAL
            bt = brec.get("t_steady_s")
            at = final_rec.get("t_steady_s")
            if bt and at and float(bt) > 0 and float(at) > 0:
                spd = float(bt) / float(at)

        extras = [
            ("route", f"{str(final_rec.get('route_mode')):<22s}"),
            ("jit", f"{float(final_rec.get('t_jit_compile_s') or 0.0):5.2f}s"),
        ]
        if spd is not None:
            extras.append(("spd", f"{spd:5.2f}x"))
        elif bst in ("OOM", "TIMEOUT", "SCF_NOT_CONVERGED", "ERROR"):
            extras.append(("base", f"RESCUED({bst})"))

        logger.log_task(
            idx=executed_idx,
            task_id=tid,
            nao=nao,
            status=str(final_rec.get("status")),
            steady_s=final_rec.get("t_steady_s"),
            peak_mem_gb=final_rec.get("peak_mem_gb"),
            extras=extras,
            baseline_status=bst,
            delta_e_kcal=de_kcal if final_rec.get("exchange_family") == "RI_K" else None,
            speedup=spd,
        )

        # New kernels are already in the kernel folder; this also updates the optional archive.
        if cache_archive is not None and int(final_rec.get("new_cubins_compiled") or 0) > 0:
            try:
                persist_incremental_cubins_to_archive(local_cache_root=eff_cache_root, cache_archive=cache_archive)
            except Exception as sync_exc:
                print(f"[IncrementalCacheSync] Warning during post-task sync: {sync_exc}", flush=True)

    banner_stats = logger.print_summary_banner()
    cubin_sync_summary: Dict[str, Any] = {"updated": False, "reason": "no_cache_archive"}
    if cache_archive is not None:
        try:
            cubin_sync_summary = persist_incremental_cubins_to_archive(
                local_cache_root=eff_cache_root,
                cache_archive=cache_archive,
            )
        except Exception as sync_exc:
            cubin_sync_summary = {"updated": False, "error": str(sync_exc)}
            print(f"[IncrementalCacheSync] Warning during batch-end sync: {sync_exc}", flush=True)

    if num_shards == 1:
        audit = consolidate_and_audit_results(
            project_root=project_root,
            hw_id=hw_id,
            out_dir=out_dir,
            benchmark_rel=benchmark_rel,
            reactions_rel=reactions_rel,
        )
        rxn_eval = audit["reaction_energy_audit"]
        if rxn_eval["reactions"]:
            print(f"[UnifiedRunner] Completed reactions vs baseline (tol={rxn_eval['tol_kcal']} kcal/mol):")
            for r_i, row in enumerate(rxn_eval["reactions"], 1):
                print(
                    format_reaction_summary_line(
                        r_i,
                        len(rxn_eval["reactions"]),
                        row["rxn_id"],
                        row["de_test_kcal"],
                        row["de_ref_kcal"],
                        row["error_kcal"],
                        row["passed"],
                    ),
                    flush=True,
                )
        return {"banner": banner_stats, "audit": audit, "cubin_sync": cubin_sync_summary}

    return {"banner": banner_stats, "shard_jsonl": str(shard_jsonl_path), "cubin_sync": cubin_sync_summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AdaQC batch runner.")
    parser.add_argument("--project_root", type=str, default="", help="Project root override.")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="benchmarks/initial_benchmark/initial_benchmark.json",
        help="Relative path to benchmark manifest JSON.",
    )
    parser.add_argument(
        "--reactions",
        type=str,
        default="benchmarks/reactions/reaction_definitions.json",
        help="Relative path to reaction definitions JSON.",
    )
    parser.add_argument("--hw_id", type=str, default="l4_24gb", help="Hardware identifier.")
    parser.add_argument("--out_dir", type=str, default="", help="Output directory override.")
    parser.add_argument("--cache_archive", type=str, default="", help="Optional path to sm_<cc>_full_cache.tar.gz.")
    parser.add_argument("--local_cache_root", type=str, default="", help="Optional local scratch cache root.")
    parser.add_argument("--dry_run_audit", action="store_true", default=False, help="Run zero-compute routing audit.")
    parser.add_argument("--dry_run_out", type=str, default="", help="Optional output JSON for --dry_run_audit.")
    parser.add_argument("--merge_shards", action="store_true", default=False, help="Merge shard JSONLs and audit reactions.")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from completed records.")
    parser.add_argument("--force_rerun", action="store_true", default=False, help="Force re-execution of selected tasks.")
    parser.add_argument("--max_tasks", type=int, default=0, help="Cap on pending tasks to execute.")
    parser.add_argument("--shard_idx", type=int, default=0, help="Zero-based shard index.")
    parser.add_argument("--num_shards", type=int, default=1, help="Total shard count.")
    parser.add_argument("--preset", type=str, default="", help="Named task preset (smoke_8, a100_smoke_12).")
    parser.add_argument("--task_ids", type=str, default="", help="Comma-separated list of task_ids to execute.")
    parser.add_argument("--min_nao", type=int, default=0, help="Minimum N_AO filter (inclusive).")
    parser.add_argument("--max_nao", type=int, default=0, help="Maximum N_AO filter (inclusive).")
    parser.add_argument("--exclude_heavy_bosses", action="store_true", default=False, help="Skip >45-min Tier-4 heavy Boss tasks.")
    parser.add_argument("--only_heavy_bosses", action="store_true", default=False, help="Run only Tier-4 heavy Boss tasks.")
    parser.add_argument("--allow_cpu_fallback", action="store_true", default=False, help="Allow CPU PySCF fallback for testing without a GPU.")
    parser.add_argument("--single_worker_json", type=str, default="", help="Internal worker flag: single input payload JSON.")
    parser.add_argument("--single_out_json", type=str, default="", help="Internal worker flag: single output record JSON.")
    parser.add_argument("--artifacts_dir", type=str, default="/tmp/unified_artifacts", help="Scratch artifacts directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = resolve_project_root(args.project_root or None)
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else (root / "results" / "initial_benchmark" / args.hw_id / "adaptive_accelerated")
    )

    if args.single_worker_json:
        payload = json.loads(Path(args.single_worker_json).read_text(encoding="utf-8"))
        dec_dict = dict(payload["decision"])
        dec_dict["fallback_chain"] = tuple(dec_dict.get("fallback_chain", (dec_dict["route_mode"],)))
        decision = RouteDecision(**dec_dict)
        hw_prof = HardwareProfile(**payload["hw_profile"])
        rec = execute_single_unified_task(
            task=payload["task"],
            decision=decision,
            hw_profile=hw_prof,
            project_root=root,
            hw_id=args.hw_id,
            artifacts_dir=Path(args.artifacts_dir),
            out_dir=out_dir,
            allow_cpu_fallback=bool(args.allow_cpu_fallback),
        )
        Path(args.single_out_json).write_text(json.dumps(rec, ensure_ascii=True), encoding="utf-8")
        return

    if args.dry_run_audit:
        ensure_cutensor_and_joltqc_env(project_root=root, install_joltqc_if_missing=False)
        try:
            hw_prof = probe_gpu_hardware_with_ozaki_gate(project_root=str(root))
        except Exception:
            if not args.allow_cpu_fallback:
                raise
            hw_prof = probe_gpu_hardware(mock_spec={"gpu_name": "NVIDIA L4 (dry-run mock)", "enable_ozaki_ii": True})
        dry_out = Path(args.dry_run_out).resolve() if args.dry_run_out else (out_dir / "dry_run_routing_audit.json")
        rep = execute_dry_run_audit(
            project_root=root,
            hw_profile=hw_prof,
            hw_id=args.hw_id,
            benchmark_rel=args.benchmark,
            reactions_rel=args.reactions,
            out_json_path=dry_out,
        )
        print(
            f"[UnifiedDryRun] tasks={rep['total_tasks']} | routes={rep['route_distribution']} | "
            f"ozaki_tasks={rep['ozaki_enabled_tasks']} | cross_rxn_remaining="
            f"{rep['reaction_consistency_summary']['cross_route_reactions_remaining']} -> {dry_out}",
            flush=True,
        )
        return

    if args.merge_shards:
        audit = consolidate_and_audit_results(
            project_root=root,
            hw_id=args.hw_id,
            out_dir=out_dir,
            benchmark_rel=args.benchmark,
            reactions_rel=args.reactions,
        )
        print(
            f"[UnifiedMerge] recorded={audit['total_recorded']}/{audit['total_benchmark_tasks']} | "
            f"converged={audit['total_converged']} | rescued={audit['total_rescued_baseline_failures']} | "
            f"geomean_speedup={audit['overall_geomean_steady_speedup']}x",
            flush=True,
        )
        return

    cache_arc = Path(args.cache_archive).resolve() if args.cache_archive else None
    local_croot = Path(args.local_cache_root).resolve() if args.local_cache_root else None
    run_unified_batch_harness(
        project_root=root,
        hw_id=args.hw_id,
        out_dir=out_dir,
        benchmark_rel=args.benchmark,
        reactions_rel=args.reactions,
        cache_archive=cache_arc,
        local_cache_root=local_croot,
        resume=bool(args.resume),
        force_rerun=bool(args.force_rerun),
        max_tasks=int(args.max_tasks),
        shard_idx=int(args.shard_idx),
        num_shards=int(args.num_shards),
        preset=args.preset,
        task_ids_csv=args.task_ids,
        min_nao=int(args.min_nao),
        max_nao=int(args.max_nao),
        exclude_heavy_bosses=bool(args.exclude_heavy_bosses),
        only_heavy_bosses=bool(args.only_heavy_bosses),
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )


if __name__ == "__main__":
    main()
