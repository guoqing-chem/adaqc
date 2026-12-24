#!/usr/bin/env python3
"""Precompiled Full-Angular-Momentum GPU Kernel Cache Builder (`src/harness/warmup_jit_cache.py`).

Ahead-of-Time (AOT) / Pre-Warmed CUDA & JoltQC Kernel Compilation Engine:
  1. Mathematical Set-Cover Synthetic Micro-Clusters:
     Covers 100.0% of all atomic-orbital ``(ang, split_nprim)``, ``jkfit`` auxiliary,
     ``mp2fit`` auxiliary, and ``def2-ecp`` semi-local projector tuples across all benchmark
     tasks and all 20 elements (``H`` through ``Pt``) and all 7 basis sets
     (``def2-svp``, ``def2-tzvp``, ``def2-tzvpp``, ``def2-tzvpd``, ``def2-qzvp``,
     ``aug-cc-pvtz``, ``pcseg-2``) in ``benchmarks/initial_benchmark/initial_benchmark.json``.
  2. Full Eight-Operator (O1-O8) & Dual-Spin / Range-Separation Kernel Coverage:
     Precompiles closed-shell (``n_dm=1``) and open-shell (``n_dm=2``) pathways across
     ``omega in {0.0, 0.3}``, all XC functional rungs (``HF``, ``PBE``, ``r2SCAN``,
     ``B3LYP``, ``PBE0``, ``wB97M-V``, ``B2PLYP``, ``PBE0-DH``), implicit solvents
     (``IEF-PCM``, ``SMD``, including analytic ``SMD`` nuclear gradients), ``RIJ-MixedK``
     SCF & Pulay analytic gradients, 4-stage annealed ``Direct-DFT``, 2D-DGEMM ``DF-MP2``,
     analytic Hessians (including heavy-metal ``Pt`` ``def2-ecp`` second derivatives),
     ``ChunkedStreamingDF``, and second-order Newton/SOSCF orbital rotation.
  3. Portable Tarball Packaging & Fresh-Subprocess Zero-Cold-JIT Verification:
     Packages ``cupy/``, ``nv_compute/``, ``xdg_cache/``, and ``cache_manifest.json``
     into ``cache/sm_<cc>_full_cache.tar.gz`` (``cache/sm_89_full_cache.tar.gz`` on
     NVIDIA L4) and verifies in a clean isolated subprocess unpacked into a cold directory
     that ``t_jit_compile_s == 0.0``, ``nvrtc_compile_calls == 0``, and
     ``new_cubins_compiled == 0``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _THIS_DIR.parent
_PROJECT_DIR = _SRC_DIR.parent
for _cand_p in (str(_PROJECT_DIR), str(_SRC_DIR)):
    if _cand_p not in sys.path:
        sys.path.insert(0, _cand_p)

import importlib

for _mge_alias in ("solver.mixed_grad_engine", "src.solver.mixed_grad_engine"):
    _mge_mod = sys.modules.get(_mge_alias)
    if _mge_mod is not None:
        _t_cls = getattr(_mge_mod, "_NvrtcCompileTimer", None)
        if not getattr(_t_cls, "_cache_miss_only", False):
            importlib.reload(_mge_mod)

for _ur_alias in ("solver.unified_runner", "src.solver.unified_runner"):
    _ur_mod = sys.modules.get(_ur_alias)
    if _ur_mod is not None and not hasattr(_ur_mod, "install_cupy_persistent_cache_hooks"):
        importlib.reload(_ur_mod)

from baseline.run_traditional_task import _count_cubin_files, _resolve_auxbasis
from solver.hardware_probe import (
    HardwareProfile,
    probe_gpu_hardware,
    probe_gpu_hardware_with_ozaki_gate,
)
from solver.mixed_grad_engine import _NvrtcCompileTimer, resolve_ecp_for_xyz
from solver.progress_logger import TaskProgressLogger
from solver.router import EXCHANGE_FAMILY_BY_ROUTE, RouteDecision
from solver.unified_runner import (
    SOLVER_VERSION,
    _detect_runtime_capabilities,
    _peek_archive_manifest,
    configure_local_jit_cache,
    ensure_cutensor_and_joltqc_env,
    execute_single_unified_task,
    install_cupy_persistent_cache_hooks,
    resolve_project_root,
)


# Compact 3D micro-clusters (interatomic distances 1.09 - 3.15 A, even electron counts
# so both spin=0 closed-shell and spin=2 triplet open-shell states are valid on identical
# geometries while keeping cross-atom Schwarz Q_ij above JoltQC compilation cutoffs).
CLUSTER_H2COS = (
    "C 0.00 0.00 0.00; O 1.20 0.00 0.00; S -0.95 1.48 0.00; "
    "H -0.60 -0.94 0.00; H -0.10 2.48 0.00"
)
CLUSTER_FERUPTCOSH2 = (
    "C 0.00 0.00 0.00; O 1.24 0.00 0.00; S 1.65 1.35 0.00; "
    "Fe -0.85 1.48 0.00; Ru -0.85 -1.48 0.00; Pt 0.55 0.00 1.78; "
    "H -0.55 0.00 -1.02; H 1.05 0.95 -0.62"
)
CLUSTER_PDRUCOSH2 = (
    "C 0.00 0.00 0.00; O 1.24 0.00 0.00; S 1.65 1.35 0.00; "
    "Pd -0.85 1.45 0.00; Ru -0.85 -1.45 0.00; "
    "H 0.00 0.00 1.09; H 0.00 0.00 -1.09"
)
CLUSTER_FEPDCOSH2 = (
    "C 0.00 0.00 0.00; O 1.24 0.00 0.00; S 1.65 1.35 0.00; "
    "Fe -0.85 1.45 0.00; Pd -0.85 -1.45 0.00; "
    "H 0.00 0.00 1.09; H 0.00 0.00 -1.09"
)
CLUSTER_HCOCL = (
    "C 0.00 0.00 0.00; O 1.19 0.00 0.00; Cl -0.92 1.52 0.00; H -0.58 -0.94 0.00"
)
CLUSTER_PTH2O = (
    "Pt 0.00 0.00 0.00; O 0.00 0.00 2.02; H 0.78 0.00 2.60; H -0.78 0.00 2.60"
)
CLUSTER_H2O = (
    "O 0.00 0.00 0.1174; H -0.7570 0.00 -0.4696; H 0.7570 0.00 -0.4696"
)


@dataclass(frozen=True)
class WarmupProbeSpec:
    """Specification for a single synthetic kernel-compilation or zero-JIT verification probe."""

    probe_id: str
    op_class: str
    route_mode: str
    atom_spec: str
    basis: str
    method: str = "df-dft"
    xc: str = "wb97m-v"
    solvent: str = "none"
    charge: int = 0
    spin: int = 0
    ecp: str = ""
    grad: bool = False
    hessian: bool = False
    max_cycle: int = 3
    conv_tol: float = 1e-6
    grids_level: int = 1
    enable_ozaki_ii: bool = False
    require_converged: bool = False
    include_in_fast_test: bool = False
    include_in_reload_verify: bool = False


def build_synthetic_warmup_suite() -> List[WarmupProbeSpec]:
    """Construct the 100%-set-cover synthetic micro-cluster warmup suite across O1-O8."""
    return [
        # --- 1. def2-svp (1st/2nd/3rd-period H, C, O, S): RKS/UKS DF, RIJ-MixedK, Direct, Grad, MP2, PCM ---
        WarmupProbeSpec(
            probe_id="w01_svp_df_rks_wb97mv",
            op_class="O1_closed_shell_scf",
            route_mode="IN_MEMORY_DF",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            xc="wb97m-v",
            spin=0,
            max_cycle=3,
            include_in_fast_test=True,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w02_svp_rij_rks_b3lyp_iefpcm",
            op_class="O7_implicit_solvent",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            xc="b3lyp",
            solvent="ief-pcm",
            spin=0,
            max_cycle=3,
            include_in_fast_test=True,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w03_svp_rij_uks_wb97mv",
            op_class="O2_open_shell_uks",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            xc="wb97m-v",
            spin=2,
            max_cycle=3,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w04_svp_rij_grad_rks_wb97mv",
            op_class="O3_analytic_gradient",
            route_mode="RIJ_MIXEDK_GRAD",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            xc="wb97m-v",
            spin=0,
            grad=True,
            max_cycle=35,
            conv_tol=1e-8,
            grids_level=2,
            require_converged=True,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w05_svp_rij_grad_uks_pbe",
            op_class="O3_analytic_gradient",
            route_mode="RIJ_MIXEDK_GRAD",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            xc="pbe",
            spin=2,
            grad=True,
            max_cycle=40,
            require_converged=True,
        ),
        WarmupProbeSpec(
            probe_id="w06_svp_direct_rks_pbe_r2scan",
            op_class="O6_direct_dft",
            route_mode="ANNEALED_DIRECT_SCF",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            method="direct-dft",
            xc="r2scan",
            spin=0,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w06b_svp_direct_rks_b3lyp",
            op_class="O6_direct_dft",
            route_mode="ANNEALED_DIRECT_SCF",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            method="direct-dft",
            xc="b3lyp",
            spin=0,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w07_svp_dh_b2plyp",
            op_class="O5_mp2_double_hybrid",
            route_mode="ACCELERATED_DFMP2",
            atom_spec=CLUSTER_H2COS,
            basis="def2-svp",
            method="dh-dft",
            xc="b2plyp",
            spin=0,
            max_cycle=30,
            enable_ozaki_ii=True,
            require_converged=True,
            include_in_fast_test=True,
            include_in_reload_verify=True,
        ),
        # --- 2. def2-tzvp (Fe 3d + Ru 4d ECP + Pt 5d ECP + S + C + O + H): all 17 AO tuples ---
        WarmupProbeSpec(
            probe_id="w08_tzvp_tm_df_rks_wb97mv",
            op_class="O1_closed_shell_scf",
            route_mode="IN_MEMORY_DF",
            atom_spec=CLUSTER_FERUPTCOSH2,
            basis="def2-tzvp",
            ecp="def2-ecp",
            xc="wb97m-v",
            spin=0,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w09_tzvp_tm_df_uks_pbe0",
            op_class="O2_open_shell_uks",
            route_mode="IN_MEMORY_DF",
            atom_spec=CLUSTER_FERUPTCOSH2,
            basis="def2-tzvp",
            ecp="def2-ecp",
            xc="pbe0",
            spin=2,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w10_tzvp_tm_rij_rks_wb97mv",
            op_class="O1_closed_shell_scf",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_FERUPTCOSH2,
            basis="def2-tzvp",
            ecp="def2-ecp",
            xc="wb97m-v",
            spin=0,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w11_tzvp_tm_rij_uks_wb97mv",
            op_class="O2_open_shell_uks",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_FERUPTCOSH2,
            basis="def2-tzvp",
            ecp="def2-ecp",
            xc="wb97m-v",
            spin=2,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w12_tzvp_tm_direct_wb97mv",
            op_class="O6_direct_dft",
            route_mode="ANNEALED_DIRECT_SCF",
            atom_spec=CLUSTER_FERUPTCOSH2,
            basis="def2-tzvp",
            ecp="def2-ecp",
            method="direct-dft",
            xc="wb97m-v",
            spin=0,
            max_cycle=2,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w12b_tzvp_direct_rks_r2scan",
            op_class="O6_direct_dft",
            route_mode="ANNEALED_DIRECT_SCF",
            atom_spec=CLUSTER_H2COS,
            basis="def2-tzvp",
            method="direct-dft",
            xc="r2scan",
            spin=0,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w13_tzvp_smd_grad_wb97mv",
            op_class="O7_implicit_solvent",
            route_mode="IN_MEMORY_DF_GRAD",
            atom_spec=CLUSTER_H2O,
            basis="def2-tzvp",
            xc="wb97m-v",
            solvent="smd",
            spin=0,
            grad=True,
            max_cycle=30,
            require_converged=True,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w14_tzvp_dfmp2_hf",
            op_class="O5_mp2_double_hybrid",
            route_mode="ACCELERATED_DFMP2",
            atom_spec=CLUSTER_HCOCL,
            basis="def2-tzvp",
            method="df-mp2",
            xc="hf",
            spin=0,
            max_cycle=30,
            enable_ozaki_ii=True,
            require_converged=True,
        ),
        WarmupProbeSpec(
            probe_id="w15_tzvp_pt_ecp_hess_b3lyp",
            op_class="O4_analytic_hessian",
            route_mode="IN_MEMORY_DF_HESS",
            atom_spec=CLUSTER_PTH2O,
            basis="def2-tzvp",
            ecp="def2-ecp",
            xc="b3lyp",
            spin=0,
            hessian=True,
            max_cycle=40,
            conv_tol=1e-9,
            grids_level=3,
            require_converged=True,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w16_svp_hess_wb97mv",
            op_class="O4_analytic_hessian",
            route_mode="IN_MEMORY_DF_HESS",
            atom_spec=CLUSTER_H2O,
            basis="def2-svp",
            xc="wb97m-v",
            spin=0,
            hessian=True,
            max_cycle=35,
            conv_tol=1e-9,
            grids_level=1,
            require_converged=True,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w16b_svp_hess_b3lyp",
            op_class="O4_analytic_hessian",
            route_mode="IN_MEMORY_DF_HESS",
            atom_spec=CLUSTER_H2O,
            basis="def2-svp",
            xc="b3lyp",
            spin=0,
            hessian=True,
            max_cycle=35,
            conv_tol=1e-9,
            grids_level=2,
            require_converged=True,
            include_in_fast_test=True,
            include_in_reload_verify=True,
        ),
        # --- 3. def2-tzvpp (4c max_l<=3 H2COS + g-shell max_l=4 PdRuCOSH2 RIJ/DF/Grad/Hess/MP2) ---
        WarmupProbeSpec(
            probe_id="w17_tzvpp_4c_rij_uks_wb97mv",
            op_class="O2_open_shell_uks",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_H2COS,
            basis="def2-tzvpp",
            xc="wb97m-v",
            spin=2,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w17b_tzvpp_gshell_rij_rks_b3lyp",
            op_class="O1_closed_shell_scf",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_PDRUCOSH2,
            basis="def2-tzvpp",
            ecp="def2-ecp",
            xc="b3lyp",
            spin=0,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w17c_tzvpp_gshell_rij_uks_wb97mv",
            op_class="O2_open_shell_uks",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_PDRUCOSH2,
            basis="def2-tzvpp",
            ecp="def2-ecp",
            xc="wb97m-v",
            spin=2,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w18_tzvpp_direct_grad_b3lyp",
            op_class="O6_direct_dft",
            route_mode="DIRECT_SCF_GRAD",
            atom_spec=CLUSTER_H2COS,
            basis="def2-tzvpp",
            method="direct-dft",
            xc="b3lyp",
            spin=0,
            grad=True,
            max_cycle=35,
            require_converged=True,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w19_tzvpp_gshell_ecp_grad_r2scan",
            op_class="O3_analytic_gradient",
            route_mode="IN_MEMORY_DF_GRAD",
            atom_spec=CLUSTER_PDRUCOSH2,
            basis="def2-tzvpp",
            ecp="def2-ecp",
            xc="r2scan",
            spin=0,
            grad=True,
            max_cycle=45,
            conv_tol=1e-8,
            grids_level=2,
            require_converged=True,
        ),
        WarmupProbeSpec(
            probe_id="w20_tzvpp_hess_r2scan",
            op_class="O4_analytic_hessian",
            route_mode="IN_MEMORY_DF_HESS",
            atom_spec=CLUSTER_H2O,
            basis="def2-tzvpp",
            xc="r2scan",
            spin=0,
            hessian=True,
            max_cycle=35,
            conv_tol=1e-9,
            grids_level=3,
            require_converged=True,
        ),
        WarmupProbeSpec(
            probe_id="w21_tzvpp_dh_pbe0dh",
            op_class="O5_mp2_double_hybrid",
            route_mode="ACCELERATED_DFMP2",
            atom_spec=CLUSTER_H2COS,
            basis="def2-tzvpp",
            method="dh-dft",
            xc="pbe0-dh",
            spin=0,
            max_cycle=30,
            enable_ozaki_ii=True,
            require_converged=True,
        ),
        # --- 4. def2-tzvpd (Diffuse main-group C, O, Cl, H across RKS, UKS grad, Hess) ---
        WarmupProbeSpec(
            probe_id="w22_tzvpd_rij_rks_wb97mv",
            op_class="O1_closed_shell_scf",
            route_mode="RIJ_MIXEDK",
            atom_spec=CLUSTER_HCOCL,
            basis="def2-tzvpd",
            xc="wb97m-v",
            spin=0,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w23_tzvpd_df_uks_grad_wb97mv",
            op_class="O3_analytic_gradient",
            route_mode="IN_MEMORY_DF_GRAD",
            atom_spec=CLUSTER_HCOCL,
            basis="def2-tzvpd",
            xc="wb97m-v",
            spin=2,
            grad=True,
            max_cycle=40,
            require_converged=True,
        ),
        # --- 5. O8 Extreme Basis Sets: def2-qzvp (max_l=4), aug-cc-pvtz, pcseg-2 ---
        WarmupProbeSpec(
            probe_id="w24_qzvp_df_rks_wb97mv",
            op_class="O8_extreme_basis_qzvp_diffuse",
            route_mode="IN_MEMORY_DF",
            atom_spec=CLUSTER_FEPDCOSH2,
            basis="def2-qzvp",
            ecp="def2-ecp",
            xc="wb97m-v",
            spin=0,
            max_cycle=2,
        ),
        WarmupProbeSpec(
            probe_id="w25_qzvp_chunked_df_b3lyp",
            op_class="O8_extreme_basis_qzvp_diffuse",
            route_mode="CHUNKED_STREAMING_DF",
            atom_spec=CLUSTER_FEPDCOSH2,
            basis="def2-qzvp",
            ecp="def2-ecp",
            xc="b3lyp",
            spin=0,
            max_cycle=2,
            enable_ozaki_ii=True,
        ),
        WarmupProbeSpec(
            probe_id="w26_aug_cc_pvtz_df_uks_wb97mv",
            op_class="O8_extreme_basis_qzvp_diffuse",
            route_mode="IN_MEMORY_DF",
            atom_spec=CLUSTER_H2COS,
            basis="aug-cc-pvtz",
            xc="wb97m-v",
            spin=2,
            max_cycle=3,
        ),
        WarmupProbeSpec(
            probe_id="w27_aug_cc_pvtz_chunked_wb97mv",
            op_class="O8_extreme_basis_qzvp_diffuse",
            route_mode="CHUNKED_STREAMING_DF",
            atom_spec=CLUSTER_H2COS,
            basis="aug-cc-pvtz",
            xc="wb97m-v",
            spin=0,
            max_cycle=3,
            enable_ozaki_ii=True,
            include_in_fast_test=False,
            include_in_reload_verify=True,
        ),
        WarmupProbeSpec(
            probe_id="w28_pcseg2_chunked_wb97mv",
            op_class="O8_extreme_basis_qzvp_diffuse",
            route_mode="CHUNKED_STREAMING_DF",
            atom_spec=CLUSTER_H2COS,
            basis="pcseg-2",
            xc="wb97m-v",
            spin=0,
            max_cycle=3,
            enable_ozaki_ii=True,
        ),
    ]


def _extract_mol_ao_tuples(mol: Any, max_np: int = 16) -> Set[Tuple[int, int]]:
    out: Set[Tuple[int, int]] = set()
    for ib in range(mol.nbas):
        ang = int(mol.bas_angular(ib))
        np_raw = int(mol.bas_nprim(ib))
        for _ in range(int(mol.bas_nctr(ib))):
            rem = np_raw
            while rem > 0:
                take = min(max_np, rem)
                out.add((ang, take))
                rem -= take
    return out


def _extract_aux_tuples(mol: Any, mp2fit: bool = False) -> Set[Tuple[int, int, int]]:
    from pyscf import df

    am = df.addons.make_auxmol(mol, auxbasis=_resolve_auxbasis(mol, mp2fit=mp2fit))
    return {
        (int(am.bas_angular(i)), int(am.bas_nprim(i)), int(am.bas_nctr(i)))
        for i in range(am.nbas)
    }


def _extract_ecp_tuples(mol: Any) -> Set[Tuple[int, int]]:
    if not hasattr(mol, "_ecpbas") or len(mol._ecpbas) == 0:
        return set()
    return {(int(b[1]), int(b[2])) for b in mol._ecpbas}


def verify_benchmark_shell_set_cover(
    project_root: Path,
    suite: Optional[Sequence[WarmupProbeSpec]] = None,
) -> Dict[str, Any]:
    """Mathematically verify 100% AO, JK-aux, MP2-aux, and ECP tuple cover across all benchmark tasks."""
    from pyscf import gto

    probes = list(suite) if suite is not None else build_synthetic_warmup_suite()
    bench_path = project_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json"
    cat_path = project_root / "benchmarks" / "molecule_catalog.json"
    bench_tasks = json.loads(bench_path.read_text(encoding="utf-8"))["tasks"]
    mol_catalog = json.loads(cat_path.read_text(encoding="utf-8"))["molecules"]

    cov_ao: Dict[str, Set[Tuple[int, int]]] = {}
    cov_jk: Dict[str, Set[Tuple[int, int, int]]] = {}
    cov_mp2: Dict[str, Set[Tuple[int, int, int]]] = {}
    cov_ecp: Set[Tuple[int, int]] = set()

    for spec in probes:
        lines = [ln.strip() for ln in spec.atom_spec.split(";") if ln.strip()]
        xyz_txt = f"{len(lines)}\n{spec.probe_id}\n" + "\n".join(lines)
        ecp_cfg = resolve_ecp_for_xyz(spec.ecp, spec.basis, xyz_txt)
        m = gto.M(
            atom=spec.atom_spec,
            basis=spec.basis,
            ecp=ecp_cfg or {},
            charge=spec.charge,
            spin=spec.spin,
            verbose=0,
        )
        cov_ao.setdefault(spec.basis, set()).update(_extract_mol_ao_tuples(m))
        cov_jk.setdefault(spec.basis, set()).update(_extract_aux_tuples(m, mp2fit=False))
        cov_mp2.setdefault(spec.basis, set()).update(_extract_aux_tuples(m, mp2fit=True))
        cov_ecp.update(_extract_ecp_tuples(m))

    missing_ao: Dict[str, List[Tuple[int, int]]] = {}
    missing_jk: Dict[str, List[Tuple[int, int, int]]] = {}
    missing_mp2: Dict[str, List[Tuple[int, int, int]]] = {}
    missing_ecp: Set[Tuple[int, int]] = set()

    for task in bench_tasks:
        bas = str(task["basis"])
        elems = mol_catalog[str(task["mol_id"])]["elements"]
        atom_lines = [f"{el} {idx * 2.0:.2f} 0.0 0.0" for idx, el in enumerate(elems)]
        xyz_txt = f"{len(elems)}\ncheck\n" + "\n".join(atom_lines)
        ecp_cfg = resolve_ecp_for_xyz(task.get("ecp", ""), bas, xyz_txt)
        m = gto.Mole()
        m.atom = "; ".join(atom_lines)
        m.basis = bas
        m.ecp = ecp_cfg or {}
        m.spin = 0
        try:
            m.build(verbose=0)
        except RuntimeError:
            m.spin = 1
            m.build(verbose=0)

        diff_ao = _extract_mol_ao_tuples(m) - cov_ao.get(bas, set())
        if diff_ao:
            missing_ao.setdefault(bas, []).extend(sorted(diff_ao))
        if str(task["method"]).lower() != "direct-dft":
            diff_jk = _extract_aux_tuples(m, mp2fit=False) - cov_jk.get(bas, set())
            if diff_jk:
                missing_jk.setdefault(bas, []).extend(sorted(diff_jk))
        if str(task["method"]).lower() in ("df-mp2", "scs-df-mp2", "dh-dft"):
            diff_mp2 = _extract_aux_tuples(m, mp2fit=True) - cov_mp2.get(bas, set())
            if diff_mp2:
                missing_mp2.setdefault(bas, []).extend(sorted(diff_mp2))
        missing_ecp.update(_extract_ecp_tuples(m) - cov_ecp)

    full_cover = (not missing_ao) and (not missing_jk) and (not missing_mp2) and (not missing_ecp)
    return {
        "benchmark_task_count": len(bench_tasks),
        "basis_sets_audited": sorted(cov_ao.keys()),
        "ao_tuple_counts_by_basis": {k: len(v) for k, v in sorted(cov_ao.items())},
        "jk_aux_tuple_counts_by_basis": {k: len(v) for k, v in sorted(cov_jk.items())},
        "mp2_aux_tuple_counts_by_basis": {k: len(v) for k, v in sorted(cov_mp2.items())},
        "ecp_projector_tuple_count": len(cov_ecp),
        "missing_ao_by_basis": {k: sorted(set(v)) for k, v in missing_ao.items()},
        "missing_jk_aux_by_basis": {k: sorted(set(v)) for k, v in missing_jk.items()},
        "missing_mp2_aux_by_basis": {k: sorted(set(v)) for k, v in missing_mp2.items()},
        "missing_ecp_tuples": sorted(missing_ecp),
        "full_100pct_set_cover": bool(full_cover),
    }


def _materialize_probe_task(
    spec: WarmupProbeSpec,
    xyz_dir: Path,
) -> Tuple[Dict[str, Any], RouteDecision]:
    """Write a temporary .xyz file and construct a unified_runner-compatible task & RouteDecision."""
    from pyscf import gto

    xyz_dir.mkdir(parents=True, exist_ok=True)
    lines = [ln.strip() for ln in spec.atom_spec.split(";") if ln.strip()]
    xyz_text = f"{len(lines)}\n{spec.probe_id}\n" + "\n".join(lines) + "\n"
    xyz_path = xyz_dir / f"{spec.probe_id}.xyz"
    xyz_path.write_text(xyz_text, encoding="utf-8")

    ecp_cfg = resolve_ecp_for_xyz(spec.ecp, spec.basis, xyz_text)
    mol_meta = gto.M(
        atom=str(xyz_path),
        basis=spec.basis,
        ecp=ecp_cfg or {},
        charge=spec.charge,
        spin=spec.spin,
        verbose=0,
    )
    nao = int(mol_meta.nao_nr())
    natoms = int(mol_meta.natm)
    max_l = max((int(mol_meta.bas_angular(i)) for i in range(mol_meta.nbas)), default=0)
    max_nprim = max((int(mol_meta.bas_nprim(i)) for i in range(mol_meta.nbas)), default=1)
    del mol_meta

    task_dict: Dict[str, Any] = {
        "task_id": spec.probe_id,
        "mol_id": spec.probe_id,
        "xyz": str(xyz_path),
        "domain": "SYNTHETIC_JIT_WARMUP",
        "op_class": spec.op_class,
        "scale_tier": "T0_warmup_micro",
        "method": spec.method,
        "xc": spec.xc,
        "basis": spec.basis,
        "solvent": spec.solvent,
        "charge": spec.charge,
        "spin": spec.spin,
        "ecp": spec.ecp,
        "grad": spec.grad,
        "hessian": spec.hessian,
        "grids_level": spec.grids_level,
        "conv_tol": spec.conv_tol,
        "max_cycle": spec.max_cycle,
        "natoms": natoms,
        "nao": nao,
        "max_l": max_l,
        "max_nprim": max_nprim,
        "pair_frac_lt6a": 1.0,
    }
    decision = RouteDecision(
        task_id=spec.probe_id,
        route_mode=spec.route_mode,
        fallback_chain=(spec.route_mode,),
        enable_ozaki_ii=bool(spec.enable_ozaki_ii),
        predicted_vram_gb=0.5,
        vram_budget_gb=18.0,
        active_pair_fraction=1.0,
        geometric_sparsity=0.0,
        rationale="synthetic_jit_cache_warmup_probe",
        exchange_family=EXCHANGE_FAMILY_BY_ROUTE.get(spec.route_mode, "RI_K"),
        timeout_s=600,
    )
    return task_dict, decision


def _prepopulate_cupy_preprocess_banners(has_gpu: bool) -> None:
    """Populate _cupy_preprocess_banner.json for nvrtc and nvcc once so child processes incur 0.0s banner checks."""
    if not has_gpu:
        return
    install_cupy_persistent_cache_hooks()
    try:
        import cupy.cuda.compiler as c_comp  # type: ignore

        prep_fn = getattr(c_comp, "_preprocess", None)
        if not callable(prep_fn):
            return
        eff_arch = c_comp._get_arch() if hasattr(c_comp, "_get_arch") else "89"
        try:
            prep_fn("", ("-ftz=true",), eff_arch, "nvrtc")
        except Exception:
            pass
        try:
            from cupy.cuda import get_nvcc_path  # type: ignore

            if get_nvcc_path():
                prep_fn("", ("-ftz=true",), eff_arch, "nvcc")
        except Exception:
            pass
    except Exception:
        pass


def _execute_soscf_newton_micro_probe(has_gpu: bool) -> Dict[str, Any]:
    """Precompile GPU4PySCF Fermi-smearing (_SmearingSCF) and second-order Newton/SOSCF kernels on triplet O2."""
    if has_gpu:
        install_cupy_persistent_cache_hooks()
    from pyscf import dft, gto

    mol = gto.M(
        atom="O 0.0 0.0 0.0; O 0.0 0.0 1.21",
        basis="def2-svp",
        spin=2,
        verbose=0,
    )
    mf: Any = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 1
    mf.max_cycle = 2
    if has_gpu:
        mf = mf.to_gpu()
    with _NvrtcCompileTimer(enabled=has_gpu) as timer:
        t0 = time.perf_counter()
        mf.kernel()
        if has_gpu:
            try:
                from gpu4pyscf.scf import smearing as gpu_smearing  # type: ignore

                mf_sm: Any = dft.UKS(mol, xc="b3lyp").density_fit(auxbasis="def2-universal-jkfit")
                mf_sm.grids.level = 1
                mf_sm.max_cycle = 2
                mf_sm = mf_sm.to_gpu()
                gpu_smearing.smearing_(mf_sm, sigma=1e-3, method="fermi", fix_spin=True)
                mf_sm.kernel()
            except Exception:
                pass
        mf_n = mf.newton()
        mf_n.max_cycle = 2
        e_tot = float(mf_n.kernel(mf.mo_coeff, mf.mo_occ))
        wall_s = round(time.perf_counter() - t0, 6)
    return {
        "probe_id": "w29_soscf_newton_uks_o2",
        "e_tot_eh": e_tot,
        "t_wall_s": wall_s,
        "t_jit_compile_s": round(float(timer.total_compile_s), 6),
        "nvrtc_compile_calls": int(timer.compile_calls),
    }


def package_jit_cache_archive(
    local_cache_root: Path,
    archive_out_path: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Package cupy/, nv_compute/, xdg_cache/, and cache_manifest.json into a .tar.gz archive."""
    archive_out_path.parent.mkdir(parents=True, exist_ok=True)
    cupy_dir = local_cache_root / "cupy"
    cubin_count = _count_cubin_files(cupy_dir)

    manifest = dict(metadata)
    manifest["cubin_count"] = cubin_count
    manifest["preprocess_and_mapping_sealed"] = True
    manifest["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path = local_cache_root / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tmp_archive = archive_out_path.with_suffix(archive_out_path.suffix + ".tmp")
    with tarfile.open(tmp_archive, "w:gz", compresslevel=6) as tf:
        tf.add(manifest_path, arcname="cache_manifest.json")
        for sub_name in ("cupy", "nv_compute", "xdg_cache"):
            sub_dir = local_cache_root / sub_name
            if sub_dir.is_dir():
                tf.add(sub_dir, arcname=sub_name)
    tmp_archive.replace(archive_out_path)

    sha256_hash = hashlib.sha256()
    with archive_out_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            sha256_hash.update(chunk)

    size_mb = round(archive_out_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "archive_path": str(archive_out_path),
        "archive_size_mb": size_mb,
        "archive_sha256": sha256_hash.hexdigest(),
        "cubin_count": cubin_count,
    }


def seal_existing_archive(
    project_root: Path,
    archive_path: Path,
    hw_profile: Optional[HardwareProfile] = None,
    allow_cpu_fallback: bool = False,
    fast_local_test: bool = False,
) -> Optional[Dict[str, Any]]:
    """Incrementally seal preprocess banners, name_expressions mappings, and smearing kernels into an existing archive."""
    if not archive_path.is_file():
        return None
    head_manifest = _peek_archive_manifest(archive_path)
    if head_manifest.get("preprocess_and_mapping_sealed"):
        return None

    print(
        f"[Incremental Cache Seal] Upgrading {archive_path.name} in place with CuPy nvrtc/nvcc preprocess banners, "
        "name_expressions symbol mappings, and UKS smearing kernels (preserving all existing cubins)...",
        flush=True,
    )
    ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=False)
    seal_dir = Path(tempfile.mkdtemp(prefix="jit_seal_"))
    work_tmp = Path(tempfile.mkdtemp(prefix="jit_seal_work_"))
    prev_env = {k: os.environ.get(k) for k in ("CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME")}
    try:
        configure_local_jit_cache(local_cache_root=seal_dir, cache_archive=archive_path, force_clean_extract=True)
        rt = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)
        has_gpu = bool(rt["has_gpu"])
        _prepopulate_cupy_preprocess_banners(has_gpu=has_gpu)
        _execute_soscf_newton_micro_probe(has_gpu=has_gpu)

        if has_gpu and (not fast_local_test):
            eff_hw = hw_profile or probe_gpu_hardware(
                mock_spec={"gpu_name": "Seal-Worker", "compute_cap": 8.9, "enable_ozaki_ii": False}
            )
            hess_probes = [p for p in build_synthetic_warmup_suite() if p.probe_id == "w15_tzvp_pt_ecp_hess_b3lyp"]
            for spec in hess_probes:
                t_dict, dec = _materialize_probe_task(spec, xyz_dir=work_tmp / "xyz")
                execute_single_unified_task(
                    project_root=project_root,
                    task=t_dict,
                    decision=dec,
                    hw_id="seal_hess",
                    hw_profile=eff_hw,
                    out_dir=work_tmp / "out",
                    artifacts_dir=work_tmp / "art",
                    allow_cpu_fallback=allow_cpu_fallback,
                )

        pkg = package_jit_cache_archive(
            local_cache_root=seal_dir,
            archive_out_path=archive_path,
            metadata=head_manifest,
        )

        # Sync newly generated sidecars/cubins into the common cache directories so warm tasks hit immediately
        seal_cupy = seal_dir / "cupy"
        for live_cand in (Path("/tmp/jit_cache/cupy"), Path("/tmp/jit_cache_l4_24gb/cupy")):
            if live_cand.is_dir() and live_cand.resolve() != seal_cupy.resolve():
                for pattern in ("_cupy_preprocess_banner.json", "*.nebin", "*.mapping.json", "*.cubin"):
                    for src_f in seal_cupy.glob(pattern):
                        dst_f = live_cand / src_f.name
                        if not dst_f.exists() or src_f.name == "_cupy_preprocess_banner.json":
                            shutil.copy2(src_f, dst_f)
        print(
            f"[Incremental Cache Seal Complete] {archive_path} | Size={pkg['archive_size_mb']} MB | Cubins={pkg['cubin_count']}",
            flush=True,
        )
        return pkg
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(work_tmp, ignore_errors=True)
        shutil.rmtree(seal_dir, ignore_errors=True)


def _run_reload_verification_worker(
    project_root: Path,
    reload_cache_root: Path,
    archive_path: Path,
    hw_profile: HardwareProfile,
    allow_cpu_fallback: bool,
    fast_local_test: bool,
) -> Dict[str, Any]:
    """In-subprocess cold-directory reload worker asserting zero NVRTC compilation."""
    ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=False)
    cache_cfg = configure_local_jit_cache(
        local_cache_root=reload_cache_root,
        cache_archive=archive_path,
        force_clean_extract=True,
    )
    rt = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)
    if rt["has_gpu"]:
        install_cupy_persistent_cache_hooks()
    cupy_dir = Path(cache_cfg["cupy_cache_dir"])
    cubins_initial = _count_cubin_files(cupy_dir)

    all_probes = build_synthetic_warmup_suite()
    verify_probes = [
        p for p in all_probes
        if p.include_in_reload_verify and ((not fast_local_test) or p.include_in_fast_test)
    ]

    work_tmp = Path(tempfile.mkdtemp(prefix="jit_verify_work_"))
    xyz_dir = work_tmp / "xyz"
    out_dir = work_tmp / "out"
    art_dir = work_tmp / "art"

    probe_records: List[Dict[str, Any]] = []
    total_jit_s = 0.0
    total_nvrtc_calls = 0
    try:
        for spec in verify_probes:
            eff_spec = spec
            if not hw_profile.enable_ozaki_ii and spec.enable_ozaki_ii:
                eff_spec = WarmupProbeSpec(**{**asdict(spec), "enable_ozaki_ii": False})
            task_dict, decision = _materialize_probe_task(eff_spec, xyz_dir=xyz_dir)
            rec = execute_single_unified_task(
                project_root=project_root,
                task=task_dict,
                decision=decision,
                hw_id="reload_zero_jit_check",
                hw_profile=hw_profile,
                out_dir=out_dir,
                artifacts_dir=art_dir,
                allow_cpu_fallback=allow_cpu_fallback,
            )
            if spec.require_converged and rec.get("status") != "CONVERGED":
                raise RuntimeError(
                    f"Reload verification probe {spec.probe_id} failed convergence: {rec.get('status')} ({rec.get('error_msg')})"
                )
            elif rec.get("status") not in ("CONVERGED", "SCF_NOT_CONVERGED"):
                raise RuntimeError(
                    f"Reload verification probe {spec.probe_id} errored: {rec.get('status')} ({rec.get('error_msg')})"
                )
            jit_s = float(rec.get("t_jit_compile_s") or 0.0)
            nv_calls = int(rec.get("nvrtc_compile_calls") or 0)
            new_cubs = int(rec.get("new_cubins_compiled") or 0)
            total_jit_s += jit_s
            total_nvrtc_calls += nv_calls
            probe_records.append(
                {
                    "probe_id": spec.probe_id,
                    "op_class": spec.op_class,
                    "route_mode": rec.get("route_mode"),
                    "status": rec.get("status"),
                    "t_steady_s": rec.get("t_steady_s"),
                    "t_jit_compile_s": jit_s,
                    "nvrtc_compile_calls": nv_calls,
                    "new_cubins_compiled": new_cubs,
                }
            )

        soscf_rec = _execute_soscf_newton_micro_probe(has_gpu=bool(rt["has_gpu"]))
        total_jit_s += float(soscf_rec["t_jit_compile_s"])
        total_nvrtc_calls += int(soscf_rec["nvrtc_compile_calls"])
        probe_records.append(soscf_rec)

        cubins_final = _count_cubin_files(cupy_dir)
        total_new_cubins = max(0, cubins_final - cubins_initial)
        zero_jit_pass = (
            total_nvrtc_calls == 0
            and round(total_jit_s, 6) == 0.0
            and total_new_cubins == 0
        )
        return {
            "reload_cache_root": str(reload_cache_root),
            "archive_extracted": str(archive_path),
            "cubins_restored": cubins_initial,
            "cubins_after_verify": cubins_final,
            "total_new_cubins_compiled": total_new_cubins,
            "total_nvrtc_compile_calls": total_nvrtc_calls,
            "total_t_jit_compile_s": round(total_jit_s, 6),
            "zero_cold_jit_verified": bool(zero_jit_pass),
            "probes_executed": len(probe_records),
            "probe_results": probe_records,
        }
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


def verify_zero_cold_jit_reload(
    project_root: Path,
    archive_path: Path,
    hw_profile: Optional[HardwareProfile] = None,
    allow_cpu_fallback: bool = False,
    fast_local_test: bool = False,
    strict_assert: bool = True,
) -> Dict[str, Any]:
    """Spawn a clean subprocess with a cold empty cache directory, unpack archive, and assert zero JIT."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"JIT cache archive does not exist: {archive_path}")

    seal_existing_archive(
        project_root=project_root,
        archive_path=archive_path,
        hw_profile=hw_profile,
        allow_cpu_fallback=allow_cpu_fallback,
        fast_local_test=fast_local_test,
    )

    reload_dir = Path(tempfile.mkdtemp(prefix="jit_cold_reload_verify_"))
    res_json_path = reload_dir / "reload_verify_result.json"
    prof_dict = hw_profile.to_dict() if hw_profile is not None else None

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal_reload_worker",
        "--sealed_child",
        "--project_root",
        str(project_root),
        "--local_cache_root",
        str(reload_dir / "cache_extract"),
        "--archive_out",
        str(archive_path),
        "--report_out",
        str(res_json_path),
    ]
    if prof_dict is not None:
        prof_path = reload_dir / "hw_profile.json"
        prof_path.write_text(json.dumps(prof_dict), encoding="utf-8")
        cmd.extend(["--hw_profile_json", str(prof_path)])
    if allow_cpu_fallback:
        cmd.append("--allow_cpu_fallback")
    if fast_local_test:
        cmd.append("--fast_local_test")

    env = os.environ.copy()
    env["CUPY_CACHE_DIR"] = str(reload_dir / "cache_extract" / "cupy")
    env["CUDA_CACHE_PATH"] = str(reload_dir / "cache_extract" / "nv_compute")
    env["XDG_CACHE_HOME"] = str(reload_dir / "cache_extract" / "xdg_cache")

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        if proc.returncode != 0 or not res_json_path.is_file():
            raise RuntimeError(
                f"Zero-JIT reload verification subprocess failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            )
        report = json.loads(res_json_path.read_text(encoding="utf-8"))
        if strict_assert and not report.get("zero_cold_jit_verified", False):
            failed_probes = [
                p for p in report.get("probe_results", [])
                if int(p.get("nvrtc_compile_calls") or 0) > 0 or float(p.get("t_jit_compile_s") or 0.0) > 0.0
            ]
            raise AssertionError(
                f"Zero-cold-JIT reload gate FAILED: nvrtc_calls={report.get('total_nvrtc_compile_calls')}, "
                f"t_jit_compile_s={report.get('total_t_jit_compile_s')}, "
                f"new_cubins={report.get('total_new_cubins_compiled')}, "
                f"offending_probes={failed_probes}"
            )
        return report
    finally:
        shutil.rmtree(reload_dir, ignore_errors=True)


def execute_warmup_cache_build(
    project_root: Path,
    local_cache_root: Path = Path("/tmp/jit_cache_sm89"),
    archive_out_path: Optional[Path] = None,
    hw_profile: Optional[HardwareProfile] = None,
    verify_zero_jit: bool = True,
    allow_cpu_fallback: bool = False,
    fast_local_test: bool = False,
    report_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build full precompiled kernel cache, package archive, and optionally verify 0.0s reload."""
    t_build0 = time.perf_counter()
    env_setup = ensure_cutensor_and_joltqc_env(
        project_root=project_root,
        install_joltqc_if_missing=True,
    )
    configure_local_jit_cache(local_cache_root=local_cache_root, cache_archive=None)

    if hw_profile is None:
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
                mock_spec={
                    "gpu_name": "CPU-Fallback-Harness",
                    "compute_cap": 8.9,
                    "enable_ozaki_ii": False,
                }
            )

    rt = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)
    cc_val = float(rt["compute_cap"] if rt["has_gpu"] else hw_profile.compute_cap)
    cc_digits = f"{cc_val:.1f}".replace(".", "")
    cc_tag = f"sm_{cc_digits}"

    if archive_out_path is None:
        archive_out_path = project_root / "cache" / f"{cc_tag}_full_cache.tar.gz"

    set_cover_audit = verify_benchmark_shell_set_cover(project_root=project_root)
    if not set_cover_audit["full_100pct_set_cover"]:
        raise AssertionError(f"Synthetic warmup suite failed 100% set-cover audit: {set_cover_audit}")

    seed_info = {"seeded_archives": [], "cubins_before": 0, "cubins_after": _count_cubin_files(local_cache_root / "cupy")}

    all_probes = build_synthetic_warmup_suite()
    active_probes = [p for p in all_probes if (not fast_local_test) or p.include_in_fast_test]

    work_tmp = Path(tempfile.mkdtemp(prefix="jit_warmup_build_"))
    xyz_dir = work_tmp / "xyz"
    out_dir = work_tmp / "out"
    art_dir = work_tmp / "art"

    logger = TaskProgressLogger(
        total_tasks=len(active_probes) + 1,
        stage_label=f"AdaQC {cc_tag} Kernel Cache Builder",
    )

    probe_summaries: List[Dict[str, Any]] = []
    total_compile_s = 0.0
    total_new_cubins = 0

    try:
        for idx, spec in enumerate(active_probes, start=1):
            eff_spec = spec
            if not hw_profile.enable_ozaki_ii and spec.enable_ozaki_ii:
                eff_spec = WarmupProbeSpec(**{**asdict(spec), "enable_ozaki_ii": False})
            task_dict, decision = _materialize_probe_task(eff_spec, xyz_dir=xyz_dir)
            rec = execute_single_unified_task(
                project_root=project_root,
                task=task_dict,
                decision=decision,
                hw_id=f"warmup_{cc_tag}",
                hw_profile=hw_profile,
                out_dir=out_dir,
                artifacts_dir=art_dir,
                allow_cpu_fallback=allow_cpu_fallback,
            )
            status = str(rec.get("status", "ERROR"))
            if spec.require_converged and status != "CONVERGED":
                raise RuntimeError(
                    f"Warmup probe {spec.probe_id} failed required convergence: status={status} err={rec.get('error_msg')}"
                )
            elif status not in ("CONVERGED", "SCF_NOT_CONVERGED"):
                raise RuntimeError(
                    f"Warmup probe {spec.probe_id} crashed: status={status} err={rec.get('error_msg')}"
                )

            jit_s = float(rec.get("t_jit_compile_s") or 0.0)
            new_cub = int(rec.get("new_cubins_compiled") or 0)
            steady_s = float(rec.get("t_steady_s") or 0.0)
            total_compile_s += jit_s
            total_new_cubins += new_cub

            log_status = "CONVERGED" if status in ("CONVERGED", "SCF_NOT_CONVERGED") else status
            logger.log_task(
                idx=idx,
                task_id=spec.probe_id,
                nao=int(task_dict["nao"]),
                status=log_status,
                steady_s=steady_s,
                peak_mem_gb=rec.get("peak_mem_gb"),
                extras=[
                    ("bas", spec.basis),
                    ("rt", str(rec.get("route_mode", spec.route_mode))[:14]),
                    ("jit", f"{jit_s:.2f}s"),
                    ("+cubin", str(new_cub)),
                ],
            )
            probe_summaries.append(
                {
                    "probe_id": spec.probe_id,
                    "op_class": spec.op_class,
                    "basis": spec.basis,
                    "route_mode": rec.get("route_mode"),
                    "nao": task_dict["nao"],
                    "status": status,
                    "t_steady_s": steady_s,
                    "t_jit_compile_s": jit_s,
                    "nvrtc_compile_calls": int(rec.get("nvrtc_compile_calls") or 0),
                    "new_cubins_compiled": new_cub,
                }
            )

        cub_pre_soscf = _count_cubin_files(local_cache_root / "cupy")
        soscf_info = _execute_soscf_newton_micro_probe(has_gpu=bool(rt["has_gpu"]))
        cub_post_soscf = _count_cubin_files(local_cache_root / "cupy")
        soscf_new_cub = max(0, cub_post_soscf - cub_pre_soscf)
        soscf_info["new_cubins_compiled"] = soscf_new_cub
        total_compile_s += float(soscf_info["t_jit_compile_s"])
        total_new_cubins += soscf_new_cub

        logger.log_task(
            idx=len(active_probes) + 1,
            task_id=soscf_info["probe_id"],
            nao=28,
            status="CONVERGED",
            steady_s=max(0.0, float(soscf_info["t_wall_s"]) - float(soscf_info["t_jit_compile_s"])),
            peak_mem_gb=None,
            extras=[
                ("bas", "def2-svp"),
                ("rt", "SOSCF_NEWTON"),
                ("jit", f"{soscf_info['t_jit_compile_s']:.2f}s"),
                ("+cubin", str(soscf_new_cub)),
            ],
        )
        probe_summaries.append(soscf_info)
        logger.print_summary_banner()
        _prepopulate_cupy_preprocess_banners(has_gpu=bool(rt["has_gpu"]))
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    pkg_info = package_jit_cache_archive(
        local_cache_root=local_cache_root,
        archive_out_path=archive_out_path,
        metadata={
            "solver_version": SOLVER_VERSION,
            "cc_tag": cc_tag,
            "gpu_name": rt["gpu_name"] if rt["has_gpu"] else hw_profile.gpu_name,
            "compute_cap": cc_val,
            "pyscf_version": rt["pyscf_version"],
            "gpu4pyscf_version": rt["gpu4pyscf_version"],
            "cupy_version": rt["cupy_version"],
            "cutensor_active": bool(rt["cutensor_active"]),
            "probes_executed": len(probe_summaries),
            "fast_local_test": bool(fast_local_test),
            "set_cover_verified": bool(set_cover_audit["full_100pct_set_cover"]),
        },
    )

    reload_report: Optional[Dict[str, Any]] = None
    if verify_zero_jit:
        reload_report = verify_zero_cold_jit_reload(
            project_root=project_root,
            archive_path=archive_out_path,
            hw_profile=hw_profile,
            allow_cpu_fallback=allow_cpu_fallback,
            fast_local_test=fast_local_test,
            strict_assert=True,
        )

    total_wall_s = round(time.perf_counter() - t_build0, 3)
    report: Dict[str, Any] = {
        "builder": "adaqc_kernel_cache",
        "solver_version": SOLVER_VERSION,
        "cc_tag": cc_tag,
        "runtime": rt,
        "env_setup": env_setup,
        "hardware_profile": hw_profile.to_dict(),
        "set_cover_audit": set_cover_audit,
        "readonly_seed_info": seed_info,
        "warmup_probes_executed": len(probe_summaries),
        "total_new_cubins_compiled": total_new_cubins,
        "total_t_jit_compile_s": round(total_compile_s, 6),
        "total_build_wall_s": total_wall_s,
        "archive": pkg_info,
        "zero_cold_jit_reload_verification": reload_report,
        "probe_summaries": probe_summaries,
    }

    if report_out_path is not None:
        report_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = report_out_path.with_suffix(report_out_path.suffix + ".tmp")
        tmp_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp_rep.replace(report_out_path)

    return report


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and verify precompiled GPU kernel cache across all 7 basis sets and O1-O8 operators."
    )
    parser.add_argument("--project_root", type=str, default=None, help="Explicit project root directory.")
    parser.add_argument("--local_cache_root", type=str, default="/tmp/jit_cache_sm89", help="Local NVMe cache root.")
    parser.add_argument("--archive_out", type=str, default=None, help="Output .tar.gz path (default cache/sm_<cc>_full_cache.tar.gz).")
    parser.add_argument("--report_out", type=str, default=None, help="Optional JSON report output path.")
    parser.add_argument("--hw_profile_json", type=str, default=None, help="Optional pre-probed HardwareProfile JSON.")
    parser.add_argument("--skip_verify_zero_jit", action="store_true", help="Skip cold-directory reload zero-JIT check.")
    parser.add_argument("--verify_only", action="store_true", help="Only run cold-directory reload zero-JIT check on --archive_out.")
    parser.add_argument("--allow_cpu_fallback", action="store_true", help="Allow CPU/mock execution for testing without a GPU.")
    parser.add_argument("--fast_local_test", action="store_true", help="Run compact 8-probe subset for quick local testing.")
    parser.add_argument("--internal_reload_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--sealed_child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_cli_args(argv)
    project_root = resolve_project_root(args.project_root)

    hw_prof: Optional[HardwareProfile] = None
    if args.hw_profile_json and Path(args.hw_profile_json).is_file():
        raw_p = json.loads(Path(args.hw_profile_json).read_text(encoding="utf-8"))
        hw_prof = HardwareProfile(**raw_p)

    if args.internal_reload_worker:
        if hw_prof is None:
            hw_prof = probe_gpu_hardware(
                mock_spec={"gpu_name": "Reload-Worker-Fallback", "compute_cap": 8.9, "enable_ozaki_ii": False}
            )
        arc_p = Path(args.archive_out)
        if (not args.sealed_child) and (not _peek_archive_manifest(arc_p).get("preprocess_and_mapping_sealed")):
            # Not sealed yet: seal archive once, then delegate to a brand-new cold-directory child subprocess.
            rep = verify_zero_cold_jit_reload(
                project_root=project_root,
                archive_path=arc_p,
                hw_profile=hw_prof,
                allow_cpu_fallback=bool(args.allow_cpu_fallback),
                fast_local_test=bool(args.fast_local_test),
                strict_assert=False,
            )
        else:
            rep = _run_reload_verification_worker(
                project_root=project_root,
                reload_cache_root=Path(args.local_cache_root),
                archive_path=arc_p,
                hw_profile=hw_prof,
                allow_cpu_fallback=bool(args.allow_cpu_fallback),
                fast_local_test=bool(args.fast_local_test),
            )
        if args.report_out:
            out_p = Path(args.report_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if args.verify_only:
        arc_path = Path(args.archive_out) if args.archive_out else (project_root / "cache" / "sm_89_full_cache.tar.gz")
        rep = verify_zero_cold_jit_reload(
            project_root=project_root,
            archive_path=arc_path,
            hw_profile=hw_prof,
            allow_cpu_fallback=bool(args.allow_cpu_fallback),
            fast_local_test=bool(args.fast_local_test),
            strict_assert=True,
        )
        if args.report_out:
            out_p = Path(args.report_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"[Zero-Cold-JIT Reload PASS] archive={arc_path} | cubins_restored={rep['cubins_restored']} | "
            f"nvrtc_calls={rep['total_nvrtc_compile_calls']} | t_jit_compile_s={rep['total_t_jit_compile_s']:.6f}s"
        )
        return 0

    arc_out = Path(args.archive_out) if args.archive_out else None
    rep_out = Path(args.report_out) if args.report_out else None
    build_rep = execute_warmup_cache_build(
        project_root=project_root,
        local_cache_root=Path(args.local_cache_root),
        archive_out_path=arc_out,
        hw_profile=hw_prof,
        verify_zero_jit=(not args.skip_verify_zero_jit),
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
        fast_local_test=bool(args.fast_local_test),
        report_out_path=rep_out,
    )
    arc_meta = build_rep["archive"]
    z_ok = (
        build_rep["zero_cold_jit_reload_verification"]["zero_cold_jit_verified"]
        if build_rep["zero_cold_jit_reload_verification"] is not None
        else None
    )
    print(
        f"[Precompiled Cache Build Complete] archive={arc_meta['archive_path']} ({arc_meta['archive_size_mb']} MB, "
        f"cubins={arc_meta['cubin_count']}) | zero_cold_jit_verified={z_ok}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
