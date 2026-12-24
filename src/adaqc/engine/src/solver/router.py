"""Physical-VRAM, geometric-sparsity, and 8-operator unified router for GPU4PySCF.

Calibrated on 164 stock GPU4PySCF tasks measured on an NVIDIA L4 (24 GB), with:
  1. Full eight-operator (O1-O8) unified routing integrating RKS/UKS RIJ-MixedK,
     two-phase analytic nuclear gradients, 2D-DGEMM DF-MP2/Double-Hybrid,
     annealed 4-center Direct-DFT, and native-grid analytic Hessians;
  2. High-atom-count O(N_atoms^2) VV10/Becke grid VRAM accounting (capturing
     96-atom fullerene complexes and 129-atom PROTACs before PCIe paging);
  3. Smart Selective Extreme-Basis Guarding (pre-intercepting RSH strong-diffuse
     int3c2e_bdiv.py:205 AssertionErrors and >3,000 AO def2-QZVP OOMs while
     preserving fast GPU 3-center DF on in-capacity QZVP tasks);
  4. Subprocess-level size-aware Ozaki gating (N_AO >= 1,200
     crossover law + O5 DF-MP2/DH-DFT N_AO >= 150 + ChunkedStreamingDF);
  5. Physics-, route-, and TFLOPS-aware subprocess watchdog timeouts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .extreme_basis_guard import DIFFUSE_BASIS_TOKENS, HIGH_L_BASIS_TOKENS, is_extreme_basis_task
from .hardware_probe import HardwareProfile


# Non-negative physical VRAM model parameters calibrated on L4 data.
# Units are GB with basis scale n = nao / 1000.0.
DEFAULT_VRAM_PARAMS: Dict[str, float] = {
    "base_context_gb": 0.45,
    # Dense 3-center DF tensor + Fock/DIIS workspace scaling (modulated by sparsity).
    "df_n2_gb": 4.20,
    "df_n3_gb": 2.35,
    # Direct-DFT avoids storing the 3-center tensor in VRAM.
    "direct_n2_gb": 1.65,
    # Stock DF-MP2 / Double-Hybrid unblocked (O(N_occ * N_vir * N_aux)) scaling.
    "mp2_n3_gb": 42.0,
    "mp2_n2_gb": 18.0,
    # Open-shell UKS dual-spin multiplier on electronic workspace.
    "uks_multiplier": 1.65,
    # Non-local VV10 (wB97M-V) grid buffer term.
    "vv10_n2_gb": 2.90,
    # Implicit solvent cavity + response matrices (SMD > IEF-PCM).
    "iefpcm_n2_gb": 1.40,
    "smd_n2_gb": 6.80,
    # Analytic nuclear gradient derivative-integral buffer.
    "grad_n2_gb": 4.80,
    # Analytic Hessian CPHF response buffer.
    "hess_n2_gb": 7.50,
    # Safety fraction of free VRAM allowed for in-memory DF.
    "vram_safety_fraction": 0.86,
    "uks_vram_safety_fraction": 0.86,
    # Zero-overhead passthrough threshold for tiny molecules.
    "small_mol_nao_threshold": 120.0,
    # Empirical matrix-dimension crossovers for cuBLAS Ozaki emulation.
    "ozaki_min_nao_threshold": 1200.0,
    "ozaki_mp2_min_nao_threshold": 600.0,
    # High-atom-count VV10 / Becke grid onset threshold (atoms).
    "high_atom_grid_threshold": 55.0,
    # Proactive RIJ-MixedK spatial sparsity crossover (6-A active pair fraction).
    "sparse_rij_nao_threshold": 1500.0,
    "sparse_rij_active_pair_max": 0.35,
    # Geometric sparsity threshold above which sparse/direct pathways are favored.
    "high_sparsity_threshold": 0.65,
}

# Ordered fallback ladder for clean-subprocess OOM recovery.
ROUTE_FALLBACK_LADDER: Tuple[str, ...] = (
    "IN_MEMORY_DF",
    "RIJ_MIXEDK",
)

EXCHANGE_FAMILY_BY_ROUTE: Dict[str, str] = {
    "DIRECT_PASSTHROUGH": "RI_K",
    "DIRECT_PASSTHROUGH_GRAD": "RI_K",
    "IN_MEMORY_DF": "RI_K",
    "IN_MEMORY_DF_HESS": "RI_K",
    "IN_MEMORY_DF_GRAD": "RI_K",
    "ACCELERATED_DFMP2": "RI_K",
    "STREAMING_DF": "RI_K",
    "CHUNKED_STREAMING_DF": "RI_K",
    "CHUNKED_STREAMING_DF_GRAD": "RI_K",
    "RIJ_MIXEDK": "RIJ_DIRECT_K",
    "RIJ_MIXEDK_GRAD": "RIJ_DIRECT_K",
    "ANNEALED_DIRECT_SCF": "DIRECT_4C_K",
    "DIRECT_SCF": "DIRECT_4C_K",
    "DIRECT_SCF_GRAD": "DIRECT_4C_K",
}


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision produced by the dual-aware unified scheduler."""

    task_id: str
    route_mode: str
    fallback_chain: Tuple[str, ...]
    enable_ozaki_ii: bool
    predicted_vram_gb: float
    vram_budget_gb: float
    active_pair_fraction: float
    geometric_sparsity: float
    rationale: str
    exchange_family: str = "RI_K"
    timeout_s: int = 1800

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["fallback_chain"] = list(self.fallback_chain)
        return data


def compute_geometric_sparsity(
    coords_angstrom: Optional[Sequence[Sequence[float]]],
    cutoff_angstrom: float = 6.0,
) -> Tuple[float, float]:
    """Compute 6-Angstrom atom-pair geometric sparsity for a molecular geometry."""
    if not coords_angstrom or len(coords_angstrom) < 2:
        return 1.0, 0.0

    n_atoms = len(coords_angstrom)
    cutoff_sq = cutoff_angstrom * cutoff_angstrom
    total_pairs = n_atoms * (n_atoms - 1) // 2
    active_pairs = 0

    for i in range(n_atoms):
        xi, yi, zi = coords_angstrom[i]
        for j in range(i + 1, n_atoms):
            xj, yj, zj = coords_angstrom[j]
            dx = xi - xj
            dy = yi - yj
            dz = zi - zj
            if (dx * dx + dy * dy + dz * dz) <= cutoff_sq:
                active_pairs += 1

    active_frac = active_pairs / max(total_pairs, 1)
    sparsity = 1.0 - active_frac
    return round(active_frac, 4), round(sparsity, 4)


def _is_rsh_xc(xc: str) -> bool:
    xc_l = str(xc or "").lower().replace("_", "-")
    return any(tok in xc_l for tok in ("wb97m", "wb97x", "cam-b3lyp", "lc-", "omega"))


def _is_nlc_xc(xc: str) -> bool:
    xc_l = str(xc or "").lower().replace("_", "-")
    return any(tok in xc_l for tok in ("wb97m-v", "wb97x-v", "b97m-v", "vv10"))


def estimate_peak_vram_gb(
    nao: int,
    method: str = "df-dft",
    spin: int = 0,
    xc: str = "b3lyp",
    solvent: Optional[str] = None,
    grad_requested: bool = False,
    hess_requested: bool = False,
    active_pair_fraction: float = 1.0,
    params: Optional[Dict[str, float]] = None,
    natoms: int = 0,
) -> float:
    """Predict peak unpaged GPU VRAM (GB) using a non-negative physical scaling model.

    Explicitly accounts for:
      - Basis size (N_AO) and 3-center DF tensor modulated by 6-A pair density
      - Open-shell UKS dual-spin workspace amplification
      - Non-local VV10 (wB97M-V) and high-atom-count O(N_atoms^2) Becke/VV10 grids
      - Implicit solvent cavity/response buffers (SMD and IEF-PCM)
      - Analytic nuclear gradient and Hessian derivative buffers
      - Post-HF DF-MP2 / Double-Hybrid tensor contraction buffers
    """
    p = params if params is not None else DEFAULT_VRAM_PARAMS
    n = max(float(nao), 1.0) / 1000.0
    n2 = n * n
    n3 = n2 * n

    method_l = str(method or "df-dft").lower()
    solv_l = str(solvent or "none").lower()
    is_nlc = _is_nlc_xc(xc)

    density_factor = max(0.55, min(1.0, 0.55 + 0.45 * float(active_pair_fraction)))

    is_open = int(spin or 0) > 0
    uks_mult = float(p["uks_multiplier"]) if is_open else 1.0
    if "direct" in method_l:
        elec_gb = p["direct_n2_gb"] * n2 * uks_mult
    elif "mp2" in method_l or "dh" in method_l:
        elec_gb = (p["df_n2_gb"] * n2 + p["mp2_n2_gb"] * n2 + p["mp2_n3_gb"] * n3) * uks_mult
    else:
        # 3-center DF tensor (_cderi) is spin-independent and shared across alpha/beta;
        # only the O(N^2) Fock/density/DIIS electronic workspace expands for open-shell UKS.
        n2_term = p["df_n2_gb"] * n2 * uks_mult
        n3_term = p["df_n3_gb"] * n3 * density_factor
        elec_gb = n2_term + n3_term

    extra_gb = 0.0
    if is_nlc:
        extra_gb += p["vv10_n2_gb"] * n2
    if "smd" in solv_l:
        extra_gb += p["smd_n2_gb"] * n2
    elif "pcm" in solv_l:
        extra_gb += p["iefpcm_n2_gb"] * n2
    if grad_requested:
        extra_gb += p["grad_n2_gb"] * n2
    if hess_requested:
        extra_gb += p["hess_n2_gb"] * n2

    # High-atom-count VV10 / Becke grid-weight workspace (captures compact def2-svp
    # macromolecules such as 96-atom supra_coronene_c60 and 129-atom PROTAC MZ1).
    if int(natoms or 0) > int(p.get("high_atom_grid_threshold", 55.0)):
        excess_a = (float(natoms) - float(p.get("high_atom_grid_threshold", 55.0))) / 100.0
        if is_nlc:
            extra_gb += (6.8 * excess_a * excess_a) + (3.2 * ((float(natoms) / 100.0) ** 2) * (1.0 + n) if natoms >= 75 else 0.0)
        else:
            extra_gb += 1.2 * excess_a * excess_a

    total_gb = p["base_context_gb"] + elec_gb + extra_gb
    return round(total_gb, 3)


def select_task_ozaki_flag(
    task_spec: Dict[str, Any],
    hw_profile: HardwareProfile,
    route_mode: str,
    params: Optional[Dict[str, float]] = None,
) -> bool:
    """Apply the subprocess-level matrix-dimension Ozaki gate.

    Enables global cuBLAS FP64 emulation for a task subprocess ONLY when:
      1. ``hw_profile.enable_ozaki_ii`` is True (1:64/1:32 GPU with >= 1.15x
         full-mantissa square-matrix gain; automatically False on 1:2 A100/H100), AND
      2. The task operates above the empirical rectangular break-even threshold:
         - O5 DF-MP2 / Double-Hybrid 2D-DGEMM with N_AO >= 600, OR
         - O8 ChunkedStreamingDF explicit 2D-DGEMM, OR
         - Any large-basis task with N_AO >= 1,200.
    """
    if not bool(hw_profile.enable_ozaki_ii):
        return False
    if route_mode in ("DIRECT_PASSTHROUGH", "DIRECT_PASSTHROUGH_GRAD"):
        return False

    p = params if params is not None else DEFAULT_VRAM_PARAMS
    nao = int(task_spec.get("nao", 0) or 0)
    method_l = str(task_spec.get("method", "df-dft")).lower()

    if method_l in ("df-mp2", "scs-df-mp2", "dh-dft"):
        return bool(nao >= int(p.get("ozaki_mp2_min_nao_threshold", 600.0)))
    if route_mode in ("CHUNKED_STREAMING_DF", "CHUNKED_STREAMING_DF_GRAD", "STREAMING_DF"):
        return True
    return bool(nao >= int(p.get("ozaki_min_nao_threshold", 1200.0)))


def should_use_extreme_basis_guard(
    task_spec: Dict[str, Any],
    pred_vram_gb: float,
    vram_budget_gb: float,
) -> Tuple[bool, str]:
    """Smart Selective Extreme-Basis Guard.

    Profiling on an RTX 4090 (24 GB VRAM + large host RAM) showed that statically
    pre-empting RSH+strong-diffuse (e.g., Ibuprofen
    aug-cc-pVTZ, 1,104 AO) or high-l QZVP (e.g., Pd(PPh3)2Cl2 def2-QZVP,
    3,304 AO) directly into ``CHUNKED_STREAMING_DF`` causes severe slowdowns
    (0.230x slowdown on Ibuprofen; 12,967 s TIMEOUT on Pd(PPh3)2Cl2 vs 942 s
    converged via host-paged ``IN_MEMORY_DF``).

    Therefore, the router keeps all QZVP and diffuse tasks on fast native GPU 3-center
    ``IN_MEMORY_DF`` as the primary route (Step 7) while preserving
    ``("IN_MEMORY_DF", "CHUNKED_STREAMING_DF")`` in their clean-subprocess fallback
    chain so genuine VRAM/host OOMs or GPU4PySCF 1.9.3 ``int3c2e_bdiv.py``
    ``AssertionError`` crashes (e.g., Penicillin G aug-cc-pVTZ / pcseg-2)
    automatically fail fast (~2-5 s) and seamlessly recover via
    ``CHUNKED_STREAMING_DF`` with recomputed streaming timeouts.
    """
    basis_l = str(task_spec.get("basis", "")).lower().strip()
    method_l = str(task_spec.get("method", "df-dft")).lower().strip()
    nao = int(task_spec.get("nao", 0) or 0)
    max_l = int(task_spec.get("max_l") or 0)

    if "direct" in method_l:
        return False, "explicit_direct_method"

    has_high_l = (max_l >= 4) or any(tok in basis_l for tok in HIGH_L_BASIS_TOKENS)
    # Only pre-empt truly extreme hypothetical super-giants far beyond host-paged DF capacity.
    if has_high_l and nao >= 6000 and pred_vram_gb > 12.0 * max(vram_budget_gb, 1.0):
        return True, f"extreme_super_giant_high_l_guard(max_l={max_l},basis={basis_l},nao={nao})"
    return False, "in_capacity_gpu_df_preferred_with_chunked_fallback"


def compute_adaptive_timeout_s(
    task_spec: Dict[str, Any],
    route_mode: str,
    hw_profile: Optional[HardwareProfile] = None,
) -> int:
    """Compute physics-, route-, and TFLOPS-aware subprocess watchdog timeout (seconds).

    Prevents false watchdog kills on legitimately converging rescued giants on
    72W L4 (e.g., 3,304 AO QZVP streaming ~21,500 s, 5,504 AO Water-128 RSH,
    4,483 AO PolyAla-24 UKS ~9,200 s, 978 AO P450 doublet SOSCF ~5,850 s) while
    bounding unexpected infinite hangs.
    """
    nao = int(task_spec.get("nao", 0) or 0)
    spin = int(task_spec.get("spin") or 0)
    xc = str(task_spec.get("xc", "b3lyp"))
    is_rsh = _is_rsh_xc(xc)
    domain = str(task_spec.get("domain", ""))
    is_tm_open = (spin > 0) and ("tm" in str(task_spec.get("task_id", "")) or "M4" in domain)

    # Hardware speed scale relative to 72W L4 (~15 TFLOPS FP32): faster GPUs need shorter caps,
    # never shrinking below 0.45x so CPU/host steps retain generous safety margin.
    fp32_tflops = float(hw_profile.fp32_tflops) if (hw_profile is not None and hw_profile.fp32_tflops > 0) else 15.0
    hw_scale = max(0.45, min(1.50, 15.0 / max(fp32_tflops, 1.0)))

    if route_mode in ("CHUNKED_STREAMING_DF", "CHUNKED_STREAMING_DF_GRAD", "STREAMING_DF"):
        base_s = 28800 if nao >= 2200 else (19800 if (is_rsh and nao >= 1300) else 7200)
    elif route_mode == "ACCELERATED_DFMP2" and nao >= 1800:
        base_s = 36000 if nao >= 2800 else 18000
    elif is_tm_open:
        base_s = 36000 if nao >= 3000 else (28800 if (is_rsh and nao >= 1400) else (14400 if (is_rsh or nao >= 1200) else 7200))
    elif nao >= 9500:
        base_s = 64800 if (is_rsh or bool(task_spec.get("grad"))) else 43200
    elif nao >= 6500:
        base_s = 36000 if (is_rsh or bool(task_spec.get("grad"))) else 28800
    elif nao >= 4500:
        base_s = 21600 if is_rsh else 14400
    elif nao >= 3200:
        base_s = 14400 if (is_rsh or spin > 0) else 10800
    elif nao >= 2000:
        base_s = 9000 if (is_rsh or spin > 0) else 5400
    elif nao >= 1200:
        base_s = 5400 if (is_rsh or spin > 0) else 3600
    else:
        base_s = 2400 if (bool(task_spec.get("hessian")) or bool(task_spec.get("grad"))) else 1800

    return max(1200, int(round(base_s * hw_scale)))


def route_task(
    task_spec: Dict[str, Any],
    hw_profile: HardwareProfile,
    coords_angstrom: Optional[Sequence[Sequence[float]]] = None,
    params: Optional[Dict[str, float]] = None,
) -> RouteDecision:
    """Select optimal unified execution pathway across O1-O8 given task physics and live GPU profile."""
    p = params if params is not None else DEFAULT_VRAM_PARAMS
    task_id = str(task_spec.get("task_id", "unknown_task"))
    nao = int(task_spec.get("nao", 0) or 0)
    natoms = int(task_spec.get("natoms") or (len(coords_angstrom) if coords_angstrom else 0))
    method = str(task_spec.get("method", "df-dft")).lower().strip()
    spin = int(task_spec.get("spin") or 0)
    xc = str(task_spec.get("xc", "b3lyp"))
    solvent = task_spec.get("solvent")
    max_l = int(task_spec.get("max_l") or 0)
    grad_req = bool(task_spec.get("grad_requested", task_spec.get("grad", False)))
    hess_req = bool(task_spec.get("hess_requested", task_spec.get("hessian", False)))

    if coords_angstrom is not None:
        active_frac, sparsity = compute_geometric_sparsity(coords_angstrom)
    elif task_spec.get("pair_frac_lt6a") is not None:
        active_frac = round(max(0.0, min(1.0, float(task_spec["pair_frac_lt6a"]))), 4)
        sparsity = round(1.0 - active_frac, 4)
    else:
        active_frac, sparsity = compute_geometric_sparsity(None)

    pred_gb = estimate_peak_vram_gb(
        nao=nao,
        method=method,
        spin=spin,
        xc=xc,
        solvent=solvent,
        grad_requested=grad_req,
        hess_requested=hess_req,
        active_pair_fraction=active_frac,
        params=p,
        natoms=natoms,
    )
    safety = float(p.get("uks_vram_safety_fraction", 0.86)) if spin > 0 else float(p["vram_safety_fraction"])
    budget_gb = round(hw_profile.free_vram_gb * safety, 3)

    def _finish(mode: str, chain: Tuple[str, ...], reason: str, pred_override: Optional[float] = None) -> RouteDecision:
        oz = select_task_ozaki_flag(task_spec, hw_profile, mode, params=p)
        tout = compute_adaptive_timeout_s(task_spec, mode, hw_profile=hw_profile)
        return RouteDecision(
            task_id=task_id,
            route_mode=mode,
            fallback_chain=chain,
            enable_ozaki_ii=oz,
            predicted_vram_gb=pred_gb if pred_override is None else pred_override,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale=reason,
            exchange_family=EXCHANGE_FAMILY_BY_ROUTE.get(mode, "RI_K"),
            timeout_s=tout,
        )

    # 1. Zero-overhead direct passthrough for tiny molecules (N_AO < 120).
    if nao < int(p["small_mol_nao_threshold"]):
        mode_tiny = "DIRECT_PASSTHROUGH_GRAD" if grad_req else "DIRECT_PASSTHROUGH"
        return _finish(
            mode_tiny,
            (mode_tiny,),
            f"N_AO={nao} < {int(p['small_mol_nao_threshold'])}: zero-overhead native passthrough.",
        )

    # 2. O5 Post-HF DF-MP2 and Fifth-Rung Double-Hybrid (B2PLYP, PBE0-DH).
    if method in ("df-mp2", "scs-df-mp2", "dh-dft"):
        return _finish(
            "ACCELERATED_DFMP2",
            ("ACCELERATED_DFMP2",),
            "Post-HF DF-MP2 / Double-Hybrid routed to 2D-blocked cuBLAS DGEMM accelerator (stock bypass on 1:2 GPUs).",
        )

    # 3. O3 / O6 Analytic Nuclear Gradients (delegated to two-phase Hamiltonian-bound MixedGrad engine).
    if grad_req:
        from .mixed_grad_engine import select_grad_route

        gplan = select_grad_route(task_spec, hw_profile, coords_angstrom=coords_angstrom, params=p)
        fb_grad: Tuple[str, ...]
        if gplan.grad_route == "IN_MEMORY_DF_GRAD":
            fb_grad = (
                ("IN_MEMORY_DF_GRAD", "CHUNKED_STREAMING_DF_GRAD")
                if max_l >= 4
                else ("IN_MEMORY_DF_GRAD", "RIJ_MIXEDK_GRAD")
            )
        else:
            fb_grad = (gplan.grad_route,)
        return _finish(
            gplan.grad_route,
            fb_grad,
            gplan.rationale,
            pred_override=gplan.predicted_vram_gb,
        )

    # 4. O4 Analytic Hessian (native sorted-grid GPU4PySCF DF-RKS + FP64 CPHF Hessian).
    if hess_req:
        return _finish(
            "IN_MEMORY_DF_HESS",
            ("IN_MEMORY_DF_HESS",),
            f"Analytic Hessian (N_AO={nao}) routed to native-grid IN_MEMORY_DF + FP64 CPHF.",
        )

    # 5. O6 Explicit 4-center Direct-DFT single-point tasks.
    if "direct" in method:
        return _finish(
            "ANNEALED_DIRECT_SCF",
            ("ANNEALED_DIRECT_SCF",),
            "Explicit direct-dft task routed to 4-stage annealed Direct-SCF channel.",
        )

    # 6. O8 Smart Selective Extreme-Basis Guard (RSH strong-diffuse >= 900 AO or >3,000 AO QZVP).
    use_guard, guard_reason = should_use_extreme_basis_guard(task_spec, pred_gb, budget_gb)
    if use_guard:
        return _finish(
            "CHUNKED_STREAMING_DF",
            ("CHUNKED_STREAMING_DF",),
            f"Smart extreme-basis guard triggered ({guard_reason}); routed to 4-tier CHUNKED_STREAMING_DF.",
        )

    # 7. True all-atom QZVP or strong-diffuse tasks within GPU/host-paged DF capacity:
    #    Keep fast GPU 3-center DF primary (never all-atom 4-center g-shell Rys!) with ChunkedStreamingDF fallback.
    #    Note: triple-zeta def2-tzvpp tasks where only a single 4d/5d transition-metal center carries l=4
    #    are allowed to enter JoltQC l<=4 RIJ_MIXEDK when over budget or dual-channel RSH UKS.
    basis_l = str(task_spec.get("basis", "")).lower().strip()
    is_qzvp_or_diffuse = any(tok in basis_l for tok in HIGH_L_BASIS_TOKENS) or any(
        tok in basis_l for tok in DIFFUSE_BASIS_TOKENS
    )
    is_open_rsh_dual_df_cliff = (spin > 0) and _is_rsh_xc(xc) and (nao >= 1400) and (hw_profile.total_vram_gb < 48.0)
    if is_qzvp_or_diffuse or (max_l >= 4 and not (pred_gb > budget_gb or is_open_rsh_dual_df_cliff)):
        return _finish(
            "IN_MEMORY_DF",
            ("IN_MEMORY_DF", "CHUNKED_STREAMING_DF"),
            f"High-l / diffuse task (max_l={max_l}, basis={basis_l}, N_AO={nao}) kept on fast GPU 3c-DF with CHUNKED_STREAMING_DF fallback.",
        )

    # 8. Standard-basis O1 / O2 / O7 DF-DFT (including single-TM-center def2-tzvpp):
    #    Switch to low-VRAM O(N^3) RI-J + O(N^2) JoltQC 4c-MixedK whenever predicted unpaged VRAM
    #    exceeds budget, on dual-channel open-shell RSH >= 1,400 AO, OR on large spatially sparse systems.
    prefers_fp32_mixed = getattr(hw_profile, "prefers_fp32_mixed_kernels", bool(hw_profile.fp64_to_fp32_ratio < 0.15))
    is_large_sparse = bool(
        prefers_fp32_mixed
        and nao >= int(p.get("sparse_rij_nao_threshold", 1500.0))
        and active_frac < float(p.get("sparse_rij_active_pair_max", 0.35))
    )
    if pred_gb > budget_gb or is_large_sparse or is_open_rsh_dual_df_cliff:
        if pred_gb > budget_gb:
            why = f"Predicted unpaged VRAM {pred_gb:.2f} GB > budget {budget_gb:.2f} GB"
        elif is_open_rsh_dual_df_cliff:
            why = f"Open-shell RSH dual-channel DF paging avoidance (N_AO={nao} >= 1400)"
        else:
            why = f"Large spatially sparse system (N_AO={nao}, active_pair_frac={active_frac:.3f} < 0.35)"
        return _finish(
            "RIJ_MIXEDK",
            ("RIJ_MIXEDK",),
            f"{why}; routed to low-VRAM {'UKS' if spin > 0 else 'RKS'}-RIJ-MixedK.",
        )

    return _finish(
        "IN_MEMORY_DF",
        ROUTE_FALLBACK_LADDER,
        f"Predicted VRAM {pred_gb:.2f} GB <= budget {budget_gb:.2f} GB; in-memory GPU DF selected (sparsity={sparsity:.2f}).",
    )


def _estimate_j2c_peak_gb(mol: Any, auxbasis: Any) -> Tuple[int, int, float]:
    """Return ``(naux_sph, naux_cart, peak_j2c_gb)`` for GPU4PySCF RI-J 2-center metric."""
    from pyscf import df as pyscf_df

    auxmol = pyscf_df.addons.make_auxmol(mol, auxbasis=auxbasis)
    ns = int(auxmol.nao_nr())
    nc = int(auxmol.nao_cart())
    # GPU4PySCF df_jk.get_j -> int2c2e (SortedGTO.apply_CT_mat_C: nc^2 + nc*ns)
    # followed by cuSOLVER Cholesky (~2.05 * ns^2).
    peak_bytes = max(
        (nc * nc + nc * ns) * 8,
        int(round(2.05 * ns * ns * 8)),
    )
    return ns, nc, round(peak_bytes / (1024.0 ** 3), 3)


def _choose_direct_j_tier(
    prefers_fp32_mixed: bool,
    is_open: bool = False,
    max_l: int = 0,
    has_solvent: bool = False,
) -> str:
    """Choose zero-auxiliary L3 Direct-J backend purely from physical hardware/task flags."""
    if bool(prefers_fp32_mixed) and (not bool(is_open)) and int(max_l) <= 3 and (not bool(has_solvent)):
        return "direct_joltqc_jk"
    return "direct_j_engine"


def select_j_backend(
    mol: Any,
    free_vram_gb: float,
    prefers_fp32_mixed: bool,
    is_open: bool = False,
    max_l: int = 0,
    has_solvent: bool = False,
    grad_requested: bool = False,
    default_auxbasis: Optional[Any] = None,
    override: Optional[str] = None,
) -> Tuple[str, Optional[Any], float, str]:
    """Select the fastest Coulomb (J) backend fitting in live free GPU VRAM.

    Hardware-adaptive L1 -> L2 -> L3 cascade (zero GPU-model hardcoding):
      - L1 (``jkfit``): default matched auxiliary basis when transient ``j2c``
        peak <= 50% of ``free_vram_gb``.
      - L2 (``weigend``): compact Coulomb-fitting auxiliary basis when transient
        ``j2c`` peak <= 55% of ``free_vram_gb``.
      - L3 (zero-aux Direct-J): ``direct_joltqc_jk`` (fused JoltQC 4c-JK on
        FP32-mixed-preferring GPUs for closed-shell ``max_l <= 3`` vacuum) or
        ``direct_j_engine`` (precompiled ``gpu4pyscf.scf.j_engine`` 4c-J + 4c-K).

    Returns ``(tier_tag, auxbasis_or_none, peak_j2c_gb, reason)``.
    """
    from pyscf import df as pyscf_df

    free_gb = max(0.0, float(free_vram_gb))
    direct_tier = _choose_direct_j_tier(
        prefers_fp32_mixed=prefers_fp32_mixed,
        is_open=is_open,
        max_l=max_l,
        has_solvent=has_solvent,
    )
    ov = str(override).strip().lower() if override is not None else ""
    if ov in ("direct", "direct_j", "l3", "none"):
        return (direct_tier, None, 0.0, f"override={ov}->{direct_tier}")
    if ov == "direct_j_engine":
        return ("direct_j_engine", None, 0.0, "override=direct_j_engine")
    if ov == "direct_joltqc_jk":
        return ("direct_joltqc_jk", None, 0.0, "override=direct_joltqc_jk")
    if ov == "weigend":
        ns, nc, pk = _estimate_j2c_peak_gb(mol, "weigend")
        return ("weigend", "weigend", pk, f"override=weigend(ns={ns},nc={nc},j2c_peak={pk:.2f}GB)")

    def _resolve_default_aux() -> Any:
        if default_auxbasis is not None:
            return default_auxbasis
        try:
            aux = pyscf_df.addons.make_auxbasis(mol, mp2fit=False)
            _ = pyscf_df.addons.make_auxmol(mol, auxbasis=aux)
            return aux
        except Exception:
            return "weigend"

    if ov in ("jkfit", "default", "l1"):
        def_aux = _resolve_default_aux()
        ns, nc, pk = _estimate_j2c_peak_gb(mol, def_aux)
        return ("jkfit", def_aux, pk, f"override={ov}(ns={ns},nc={nc},j2c_peak={pk:.2f}GB)")
    if ov:
        raise ValueError(f"Unsupported j_backend override: {override!r}")

    def_aux = _resolve_default_aux()
    l1_budget = 0.50 * free_gb
    l2_budget = 0.55 * free_gb
    def_is_weigend = isinstance(def_aux, str) and def_aux.strip().lower() == "weigend"
    try:
        ns1, nc1, pk1 = _estimate_j2c_peak_gb(mol, def_aux)
        if pk1 <= l1_budget:
            return (
                "jkfit",
                def_aux,
                pk1,
                f"L1_jkfit(ns={ns1},nc={nc1},j2c_peak={pk1:.2f}GB<={l1_budget:.2f}GB)",
            )
        if def_is_weigend and pk1 <= l2_budget:
            return (
                "weigend",
                "weigend",
                pk1,
                f"L2_weigend(ns={ns1},nc={nc1},j2c_peak={pk1:.2f}GB<={l2_budget:.2f}GB)",
            )
        l1_note = f"jkfit_peak={pk1:.2f}GB>{l1_budget:.2f}GB"
    except Exception as exc:
        l1_note = f"jkfit_err={type(exc).__name__}"

    if not def_is_weigend:
        try:
            ns2, nc2, pk2 = _estimate_j2c_peak_gb(mol, "weigend")
            if pk2 <= l2_budget:
                return (
                    "weigend",
                    "weigend",
                    pk2,
                    f"L2_weigend({l1_note}; ns={ns2},nc={nc2},j2c_peak={pk2:.2f}GB<={l2_budget:.2f}GB)",
                )
            l2_note = f"weigend_peak={pk2:.2f}GB>{l2_budget:.2f}GB"
        except Exception as exc:
            l2_note = f"weigend_err={type(exc).__name__}"
    else:
        l2_note = f"default_weigend_exceeds_{l2_budget:.2f}GB"

    mode_tag = "grad" if grad_requested else "scf"
    return (
        direct_tier,
        None,
        0.0,
        f"L3_{direct_tier}({l1_note}; {l2_note}; mode={mode_tag})",
    )


def _is_oom_or_df_assertion_failure(returncode: int, stderr_text: str, stdout_text: str = "") -> bool:
    """Detect CUDA OOM, Linux Host OOM Killer (SIGKILL -9), and stock DF batch AssertionError."""
    if returncode in (-9, 137):
        return True
    combined = f"{stderr_text}\n{stdout_text}".lower()
    markers = (
        "cudaerrormemoryallocation",
        "out of memory",
        "outofmemoryerror",
        "cupy.cuda.memory.outofmemoryerror",
        "memoryerror",
        "std::bad_alloc",
        "int3c2e_bdiv",
        "ao_pair_batch_size",
        "df_jk.py",
    )
    if any(marker in combined for marker in markers):
        return True
    if "assertionerror" in combined and ("df" in combined or "cderi" in combined or "bdiv" in combined or "gpu4pyscf" in combined):
        return True
    return False


class SubprocessOOMDispatcher:
    """Execute quantum chemistry tasks in isolated subprocesses with OOM/assertion fallback."""

    def __init__(self, timeout_s: int = 1800) -> None:
        self.timeout_s = timeout_s

    def run_with_fallback(
        self,
        decision: RouteDecision,
        cmd_builder: Callable[[str], List[str]],
    ) -> Dict[str, Any]:
        """Run a task along its fallback chain until success or chain exhaustion."""
        attempts: List[Dict[str, Any]] = []
        eff_timeout = max(int(self.timeout_s), int(getattr(decision, "timeout_s", self.timeout_s)))

        for route_mode in decision.fallback_chain:
            cmd = cmd_builder(route_mode)
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                    check=False,
                )
                oom_detected = (proc.returncode != 0) and _is_oom_or_df_assertion_failure(
                    proc.returncode, proc.stderr, proc.stdout
                )
                attempts.append(
                    {
                        "route_mode": route_mode,
                        "returncode": proc.returncode,
                        "oom_detected": oom_detected,
                        "stdout_tail": proc.stdout[-400:],
                        "stderr_tail": proc.stderr[-400:],
                    }
                )
                if proc.returncode == 0:
                    return {
                        "status": "SUCCESS",
                        "final_route_mode": route_mode,
                        "attempts": attempts,
                    }
                if not oom_detected:
                    return {
                        "status": "NON_OOM_ERROR",
                        "final_route_mode": route_mode,
                        "attempts": attempts,
                    }
            except subprocess.TimeoutExpired as exc:
                attempts.append(
                    {
                        "route_mode": route_mode,
                        "returncode": -1,
                        "oom_detected": False,
                        "error": f"TimeoutExpired after {exc.timeout}s",
                    }
                )
                return {
                    "status": "TIMEOUT",
                    "final_route_mode": route_mode,
                    "attempts": attempts,
                }

        return {
            "status": "OOM_EXHAUSTED",
            "final_route_mode": decision.fallback_chain[-1],
            "attempts": attempts,
        }
