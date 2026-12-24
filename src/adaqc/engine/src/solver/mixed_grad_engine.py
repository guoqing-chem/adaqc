"""Low-VRAM hybrid-Hamiltonian analytic nuclear gradient synthesizer.

Implements the Variational Hamiltonian Binding Law across closed-shell RKS and
open-shell UKS analytic nuclear gradients, range-separated hybrids + VV10
(wB97M-V), meta-GGA kinetic-energy density gradients (r2SCAN), heavy-element
effective core potentials (def2-ecp), and implicit solvation (SMD / IEF-PCM):

  1. Variational Hamiltonian Binding Law & Two-Phase Sequential VRAM Model:
     The nuclear gradient exchange operator 100% follows the exchange channel
     selected for SCF, while modeling joint SCF + Nuclear Gradient physical VRAM
     as ``max(vram_scf_phase, vram_grad_phase)`` rather than summing them
     simultaneously (reflecting ``mf.with_df.reset()`` releasing ``_cderi``
     prior to nuclear gradient allocation, while explicitly capturing ``O(N_atoms^2)``
     VV10 and Becke grid-response buffers):
       - ``DIRECT_PASSTHROUGH_GRAD`` (N_AO < 120): Zero-overhead native stock
         DF-DFT SCF + native DF gradient without kernel hooks.
       - ``IN_MEMORY_DF_GRAD`` (``max(vram_scf_phase, vram_grad_phase) <= budget``):
         In-memory DF-J + DF-K SCF coupled to native DF-J + DF-K nuclear gradient +
         threshold-gated ``SparseMixedXCGradContext`` (zero auxiliary truncation
         offset and zero 4-center K-gradient slowdown on in-VRAM drug molecules).
       - ``RIJ_MIXEDK_GRAD`` (over-VRAM-budget non-extreme systems, e.g.
         129-atom PROTAC MZ1 wB97M-V, open-shell Ru(bpy)3 T1, 2,228 AO Taxol,
         2,400 AO Water-100): Couples ``RKS-RIJ-MixedK`` / ``UKS-RIJ-MixedK`` SCF
         with a synthesized low-VRAM analytic nuclear gradient:
           (a) Streaming O(N^3) DF-RI-J Coulomb nuclear gradient (including full
               auxiliary-basis Pulay derivative ``int2c2e_ip1_per_atom``) via
               ``gpu4pyscf.df.grad.rhf._j_energy_per_atom``, completely avoiding
               O(N_aux * N_occ^2) ``j3c_oo`` and O(N_aux * N_AO^2) ``_cderi``;
           (b) Screened 4-center Direct-K exchange nuclear gradient via
               ``gpu4pyscf.grad.rhf._jk_energy_per_atom`` (supporting both
               n_dm = 1 RKS and n_dm = 2 UKS in a single Rys pass, and using the
               fast attenuated short-range ``omega = -|omega|`` decomposition
               ``alpha * K(0) + (hyb - alpha) * K(-omega)`` on RSH functionals);
           (c) Hardware-aware ``SparseMixedXCGradContext`` + native 1e/ECP/VV10
               and ``WithSolventGrad`` (SMD cavity + CDS derivatives).
       - ``DIRECT_SCF_GRAD`` (explicit ``direct-dft`` tasks): 4-center Direct
         SCF (with dynamic 4-stage cutoff annealing + full Fock flush on JoltQC)
         + native 4-center Direct JK nuclear gradient + ``SparseMixedXCGradContext``.
       - ``CHUNKED_STREAMING_DF_GRAD`` (high-angular-momentum ``max_l >= 4`` or
         strong diffuse crash-prone basis sets over VRAM budget): 4-tier
         ``ChunkedStreamingDF`` SCF + streaming DF nuclear gradient.

  2. Threshold-Gated ``SparseMixedXCGradContext`` & Decoupled Mixed-Precision Dispatch:
     Replaces ``gpu4pyscf.grad.rks._d1_dot_`` with contiguous 2D IEEE-754 FP32
     SGEMM followed by exact FP64 accumulation into ``out`` whenever
     ``hw_profile.prefers_fp32_mixed_kernels`` is True (1:64 / 1:32 GPUs, even
     when global cuBLAS Ozaki-I emulation is disabled on cuBLAS 13.1), ``N_AO >= 120``,
     and the tile matrix-multiply work ``m * k * n >= min_flop_elements``
     (bypassing Python/cast overhead on tiny sparse grid blocks), while
     automatically bypassing on native 1:2 FP64 datacenter GPUs (A100/H100).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import functools
import gc
import math
import time
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .extreme_basis_guard import (
    DIFFUSE_BASIS_TOKENS,
    HIGH_L_BASIS_TOKENS,
    attach_chunked_streaming_df,
    is_extreme_basis_task,
)
from .hardware_probe import HardwareProfile
from .rks_rij_mixedk import RKSRIJMixedKConfig, compute_rks_target_cutoff_fp64, run_rks_rij_mixedk_scf
from .router import (
    DEFAULT_VRAM_PARAMS,
    _choose_direct_j_tier,
    compute_geometric_sparsity,
    estimate_peak_vram_gb,
    select_j_backend,
)
from .scf_convergence_controller import (
    ScfController,
    attach_implicit_solvent,
    finalize_gpu_solvent,
    profile_from_mf,
    run_controlled_scf,
)
from .uks_rij_mixedk import UKSAnnealingController, UKSRIJMixedKConfig, run_uks_with_convergence_guard


HARTREE_TO_KCAL: float = 627.5094740631

HEAVY_ECP_ELEMENTS = {
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
}


@dataclass(frozen=True)
class GradRoutePlan:
    """Joint SCF + Analytic Nuclear Gradient variational route plan."""

    task_id: str
    grad_route: str
    scf_channel: str
    grad_jk_channel: str
    enable_sparse_mixed_xc: bool
    enable_ozaki_ii: bool
    predicted_vram_gb: float
    vram_budget_gb: float
    active_pair_fraction: float
    geometric_sparsity: float
    rationale: str
    predicted_scf_vram_gb: float = 0.0
    predicted_grad_vram_gb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MixedGradSolveResult:
    """Structured result for a joint SCF + analytic nuclear gradient execution."""

    converged: bool
    grad_route: str
    scf_channel: str
    grad_jk_channel: str
    k_backend_scf: str
    e_tot_ha: float
    scf_cycles: int
    s_squared: Optional[float]
    used_convergence_guard: bool
    guard_strategy: str
    forces_eh_bohr: Optional[np.ndarray]
    grad_rms_eh_bohr: Optional[float]
    grad_max_eh_bohr: Optional[float]
    t_scf_s: float
    t_grad_s: float
    t_steady_s: float
    t_grad_j_s: float
    t_grad_k_s: float
    t_grad_vxc_s: float
    t_grad_nlc_s: float
    t_grad_solv_s: float
    t_grad_1e_s: float
    d1_dot_fp32_calls: int
    sparse_mixed_xc_active: bool
    peak_vram_gb: float
    joltqc_error: Optional[str] = None
    soscf_error: Optional[str] = None
    t_jit_compile_s: float = 0.0
    nvrtc_compile_calls: int = 0
    oom_fallback_triggered: bool = False
    initial_grad_route: Optional[str] = None
    extra_notes: Dict[str, Any] = field(default_factory=dict)
    scf_control: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_forces: bool = False) -> Dict[str, Any]:
        data = asdict(self)
        if not include_forces:
            data.pop("forces_eh_bohr", None)
        elif self.forces_eh_bohr is not None:
            data["forces_eh_bohr"] = self.forces_eh_bohr.tolist()
        return data


def _is_cuda_or_host_oom(exc: BaseException) -> bool:
    """Detect CuPy / CUDA runtime / Python MemoryError out-of-memory exceptions."""
    if isinstance(exc, MemoryError):
        return True
    cls_name = type(exc).__name__.lower()
    msg = f"{cls_name}: {exc}".lower()
    markers = (
        "outofmemoryerror",
        "cudaerrormemoryallocation",
        "out of memory",
        "not enough gpu memory",
        "memoryerror",
    )
    return any(m in msg for m in markers)


class _NvrtcCompileTimer:
    """Non-intrusively measures wall-clock seconds spent inside genuine CuPy NVRTC / NVCC compilations.

    Hooks only actual cache-miss compiler entry points (``_compile_using_nvrtc_no_warning``,
    ``compile_using_nvrtc``, ``compile_using_nvcc``, and ``compile_using_hipcc``) rather than outer
    disk-cache lookup wrappers (``_compile_module_with_cache``), and excludes empty-source
    compiler version banner checks (``preprocess.cu``), eliminating false-positive counts on
    ``cuModuleLoadData`` disk-cache hits while capturing 100% of genuine kernel compilations.

    Cooperative nesting: Stores the active-timer list and recursion depth directly on
    ``cupy.cuda.compiler`` so nested instances (e.g. ``unified_runner`` wrapping
    ``mixed_grad_engine`` or recursive OOM fallbacks, even across module import aliases) all
    receive exact compile wall times and optional ``on_state_change(compiling: bool)``
    notifications (used to exclude JIT idle windows from ``PowerMonitor``) without double-wrapping
    or silently skipping inner timers.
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
        self.total_compile_s: float = 0.0
        self.compile_calls: int = 0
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
                            # Credit timers active during this compile (intersect with still-registered or snapshot)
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



def estimate_two_phase_grad_vram_gb(
    nao: int,
    natoms: int = 0,
    method: str = "df-dft",
    spin: int = 0,
    xc: str = "b3lyp",
    solvent: Optional[str] = None,
    active_pair_fraction: float = 1.0,
    params: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float]:
    """Estimate (vram_scf_phase_gb, vram_grad_phase_gb, max_joint_vram_gb).

    Models SCF and Analytic Nuclear Gradient physically as sequential phases:
      - Phase 1 (SCF): In-memory 3-center ``_cderi`` + Fock/DIIS workspace
        (``grad_requested=False``) plus excess high-atom-count VV10 / Becke grid
        allocations (``O(N_atoms^2)`` when ``N_atoms > 55``, capturing 129-atom
        ``def2-svp`` PROTAC MZ1 wB97M-V and 300-atom Water-100).
      - Phase 2 (Nuclear Gradient): Post-``mf.with_df.reset()`` streaming 3-center
        DF-JK gradient workspace + ``dweight_dA`` / ``E_Bgr_i`` Becke and VV10
        grid-response tensors.
    """
    p = params if params is not None else DEFAULT_VRAM_PARAMS
    scf_base_gb = estimate_peak_vram_gb(
        nao=nao,
        method=method,
        spin=spin,
        xc=xc,
        solvent=solvent,
        grad_requested=False,
        hess_requested=False,
        active_pair_fraction=active_pair_fraction,
        params=p,
    )
    xc_l = str(xc or "").lower().replace("_", "-")
    solv_l = str(solvent or "none").lower()
    is_nlc = ("wb97m-v" in xc_l) or ("wb97x-v" in xc_l) or ("b97m-v" in xc_l) or ("vv10" in xc_l)

    eff_nat = max(int(natoms or 0), max(2, int(round(nao / 24.0))))
    excess_a = max(0.0, (float(eff_nat) - 55.0) / 100.0)
    atom_scf_gb = (6.8 * excess_a * excess_a) if is_nlc else (1.2 * excess_a * excess_a)
    vram_scf_gb = round(scf_base_gb + atom_scf_gb, 3)

    n = max(float(nao), 1.0) / 1000.0
    n2 = n * n
    a = float(eff_nat) / 100.0
    spin_mult = 1.45 if int(spin or 0) != 0 else 1.0
    vram_grad_gb = (
        0.65
        + (2.60 * n2 * spin_mult)
        + ((5.60 * a * a) if is_nlc else (1.40 * a * a))
    )
    if "smd" in solv_l:
        vram_grad_gb += 3.50 * n2
    elif "pcm" in solv_l:
        vram_grad_gb += 1.00 * n2
    vram_grad_gb = round(vram_grad_gb, 3)

    return vram_scf_gb, vram_grad_gb, max(vram_scf_gb, vram_grad_gb)


def select_grad_route(
    task_spec: Dict[str, Any],
    hw_profile: HardwareProfile,
    coords_angstrom: Optional[Sequence[Sequence[float]]] = None,
    params: Optional[Dict[str, float]] = None,
    force_route: Optional[str] = None,
) -> GradRoutePlan:
    """Select variational SCF + nuclear gradient route obeying Hamiltonian binding."""
    p = params if params is not None else DEFAULT_VRAM_PARAMS
    task_id = str(task_spec.get("task_id", "unknown_grad_task"))
    nao = int(task_spec.get("nao", 0))
    natoms = int(task_spec.get("natoms") or task_spec.get("n_atoms") or (len(coords_angstrom) if coords_angstrom else 0))
    method = str(task_spec.get("method", "df-dft")).lower().strip()
    spin = int(task_spec.get("spin") or 0)
    xc = str(task_spec.get("xc", "b3lyp"))
    solvent = task_spec.get("solvent")
    is_open = spin != 0

    if coords_angstrom is not None:
        active_frac, sparsity = compute_geometric_sparsity(coords_angstrom)
    elif task_spec.get("pair_frac_lt6a") is not None:
        active_frac = round(max(0.0, min(1.0, float(task_spec["pair_frac_lt6a"]))), 4)
        sparsity = round(1.0 - active_frac, 4)
    else:
        active_frac, sparsity = compute_geometric_sparsity(None)

    pred_scf_gb, pred_grad_gb, pred_gb = estimate_two_phase_grad_vram_gb(
        nao=nao,
        natoms=natoms,
        method=method,
        spin=spin,
        xc=xc,
        solvent=solvent,
        active_pair_fraction=active_frac,
        params=p,
    )
    safety = float(p.get("uks_vram_safety_fraction", 0.86)) if is_open else float(p["vram_safety_fraction"])
    budget_gb = round(float(hw_profile.free_vram_gb) * safety, 3)

    # Decouple custom FP32/FP64 mixed-precision kernels from global cuBLAS Ozaki emulation!
    prefers_fp32_mixed = getattr(hw_profile, "prefers_fp32_mixed_kernels", bool(hw_profile.fp64_to_fp32_ratio < 0.15))
    use_mixed_xc = bool(prefers_fp32_mixed and nao >= int(p["small_mol_nao_threshold"]))

    if force_route:
        fr = force_route.strip().upper()
        scf_ch = "UKS_RIJ_MIXEDK" if (is_open and "RIJ" in fr) else ("RKS_RIJ_MIXEDK" if "RIJ" in fr else fr)
        jk_ch = "SYNTHESIZED_DFJ_DIRECTK" if "RIJ" in fr else ("DIRECT_JK" if "DIRECT_SCF" in fr else "IN_MEMORY_DF_JK")
        return GradRoutePlan(
            task_id=task_id,
            grad_route=fr,
            scf_channel=scf_ch,
            grad_jk_channel=jk_ch,
            enable_sparse_mixed_xc=use_mixed_xc and fr != "DIRECT_PASSTHROUGH_GRAD",
            enable_ozaki_ii=bool(hw_profile.enable_ozaki_ii and fr != "DIRECT_PASSTHROUGH_GRAD"),
            predicted_vram_gb=pred_gb,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale=f"Explicit forced gradient route: {fr}.",
            predicted_scf_vram_gb=pred_scf_gb,
            predicted_grad_vram_gb=pred_grad_gb,
        )

    # 1. Tiny-molecule zero-overhead native passthrough (N_AO < 120).
    if nao < int(p["small_mol_nao_threshold"]):
        return GradRoutePlan(
            task_id=task_id,
            grad_route="DIRECT_PASSTHROUGH_GRAD",
            scf_channel="IN_MEMORY_DF_UKS" if is_open else "IN_MEMORY_DF_RKS",
            grad_jk_channel="STOCK_DF_JK",
            enable_sparse_mixed_xc=False,
            enable_ozaki_ii=False,
            predicted_vram_gb=pred_gb,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale=f"N_AO={nao} < {int(p['small_mol_nao_threshold'])}: zero-overhead native passthrough.",
            predicted_scf_vram_gb=pred_scf_gb,
            predicted_grad_vram_gb=pred_grad_gb,
        )

    # 2. Explicit direct-dft tasks stay strictly on 4-center Direct-J + Direct-K.
    if "direct" in method:
        return GradRoutePlan(
            task_id=task_id,
            grad_route="DIRECT_SCF_GRAD",
            scf_channel="DIRECT_UKS" if is_open else "DIRECT_RKS",
            grad_jk_channel="DIRECT_4C_JK",
            enable_sparse_mixed_xc=use_mixed_xc,
            enable_ozaki_ii=bool(hw_profile.enable_ozaki_ii),
            predicted_vram_gb=pred_gb,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale="Explicit direct-dft task keeps annealed 4-center Direct-JK across SCF and gradient.",
            predicted_scf_vram_gb=pred_scf_gb,
            predicted_grad_vram_gb=pred_grad_gb,
        )

    # 3. Within physical two-phase VRAM budget (and not a crash-prone diffuse RSH case):
    #    Keep fast in-memory DF-J + DF-K across SCF and gradient + SparseMixedXCGradContext.
    is_extreme, extreme_reason = is_extreme_basis_task(task_spec)
    xc_l = xc.lower().replace("_", "-")
    basis_l = str(task_spec.get("basis", "")).lower()
    is_rsh_strong_diffuse = (
        ("wb97m" in xc_l or "wb97x" in xc_l or "cam-b3lyp" in xc_l)
        and any(tok in basis_l for tok in ("aug-cc-", "aug_cc_", "pcseg-", "pcseg_"))
    )

    max_l = int(task_spec.get("max_l") or 0)
    eff_sparse_nao = int(p.get("sparse_rij_nao_threshold", 1500.0))
    eff_sparse_p6 = 0.41
    is_proactive_sparse_grad = bool(
        prefers_fp32_mixed and (nao >= eff_sparse_nao) and (active_frac < eff_sparse_p6) and (max_l <= 3)
    )

    if pred_gb <= budget_gb and (not is_rsh_strong_diffuse) and (not is_proactive_sparse_grad):
        return GradRoutePlan(
            task_id=task_id,
            grad_route="IN_MEMORY_DF_GRAD",
            scf_channel="IN_MEMORY_DF_UKS" if is_open else "IN_MEMORY_DF_RKS",
            grad_jk_channel="IN_MEMORY_DF_JK",
            enable_sparse_mixed_xc=use_mixed_xc,
            enable_ozaki_ii=bool(hw_profile.enable_ozaki_ii),
            predicted_vram_gb=pred_gb,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale=(
                f"Two-phase max(SCF={pred_scf_gb:.2f} GB, Grad={pred_grad_gb:.2f} GB) = {pred_gb:.2f} GB "
                f"<= budget {budget_gb:.2f} GB; variationally bound to In-Memory DF-JK + SparseMixedXCGradContext."
            ),
            predicted_scf_vram_gb=pred_scf_gb,
            predicted_grad_vram_gb=pred_grad_gb,
        )

    # 4. Over VRAM budget with g-shells (max_l >= 4) or crash-prone RSH diffuse basis:
    #    Protect against 4-center g-shell JIT explosion via ChunkedStreamingDF.
    if max_l >= 4 or is_rsh_strong_diffuse:
        return GradRoutePlan(
            task_id=task_id,
            grad_route="CHUNKED_STREAMING_DF_GRAD",
            scf_channel="CHUNKED_STREAMING_DF",
            grad_jk_channel="STREAMING_DF_JK",
            enable_sparse_mixed_xc=use_mixed_xc,
            enable_ozaki_ii=bool(hw_profile.enable_ozaki_ii),
            predicted_vram_gb=pred_gb,
            vram_budget_gb=budget_gb,
            active_pair_fraction=active_frac,
            geometric_sparsity=sparsity,
            rationale=(
                f"Extreme basis ({extreme_reason}) over budget or RSH-diffuse; "
                f"routed to ChunkedStreamingDF + streaming DF gradient."
            ),
            predicted_scf_vram_gb=pred_scf_gb,
            predicted_grad_vram_gb=pred_grad_gb,
        )

    # 5. Over VRAM budget OR large 3D-sparse standard basis (max_l <= 3):
    #    Bind SCF and Nuclear Gradient to low-VRAM O(N^3) RIJ-MixedK Hamiltonian!
    grad_why = (
        f"Two-phase max(SCF={pred_scf_gb:.2f} GB, Grad={pred_grad_gb:.2f} GB) = {pred_gb:.2f} GB > budget {budget_gb:.2f} GB"
        if pred_gb > budget_gb
        else f"Proactive 3D-sparse gradient acceleration (N_AO={nao} >= {eff_sparse_nao}, active_pair_frac={active_frac:.3f} < {eff_sparse_p6:.2f})"
    )
    return GradRoutePlan(
        task_id=task_id,
        grad_route="RIJ_MIXEDK_GRAD",
        scf_channel="UKS_RIJ_MIXEDK" if is_open else "RKS_RIJ_MIXEDK",
        grad_jk_channel="SYNTHESIZED_DFJ_DIRECTK",
        enable_sparse_mixed_xc=use_mixed_xc,
        enable_ozaki_ii=bool(hw_profile.enable_ozaki_ii),
        predicted_vram_gb=pred_gb,
        vram_budget_gb=budget_gb,
        active_pair_fraction=active_frac,
        geometric_sparsity=sparsity,
        rationale=f"{grad_why}; variationally bound to RIJ-MixedK SCF + Synthesized DF-J / 4c-Direct-K gradient.",
        predicted_scf_vram_gb=pred_scf_gb,
        predicted_grad_vram_gb=pred_grad_gb,
    )


class SparseMixedXCGradContext:
    """Hardware-aware FP32-SGEMM -> FP64-accumulate accelerator for sparse XC/MGGA-tau gradients.

    Hooks ``gpu4pyscf.grad.rks._d1_dot_`` (which is shared by ``grad.rks``,
    ``df.grad.rks``, ``grad.uks``, ``df.grad.uks``, and ``get_nlc_exc`` VV10
    grid derivative loops in GPU4PySCF 1.9.3), preserving 100% of ``sorted_mol``
    + ``non0tab`` shell sparsity, ``eval_ao``, ``eval_xc_eff``, and FP64 density
    contraction while executing large dense ``(3*M, K) @ (K, N)`` matrix products
    in IEEE-754 FP32 SGEMM with exact FP64 accumulation into ``out``. Small sparse
    tiles below ``min_flop_elements`` bypass casting overhead directly to native
    compiled ``_d1_dot_``.
    """

    def __init__(self, enabled: bool = True, min_flop_elements: int = 131072) -> None:
        self.enabled = bool(enabled)
        self.min_flop_elements = int(min_flop_elements)
        self._patches: List[Tuple[Any, str, Any]] = []
        self.call_count: int = 0
        self.bypassed_small_calls: int = 0

    def __enter__(self) -> "SparseMixedXCGradContext":
        if not self.enabled:
            return self
        import importlib

        try:
            import cupy as cp
        except Exception:
            return self

        for mod_name in (
            "gpu4pyscf.grad.rks",
            "gpu4pyscf.df.grad.rks",
            "gpu4pyscf.grad.uks",
            "gpu4pyscf.df.grad.uks",
        ):
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            orig_fn = getattr(mod, "_d1_dot_", None)
            if orig_fn is None or getattr(orig_fn, "_sparse_mixed_xc_fp32", False):
                continue

            ctx = self
            min_work = self.min_flop_elements

            def _make_fast_d1_dot(fallback_fn: Any) -> Any:
                def _d1_dot_fp32_to_fp64(
                    ao1: Any,
                    ao2: Any,
                    alpha: float = 1.0,
                    beta: float = 0.0,
                    transpose: bool = False,
                    out: Any = None,
                ) -> Any:
                    a = cp.asarray(ao1)
                    b = cp.asarray(ao2)
                    if (
                        a.ndim == 3
                        and b.ndim == 2
                        and a.shape[2] == b.shape[0]
                        and not cp.iscomplexobj(a)
                        and not cp.iscomplexobj(b)
                    ):
                        c0, m, k = a.shape
                        n = b.shape[1]
                        if (m * k * n) < min_work:
                            ctx.bypassed_small_calls += 1
                            return fallback_fn(
                                ao1, ao2, alpha=alpha, beta=beta, transpose=transpose, out=out
                            )
                        ctx.call_count += 1
                        a32 = cp.ascontiguousarray(a, dtype=cp.float32).reshape(c0 * m, k)
                        b32 = cp.ascontiguousarray(b, dtype=cp.float32)
                        prod32 = (a32 @ b32).reshape(c0, m, n)
                        if transpose:
                            prod32 = prod32.transpose(0, 2, 1)
                            target_shape = (c0, n, m)
                        else:
                            target_shape = (c0, m, n)
                        if alpha != 1.0:
                            prod32 = prod32 * np.float32(alpha)

                        if out is None:
                            return prod32.astype(cp.float64)

                        if isinstance(out, cp.ndarray) and out.dtype == cp.float64:
                            req_elems = c0 * target_shape[1] * target_shape[2]
                            if out.shape == target_shape and out.flags.c_contiguous:
                                out_view = out
                            elif out.size >= req_elems and out.flags.c_contiguous:
                                out_view = out.ravel()[:req_elems].reshape(target_shape)
                            else:
                                return fallback_fn(
                                    ao1, ao2, alpha=alpha, beta=beta, transpose=transpose, out=out
                                )
                            if beta == 0.0:
                                out_view[:] = prod32
                            elif beta == 1.0:
                                out_view += prod32
                            else:
                                out_view *= float(beta)
                                out_view += prod32
                            return out_view

                    return fallback_fn(
                        ao1, ao2, alpha=alpha, beta=beta, transpose=transpose, out=out
                    )

                _d1_dot_fp32_to_fp64._sparse_mixed_xc_fp32 = True  # type: ignore[attr-defined]
                return _d1_dot_fp32_to_fp64

            setattr(mod, "_d1_dot_", _make_fast_d1_dot(orig_fn))
            self._patches.append((mod, "_d1_dot_", orig_fn))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        for mod, attr, orig in reversed(self._patches):
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass
        self._patches.clear()
        return False


def _sync_if_gpu(is_gpu: bool) -> None:
    if is_gpu:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def _used_vram_gb_if_gpu(is_gpu: bool, base_used_b: int = 0) -> float:
    if not is_gpu:
        return 0.0
    import cupy as cp

    free_b, total_b = cp.cuda.runtime.memGetInfo()
    used_delta = max(0, (total_b - free_b) - base_used_b)
    pool_b = cp.get_default_memory_pool().total_bytes()
    return max(used_delta, pool_b) / (1024.0 ** 3)


def compute_synthesized_rij_mixedk_grad(
    mf: Any,
    k_grad_tol: float = 1e-10,
    enable_sparse_mixed_xc: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute variational RIJ-MixedK analytic nuclear gradient on GPU4PySCF or CPU PySCF.

    Synthesizes:
      - Streaming O(N^3) DF-RI-J Coulomb derivative (including auxiliary Pulay
        basis response ``auxbasis_response=True``) with zero ``j3c_oo`` / ``_cderi`` VRAM;
      - Screened 4-center Direct-K exchange derivative (``direct_scf_tol=k_grad_tol``),
        evaluating RSH functionals via the fast attenuated short-range ``omega < 0``
        decomposition ``alpha * K(0) + (hyb - alpha) * K(-|omega|)``;
      - ``SparseMixedXCGradContext`` for XC / MGGA-tau / VV10 grid contractions;
      - Full native 1e, ``def2-ecp``, Pulay overlap ``-Tr(W S^[x])``, dispersion,
        and implicit solvent (``WithSolventGrad`` SMD/PCM) nuclear derivatives.
    """
    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__
    mol = mf.mol
    ni = getattr(mf, "_numint", None)
    is_pure_hf = ni is None
    is_hybrid = True if is_pure_hf else bool(ni.libxc.is_hybrid_xc(mf.xc))
    omega, alpha, hyb = (
        (0.0, 1.0, 1.0)
        if is_pure_hf
        else ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    )

    timings: Dict[str, Any] = {
        "t_grad_total_s": 0.0,
        "t_grad_j_s": 0.0,
        "t_grad_k_s": 0.0,
        "t_grad_vxc_s": 0.0,
        "t_grad_nlc_s": 0.0,
        "t_grad_solv_s": 0.0,
        "t_grad_1e_s": 0.0,
        "d1_dot_fp32_calls": 0,
    }

    if not is_gpu:
        # CPU PySCF reference fallback for testing without a GPU:
        # Combines exact DF-J nuclear gradient (with auxbasis_response) + exact 4c-Direct-K
        # nuclear gradient + exact XC/1e/solvent nuclear gradient.
        t_all0 = time.perf_counter()
        from pyscf import dft as cpu_dft
        from pyscf import scf as cpu_scf
        from pyscf.df.grad import rhf as cpu_df_rhf_grad
        from pyscf.grad import rhf as cpu_rhf_grad

        is_open = int(mol.spin) != 0
        if is_pure_hf:
            mf_dir: Any = cpu_scf.UHF(mol) if is_open else cpu_scf.RHF(mol)
        else:
            mf_dir = cpu_dft.UKS(mol, xc=mf.xc) if is_open else cpu_dft.RKS(mol, xc=mf.xc)
            mf_dir.grids = mf.grids
            if hasattr(mf, "nlcgrids"):
                mf_dir.nlcgrids = mf.nlcgrids
        mf_dir.mo_coeff = mf.mo_coeff
        mf_dir.mo_energy = mf.mo_energy
        mf_dir.mo_occ = mf.mo_occ
        mf_dir.e_tot = mf.e_tot
        mf_dir.direct_scf_tol = float(k_grad_tol)
        g_dir = mf_dir.nuc_grad_method()

        dm0 = np.asarray(mf.make_rdm1(), dtype=np.float64)
        dm_tot = (dm0[0] + dm0[1]) if dm0.ndim == 3 else dm0
        aoslices = mol.aoslice_by_atom()

        def _contract_vj_grad_per_atom(vj_3x_nao: np.ndarray) -> np.ndarray:
            de_j = np.zeros((mol.natm, 3), dtype=np.float64)
            for ia in range(mol.natm):
                p0, p1 = aoslices[ia, 2:]
                de_j[ia] = np.einsum("xij,ij->x", vj_3x_nao[:, p0:p1], dm_tot[p0:p1]) * 2.0
            return de_j

        mf_j_df = cpu_dft.RKS(mol, xc="pbe").density_fit(auxbasis=mf.with_df.auxbasis)
        mf_j_df.with_df = mf.with_df
        g_j_df_obj = cpu_df_rhf_grad.Gradients(mf_j_df)
        g_j_df_obj.auxbasis_response = True
        tj0 = time.perf_counter()
        vj_df = g_j_df_obj.get_j(mol, dm_tot)
        de_j_df = _contract_vj_grad_per_atom(np.asarray(vj_df, dtype=np.float64))
        if getattr(vj_df, "aux", None) is not None:
            aux_arr = np.asarray(vj_df.aux, dtype=np.float64)
            de_j_df += aux_arr.sum((0, 1)) if aux_arr.ndim == 4 else aux_arr
        timings["t_grad_j_s"] = round(time.perf_counter() - tj0, 6)

        g_j_4c_obj = cpu_rhf_grad.Gradients(cpu_dft.RKS(mol, xc="pbe"))
        vj_4c = np.asarray(g_j_4c_obj.get_j(mol, dm_tot), dtype=np.float64)
        de_j_4c = _contract_vj_grad_per_atom(vj_4c)

        tk0 = time.perf_counter()
        de_solute_dir = np.asarray(g_dir.kernel(), dtype=np.float64)
        timings["t_grad_k_s"] = round(time.perf_counter() - tk0, 6)

        de_total = de_solute_dir + (de_j_df - de_j_4c)
        if getattr(mf, "with_solvent", None) is not None:
            ts0 = time.perf_counter()
            de_solv = np.asarray(mf.with_solvent.grad(dm_tot), dtype=np.float64)
            if hasattr(mf.with_solvent, "get_cds"):
                from pyscf.solvent.grad import smd as cpu_smd_grad

                if hasattr(cpu_smd_grad, "get_cds"):
                    de_solv = de_solv + np.asarray(cpu_smd_grad.get_cds(mf.with_solvent), dtype=np.float64)
            de_total = de_total + de_solv
            timings["t_grad_solv_s"] = round(time.perf_counter() - ts0, 6)

        timings["t_grad_total_s"] = round(time.perf_counter() - t_all0, 6)
        return de_total, timings

    # --- GPU4PySCF 1.9.3 Native Synthesized Execution ---
    import cupy as cp
    from gpu4pyscf.df.grad import rhf as gpu_df_rhf_grad
    from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
    from gpu4pyscf.grad import rhf as gpu_rhf_grad
    from gpu4pyscf.grad import rks as gpu_rks_grad
    from gpu4pyscf.grad import uks as gpu_uks_grad
    from gpu4pyscf.gto.mole import SortedMole
    from gpu4pyscf.lib.cupy_helper import tag_array as gpu_tag_array
    from gpu4pyscf.scf.jk import _VHFOpt

    if getattr(mf, "with_df", None) is None:
        raise ValueError("Synthesized RIJ-MixedK gradient requires mf.with_df for streaming RI-J.")

    # Release any SCF 3-center cache immediately before building gradient objects
    mf.with_df.reset()
    cp.get_default_memory_pool().free_all_blocks()

    g_obj = mf.nuc_grad_method()
    g_obj.auxbasis_response = True
    is_open = int(mol.spin) != 0

    vhfopt_cache: Dict[float, Any] = {}

    def _get_vhfopt(om_val: float) -> Any:
        key = float(om_val)
        if key not in vhfopt_cache:
            if abs(key) < 1e-12:
                vhfopt_cache[key] = _VHFOpt(mol, float(k_grad_tol)).build()
            else:
                with mol.with_range_coulomb(key):
                    vhfopt_cache[key] = _VHFOpt(mol, float(k_grad_tol)).build()
        return vhfopt_cache[key]

    def _synthesized_energy_ee(self_g: Any, mol_in: Any = None, dm_in: Any = None, verbose: Any = None) -> np.ndarray:
        if mol_in is None:
            mol_in = self_g.mol
        base_mf = self_g.base
        if dm_in is None:
            dm_in = base_mf.make_rdm1()
        if not hasattr(dm_in, "mo_coeff"):
            dm_in = gpu_tag_array(dm_in, mo_coeff=base_mf.mo_coeff)
        if not hasattr(dm_in, "mo_occ"):
            dm_in = gpu_tag_array(dm_in, mo_occ=base_mf.mo_occ)

        if is_pure_hf:
            exc1: Any = np.zeros((mol_in.natm, 3), dtype=np.float64)
        else:
            grids = self_g.grids if self_g.grids is not None else base_mf.grids
            if grids.coords is None:
                grids.build(sort_grids=True)

            # 1. Semilocal XC nuclear gradient (accelerated by SparseMixedXCGradContext if enabled)
            _sync_if_gpu(True)
            tv0 = time.perf_counter()
            if is_open:
                if self_g.grid_response:
                    exc_g, exc1 = gpu_uks_grad.get_exc_full_response(ni, mol_in, grids, base_mf.xc, dm_in, verbose=verbose)
                    exc1 = exc1 * 2 + exc_g
                else:
                    _, exc1 = gpu_uks_grad.get_exc(ni, mol_in, grids, base_mf.xc, dm_in, verbose=verbose)
                    exc1 = exc1 * 2
            else:
                if self_g.grid_response:
                    exc_g, exc1 = gpu_rks_grad.get_exc_full_response(ni, mol_in, grids, base_mf.xc, dm_in, verbose=verbose)
                    exc1 = exc1 * 2 + exc_g
                else:
                    _, exc1 = gpu_rks_grad.get_exc(ni, mol_in, grids, base_mf.xc, dm_in, verbose=verbose)
                    exc1 = exc1 * 2
            _sync_if_gpu(True)
            timings["t_grad_vxc_s"] += time.perf_counter() - tv0

            # 2. Non-local VV10 correlation nuclear gradient (if present)
            if base_mf.do_nlc():
                _sync_if_gpu(True)
                tn0 = time.perf_counter()
                enlc1_per_atom, enlc1_grid = gpu_rks_grad._get_denlc(self_g, mol_in, dm_in)
                exc1 = exc1 + enlc1_per_atom * 2
                if self_g.grid_response:
                    exc1 = exc1 + enlc1_grid
                _sync_if_gpu(True)
                timings["t_grad_nlc_s"] += time.perf_counter() - tn0

        # 3. Streaming O(N^3) DF-RI-J Coulomb nuclear gradient (with auxbasis_response)
        _sync_if_gpu(True)
        tj0 = time.perf_counter()
        df_mol = base_mf.with_df.mol
        auxmol = getattr(base_mf.with_df, "auxmol", None)
        if auxmol is None:
            from pyscf import df as pyscf_df

            auxmol = pyscf_df.addons.make_auxmol(df_mol, base_mf.with_df.auxbasis)
            base_mf.with_df.auxmol = auxmol
        base_mf.with_df.reset()
        sorted_mol = SortedMole.from_mol(df_mol, decontract=True)
        int3c2e_opt = Int3c2eOpt(sorted_mol, auxmol).build()
        dm_tot = (dm_in[0] + dm_in[1]) if is_open else dm_in
        ej_df = gpu_df_rhf_grad._j_energy_per_atom(
            int3c2e_opt,
            dm_tot,
            hermi=1,
            auxbasis_response=bool(getattr(self_g, "auxbasis_response", True)),
            verbose=verbose,
        )
        exc1 = exc1 + ej_df
        del int3c2e_opt, sorted_mol
        cp.get_default_memory_pool().free_all_blocks()
        _sync_if_gpu(True)
        timings["t_grad_j_s"] += time.perf_counter() - tj0

        # 4. Screened 4-center Direct-K exchange nuclear gradient (n_dm=1 RKS or n_dm=2 UKS)
        #    Uses GPU4PySCF direct-grad short-range omega = -|omega| decomposition on RSH!
        if is_hybrid:
            _sync_if_gpu(True)
            tk0 = time.perf_counter()
            k_fac_0 = 0.0
            if omega == 0:
                k_fac_0 = float(hyb)
            elif alpha == 0:
                k_fac_0 = 0.0
            else:
                k_fac_0 = float(alpha)

            if abs(k_fac_0) > 1e-12:
                vhf0 = _get_vhfopt(0.0)
                ek_0 = gpu_rhf_grad._jk_energy_per_atom(
                    vhf0,
                    dm_in,
                    j_factor=0.0,
                    k_factor=k_fac_0,
                    verbose=verbose,
                )
                exc1 = exc1 + ek_0

            if omega != 0:
                om_sr = -abs(float(omega))
                if alpha == 0:
                    k_fac_sr = float(hyb)
                elif hyb == 0:
                    k_fac_sr = -float(alpha)
                else:
                    k_fac_sr = float(hyb - alpha)
                if abs(k_fac_sr) > 1e-12:
                    vhf_sr = _get_vhfopt(om_sr)
                    ek_sr = gpu_rhf_grad._jk_energy_per_atom(
                        vhf_sr,
                        dm_in,
                        j_factor=0.0,
                        k_factor=k_fac_sr,
                        omega=om_sr,
                        verbose=verbose,
                    )
                    exc1 = exc1 + ek_sr

            vhfopt_cache.clear()
            cp.get_default_memory_pool().free_all_blocks()
            _sync_if_gpu(True)
            timings["t_grad_k_s"] += time.perf_counter() - tk0

        return exc1

    # Bind _synthesized_energy_ee onto g_obj (works seamlessly whether g_obj is
    # vacuum Gradients or WithSolventGrad wrapping vacuum Gradients via super().kernel()!).
    g_obj.energy_ee = MethodType(_synthesized_energy_ee, g_obj)

    _sync_if_gpu(True)
    t_all0 = time.perf_counter()
    with SparseMixedXCGradContext(enabled=enable_sparse_mixed_xc) as sp_ctx:
        forces_raw = g_obj.kernel()
    _sync_if_gpu(True)
    t_total = time.perf_counter() - t_all0

    forces_np = (
        np.asarray(forces_raw.get(), dtype=np.float64)
        if hasattr(forces_raw, "get")
        else np.asarray(forces_raw, dtype=np.float64)
    )
    if getattr(g_obj, "de_solvent", None) is not None:
        # Record solvent marker
        timings["has_solvent_grad"] = True

    timings["d1_dot_fp32_calls"] = int(sp_ctx.call_count)
    timings["t_grad_total_s"] = round(t_total, 6)
    timings["t_grad_j_s"] = round(timings["t_grad_j_s"], 6)
    timings["t_grad_k_s"] = round(timings["t_grad_k_s"], 6)
    timings["t_grad_vxc_s"] = round(timings["t_grad_vxc_s"], 6)
    timings["t_grad_nlc_s"] = round(timings["t_grad_nlc_s"], 6)
    timings["t_grad_1e_s"] = round(
        max(
            0.0,
            t_total
            - (
                timings["t_grad_j_s"]
                + timings["t_grad_k_s"]
                + timings["t_grad_vxc_s"]
                + timings["t_grad_nlc_s"]
            ),
        ),
        6,
    )
    return forces_np, timings


def _run_native_or_df_grad_with_timing(
    mf: Any,
    enable_sparse_mixed_xc: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run stock DF or Direct nuclear gradient wrapped with SparseMixedXCGradContext and sub-timers."""
    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__
    timings: Dict[str, Any] = {
        "t_grad_total_s": 0.0,
        "t_grad_j_s": 0.0,
        "t_grad_k_s": 0.0,
        "t_grad_vxc_s": 0.0,
        "t_grad_nlc_s": 0.0,
        "t_grad_solv_s": 0.0,
        "t_grad_1e_s": 0.0,
        "d1_dot_fp32_calls": 0,
    }

    g_obj = mf.nuc_grad_method()
    if hasattr(g_obj, "auxbasis_response"):
        g_obj.auxbasis_response = True

    if is_gpu and hasattr(g_obj, "jk_energy_per_atom"):
        orig_jk_epa = g_obj.jk_energy_per_atom

        def _timed_jk_epa(self_g: Any, *args: Any, **kwargs: Any) -> Any:
            _sync_if_gpu(True)
            t0 = time.perf_counter()
            out = orig_jk_epa(*args, **kwargs)
            _sync_if_gpu(True)
            dt = time.perf_counter() - t0
            k_fac = kwargs.get("k_factor", args[2] if len(args) > 2 else 1.0)
            j_fac = kwargs.get("j_factor", args[1] if len(args) > 1 else 1.0)
            if float(k_fac or 0.0) == 0.0:
                timings["t_grad_j_s"] += dt
            elif float(j_fac or 0.0) == 0.0:
                timings["t_grad_k_s"] += dt
            else:
                timings["t_grad_k_s"] += dt
            return out

        g_obj.jk_energy_per_atom = MethodType(_timed_jk_epa, g_obj)

    _sync_if_gpu(is_gpu)
    t_all0 = time.perf_counter()
    with SparseMixedXCGradContext(enabled=enable_sparse_mixed_xc and is_gpu) as sp_ctx:
        forces_raw = g_obj.kernel()
    _sync_if_gpu(is_gpu)
    t_total = time.perf_counter() - t_all0

    forces_np = (
        np.asarray(forces_raw.get(), dtype=np.float64)
        if hasattr(forces_raw, "get")
        else np.asarray(forces_raw, dtype=np.float64)
    )
    timings["d1_dot_fp32_calls"] = int(sp_ctx.call_count)
    timings["t_grad_total_s"] = round(t_total, 6)
    timings["t_grad_j_s"] = round(timings["t_grad_j_s"], 6)
    timings["t_grad_k_s"] = round(timings["t_grad_k_s"], 6)
    return forces_np, timings


def resolve_ecp_for_xyz(ecp_flag: str, basis: str, xyz_text: str) -> Any:
    """Resolve PySCF ECP dictionary for heavy Z > 36 elements from XYZ text."""
    if not ecp_flag:
        return None
    low = str(ecp_flag).strip().lower()
    if low in ("", "none", "false", "0"):
        return None
    # Header-aware: the comment line after the atom-count line may be empty, so the header is
    # located on the raw lines and blank lines are dropped only from the atom block.
    raw_lines = xyz_text.splitlines()
    first = next((i for i, ln in enumerate(raw_lines) if ln.strip()), None)
    if first is None:
        return None
    natoms = int(raw_lines[first].split()[0])
    atom_lines = [ln.strip() for ln in raw_lines[first + 2 :] if ln.strip()][:natoms]
    if not atom_lines:
        return None
    elems = {ln.split()[0].capitalize() for ln in atom_lines if ln.split()}
    heavy = sorted(elems & HEAVY_ECP_ELEMENTS)
    if not heavy:
        return None
    ecp_name = basis.lower() if basis.lower() in ("def2-svp", "def2-tzvp", "def2-tzvpp", "def2-qzvp") else "def2-tzvp"
    return {sym: ecp_name for sym in heavy}


def _run_annealed_joltqc_direct_rks_scf(
    mf: Any,
    coarse_cutoff_fp64: float = 1e-6,
    final_polish_cutoff_fp64: float = 1e-10,
    jk_cutoff_fp32: float = 1e-12,
    max_inc_dm_thresh: float = 0.25,
    max_incremental_steps: int = 12,
    enable_rescue: bool = False,
    task_spec: Optional[Dict[str, Any]] = None,
    return_control: bool = False,
) -> Tuple[Any, ...]:
    """Run closed-shell 4-center Direct-RKS with JoltQC 4-stage cutoff annealing + full Fock flush.

    Preserves native GPU4PySCF ``nr_rks`` / ``nr_nlc_vxc`` grids untouched (preventing
    downstream nuclear gradient grid incompatibilities) while annealing JoltQC
    ``generate_jk_kernel`` & ``generate_get_k`` from ``1e-6 -> target -> polish -> 1e-10``
    with guaranteed non-incremental full Fock flushes at every cutoff transition.

    The SCF iterations run under ``scf_convergence_controller.ScfController`` with
    the annealer handed over, so the optional rescue ladder keeps the annealed JoltQC Fock
    builder. Returns ``(e_tot, converged, cycles, k_backend, error)`` and appends the
    ``ScfControlResult`` when ``return_control`` is set.
    """
    mol = mf.mol
    nao = int(mol.nao_nr())
    ni = getattr(mf, "_numint", None)
    is_pure_hf = ni is None
    is_hybrid = True if is_pure_hf else bool(ni.libxc.is_hybrid_xc(mf.xc))

    try:
        import cupy as cp
        from gpu4pyscf.dft import rks as gpu_rks
        from gpu4pyscf.lib.cupy_helper import tag_array as gpu_tag_array
        from jqc.constants import TILE
        from jqc.pyscf import jk as jqc_jk
        from jqc.pyscf.basis import BasisLayout

        basis_layout = BasisLayout.from_mol(mol, alignment=TILE)
        test_jk = jqc_jk.generate_jk_kernel(
            basis_layout,
            cutoff_fp32=jk_cutoff_fp32,
            cutoff_fp64=coarse_cutoff_fp64,
        )
        test_k = (
            jqc_jk.generate_get_k(
                basis_layout,
                cutoff_fp32=jk_cutoff_fp32,
                cutoff_fp64=coarse_cutoff_fp64,
            )
            if is_hybrid
            else None
        )
    except Exception as exc:
        # Clean fallback to native GPU4PySCF 4-center Direct-RKS/RHF under the unified controller
        fb_ctl = run_controlled_scf(mf, enable_rescue=bool(enable_rescue), task_spec=task_spec, route_tag="DIRECT_SCF")
        fb_out = (
            float(fb_ctl.e_tot_ha),
            bool(fb_ctl.converged),
            int(fb_ctl.n_cycles),
            "direct_4c_scf",
            f"{type(exc).__name__}: {exc}",
        )
        return fb_out + (fb_ctl,) if return_control else fb_out

    jk_inc_tight = jqc_jk.generate_jk_kernel(
        basis_layout,
        cutoff_fp32=1e-14,
        cutoff_fp64=1e-13,
    )
    k_inc_tight = (
        jqc_jk.generate_get_k(
            basis_layout,
            cutoff_fp32=1e-14,
            cutoff_fp64=1e-13,
        )
        if is_hybrid
        else None
    )

    state: Dict[str, Any] = {
        "jk_fn": test_jk,
        "k_fn": test_k,
        "inc_steps": 0,
    }

    eff_final_fp64 = min(float(final_polish_cutoff_fp64), 1e-12) if nao >= 1200 else float(final_polish_cutoff_fp64)

    def _rebind_direct_cutoff(new_cutoff: float) -> None:
        eff_fp32 = min(float(jk_cutoff_fp32), 1e-13) if (nao >= 1200 and new_cutoff <= 1e-9) else float(jk_cutoff_fp32)
        state["jk_fn"] = jqc_jk.generate_jk_kernel(
            basis_layout,
            cutoff_fp32=eff_fp32,
            cutoff_fp64=new_cutoff,
        )
        if is_hybrid:
            state["k_fn"] = jqc_jk.generate_get_k(
                basis_layout,
                cutoff_fp32=eff_fp32,
                cutoff_fp64=new_cutoff,
            )

    eff_target = compute_rks_target_cutoff_fp64(nao)
    eff_polish = min(eff_target * 0.1, 1e-9)
    annealer = UKSAnnealingController(
        rebind_fn=_rebind_direct_cutoff,
        coarse_cutoff=coarse_cutoff_fp64,
        target_cutoff=eff_target,
        polish_cutoff=eff_polish,
        final_polish_cutoff=eff_final_fp64,
        enable_annealing=True,
        verbose=False,
    )
    annealer.initial_setup()

    def _get_veff_direct_annealed(
        ks: Any,
        mol_in: Any = None,
        dm: Any = None,
        dm_last: Any = 0,
        vhf_last: Any = 0,
        hermi: int = 1,
    ) -> Any:
        if mol_in is None:
            mol_in = ks.mol
        if dm is None:
            dm = ks.make_rdm1()
        dm_arr = cp.ascontiguousarray(cp.asarray(dm))
        if not is_pure_hf and ks.grids.coords is None:
            gpu_rks.initialize_grids(ks, mol_in, dm_arr)

        if hermi == 2 or is_pure_hf:
            exc, vxc = 0.0, 0.0
        else:
            _, exc, vxc = ni.nr_rks(mol_in, ks.grids, ks.xc, dm_arr)
            if ks.do_nlc():
                xc_nlc = ks.xc if ni.libxc.is_nlc(ks.xc) else ks.nlc
                _, enlc, vnlc = ni.nr_nlc_vxc(mol_in, ks.nlcgrids, xc_nlc, dm_arr)
                exc = float(exc) + float(enlc)
                vxc = vxc + vnlc
            if nao >= 5500:
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

        force_flush = annealer.consume_flush_flag()
        use_inc = False
        max_diff = 1.0
        dm_jk = dm_arr
        if (
            (not force_flush)
            and getattr(ks, "_eri", None) is None
            and getattr(ks, "direct_scf", True)
            and getattr(vhf_last, "vj", None) is not None
            and dm_last is not None
            and not isinstance(dm_last, (int, float))
            and hermi == 1
            and dm_arr.ndim == 2
        ):
            dm_diff = cp.ascontiguousarray(dm_arr - cp.asarray(dm_last))
            max_diff_raw = cp.max(cp.abs(dm_diff))
            max_diff = float(max_diff_raw.get()) if hasattr(max_diff_raw, "get") else float(max_diff_raw)
            if max_diff <= max_inc_dm_thresh and state["inc_steps"] < max_incremental_steps:
                use_inc = True
                dm_jk = dm_diff
                state["inc_steps"] += 1

        if not use_inc:
            state["inc_steps"] = 0

        # When |dm_diff| < 1e-2 on incremental steps, prevent q_ij * |dm_diff| * q_kl from
        # dropping 1e-9 Ha long-range 4c Coulomb J tiles below 1e-12 (~1e-7 Ha jitter on >=2,000 AO).
        use_tight_inc = bool(use_inc and max_diff < 1e-2)
        active_jk_fn = jk_inc_tight if use_tight_inc else state["jk_fn"]
        active_k_fn = k_inc_tight if use_tight_inc else state["k_fn"]

        if not is_hybrid:
            vj = active_jk_fn(mol_in, dm_jk, hermi=hermi, with_j=True, with_k=False)[0]
            vk = None
            if use_inc:
                vj = vj + vhf_last.vj
            vxc = vj if is_pure_hf else (vxc + vj)
        else:
            omega, alpha, hyb = (
                (0.0, 1.0, 1.0)
                if is_pure_hf
                else ni.rsh_and_hybrid_coeff(ks.xc, spin=mol_in.spin)
            )
            vj, vk = active_jk_fn(mol_in, dm_jk, hermi=hermi)
            vk = vk * float(hyb)
            if abs(float(omega)) > 1e-10 and abs(float(alpha) - float(hyb)) > 1e-12 and active_k_fn is not None:
                vklr = active_k_fn(mol_in, dm_jk, hermi=hermi, omega=float(omega))
                vk = vk + vklr * float(alpha - hyb)
            if use_inc and getattr(vhf_last, "vk", None) is not None:
                vj = vj + vhf_last.vj
                vk = vk + vhf_last.vk
            vxc = (vj - 0.5 * vk) if is_pure_hf else (vxc + vj - 0.5 * vk)
            if dm_arr.ndim == 2:
                ek_raw = cp.einsum("ij,ji->", dm_arr, vk).real
                ek_val = float(ek_raw.get()) if hasattr(ek_raw, "get") else float(ek_raw)
                exc = float(exc) - ek_val * 0.25

        if dm_arr.ndim == 2:
            ej_raw = cp.einsum("ij,ji->", dm_arr, vj).real
            ecoul = (float(ej_raw.get()) if hasattr(ej_raw, "get") else float(ej_raw)) * 0.5
        else:
            ecoul = None
        return gpu_tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)

    orig_get_veff = mf.get_veff
    orig_cb = getattr(mf, "callback", None)
    cycle_box = {"n": 0}

    def _direct_cb(envs: Dict[str, Any]) -> None:
        cycle_box["n"] += 1
        annealer.on_scf_cycle(envs)
        if nao >= 5500:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        if callable(orig_cb):
            orig_cb(envs)

    mf.get_veff = MethodType(_get_veff_direct_annealed, mf)
    mf.callback = _direct_cb
    try:
        ctl_res = ScfController(
            mf,
            profile_from_mf(mf, task_spec=task_spec, route_tag="ANNEALED_DIRECT_SCF"),
            annealer=annealer,
        ).solve(enable_rescue=bool(enable_rescue))
    finally:
        mf.get_veff = orig_get_veff
        mf.callback = orig_cb

    n_cyc = int(ctl_res.n_cycles) or int(cycle_box["n"])
    out = (float(ctl_res.e_tot_ha), bool(ctl_res.converged), n_cyc, "joltqc_direct_4c_annealed", None)
    return out + (ctl_res,) if return_control else out


def run_adaptive_scf_and_gradient(
    mol: Any,
    task_spec: Dict[str, Any],
    hw_profile: HardwareProfile,
    k_grad_tol: float = 1e-10,
    force_route: Optional[str] = None,
    use_gpu: bool = True,
    allow_oom_fallback: bool = True,
) -> MixedGradSolveResult:
    """End-to-end adaptive SCF + variational analytic nuclear gradient execution.

    Includes automatic clean-VRAM fallback recovery: if an ``IN_MEMORY_DF_GRAD``
    task encounters an unexpected runtime CUDA/Host OOM (e.g., memory pool
    fragmentation near the 24 GB ceiling), all 3-center DF tensors and CuPy
    memory pools are immediately purged and the task seamlessly re-executes on
    ``RIJ_MIXEDK_GRAD`` (or ``CHUNKED_STREAMING_DF_GRAD`` when ``max_l >= 4``),
    guaranteeing zero unhandled OOM task failures.
    """
    from pyscf import df as pyscf_df
    from pyscf import dft as pyscf_dft

    plan = select_grad_route(
        task_spec=task_spec,
        hw_profile=hw_profile,
        force_route=force_route,
    )

    xc_code = str(task_spec.get("xc", "b3lyp")).lower().replace("_", "-")
    spin = int(task_spec.get("spin", getattr(mol, "spin", 0)) or 0)
    is_open = spin != 0
    solv = str(task_spec.get("solvent", "none") or "none").lower().strip()
    grids_level = int(task_spec.get("grids_level", 3))
    conv_tol = float(task_spec.get("conv_tol", 1e-9))
    max_cycle = int(task_spec.get("max_cycle", 100))

    has_gpu_pkg = False
    base_used_b = 0
    if use_gpu:
        try:
            import cupy as cp
            import gpu4pyscf  # noqa: F401

            has_gpu_pkg = True
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            cp.cuda.Stream.null.synchronize()
            fb0, tb0 = cp.cuda.runtime.memGetInfo()
            base_used_b = tb0 - fb0
        except Exception:
            has_gpu_pkg = False

    from pyscf import scf as pyscf_scf
    from .rks_rij_mixedk import configure_large_ao_diis_offload

    if xc_code == "hf":
        mf: Any = pyscf_scf.UHF(mol) if is_open else pyscf_scf.RHF(mol)
    else:
        mf = pyscf_dft.UKS(mol, xc=xc_code) if is_open else pyscf_dft.RKS(mol, xc=xc_code)
        mf.grids.level = grids_level
        if xc_code in ("wb97m-v", "wb97x-v", "b97m-v"):
            if hasattr(mf, "nlc") and not mf.nlc:
                mf.nlc = "vv10"
            mf.nlcgrids.level = 1
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle

    mol_max_l = max((int(mol.bas_angular(i)) for i in range(mol.nbas)), default=0)
    eff_max_l = max(int(task_spec.get("max_l", 0) or 0), mol_max_l)
    basis_l = str(task_spec.get("basis", "")).lower().strip()
    is_qzvp_or_diffuse = any(tok in basis_l for tok in HIGH_L_BASIS_TOKENS) or any(
        tok in basis_l for tok in DIFFUSE_BASIS_TOKENS
    )
    prefers_fp32_mixed = getattr(
        hw_profile,
        "prefers_fp32_mixed_kernels",
        bool(hw_profile.fp64_to_fp32_ratio < 0.15),
    )
    initial_grad_route = plan.grad_route
    j_tier = "none"
    j_peak_gb = 0.0
    j_guard_tag = ""

    if plan.grad_route == "RIJ_MIXEDK_GRAD":
        j_override = task_spec.get("j_backend")
        j_tier, j_aux, j_peak_gb, j_reason = select_j_backend(
            mol=mol,
            free_vram_gb=hw_profile.free_vram_gb,
            prefers_fp32_mixed=prefers_fp32_mixed,
            is_open=is_open,
            max_l=eff_max_l,
            has_solvent=(solv not in ("", "none")),
            grad_requested=True,
            override=j_override,
        )
        if j_tier != "jkfit" or j_override is not None:
            print(
                f"[J-Guard] {task_spec.get('task_id', 'grad_task')}: tier={j_tier} | {j_reason}",
                flush=True,
            )
        if j_aux is None:
            j_guard_tag = "j_guard_direct_joltqc_jk" if j_tier == "direct_joltqc_jk" else "j_guard_direct_j"
            plan = replace(
                plan,
                grad_route="DIRECT_SCF_GRAD",
                scf_channel="DIRECT_UKS" if is_open else "DIRECT_RKS",
                grad_jk_channel="DIRECT_4C_JK",
            )
        else:
            if j_tier == "weigend":
                j_guard_tag = "j_guard_weigend"
            mf = mf.density_fit(auxbasis=j_aux)
    elif plan.grad_route != "DIRECT_SCF_GRAD":
        try:
            jk_aux = pyscf_df.addons.make_auxbasis(mol, mp2fit=False)
            _ = pyscf_df.addons.make_auxmol(mol, auxbasis=jk_aux)
        except Exception:
            jk_aux = "weigend"
        mf = mf.density_fit(auxbasis=jk_aux)

    # IMPORTANT: Attach implicit solvent AFTER density_fit() so GPU4PySCF's
    # SCFWithSolvent wraps _DFHF cleanly (required by _DFHF.Gradients() check!).
    mf = attach_implicit_solvent(mf, task_spec)

    solvent_plan: Dict[str, Any] = {}
    if has_gpu_pkg:
        mf = mf.to_gpu()
        if (
            plan.grad_route == "IN_MEMORY_DF_GRAD"
            and eff_max_l <= 3
            and (not is_qzvp_or_diffuse)
            and getattr(mf, "with_df", None) is not None
            and hasattr(mf.with_df, "use_gpu_memory")
        ):
            mf.with_df.use_gpu_memory = True
        solvent_plan = finalize_gpu_solvent(mf, task_spec, hw_profile.free_vram_gb)
        configure_large_ao_diis_offload(
            mf,
            free_vram_gb=hw_profile.free_vram_gb,
            spin=spin,
            reserved_vram_gb=j_peak_gb,
        )

    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__
    peak_gb = _used_vram_gb_if_gpu(is_gpu, base_used_b)

    def _merge_guard(base: str, tag: str) -> str:
        if not tag:
            return base or "none"
        if not base or base == "none":
            return tag
        return f"{base}+{tag}"

    s_squared: Optional[float] = None
    used_guard = False
    guard_strategy = "none"
    joltqc_error: Optional[str] = None
    soscf_error: Optional[str] = None
    k_backend_scf = "stock_df"
    scf_control: Dict[str, Any] = dict(solvent_plan)

    try:
        with _NvrtcCompileTimer(enabled=is_gpu) as nvrtc_timer:
            # --- Phase 1: Converge SCF on the routed channel ---
            if plan.grad_route == "RIJ_MIXEDK_GRAD":
                if is_open:
                    uks_cfg = UKSRIJMixedKConfig(
                        route_mode="uks_rij_mixedk",
                        include_grad_vram_in_scf_route=True,
                    )
                    uks_res = run_uks_with_convergence_guard(
                        mf,
                        config=uks_cfg,
                        task_spec=task_spec,
                        free_vram_gb=hw_profile.free_vram_gb,
                    )
                    scf_conv = uks_res.converged
                    e_tot = uks_res.e_tot_ha
                    scf_cycles = uks_res.n_cycles
                    t_scf_wall = uks_res.t_steady_s
                    s_squared = uks_res.s_squared
                    used_guard = uks_res.used_convergence_guard
                    guard_strategy = uks_res.guard_strategy
                    k_backend_scf = uks_res.k_backend
                    joltqc_error = uks_res.joltqc_error
                    soscf_error = uks_res.soscf_error
                    scf_control.update(uks_res.scf_control)
                    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))
                else:
                    rks_cfg = RKSRIJMixedKConfig(free_vram_gb_hint=hw_profile.free_vram_gb)
                    rks_res = run_rks_rij_mixedk_scf(mf, config=rks_cfg)
                    scf_conv = rks_res.converged
                    e_tot = rks_res.e_tot_ha
                    scf_cycles = rks_res.n_cycles
                    t_scf_wall = rks_res.t_steady_s
                    used_guard = rks_res.used_soscf_fallback
                    guard_strategy = rks_res.guard_strategy if rks_res.used_soscf_fallback else "none"
                    scf_control.update(rks_res.scf_control)
                    k_backend_scf = rks_res.k_backend
                    joltqc_error = rks_res.joltqc_error
                    soscf_error = rks_res.soscf_error
                    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))

            elif plan.grad_route in ("IN_MEMORY_DF_GRAD", "DIRECT_PASSTHROUGH_GRAD"):
                if is_open and plan.grad_route == "IN_MEMORY_DF_GRAD":
                    uks_cfg = UKSRIJMixedKConfig(
                        route_mode="in_memory_df_uks",
                        include_grad_vram_in_scf_route=True,
                    )
                    uks_res = run_uks_with_convergence_guard(
                        mf,
                        config=uks_cfg,
                        task_spec=task_spec,
                        free_vram_gb=hw_profile.free_vram_gb,
                    )
                    scf_conv = uks_res.converged
                    e_tot = uks_res.e_tot_ha
                    scf_cycles = uks_res.n_cycles
                    t_scf_wall = uks_res.t_steady_s
                    s_squared = uks_res.s_squared
                    used_guard = uks_res.used_convergence_guard
                    guard_strategy = uks_res.guard_strategy
                    k_backend_scf = uks_res.k_backend
                    soscf_error = uks_res.soscf_error
                    scf_control.update(uks_res.scf_control)
                    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))
                else:
                    _sync_if_gpu(is_gpu)
                    ts0 = time.perf_counter()
                    if plan.grad_route == "DIRECT_PASSTHROUGH_GRAD":
                        e_tot = float(mf.kernel())
                        scf_conv = bool(getattr(mf, "converged", False))
                        scf_cycles = int(getattr(mf, "cycles", 0) or 0)
                    else:
                        scf_ctl = run_controlled_scf(
                            mf,
                            enable_rescue=int(task_spec.get("max_cycle", 100)) >= 15,
                            task_spec=task_spec,
                            route_tag=plan.grad_route,
                        )
                        e_tot = float(scf_ctl.e_tot_ha)
                        scf_conv = bool(scf_ctl.converged)
                        scf_cycles = int(scf_ctl.n_cycles)
                        used_guard = bool(scf_ctl.used_rescue)
                        guard_strategy = scf_ctl.guard_strategy
                        soscf_error = scf_ctl.soscf_error
                        scf_control.update(scf_ctl.record_fields())
                    _sync_if_gpu(is_gpu)
                    t_scf_wall = round(time.perf_counter() - ts0, 4)
                    k_backend_scf = (
                        "passthrough_df"
                        if plan.grad_route == "DIRECT_PASSTHROUGH_GRAD"
                        else "in_memory_df_rks"
                    )
                    if is_open:
                        try:
                            s_squared = round(float(mf.spin_square()[0]), 6)
                        except Exception:
                            s_squared = None
                    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))

            elif plan.grad_route == "DIRECT_SCF_GRAD":
                _sync_if_gpu(is_gpu)
                ts0 = time.perf_counter()
                if (
                    is_gpu
                    and (not is_open)
                    and prefers_fp32_mixed
                    and eff_max_l <= 3
                    and getattr(mf, "with_solvent", None) is None
                ):
                    e_tot, scf_conv, scf_cycles, k_backend_scf, joltqc_error, scf_ctl = (
                        _run_annealed_joltqc_direct_rks_scf(
                            mf,
                            enable_rescue=int(task_spec.get("max_cycle", 100)) >= 15,
                            task_spec=task_spec,
                            return_control=True,
                        )
                    )
                else:
                    k_backend_scf = "direct_4c_scf"
                    scf_ctl = run_controlled_scf(
                        mf,
                        enable_rescue=int(task_spec.get("max_cycle", 100)) >= 15,
                        task_spec=task_spec,
                        route_tag=plan.grad_route,
                    )
                    e_tot = float(scf_ctl.e_tot_ha)
                    scf_conv = bool(scf_ctl.converged)
                    scf_cycles = int(scf_ctl.n_cycles)
                used_guard = bool(scf_ctl.used_rescue)
                guard_strategy = scf_ctl.guard_strategy
                soscf_error = scf_ctl.soscf_error
                scf_control.update(scf_ctl.record_fields())
                _sync_if_gpu(is_gpu)
                t_scf_wall = round(time.perf_counter() - ts0, 4)
                peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))

            elif plan.grad_route == "CHUNKED_STREAMING_DF_GRAD":
                df_engine = attach_chunked_streaming_df(mf, hw_profile=hw_profile, use_gpu=is_gpu)
                k_backend_scf = f"chunked_df_{df_engine.storage_plan.storage_tier}"
                try:
                    _sync_if_gpu(is_gpu)
                    ts0 = time.perf_counter()
                    scf_ctl = run_controlled_scf(
                        mf,
                        enable_rescue=int(task_spec.get("max_cycle", 100)) >= 15,
                        task_spec=task_spec,
                        route_tag=plan.grad_route,
                    )
                    e_tot = float(scf_ctl.e_tot_ha)
                    _sync_if_gpu(is_gpu)
                    t_scf_wall = round(time.perf_counter() - ts0, 4)
                    scf_conv = bool(scf_ctl.converged)
                    scf_cycles = int(scf_ctl.n_cycles)
                    used_guard = bool(scf_ctl.used_rescue)
                    guard_strategy = scf_ctl.guard_strategy
                    soscf_error = scf_ctl.soscf_error
                    scf_control.update(scf_ctl.record_fields())
                    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))
                finally:
                    df_engine.close()
            else:
                raise ValueError(f"Unsupported grad_route: {plan.grad_route}")

            t_jit_scf = float(nvrtc_timer.total_compile_s)

            if not scf_conv:
                t_jit_tot = round(float(nvrtc_timer.total_compile_s), 4)
                t_scf_clean = round(max(0.0, t_scf_wall - t_jit_tot), 4)
                final_guard = _merge_guard(guard_strategy, j_guard_tag)
                return MixedGradSolveResult(
                    converged=False,
                    grad_route=plan.grad_route,
                    scf_channel=plan.scf_channel,
                    grad_jk_channel=plan.grad_jk_channel,
                    k_backend_scf=k_backend_scf,
                    e_tot_ha=e_tot,
                    scf_cycles=scf_cycles,
                    s_squared=s_squared,
                    used_convergence_guard=bool(used_guard or j_guard_tag),
                    guard_strategy=final_guard,
                    forces_eh_bohr=None,
                    grad_rms_eh_bohr=None,
                    grad_max_eh_bohr=None,
                    t_scf_s=t_scf_clean,
                    t_grad_s=0.0,
                    t_steady_s=t_scf_clean,
                    t_grad_j_s=0.0,
                    t_grad_k_s=0.0,
                    t_grad_vxc_s=0.0,
                    t_grad_nlc_s=0.0,
                    t_grad_solv_s=0.0,
                    t_grad_1e_s=0.0,
                    d1_dot_fp32_calls=0,
                    sparse_mixed_xc_active=False,
                    peak_vram_gb=round(peak_gb, 3),
                    joltqc_error=joltqc_error,
                    soscf_error=soscf_error,
                    scf_control=scf_control,
                    t_jit_compile_s=t_jit_tot,
                    nvrtc_compile_calls=int(nvrtc_timer.compile_calls),
                    oom_fallback_triggered=False,
                    initial_grad_route=initial_grad_route,
                )

            # --- Phase 2: Variationally Bound Analytic Nuclear Gradient ---
            if plan.grad_route == "RIJ_MIXEDK_GRAD":
                forces_np, g_timings = compute_synthesized_rij_mixedk_grad(
                    mf,
                    k_grad_tol=k_grad_tol,
                    enable_sparse_mixed_xc=plan.enable_sparse_mixed_xc,
                )
            else:
                if plan.grad_route == "DIRECT_SCF_GRAD" and getattr(mf, "_joltqc_applied", False) and is_gpu:
                    from gpu4pyscf.dft import gen_grid as gpu_gen_grid

                    mf.grids = gpu_gen_grid.Grids(mol)
                    mf.grids.level = grids_level
                    mf.grids.build(sort_grids=True)
                forces_np, g_timings = _run_native_or_df_grad_with_timing(
                    mf,
                    enable_sparse_mixed_xc=plan.enable_sparse_mixed_xc,
                )

    except Exception as exc:
        can_fallback_df = (
            allow_oom_fallback
            and force_route is None
            and plan.grad_route == "IN_MEMORY_DF_GRAD"
            and _is_cuda_or_host_oom(exc)
        )
        can_fallback_rij = (
            allow_oom_fallback
            and plan.grad_route == "RIJ_MIXEDK_GRAD"
            and j_tier in ("jkfit", "weigend")
            and _is_cuda_or_host_oom(exc)
        )
        if not (can_fallback_df or can_fallback_rij):
            raise

        # Purge all partial GPU/Host DF tensors and memory pools before low-VRAM fallback!
        try:
            if getattr(mf, "with_df", None) is not None:
                mf.with_df.reset()
        except Exception:
            pass
        del mf
        gc.collect()
        if has_gpu_pkg:
            try:
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                cp.cuda.Stream.null.synchronize()
            except Exception:
                pass

        if can_fallback_rij:
            direct_tier = _choose_direct_j_tier(
                prefers_fp32_mixed=prefers_fp32_mixed,
                is_open=is_open,
                max_l=eff_max_l,
                has_solvent=(solv not in ("", "none")),
            )
            fb_tag = (
                "j_guard_direct_joltqc_jk" if direct_tier == "direct_joltqc_jk" else "j_guard_direct_j"
            )
            print(
                f"[J-Guard] Runtime OOM on RIJ_MIXEDK_GRAD ({j_tier}); "
                f"retrying on DIRECT_SCF_GRAD ({direct_tier}).",
                flush=True,
            )
            fb_res = run_adaptive_scf_and_gradient(
                mol=mol,
                task_spec=task_spec,
                hw_profile=hw_profile,
                k_grad_tol=k_grad_tol,
                force_route="DIRECT_SCF_GRAD",
                use_gpu=use_gpu,
                allow_oom_fallback=False,
            )
            fb_res.used_convergence_guard = True
            fb_res.guard_strategy = _merge_guard(fb_res.guard_strategy, fb_tag)
            fb_res.oom_fallback_triggered = True
            fb_res.initial_grad_route = initial_grad_route
            fb_res.extra_notes["oom_fallback_reason"] = f"rij_j2c_oom({j_tier}): {type(exc).__name__}: {str(exc)[:180]}"
            return fb_res

        fb_route = "CHUNKED_STREAMING_DF_GRAD" if eff_max_l >= 4 else "RIJ_MIXEDK_GRAD"
        fb_res = run_adaptive_scf_and_gradient(
            mol=mol,
            task_spec=task_spec,
            hw_profile=hw_profile,
            k_grad_tol=k_grad_tol,
            force_route=fb_route,
            use_gpu=use_gpu,
            allow_oom_fallback=(fb_route == "RIJ_MIXEDK_GRAD"),
        )
        fb_res.oom_fallback_triggered = True
        fb_res.initial_grad_route = initial_grad_route
        fb_res.extra_notes["oom_fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return fb_res

    t_jit_total = float(nvrtc_timer.total_compile_s)
    t_jit_grad = max(0.0, t_jit_total - t_jit_scf)
    t_scf = round(max(0.0, float(t_scf_wall) - t_jit_scf), 4)
    t_grad_wall = float(g_timings["t_grad_total_s"])
    t_grad = round(max(0.0, t_grad_wall - t_jit_grad), 4)

    peak_gb = max(peak_gb, _used_vram_gb_if_gpu(is_gpu, base_used_b))
    grad_rms = float(np.sqrt(np.mean(forces_np * forces_np)))
    grad_max = float(np.max(np.abs(forces_np)))

    if is_gpu:
        import cupy as cp

        if getattr(mf, "with_df", None) is not None:
            mf.with_df.reset()
        cp.get_default_memory_pool().free_all_blocks()
    gc.collect()

    final_guard = _merge_guard(guard_strategy, j_guard_tag)
    return MixedGradSolveResult(
        converged=True,
        grad_route=plan.grad_route,
        scf_channel=plan.scf_channel,
        grad_jk_channel=plan.grad_jk_channel,
        k_backend_scf=k_backend_scf,
        e_tot_ha=e_tot,
        scf_cycles=scf_cycles,
        s_squared=s_squared,
        used_convergence_guard=bool(used_guard or j_guard_tag),
        guard_strategy=final_guard,
        forces_eh_bohr=forces_np,
        grad_rms_eh_bohr=grad_rms,
        grad_max_eh_bohr=grad_max,
        t_scf_s=t_scf,
        t_grad_s=t_grad,
        t_steady_s=round(t_scf + t_grad, 4),
        t_grad_j_s=float(g_timings.get("t_grad_j_s", 0.0)),
        t_grad_k_s=float(g_timings.get("t_grad_k_s", 0.0)),
        t_grad_vxc_s=float(g_timings.get("t_grad_vxc_s", 0.0)),
        t_grad_nlc_s=float(g_timings.get("t_grad_nlc_s", 0.0)),
        t_grad_solv_s=float(g_timings.get("t_grad_solv_s", 0.0)),
        t_grad_1e_s=float(g_timings.get("t_grad_1e_s", 0.0)),
        d1_dot_fp32_calls=int(g_timings.get("d1_dot_fp32_calls", 0)),
        sparse_mixed_xc_active=bool(plan.enable_sparse_mixed_xc and is_gpu),
        peak_vram_gb=round(peak_gb, 3),
        joltqc_error=joltqc_error,
        soscf_error=soscf_error,
        scf_control=scf_control,
        t_jit_compile_s=round(t_jit_total, 4),
        nvrtc_compile_calls=int(nvrtc_timer.compile_calls),
        oom_fallback_triggered=False,
        initial_grad_route=initial_grad_route,
    )


def execute_grad_warmup_probe(
    hw_profile: HardwareProfile,
    use_gpu: bool = True,
    include_f_shell_joltqc: bool = True,
    include_third_period_shells: bool = True,
) -> Dict[str, Any]:
    """Pre-warm GPU4PySCF & JoltQC JIT caches (1st/2nd/3rd-period nprim<=7 + max_l<=3 f-shells, omega=0 & 0.3) outside benchmark timers."""
    from pyscf import gto

    t0 = time.perf_counter()
    # When include_third_period_shells=True, use tiny 4-atom H2SO (H, O, S) so 1st-period (H),
    # 2nd-period (C/N/O/F), AND 3rd-period (P/S/Cl with nprim=5 in def2-svp and nprim=7,(2,2) in def2-tzvp)
    # JoltQC RawModule templates are 100% pre-compiled before timed tasks begin!
    atom_probe = (
        "S 0.0 0.0 0.0; O 0.0 0.0 1.48; H 0.0 1.15 1.85; H 0.0 -1.15 1.85"
        if include_third_period_shells
        else "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    )
    nat_probe = 4 if include_third_period_shells else 3

    mol_svp = gto.M(
        atom=atom_probe,
        basis="def2-svp",
        verbose=0,
    )
    spec_svp = {
        "task_id": "warmup_probe_svp_wb97mv",
        "nao": int(mol_svp.nao_nr()),
        "natoms": nat_probe,
        "max_l": 2,
        "method": "df-dft",
        "xc": "wb97m-v",
        "basis": "def2-svp",
        "spin": 0,
        "charge": 0,
        "solvent": "none",
        "grids_level": 1,
        "conv_tol": 1e-7,
        "max_cycle": 30,
    }
    res_df = run_adaptive_scf_and_gradient(
        mol_svp, spec_svp, hw_profile, force_route="IN_MEMORY_DF_GRAD", use_gpu=use_gpu
    )
    res_rij = run_adaptive_scf_and_gradient(
        mol_svp, spec_svp, hw_profile, force_route="RIJ_MIXEDK_GRAD", use_gpu=use_gpu
    )

    f_shell_warmed = False
    f_shell_backend = "skipped"
    if include_f_shell_joltqc:
        # def2-tzvp on H2SO covers s(nprim=1,2,3,6,7), p(nprim=1,4,5), d(nprim=1,2), AND f(l=3, nprim=1)
        # across both full-range (omega=0) and range-separated (omega=0.3) JoltQC 4c-JK + Rys gradients!
        tz_basis = "def2-tzvp" if include_third_period_shells else "def2-tzvpp"
        mol_tz = gto.M(
            atom=atom_probe,
            basis=tz_basis,
            verbose=0,
        )
        spec_tz_dir = {
            "task_id": "warmup_probe_tz_direct_wb97mv",
            "nao": int(mol_tz.nao_nr()),
            "natoms": nat_probe,
            "max_l": 3,
            "method": "direct-dft",
            "xc": "wb97m-v",
            "basis": tz_basis,
            "spin": 0,
            "charge": 0,
            "solvent": "none",
            "grids_level": 1,
            "conv_tol": 1e-7,
            "max_cycle": 25,
        }
        res_dir_f = run_adaptive_scf_and_gradient(
            mol_tz, spec_tz_dir, hw_profile, force_route="DIRECT_SCF_GRAD", use_gpu=use_gpu
        )
        f_shell_warmed = bool(res_dir_f.converged)
        f_shell_backend = res_dir_f.k_backend_scf
        del mol_tz

    del mol_svp
    if use_gpu:
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
    gc.collect()

    return {
        "probe_molecule": "H2SO" if include_third_period_shells else "H2O",
        "df_converged": bool(res_df.converged),
        "rij_converged": bool(res_rij.converged),
        "rij_k_backend": res_rij.k_backend_scf,
        "rij_joltqc_error": res_rij.joltqc_error,
        "df_max_force_eh_bohr": res_df.grad_max_eh_bohr,
        "rij_max_force_eh_bohr": res_rij.grad_max_eh_bohr,
        "f_shell_warmed": f_shell_warmed,
        "f_shell_direct_backend": f_shell_backend,
        "warmup_wall_s": round(time.perf_counter() - t0, 3),
    }


def verify_rij_mixedk_finite_difference(
    atom_spec: str,
    xc: str = "b3lyp",
    basis: str = "def2-svp",
    spin: int = 0,
    charge: int = 0,
    delta_bohr: float = 1e-4,
    atom_indices: Sequence[int] = (0,),
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """First-principles central finite-difference Pulay stationarity check on RIJ-MixedK.

    Evaluates E_RIJ-MixedK(R + d) and E_RIJ-MixedK(R - d) at tight conv_tol = 1e-11
    and compares [E(R+d) - E(R-d)] / (2*d) against the synthesized analytic gradient
    (DF-RI-J + 4c-Direct-K + XC) at the identical RIJ-MixedK stationary point.
    """
    from pyscf import gto

    BOHR_TO_ANG = 0.529177210903
    dummy_hw = HardwareProfile(
        gpu_name="FD_Verifier",
        compute_cap=8.9,
        total_vram_gb=24.0,
        free_vram_gb=21.8,
        fp32_tflops=14.8,
        fp64_tflops=0.405,
        fp64_to_fp32_ratio=0.0274,
        enable_ozaki_ii=True,
        probe_wall_ms=1.0,
    )

    mol0 = gto.M(atom=atom_spec, basis=basis, charge=charge, spin=spin, verbose=0)
    spec0 = {
        "task_id": f"fd_check_{xc}_{spin}",
        "nao": int(mol0.nao_nr()),
        "method": "df-dft",
        "xc": xc,
        "basis": basis,
        "spin": spin,
        "charge": charge,
        "solvent": "none",
        "grids_level": 3,
        "conv_tol": 1e-11,
        "max_cycle": 100,
    }
    ana_res = run_adaptive_scf_and_gradient(
        mol0,
        task_spec=spec0,
        hw_profile=dummy_hw,
        k_grad_tol=1e-12,
        force_route="RIJ_MIXEDK_GRAD",
        use_gpu=use_gpu,
    )
    if not ana_res.converged or ana_res.forces_eh_bohr is None:
        raise RuntimeError(f"Analytic RIJ-MixedK reference failed to converge for FD check ({xc}, spin={spin})")

    coords_bohr = np.asarray(mol0.atom_coords(unit="Bohr"), dtype=np.float64)
    symbols = [mol0.atom_symbol(i) for i in range(mol0.natm)]

    def _single_point_energy(c_bohr: np.ndarray) -> float:
        c_ang = c_bohr * BOHR_TO_ANG
        atom_lines = [
            f"{symbols[i]} {c_ang[i, 0]:.12f} {c_ang[i, 1]:.12f} {c_ang[i, 2]:.12f}"
            for i in range(len(symbols))
        ]
        m_disp = gto.M(atom="\n".join(atom_lines), basis=basis, charge=charge, spin=spin, verbose=0)
        from pyscf import df as pyscf_df
        from pyscf import dft as pyscf_dft

        xc_l = xc.lower().replace("_", "-")
        mf_d: Any = pyscf_dft.UKS(m_disp, xc=xc_l) if spin != 0 else pyscf_dft.RKS(m_disp, xc=xc_l)
        mf_d.grids.level = 3
        if xc_l in ("wb97m-v", "wb97x-v", "b97m-v"):
            if hasattr(mf_d, "nlc") and not mf_d.nlc:
                mf_d.nlc = "vv10"
            mf_d.nlcgrids.level = 1
        mf_d.conv_tol = 1e-11
        mf_d.max_cycle = 100
        mf_d = mf_d.density_fit(auxbasis=pyscf_df.addons.make_auxbasis(m_disp, mp2fit=False))
        if use_gpu:
            try:
                import gpu4pyscf  # noqa: F401

                mf_d = mf_d.to_gpu()
            except Exception:
                pass
        if spin != 0:
            r = run_uks_with_convergence_guard(
                mf_d,
                config=UKSRIJMixedKConfig(
                    route_mode="uks_rij_mixedk",
                    enable_annealing=False,
                    target_cutoff_fp64=1e-11,
                    final_polish_cutoff_fp64=1e-11,
                ),
            )
            return float(r.e_tot_ha)
        r_rks = run_rks_rij_mixedk_scf(
            mf_d,
            config=RKSRIJMixedKConfig(
                enable_annealing=False,
                target_cutoff_fp64=1e-11,
                final_polish_cutoff_fp64=1e-11,
            ),
        )
        return float(r_rks.e_tot_ha)

    fd_rows: List[Dict[str, Any]] = []
    max_abs_err = 0.0
    for ia in atom_indices:
        for axis in range(3):
            cp_pos = coords_bohr.copy()
            cm_pos = coords_bohr.copy()
            cp_pos[ia, axis] += delta_bohr
            cm_pos[ia, axis] -= delta_bohr
            ep = _single_point_energy(cp_pos)
            em = _single_point_energy(cm_pos)
            g_fd = (ep - em) / (2.0 * delta_bohr)
            g_an = float(ana_res.forces_eh_bohr[ia, axis])
            err = abs(g_an - g_fd)
            max_abs_err = max(max_abs_err, err)
            fd_rows.append(
                {
                    "atom": int(ia),
                    "axis": int(axis),
                    "g_analytic_eh_bohr": round(g_an, 9),
                    "g_fd_eh_bohr": round(g_fd, 9),
                    "abs_err_eh_bohr": float(err),
                }
            )

    return {
        "xc": xc,
        "basis": basis,
        "spin": spin,
        "e_tot_ha": ana_res.e_tot_ha,
        "max_abs_fd_err_eh_bohr": float(max_abs_err),
        "components": fd_rows,
    }
