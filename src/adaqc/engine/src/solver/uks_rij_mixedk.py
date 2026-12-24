"""Open-shell spin-polarized UKS-RIJ-MixedK solver engine.

This module extends closed-shell RIJ-MixedK to unrestricted Kohn-Sham (UKS)
systems across all open-shell spin multiplicities, range-separated hybrid
functionals (including wB97M-V with VV10 non-local correlation), and heavy
element effective core potentials (def2-ecp):

  1. Coulomb (J): O(N^3) memory-efficient direct RI-J via native GPU4PySCF
     DFUKS.get_j on the total charge density increment dP_tot = dP_alpha + dP_beta,
     never calling with_df.build() so O(2 * N_aux * N_AO^2) 3-center exchange
     storage is completely eliminated.
  2. Exact Exchange (K): Single-pass dual-spin (n_dm = 2) 4-center mixed-precision
     direct-K packing (dP_alpha, dP_beta) into a contiguous (2, N_AO, N_AO) tensor
     to drive JoltQC FP32/FP64 mixed-precision 4-center kernels (jqc.pyscf.jk)
     with four-stage dynamic threshold annealing and full/periodic non-incremental
     Fock flushes. Automatically falls back to native GPU4PySCF scf.jk.get_k
     (n_dm = 2) when JoltQC is unavailable or max_l >= 4.
  3. Variational Response Binding: Overrides mf.get_j, mf.get_k,
     and mf.get_jk alongside mf.get_veff so second-order CIAH/SOSCF orbital
     Hessian actions (uhf._gen_uhf_response) evaluate on the exact same
     RIJ-MixedK Hamiltonian without ever triggering stock _DFHF.get_jk ->
     with_df.build() 3-center Cholesky OOMs or VRAM spikes.
  4. Exchange-Correlation (XC) & VV10: Preserves native FP64 libxc spin-coupled
     derivatives (rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b) and
     evaluates spin-independent VV10 once on total density rho_a + rho_b.
  5. Numerical Stability Floor & Three-Tier Transition-Metal Convergence Guard:
     Keeps S^-1/2, DIIS, and eigh strictly in native FP64, tracks the lowest
     orbital-gradient snapshot across SCF iterations, guards early oscillation
     against false-positive aborts on descending trajectories, and recovers
     non-converged clusters ([Fe4S4]2-/3-, P450 Compound I, Ru(bpy)3 T1) via
     spin-fixed Fermi smearing -> strong damped level-shift -> Hamiltonian-consistent
     second-order SOSCF.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .scf_convergence_controller import (
    ScfController,
    apply_fermi_smearing_inplace,
    build_metal_spin_sad_guess,
    config_from_uks,
    metal_spin_signs,
    profile_from_mf,
    remove_smearing_inplace,
)


HARTREE_TO_KCAL = 627.5094740631


@dataclass
class UKSRIJMixedKConfig:
    """Configuration for open-shell UKS adaptive dual-channel solver and annealing."""

    jk_cutoff_fp32: float = 1e-12
    coarse_cutoff_fp64: float = 1e-6
    target_cutoff_fp64: Optional[float] = None
    polish_cutoff_fp64: Optional[float] = None
    final_polish_cutoff_fp64: float = 1e-10
    enable_annealing: bool = True
    anneal_max_coarse_cycles: int = 12
    anneal_coarse_de_thresh: float = 1e-2
    anneal_coarse_grad_thresh: float = 2e-1
    max_incremental_steps: int = 12
    max_inc_dm_thresh: float = 0.25
    prefer_joltqc: bool = True
    max_l_joltqc_limit: int = 4
    enable_convergence_guard: bool = True
    early_oscillation_check: bool = True
    oscillation_min_cycle: int = 38
    oscillation_window: int = 8
    oscillation_de_thresh: float = 1e-4
    oscillation_stagnation_tol: float = 5e-3
    oscillation_min_grad: float = 2e-2
    smearing_sigma_ha: float = 0.005
    smearing_max_cycles: int = 35
    level_shift_strong_ha: float = 0.50
    damp_strong: float = 0.35
    damp_diis_start_cycle: int = 10
    level_shift_max_cycles: int = 45
    polish_max_cycles: int = 40
    soscf_max_cycles: int = 25
    route_mode: str = "auto"
    include_grad_vram_in_scf_route: bool = False
    vram_budget_gb: Optional[float] = None
    vram_safety_fraction: float = 0.86
    verbose_events: bool = False


@dataclass
class UKSSolveResult:
    """Structured result for a single open-shell UKS calculation."""

    converged: bool
    e_tot_ha: float
    s_squared: float
    two_s_plus_1: float
    n_cycles: int
    t_steady_s: float
    peak_vram_gb: float
    k_backend: str
    used_convergence_guard: bool
    guard_strategy: str
    anneal_events: List[Dict[str, Any]] = field(default_factory=list)
    route_mode: str = "UKS_RIJ_MIXEDK"
    joltqc_error: Optional[str] = None
    soscf_error: Optional[str] = None
    init_guess_policy: str = "default"
    scf_control: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_uks_route(
    n_ao: int,
    xc: str = "b3lyp",
    spin: int = 1,
    method: str = "df-dft",
    solvent: Optional[str] = None,
    grad_requested: bool = False,
    active_pair_fraction: float = 1.0,
    free_vram_gb: float = 21.8,
    config: Optional[UKSRIJMixedKConfig] = None,
) -> Tuple[str, float, float, str]:
    """Select between IN_MEMORY_DF_UKS and UKS_RIJ_MIXEDK using VRAM & sparsity."""
    from .router import estimate_peak_vram_gb

    cfg = config if config is not None else UKSRIJMixedKConfig()
    mode_req = str(cfg.route_mode or "auto").strip().lower()
    eff_grad_flag = bool(grad_requested and cfg.include_grad_vram_in_scf_route)
    pred_gb = estimate_peak_vram_gb(
        nao=int(n_ao),
        method=method,
        spin=int(spin),
        xc=xc,
        solvent=solvent,
        grad_requested=eff_grad_flag,
        active_pair_fraction=active_pair_fraction,
    )
    budget_gb = round(
        float(cfg.vram_budget_gb)
        if cfg.vram_budget_gb is not None
        else float(free_vram_gb) * float(cfg.vram_safety_fraction),
        3,
    )

    if mode_req in ("rij_mixedk", "uks_rij_mixedk"):
        return ("UKS_RIJ_MIXEDK", pred_gb, budget_gb, "forced_uks_rij_mixedk")
    if mode_req in ("in_memory_df", "in_memory_df_uks"):
        return ("IN_MEMORY_DF_UKS", pred_gb, budget_gb, "forced_in_memory_df_uks")

    if "direct" in str(method or "").lower():
        return ("UKS_RIJ_MIXEDK", pred_gb, budget_gb, "explicit_direct_dft")
    if pred_gb > budget_gb:
        return (
            "UKS_RIJ_MIXEDK",
            pred_gb,
            budget_gb,
            f"vram_guard(pred={pred_gb:.2f}G>budget={budget_gb:.2f}G)",
        )
    if int(n_ao) >= 2000 and float(active_pair_fraction) < 0.35:
        return (
            "UKS_RIJ_MIXEDK",
            pred_gb,
            budget_gb,
            f"large_sparse_uks(nao={n_ao},p6={active_pair_fraction:.2f})",
        )
    return (
        "IN_MEMORY_DF_UKS",
        pred_gb,
        budget_gb,
        f"in_vram_df_fit(pred={pred_gb:.2f}G<=budget={budget_gb:.2f}G)",
    )


def compute_uks_target_cutoff_fp64(n_ao: int) -> float:
    """Select system-size-aware target FP64 cutoff for mixed-precision 4c-K."""
    if n_ao <= 600:
        return 1e-8
    if n_ao <= 1800:
        return 3e-8
    return 2e-8


class UKSAnnealingController:
    """Four-stage dynamic FP64 screening-threshold annealer with full Fock flush.

    Stages:
      - stage 0 (Coarse):   coarse_cutoff (default 1e-6) while far from stationary
      - stage 1 (Target):   target_cutoff (~1e-8 to 3e-8) once |dE| < 1e-2 & |g| < 0.2
      - stage 2 (Polish):   polish_cutoff (~1e-9) once |dE| < 1e-5 or |g| < 5e-3
      - stage 3 (FP64Lock): final_polish_cutoff (1e-10) once |dE| < 1e-7 or |g| < 5e-4
    Every stage transition triggers a non-incremental full Fock flush so that
    early coarse screening residuals are completely purged before convergence.
    """

    def __init__(
        self,
        rebind_fn: Callable[[float], None],
        coarse_cutoff: float = 1e-6,
        target_cutoff: float = 1e-8,
        polish_cutoff: float = 1e-9,
        final_polish_cutoff: float = 1e-10,
        max_coarse_cycles: int = 12,
        coarse_de_thresh: float = 1e-2,
        coarse_grad_thresh: float = 2e-1,
        enable_annealing: bool = True,
        verbose: bool = False,
    ) -> None:
        self.rebind_fn = rebind_fn
        self.enable_annealing = enable_annealing
        self.verbose = verbose
        self.max_coarse_cycles = int(max_coarse_cycles)
        self.coarse_de_thresh = float(coarse_de_thresh)
        self.coarse_grad_thresh = float(coarse_grad_thresh)

        c0 = float(coarse_cutoff)
        c1 = min(c0, float(target_cutoff))
        c2 = min(c1, float(polish_cutoff))
        c3 = min(c2, float(final_polish_cutoff))
        self.stage_cutoffs = [c0, c1, c2, c3]

        self.stage = 0 if enable_annealing else 3
        self.current_cutoff = self.stage_cutoffs[self.stage]
        self.needs_full_flush = True
        self.last_e_tot: Optional[float] = None
        self.events: List[Dict[str, Any]] = []

    def initial_setup(self) -> float:
        """Apply initial screening cutoff before SCF cycle 1."""
        self.rebind_fn(self.current_cutoff)
        self.needs_full_flush = True
        self.events.append(
            {
                "cycle": 0,
                "stage": f"init_stage_{self.stage}",
                "cutoff_fp64": self.current_cutoff,
            }
        )
        return self.current_cutoff

    def force_stage(self, new_stage: int, cycle: int = -1) -> None:
        """Explicitly advance to at least ``new_stage`` and request a full Fock flush."""
        clamped = max(self.stage, min(3, int(new_stage)))
        if clamped > self.stage:
            old_c = self.current_cutoff
            self.stage = clamped
            self.current_cutoff = self.stage_cutoffs[self.stage]
            self.rebind_fn(self.current_cutoff)
            self.events.append(
                {
                    "cycle": cycle,
                    "stage": f"forced_stage_{self.stage}",
                    "old_cutoff": old_c,
                    "new_cutoff": self.current_cutoff,
                }
            )
        self.needs_full_flush = True

    def consume_flush_flag(self) -> bool:
        """Return True once after a cutoff tightening to force a full Fock build."""
        if self.needs_full_flush:
            self.needs_full_flush = False
            return True
        return False

    def on_scf_cycle(self, envs: Dict[str, Any]) -> None:
        """Callback invoked at the end of each SCF iteration."""
        if not self.enable_annealing or self.stage >= 3:
            return
        raw_cyc = envs.get("cycle", envs.get("imacro", 0))
        cycle = int(raw_cyc) if isinstance(raw_cyc, (int, float)) else 0
        e_tot = envs.get("e_tot")
        norm_gorb = envs.get("norm_gorb")
        if e_tot is None:
            return
        e_tot_f = float(e_tot)
        de = abs(e_tot_f - self.last_e_tot) if self.last_e_tot is not None else float("inf")
        self.last_e_tot = e_tot_f
        g_val = (
            float(norm_gorb.get())
            if hasattr(norm_gorb, "get")
            else (float(norm_gorb) if norm_gorb is not None else float("inf"))
        )

        next_stage = self.stage
        if self.stage == 0:
            # Do not prematurely leave coarse screening during violent oscillation
            calm = (de < self.coarse_de_thresh and g_val < self.coarse_grad_thresh) or (g_val < 5e-2)
            if calm or (cycle >= self.max_coarse_cycles and de < 0.5):
                next_stage = 1
        elif self.stage == 1 and (de < 1e-5 or g_val < 5e-3):
            next_stage = 2
        elif self.stage == 2 and (de < 1e-7 or g_val < 5e-4):
            next_stage = 3

        if next_stage > self.stage:
            old_c = self.current_cutoff
            self.stage = next_stage
            self.current_cutoff = self.stage_cutoffs[self.stage]
            self.rebind_fn(self.current_cutoff)
            self.needs_full_flush = True
            self.events.append(
                {
                    "cycle": cycle,
                    "stage": f"stage_{next_stage}",
                    "old_cutoff": old_c,
                    "new_cutoff": self.current_cutoff,
                    "de_ha": de if math.isfinite(de) else None,
                }
            )
            if self.verbose:
                print(
                    f"  [UKS-Anneal] cycle={cycle} -> stage {next_stage}: "
                    f"cutoff_fp64 {old_c:.1e} -> {self.current_cutoff:.1e} (full Fock flush)",
                    flush=True,
                )


def compute_uks_weighted_k(
    get_k_fn: Callable[..., Any],
    mol: Any,
    dm_pair: Any,
    hermi: int = 1,
    omega: float = 0.0,
    alpha: float = 0.0,
    hyb: float = 0.0,
    xp: Any = None,
) -> Any:
    """Compute weighted dual-spin exact exchange matrix (2, N_AO, N_AO).

    Matches GPU4PySCF 1.9.3 uks.get_veff 6-argument contract:
      K_weighted = hyb * K(0) + (alpha - hyb) * K(omega)
    where dm_pair has shape (2, N_AO, N_AO) for (P_alpha, P_beta).
    """
    if xp is None:
        import numpy as np

        xp = np

    dm_arr = xp.ascontiguousarray(dm_pair)
    squeeze_2d = False
    if dm_arr.ndim == 2:
        squeeze_2d = True
        dm_arr = xp.stack([dm_arr, xp.zeros_like(dm_arr)], axis=0)
    if dm_arr.ndim != 3:
        raise ValueError(f"Expected density shape (n_dm, nao, nao), got {dm_arr.shape}")

    has_sr_full = abs(float(hyb)) > 1e-12
    has_lr = abs(float(omega)) > 1e-10 and abs(float(alpha) - float(hyb)) > 1e-12

    if not has_sr_full and not has_lr:
        out = xp.zeros_like(dm_arr)
        return out[0] if squeeze_2d else out

    vk = None
    if has_sr_full:
        vk_0 = xp.asarray(get_k_fn(mol, dm_arr, hermi=hermi))
        vk = vk_0 * float(hyb)
    if has_lr:
        vk_lr = xp.asarray(get_k_fn(mol, dm_arr, hermi=hermi, omega=float(omega)))
        term_lr = vk_lr * float(alpha - hyb)
        vk = term_lr if vk is None else (vk + term_lr)
    return vk[0] if squeeze_2d else vk


def _try_build_joltqc_get_k(
    mol: Any,
    cutoff_fp32: float,
    cutoff_fp64: float,
) -> Tuple[Optional[Callable[..., Any]], Optional[Any], Optional[str]]:
    """Build a JoltQC n_dm=2 mixed-precision 4-center get_k callable if available."""
    try:
        from jqc.constants import TILE
        from jqc.pyscf import jk as jqc_jk
        from jqc.pyscf.basis import BasisLayout

        basis_layout = BasisLayout.from_mol(mol, alignment=TILE)
        get_k_fn = jqc_jk.generate_get_k(
            basis_layout,
            cutoff_fp32=cutoff_fp32,
            cutoff_fp64=cutoff_fp64,
        )
        return get_k_fn, basis_layout, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _build_native_gpu4pyscf_get_k(mol: Any) -> Callable[..., Any]:
    """Fallback n_dm=2 single-pass 4-center direct-K via native GPU4PySCF scf.jk."""
    from gpu4pyscf.scf import jk as gpu_jk

    vhfopt_cache: Dict[float, Any] = {}

    def _native_get_k(mol_in: Any, dm_pair: Any, hermi: int = 1, omega: Optional[float] = None) -> Any:
        om_key = 0.0 if omega is None else float(omega)
        if om_key not in vhfopt_cache:
            if om_key == 0.0:
                vhfopt_cache[om_key] = gpu_jk._VHFOpt(mol_in).build()
            else:
                with mol_in.with_range_coulomb(om_key):
                    vhfopt_cache[om_key] = gpu_jk._VHFOpt(mol_in).build()
        return gpu_jk.get_k(
            mol_in,
            dm_pair,
            hermi=hermi,
            vhfopt=vhfopt_cache[om_key],
            omega=omega,
        )

    return _native_get_k


def _get_mol_max_l(mol: Any) -> int:
    if mol.nbas <= 0:
        return 0
    return max(int(mol.bas_angular(i)) for i in range(mol.nbas))


def apply_uks_rij_mixedk(
    mf: Any,
    config: Optional[UKSRIJMixedKConfig] = None,
    custom_get_k_factory: Optional[Callable[[float], Callable[..., Any]]] = None,
    free_vram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Inject open-shell UKS-RIJ-MixedK into a GPU4PySCF (or CPU PySCF) DF-UKS object.

    Overrides ``mf.get_veff`` AND ``mf.get_j``, ``mf.get_k``, ``mf.get_jk`` so
    that both first-order SCF and second-order SOSCF orbital-Hessian response
    actions (``_gen_uhf_response``) share the exact same low-VRAM RIJ-MixedK
    Hamiltonian without ever materializing 3-center ``_cderi`` exchange tensors.
    """
    if config is None:
        config = UKSRIJMixedKConfig()

    mol = mf.mol
    n_ao = int(mol.nao_nr())
    max_l = _get_mol_max_l(mol)
    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__

    if is_gpu:
        import cupy as xp
        from gpu4pyscf.lib.cupy_helper import asarray as _asarray
        from gpu4pyscf.lib.cupy_helper import tag_array as _tag_array
        from gpu4pyscf.scf import uhf as _uhf_mod
    else:
        import numpy as xp
        from pyscf import lib as _pyscf_lib

        _asarray = xp.asarray
        _tag_array = _pyscf_lib.tag_array
        _uhf_mod = None

    # Capture Coulomb J evaluator BEFORE patching mf.get_j / mf.get_jk.
    # CRITICAL: _DFHF.get_j delegates to self.get_jk(..., with_k=False), so once
    # mf.get_jk is overridden for SOSCF we must call mf.with_df.get_jk(..., with_k=False)
    # directly. In GPU4PySCF (df.py:170), with_k=False & _cderi is None routes straight
    # to df_jk.get_j (j_engine_3c2e) without ever calling with_df.build() or allocating _cderi.
    orig_mf_get_jk = mf.get_jk
    j_engine_box: Dict[str, Any] = {"opt": None, "first_j_freed": False}

    def _eval_coulomb_j(mol_in: Any, dm_2d: Any, hermi: int = 1) -> Any:
        df_obj = getattr(mf, "with_df", None)
        if df_obj is not None:
            return df_obj.get_jk(dm_2d, hermi=hermi, with_j=True, with_k=False)[0]
        if is_gpu:
            from gpu4pyscf.scf import j_engine as gpu_j_engine

            jopt = j_engine_box["opt"]
            if jopt is None or getattr(jopt, "mol", None) is not mol_in:
                tol = float(getattr(mf, "direct_scf_tol", 1e-13) or 1e-13)
                jopt = gpu_j_engine._VHFOpt(mol_in, tol).build()
                j_engine_box["opt"] = jopt
            return gpu_j_engine.get_j(mol_in, dm_2d, hermi=hermi, vhfopt=jopt)
        return orig_mf_get_jk(mol_in, dm_2d, hermi=hermi, with_j=True, with_k=False)[0]

    from .rks_rij_mixedk import configure_large_ao_diis_offload

    ni = getattr(mf, "_numint", None)
    is_pure_hf = ni is None
    is_hybrid = True if is_pure_hf else bool(ni.libxc.is_hybrid_xc(mf.xc))
    eff_free_vram_gb = float(free_vram_gb) if free_vram_gb is not None else 24.0
    diis_offloaded = configure_large_ao_diis_offload(
        mf,
        free_vram_gb=eff_free_vram_gb,
        spin=int(getattr(mol, "spin", 1) or 1),
    ) or (
        getattr(getattr(mf, "diis", None), "incore", None) is False
        or getattr(getattr(mf, "DIIS", None), "incore", None) is False
    )

    joltqc_layout = None
    k_backend = "none_pure_dft"
    state: Dict[str, Any] = {
        "k_backend": k_backend,
        "get_k_fn": None,
        "orig_get_j": _eval_coulomb_j,
        "annealer": None,
        "n_ao": n_ao,
        "max_l": max_l,
        "diis_host_offloaded": bool(diis_offloaded),
        "joltqc_error": None,
        "inc_steps_since_flush": 0,
    }

    if is_hybrid:
        if custom_get_k_factory is not None:
            k_backend = "custom_direct_k"
        elif is_gpu and config.prefer_joltqc and max_l <= config.max_l_joltqc_limit:
            test_fn, joltqc_layout, jqc_err = _try_build_joltqc_get_k(
                mol,
                cutoff_fp32=config.jk_cutoff_fp32,
                cutoff_fp64=config.coarse_cutoff_fp64,
            )
            state["joltqc_error"] = jqc_err
            if test_fn is not None:
                k_backend = "joltqc_fp32_fp64_ndm2"
                state["get_k_fn"] = test_fn
            else:
                if config.verbose_events and jqc_err:
                    print(
                        f"  [UKS-RIJ-MixedK] JoltQC unavailable ({jqc_err}); falling back to native GPU4PySCF.",
                        flush=True,
                    )
                k_backend = "native_gpu4pyscf_rys_ndm2"
                state["get_k_fn"] = _build_native_gpu4pyscf_get_k(mol)
        elif is_gpu:
            k_backend = "native_gpu4pyscf_rys_ndm2"
            state["get_k_fn"] = _build_native_gpu4pyscf_get_k(mol)
        else:
            # CPU PySCF fallback for testing without a GPU
            def _cpu_direct_k(mol_in: Any, dm_pair: Any, hermi: int = 1, omega: Optional[float] = None) -> Any:
                from pyscf.scf import hf as cpu_hf

                if omega is not None and abs(float(omega)) > 1e-10:
                    with mol_in.with_range_coulomb(float(omega)):
                        return cpu_hf.get_jk(mol_in, dm_pair, hermi=hermi, with_j=False, with_k=True)[1]
                return cpu_hf.get_jk(mol_in, dm_pair, hermi=hermi, with_j=False, with_k=True)[1]

            k_backend = "cpu_pyscf_direct_k_ndm2"
            state["get_k_fn"] = _cpu_direct_k

    state["k_backend"] = k_backend

    def _rebind_cutoff(new_cutoff_fp64: float) -> None:
        if not is_hybrid:
            return
        if custom_get_k_factory is not None:
            state["get_k_fn"] = custom_get_k_factory(new_cutoff_fp64)
        elif k_backend == "joltqc_fp32_fp64_ndm2" and joltqc_layout is not None:
            from jqc.pyscf import jk as jqc_jk

            state["get_k_fn"] = jqc_jk.generate_get_k(
                joltqc_layout,
                cutoff_fp32=config.jk_cutoff_fp32,
                cutoff_fp64=new_cutoff_fp64,
            )
        elif k_backend == "native_gpu4pyscf_rys_ndm2":
            mf.direct_scf_tol = float(new_cutoff_fp64)

    eff_target = (
        config.target_cutoff_fp64
        if config.target_cutoff_fp64 is not None
        else compute_uks_target_cutoff_fp64(n_ao)
    )
    eff_polish = (
        config.polish_cutoff_fp64
        if config.polish_cutoff_fp64 is not None
        else min(eff_target * 0.1, 1e-9)
    )

    annealer = UKSAnnealingController(
        rebind_fn=_rebind_cutoff,
        coarse_cutoff=config.coarse_cutoff_fp64 if config.enable_annealing else eff_target,
        target_cutoff=eff_target,
        polish_cutoff=eff_polish,
        final_polish_cutoff=config.final_polish_cutoff_fp64,
        max_coarse_cycles=config.anneal_max_coarse_cycles,
        coarse_de_thresh=config.anneal_coarse_de_thresh,
        coarse_grad_thresh=config.anneal_coarse_grad_thresh,
        enable_annealing=config.enable_annealing and is_hybrid,
        verbose=config.verbose_events,
    )
    annealer.initial_setup()
    state["annealer"] = annealer

    # Variational Response Binding:
    # Bind mf.get_j, mf.get_k, and mf.get_jk so SOSCF/CPHF _gen_uhf_response
    # never invokes stock _DFHF.get_jk -> with_df.build() (_cderi OOM).
    def _rij_get_j(mol_in: Any = None, dm: Any = None, hermi: int = 1, omega: Optional[float] = None) -> Any:
        if mol_in is None:
            mol_in = mf.mol
        if dm is None:
            dm = mf.make_rdm1()
        dm_a = xp.ascontiguousarray(_asarray(dm))
        if dm_a.ndim == 2:
            return _eval_coulomb_j(mol_in, dm_a, hermi=hermi)
        if dm_a.ndim == 3 and dm_a.shape[0] == 2:
            # Notice _gen_uhf_response adds vj[0] + vj[1] when dm1 has shape (2, nao, nao).
            # Return (J(dm_a[0]), J(dm_a[1])) via a single total-density contraction
            # weighted half-and-half so vj[0] + vj[1] == J(dm_a[0] + dm_a[1]) in 1 pass!
            vj_tot = _eval_coulomb_j(mol_in, xp.ascontiguousarray(dm_a[0] + dm_a[1]), hermi=hermi)
            half_j = vj_tot * 0.5
            return xp.stack([half_j, half_j], axis=0)
        return _eval_coulomb_j(mol_in, dm_a, hermi=hermi)

    def _mixedk_get_k(
        mol_in: Any = None,
        dm: Any = None,
        hermi: int = 1,
        omega: Optional[float] = None,
        lr_factor: Optional[float] = None,
        sr_factor: Optional[float] = None,
    ) -> Any:
        if mol_in is None:
            mol_in = mf.mol
        if dm is None:
            dm = mf.make_rdm1()
        dm_a = xp.ascontiguousarray(_asarray(dm))
        if not is_hybrid or state["get_k_fn"] is None:
            return xp.zeros_like(dm_a)
        om_val = 0.0 if omega is None else float(omega)
        # Support both 4-arg raw K(omega) calls (from _gen_uhf_response) and 6-arg RSH calls
        if lr_factor is None and sr_factor is None:
            squeeze = False
            if dm_a.ndim == 2:
                squeeze = True
                dm_a = xp.stack([dm_a, xp.zeros_like(dm_a)], axis=0)
            vk_out = xp.asarray(
                state["get_k_fn"](mol_in, dm_a, hermi=hermi, omega=om_val)
                if abs(om_val) > 1e-10
                else state["get_k_fn"](mol_in, dm_a, hermi=hermi)
            )
            return vk_out[0] if squeeze else vk_out
        eff_hyb = 1.0 if sr_factor is None else float(sr_factor)
        eff_alpha = eff_hyb if lr_factor is None else float(lr_factor)
        return compute_uks_weighted_k(
            get_k_fn=state["get_k_fn"],
            mol=mol_in,
            dm_pair=dm_a,
            hermi=hermi,
            omega=om_val,
            alpha=eff_alpha,
            hyb=eff_hyb,
            xp=xp,
        )

    def _rij_mixedk_get_jk(
        mol_in: Any = None,
        dm: Any = None,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
        omega: Optional[float] = None,
        lr_factor: Optional[float] = None,
        sr_factor: Optional[float] = None,
    ) -> Tuple[Any, Any]:
        vj_out = _rij_get_j(mol_in, dm, hermi=hermi, omega=omega) if with_j else None
        vk_out = (
            _mixedk_get_k(
                mol_in,
                dm,
                hermi=hermi,
                omega=omega,
                lr_factor=lr_factor,
                sr_factor=sr_factor,
            )
            if with_k
            else None
        )
        return vj_out, vk_out

    mf.get_j = _rij_get_j
    mf.get_k = _mixedk_get_k
    mf.get_jk = _rij_mixedk_get_jk

    def get_veff_uks_rij_mixedk(
        mol_in: Any = None,
        dm: Any = None,
        dm_last: Any = None,
        vhf_last: Any = None,
        hermi: int = 1,
    ) -> Any:
        if mol_in is None:
            mol_in = mf.mol
        if dm is None:
            dm = mf.make_rdm1()

        dm_arr = _asarray(dm)
        if dm_arr.ndim == 2:
            dm_arr = xp.stack([dm_arr * 0.5, dm_arr * 0.5], axis=0)
        if dm_arr.ndim != 3 or dm_arr.shape[0] != 2:
            raise ValueError(f"Expected UKS density shape (2, nao, nao), got {dm_arr.shape}")

        if not is_pure_hf and mf.grids.coords is None:
            if is_gpu:
                from gpu4pyscf.dft import rks as gpu_rks

                gpu_rks.initialize_grids(mf, mol_in, dm_arr[0] + dm_arr[1])
            else:
                mf.grids.build(with_non0tab=True)

        # 1. Dual-channel XC grids with native FP64 libxc spin-coupled derivatives
        if hermi == 2 or is_pure_hf:
            exc, vxc = 0.0, 0.0
        else:
            _, exc, vxc = ni.nr_uks(mol_in, mf.grids, mf.xc, dm_arr)
            if mf.do_nlc():
                xc_nlc = mf.xc if ni.libxc.is_nlc(mf.xc) else mf.nlc
                if is_gpu:
                    _, enlc, vnlc = ni.nr_nlc_vxc(mol_in, mf.nlcgrids, xc_nlc, dm_arr)
                    exc = float(exc) + float(enlc)
                    vxc = vxc + vnlc
                else:
                    dm_tot_nlc = dm_arr[0] + dm_arr[1]
                    _, enlc, vnlc = ni.nr_nlc_vxc(mol_in, mf.nlcgrids, xc_nlc, dm_tot_nlc)
                    exc = float(exc) + float(enlc)
                    vxc = vxc + xp.stack([vnlc, vnlc], axis=0)
            if is_gpu and n_ao >= 5500:
                try:
                    xp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

        # 2. Incremental density handling with periodic & large-step full Fock flushes
        force_flush = annealer.consume_flush_flag()
        dm_orig = dm_arr
        vj_last = None if force_flush else getattr(vhf_last, "vj", None)
        use_inc = False
        dm_last_arr = None

        if vj_last is not None and dm_last is not None and hermi == 1:
            dm_last_arr = _asarray(dm_last)
            if dm_last_arr.ndim == 2:
                dm_last_arr = xp.stack([dm_last_arr * 0.5, dm_last_arr * 0.5], axis=0)
            dm_diff = xp.ascontiguousarray(dm_arr - dm_last_arr)
            max_diff_raw = xp.max(xp.abs(dm_diff))
            max_diff = float(max_diff_raw.get()) if hasattr(max_diff_raw, "get") else float(max_diff_raw)
            if (
                max_diff <= float(config.max_inc_dm_thresh)
                and state["inc_steps_since_flush"] < int(config.max_incremental_steps)
            ):
                use_inc = True

        if use_inc and dm_last_arr is not None:
            dm_inc = dm_diff
            state["inc_steps_since_flush"] += 1
        else:
            dm_last_arr = None
            vj_last = None
            dm_inc = xp.ascontiguousarray(dm_arr)
            state["inc_steps_since_flush"] = 0

        # 3. O(N^3) RI-J on total charge density increment dP_alpha + dP_beta
        dm_tot_inc = xp.ascontiguousarray(dm_inc[0] + dm_inc[1])
        vj = _eval_coulomb_j(mol_in, dm_tot_inc, hermi=hermi)
        if is_gpu and n_ao >= 5500 and (not j_engine_box["first_j_freed"]):
            j_engine_box["first_j_freed"] = True
            try:
                xp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

        if is_gpu and _uhf_mod is not None:
            ecoul = _uhf_mod._trace_ecoul(
                vj, dm_inc, dm_last_arr, vhf_last if vj_last is not None else None
            )
        else:
            if vj_last is not None and getattr(vhf_last, "ecoul", None) is not None:
                vj_tot_prev = getattr(vhf_last, "_vj_only", None)
                vj_full = vj if vj_tot_prev is None else (vj + vj_tot_prev)
                ecoul = float(xp.einsum("ij,ji->", dm_orig[0] + dm_orig[1], vj_full).real) * 0.5
            else:
                vj_full = vj
                ecoul = float(xp.einsum("ij,ji->", dm_orig[0] + dm_orig[1], vj_full).real) * 0.5

        # 4. Single-pass dual-spin (n_dm=2) 4-center Mixed-Precision Exact Exchange K
        if is_hybrid:
            omega, alpha, hyb = (
                (0.0, 1.0, 1.0)
                if is_pure_hf
                else ni.rsh_and_hybrid_coeff(mf.xc, spin=mol_in.spin)
            )
            vk = compute_uks_weighted_k(
                get_k_fn=state["get_k_fn"],
                mol=mol_in,
                dm_pair=dm_inc,
                hermi=hermi,
                omega=omega,
                alpha=alpha,
                hyb=hyb,
                xp=xp,
            )
            vhf = vj - vk
            if vj_last is not None:
                vhf = vhf + _asarray(vj_last)
            vxc = vhf if is_pure_hf else (vxc + vhf)
            e_jk = xp.einsum("nij,nji->", dm_orig, vhf).real
            e_jk_val = float(e_jk.get()) if hasattr(e_jk, "get") else float(e_jk)
            exc = float(exc) + e_jk_val * 0.5
            if ecoul is not None:
                exc = float(exc) - float(ecoul)
        else:
            vhf = xp.stack([vj, vj], axis=0) if (is_pure_hf and vj.ndim == 2) else vj
            if vj_last is not None:
                vhf = vhf + _asarray(vj_last)
            vxc = vhf if is_pure_hf else (vxc + vhf)

        if is_gpu:
            if getattr(mf, "with_solvent", None) is not None:
                try:
                    xp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            vxc = _tag_array(vxc, ecoul=ecoul, exc=exc, vj=vhf)
        else:
            vxc = _tag_array(vxc, ecoul=ecoul, exc=exc, vj=vhf, _vj_only=vj_full)
        return vxc

    if getattr(mf, "with_solvent", None) is not None:
        from .rks_rij_mixedk import _inject_get_veff_below_solvent

        def _solute_get_veff(
            _ks: Any,
            mol_in: Any = None,
            dm: Any = None,
            dm_last: Any = None,
            vhf_last: Any = None,
            hermi: int = 1,
        ) -> Any:
            return get_veff_uks_rij_mixedk(mol_in, dm, dm_last, vhf_last, hermi)

        injected = _inject_get_veff_below_solvent(mf, _solute_get_veff)
        if not injected:
            raise RuntimeError(
                f"Failed to inject UKS-RIJ-MixedK below solvent mixin for {mf.__class__}."
            )
        state["solvent_mro_injected"] = True
    else:
        mf.get_veff = get_veff_uks_rij_mixedk
        state["solvent_mro_injected"] = False

    orig_cb = getattr(mf, "callback", None)

    def _combined_cb(envs: Dict[str, Any]) -> None:
        annealer.on_scf_cycle(envs)
        if is_gpu and diis_offloaded:
            try:
                xp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        if orig_cb is not None:
            orig_cb(envs)

    mf.callback = _combined_cb
    return state


class _EarlyOscillationStop(Exception):
    """Internal sentinel raised when SCF exhibits sustained non-descending oscillation."""


def _copy_array(arr: Any) -> Any:
    if arr is None:
        return None
    if hasattr(arr, "copy"):
        return arr.copy()
    if isinstance(arr, (tuple, list)):
        return tuple(_copy_array(x) for x in arr)
    return arr


def _compute_lowdin_factors(mol: Any) -> Tuple[Any, Any]:
    """Return symmetric Lowdin (S^1/2, S^-1/2) FP64 NumPy matrices for mol."""
    import numpy as np

    s_np = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(s_np)
    eigvals = np.maximum(eigvals, 1e-12)
    sqrt_e = np.sqrt(eigvals)
    s_half = (eigvecs * sqrt_e) @ eigvecs.T
    s_invhalf = (eigvecs / sqrt_e) @ eigvecs.T
    return s_half, s_invhalf


def _compute_lowdin_atom_spins(mol: Any, dm: Any, s_half: Any, atom_indices: Sequence[int]) -> Dict[str, float]:
    """Compute per-atom Lowdin spin populations Tr_A[S^1/2 (P_a - P_b) S^1/2] for selected atoms."""
    import numpy as np

    dm_np = np.asarray(dm.get() if hasattr(dm, "get") else dm, dtype=np.float64)
    if dm_np.ndim != 3 or dm_np.shape[0] != 2:
        return {}
    ps_low = s_half @ (dm_np[0] - dm_np[1]) @ s_half
    aoslices = mol.aoslice_by_atom()
    out: Dict[str, float] = {}
    for ia in atom_indices:
        i = int(ia)
        p0, p1 = int(aoslices[i, 2]), int(aoslices[i, 3])
        out[f"{mol.atom_symbol(i)}{i}"] = round(float(np.trace(ps_low[p0:p1, p0:p1])), 3)
    return out


def _build_flipped_spin_dm0(
    mol: Any,
    dm_hs: Any,
    flip_atoms: Sequence[int],
    s_half: Any,
    s_invhalf: Any,
) -> Any:
    """Flip alpha/beta spin density on 0-indexed atoms in the Lowdin orthogonalized basis.

    Preserves symmetry and positive semidefiniteness (eigenvalues clamped to [0, 1] in the
    Lowdin basis so meta-GGA rho/tau stay strictly non-negative on cycle 1), negates spin
    density on flipped-flipped blocks, keeps unflipped-unflipped blocks, and zeros
    flipped-unflipped cross blocks so bridging ligand spin polarization relaxes cleanly.
    """
    import numpy as np

    dm_np = np.asarray(dm_hs.get() if hasattr(dm_hs, "get") else dm_hs, dtype=np.float64)
    if dm_np.ndim != 3 or dm_np.shape[0] != 2:
        raise ValueError(f"Expected UKS high-spin dm shape (2, nao, nao), got {dm_np.shape}")
    nao = int(dm_np.shape[-1])
    natm = int(mol.natm)
    flip_set = sorted({int(a) for a in flip_atoms})
    if not flip_set or any(a < 0 or a >= natm for a in flip_set):
        raise ValueError(f"bs_flip_atoms indices out of range [0, {natm - 1}]: {list(flip_atoms)}")

    p_tot_low = s_half @ (dm_np[0] + dm_np[1]) @ s_half
    ps_low = s_half @ (dm_np[0] - dm_np[1]) @ s_half

    aoslices = mol.aoslice_by_atom()
    mask_flip = np.zeros(nao, dtype=bool)
    for ia in flip_set:
        p0, p1 = int(aoslices[ia, 2]), int(aoslices[ia, 3])
        mask_flip[p0:p1] = True
    mask_keep = ~mask_flip

    ps_new = ps_low.copy()
    ps_new[np.ix_(mask_flip, mask_flip)] *= -1.0
    ps_new[np.ix_(mask_flip, mask_keep)] = 0.0
    ps_new[np.ix_(mask_keep, mask_flip)] = 0.0

    dm_channels = []
    for raw_low in (0.5 * (p_tot_low + ps_new), 0.5 * (p_tot_low - ps_new)):
        sym_low = 0.5 * (raw_low + raw_low.T)
        w, v = np.linalg.eigh(sym_low)
        w_clip = np.clip(w, 0.0, 1.0)
        p_clip = (v * w_clip) @ v.T
        dm_ao = s_invhalf @ p_clip @ s_invhalf
        dm_channels.append(0.5 * (dm_ao + dm_ao.T))
    return np.stack(dm_channels, axis=0)


def _apply_spin_smearing_inplace(mf: Any, sigma_ha: float, is_gpu: bool) -> bool:
    """Enable spin-fixed Fermi smearing on GPU4PySCF or CPU PySCF UKS object."""
    try:
        if is_gpu:
            from gpu4pyscf.scf import smearing as gpu_smearing

            gpu_smearing.smearing_(mf, sigma=float(sigma_ha), method="fermi", fix_spin=True)
        else:
            from pyscf.scf import addons as cpu_addons

            mf_sm = cpu_addons.smearing_(mf, sigma=float(sigma_ha), method="fermi", fix_spin=True)
            mf.__class__ = mf_sm.__class__
            mf.__dict__ = mf_sm.__dict__
        return True
    except Exception:
        return False


def _remove_spin_smearing_inplace(mf: Any) -> None:
    """Cleanly restore zero-temperature integer occupations on a smeared UKS object."""
    if hasattr(mf, "sigma"):
        mf.sigma = 0.0
    if hasattr(mf, "undo_smearing"):
        try:
            clean = mf.undo_smearing()
            mf.__class__ = clean.__class__
            mf.__dict__ = clean.__dict__
        except Exception:
            pass


def run_uks_with_convergence_guard(
    mf: Any,
    config: Optional[UKSRIJMixedKConfig] = None,
    custom_get_k_factory: Optional[Callable[[float], Callable[..., Any]]] = None,
    task_spec: Optional[Dict[str, Any]] = None,
    free_vram_gb: Optional[float] = None,
) -> UKSSolveResult:
    """Run adaptive dual-channel UKS with physical VRAM tracking and 3-tier TM guard."""
    if config is None:
        config = UKSRIJMixedKConfig()

    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__

    def _free_and_used_vram_gb() -> Tuple[float, float]:
        if not is_gpu:
            return (21.8, 0.0)
        import cupy as cp

        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return (
            max(0.0, free_b / (1024.0 ** 3)),
            max(0.0, (total_b - free_b) / (1024.0 ** 3)),
        )

    def _used_vram_gb() -> float:
        return _free_and_used_vram_gb()[1]

    live_free_gb = float(free_vram_gb) if free_vram_gb is not None else _free_and_used_vram_gb()[0]
    mol = mf.mol
    n_ao = int(mol.nao_nr())
    spec = task_spec or {}
    active_frac = float(spec.get("pair_frac_lt6a") if spec.get("pair_frac_lt6a") is not None else 1.0)
    route_mode, _, _, _ = select_uks_route(
        n_ao=n_ao,
        xc=str(spec.get("xc", getattr(mf, "xc", "b3lyp"))),
        spin=int(spec.get("spin", getattr(mol, "spin", 1))),
        method=str(spec.get("method", "df-dft")),
        solvent=spec.get("solvent"),
        grad_requested=bool(spec.get("grad", spec.get("grad_requested", False))),
        active_pair_fraction=active_frac,
        free_vram_gb=live_free_gb,
        config=config,
    )

    from .rks_rij_mixedk import configure_large_ao_diis_offload

    configure_large_ao_diis_offload(
        mf,
        free_vram_gb=live_free_gb,
        spin=int(getattr(mol, "spin", 1) or 1),
    )

    if route_mode == "UKS_RIJ_MIXEDK":
        state = apply_uks_rij_mixedk(
            mf,
            config=config,
            custom_get_k_factory=custom_get_k_factory,
            free_vram_gb=live_free_gb,
        )
    else:
        state = {
            "k_backend": "in_memory_df_uks",
            "annealer": None,
            "joltqc_error": None,
        }

    orig_max_cycle = int(getattr(mf, "max_cycle", 100))
    orig_diis_start = int(getattr(mf, "diis_start_cycle", 1))
    orig_diis_space = int(getattr(mf, "diis_space", 8))
    orig_conv_tol = float(getattr(mf, "conv_tol", 1e-9))

    def _reset_diis_offload() -> None:
        configure_large_ao_diis_offload(mf, free_vram_gb=live_free_gb, spin=max(1, int(getattr(mol, "spin", 1) or 1)))

    # The iteration policy (sentinels, best-iterate snapshot, rescue ladders) lives in
    # src/solver/scf_convergence_controller.py; this driver keeps the engine wiring and the
    # broken-symmetry protocol only.
    ctl = ScfController(
        mf,
        profile_from_mf(mf, task_spec=spec, route_tag=route_mode),
        config=config_from_uks(config),
        annealer=state["annealer"],
        diis_reset_fn=_reset_diis_offload,
        vram_probe=_used_vram_gb,
    )
    bs_flip_raw = spec.get("bs_flip_atoms")
    bs_active = bool(bs_flip_raw)
    bs_protocol = str(spec.get("bs_protocol", "hs_flip")).strip().lower()
    hs_cycles = 0
    s_half_bs: Any = None
    bs_metal_indices: List[int] = []
    bs_flip_atoms: List[int] = []
    init_policy = "default"

    def _bs_log(msg: str) -> None:
        import sys

        print(msg, flush=True)
        mf_out = getattr(mf, "stdout", None)
        if mf_out is not None and mf_out is not sys.stdout and hasattr(mf_out, "write"):
            try:
                mf_out.write(msg + "\n")
                mf_out.flush()
            except Exception:
                pass

    if is_gpu:
        import cupy as cp

        cp.cuda.Device().synchronize()

    peak_gb = _used_vram_gb()
    t0 = time.perf_counter()

    if bs_active:
        from pyscf import gto as _pyscf_gto

        bs_flip_atoms = sorted({int(a) for a in bs_flip_raw})
        bs_hs_raw = spec.get("bs_high_spin")
        if bs_hs_raw is None:
            raise ValueError("bs_high_spin must be specified when bs_flip_atoms is set.")
        bs_hs = int(bs_hs_raw)
        orig_spin = int(mol.spin)
        nelec_tot = int(mol.nelectron)
        if bs_hs <= orig_spin or (nelec_tot + bs_hs) % 2 != 0:
            raise ValueError(
                f"Invalid bs_high_spin={bs_hs} for target spin={orig_spin}, nelectron={nelec_tot}."
            )
        if bs_protocol not in ("hs_flip", "direct_sad"):
            raise ValueError(f"Invalid bs_protocol={bs_protocol!r}; expected 'hs_flip' or 'direct_sad'.")
        bs_metal_indices = sorted(
            set(bs_flip_atoms)
            | {i for i in range(int(mol.natm)) if 21 <= int(_pyscf_gto.charge(mol.atom_symbol(i))) <= 80}
        )
        s_half_bs, s_invhalf_bs = _compute_lowdin_factors(mol)
        orig_nelec = getattr(mf, "_nelec", None)
        target_nelec = ((nelec_tot + orig_spin) // 2, (nelec_tot - orig_spin) // 2)
        dm_bs_np: Any = None
        ctl.begin()

        if bs_protocol == "hs_flip":
            hs_tol = float(spec.get("bs_hs_conv_tol", 1e-5))
            hs_max_cyc = int(spec.get("bs_hs_max_cycle", 100))
            hs_lshift = float(spec.get("bs_hs_level_shift", 0.15))
            hs_damp = float(spec.get("bs_hs_damp", 0.20))
            _bs_log(
                f"[BS-DFT Step 1/2] Converging high-spin state (spin={bs_hs}, "
                f"conv_tol={hs_tol:.1e}, max_cycle={hs_max_cyc}, lshift={hs_lshift:.2f}, damp={hs_damp:.2f}, "
                f"guess=metal-localized SAD)..."
            )
            t_hs0 = time.perf_counter()
            try:
                mol.spin = bs_hs
                mf.nelec = ((nelec_tot + bs_hs) // 2, (nelec_tot - bs_hs) // 2)
                hs_guess = build_metal_spin_sad_guess(mol, metal_spin_signs(mol), mf.nelec, use_gpu=is_gpu)
                ctl.run_pass(
                    dm0=hs_guess,
                    overrides={
                        "conv_tol": hs_tol,
                        "max_cycle": hs_max_cyc,
                        "level_shift": hs_lshift,
                        "damp": hs_damp,
                        "diis_start_cycle": max(orig_diis_start, 4),
                    },
                    tag="bs_high_spin",
                    sentinels=False,
                )
                del hs_guess
                if not bool(getattr(mf, "converged", False)):
                    dm_hs_seed = ctl.best_restart_dm()
                    if apply_fermi_smearing_inplace(mf, config.smearing_sigma_ha, is_gpu):
                        mf.diis = True
                        configure_large_ao_diis_offload(mf, free_vram_gb=live_free_gb, spin=bs_hs)
                        if state["annealer"] is not None:
                            state["annealer"].needs_full_flush = True
                        try:
                            ctl.run_pass(
                                dm0=dm_hs_seed,
                                overrides={
                                    "conv_tol": hs_tol,
                                    "max_cycle": 40,
                                    "level_shift": max(hs_lshift, 0.25),
                                    "damp": max(hs_damp, 0.30),
                                    "diis_start_cycle": int(config.damp_diis_start_cycle),
                                },
                                tag="bs_high_spin_smear",
                                sentinels=False,
                                swallow=True,
                            )
                        finally:
                            remove_smearing_inplace(mf)
                    del dm_hs_seed
                if is_gpu:
                    cp.cuda.Device().synchronize()
                peak_gb = max(peak_gb, _used_vram_gb())
                e_hs = float(getattr(mf, "e_tot", float("nan")) or float("nan"))
                hs_conv = bool(getattr(mf, "converged", False))
                hs_best_grad = float(ctl.snapshot.best_grad)
                dm_hs = _copy_array(mf.make_rdm1()) if hs_conv else ctl.best_restart_dm()
                try:
                    hs_ss = float(mf.spin_square()[0])
                except Exception:
                    hs_ss = float("nan")
            finally:
                mol.spin = orig_spin
                mf.nelec = orig_nelec
                mf.diis_space = orig_diis_space

            hs_cycles = int(ctl.n_cycles)
            t_hs = time.perf_counter() - t_hs0
            hs_spins = _compute_lowdin_atom_spins(mol, dm_hs, s_half_bs, bs_metal_indices)
            _bs_log(
                f"[BS-DFT Step 1/2 DONE] converged={hs_conv} | E_hs={e_hs:.8f} Eh | "
                f"cycles={hs_cycles} | t={t_hs:.2f}s | <S^2>={hs_ss:.4f} | best |g|={hs_best_grad:.3e} | "
                f"metal_spins={hs_spins}"
            )
            # A converged or nearly converged high-spin reference is flipped; otherwise the
            # target spin pattern is imposed directly on metal-localized atomic densities.
            if hs_conv or hs_best_grad < float(ctl.cfg.smear_grad_gate):
                dm_bs_np = _build_flipped_spin_dm0(mol, dm_hs, bs_flip_atoms, s_half_bs, s_invhalf_bs)
                init_policy = "metal_sad_hs+lowdin_flip"
            else:
                init_policy = "metal_sad_hs+direct_bs_sad"
                _bs_log("[BS-DFT] High-spin reference unusable; switching to the direct broken-symmetry SAD guess.")
            del dm_hs
        else:
            init_policy = "direct_bs_sad"

        if dm_bs_np is None:
            dm0_bs = build_metal_spin_sad_guess(
                mol, metal_spin_signs(mol, bs_flip_atoms, broken_symmetry=True), target_nelec, use_gpu=is_gpu
            )
        else:
            dm0_bs = cp.asarray(dm_bs_np) if is_gpu else dm_bs_np
        bs0_spins = _compute_lowdin_atom_spins(mol, dm0_bs, s_half_bs, bs_metal_indices)
        _bs_log(
            f"[BS-DFT Guess] policy={init_policy} | flipped 0-idx atoms={bs_flip_atoms} | "
            f"target spin={orig_spin} | init_metal_spins={bs0_spins}"
        )
        del dm_bs_np, s_invhalf_bs

        # Clear Step 1 DIIS/snapshot/incremental-Fock state so Step 2 never mixes high-spin iterates.
        mf.diis = True
        _reset_diis_offload()
        mf.scf_summary = {}
        mf.mo_coeff = None
        mf.mo_occ = None
        mf.mo_energy = None
        mf.converged = False
        mf.e_tot = 0.0
        ctl.reset_tracking()
        if "inc_steps_since_flush" in state:
            state["inc_steps_since_flush"] = 0
        if state["annealer"] is not None:
            state["annealer"].force_stage(1, cycle=hs_cycles)
            state["annealer"].last_e_tot = None

        step2_lshift = float(spec.get("bs_step2_level_shift", 0.10))
        step2_damp = float(spec.get("bs_step2_damp", 0.20))
        step2_overrides: Optional[Dict[str, Any]] = None
        if step2_lshift > 0.0 or step2_damp > 0.0:
            step2_overrides = {
                "level_shift": step2_lshift,
                "damp": step2_damp,
                "diis_start_cycle": max(orig_diis_start, 4),
            }
        _bs_log(
            f"[BS-DFT Step 2/2] Converging target broken-symmetry state (spin={orig_spin}, "
            f"conv_tol={orig_conv_tol:.1e}, max_cycle={orig_max_cycle}, "
            f"lshift={step2_lshift:.2f}, damp={step2_damp:.2f})..."
        )
        ctl.init_guess_policy = init_policy
        res = ctl.solve(
            dm0=dm0_bs,
            first_pass_overrides=step2_overrides,
            enable_rescue=bool(config.enable_convergence_guard),
            polish_after_shifted_first_pass=True,
        )
        del dm0_bs
    else:
        res = ctl.solve(enable_rescue=bool(config.enable_convergence_guard))

    if is_gpu:
        cp.cuda.Device().synchronize()
    peak_gb = max(peak_gb, _used_vram_gb(), float(res.peak_vram_gb))
    t_steady = time.perf_counter() - t0
    e_tot = float(res.e_tot_ha)

    try:
        ss, mult = mf.spin_square()
        s_squared = float(ss)
        two_s_plus_1 = float(mult)
    except Exception:
        s_squared = float("nan")
        two_s_plus_1 = float("nan")

    total_cycles = int(res.n_cycles)
    guard_strategy = res.guard_strategy
    if bs_active:
        bs_tag = "bs_flip" if init_policy.endswith("lowdin_flip") else "bs_direct_sad"
        guard_strategy = bs_tag if guard_strategy == "none" else f"{bs_tag}+{guard_strategy}"
        try:
            final_spins = _compute_lowdin_atom_spins(mol, mf.make_rdm1(), s_half_bs, bs_metal_indices)
        except Exception:
            final_spins = {}
        _bs_log(
            f"[BS-DFT Step 2/2 DONE] converged={bool(res.converged)} | "
            f"E_bs={e_tot:.8f} Eh | cycles={total_cycles - hs_cycles} (total={total_cycles}) | "
            f"t_total={t_steady:.2f}s | <S^2>={s_squared:.4f} | strategy={guard_strategy} | "
            f"path={res.strategy_path} | final_metal_spins={final_spins}"
        )

    anneal_events = list(state["annealer"].events) if state["annealer"] is not None else []
    return UKSSolveResult(
        converged=bool(res.converged),
        e_tot_ha=e_tot,
        s_squared=round(s_squared, 6) if math.isfinite(s_squared) else float("nan"),
        two_s_plus_1=round(two_s_plus_1, 6) if math.isfinite(two_s_plus_1) else float("nan"),
        n_cycles=total_cycles,
        t_steady_s=round(t_steady, 4),
        peak_vram_gb=round(peak_gb, 3),
        k_backend=str(state["k_backend"]),
        used_convergence_guard=bool(res.used_rescue),
        guard_strategy=guard_strategy,
        anneal_events=anneal_events,
        route_mode=route_mode,
        joltqc_error=state.get("joltqc_error"),
        soscf_error=res.soscf_error,
        init_guess_policy=init_policy,
        scf_control=res.record_fields(),
    )
