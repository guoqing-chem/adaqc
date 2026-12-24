"""Closed-shell RKS-RIJ-MixedK solver engine with variational response binding.

Provides the closed-shell (spin == 0) symmetric
counterpart to ``src/solver/uks_rij_mixedk.py`` for large-system hybrid and
range-separated hybrid DFT:

  1. Coulomb (J): O(N^3) direct streaming RI-J via ``mf.with_df.get_jk(..., with_k=False)``
     (routing directly to ``j_engine_3c2e`` on GPU without ever invoking
     ``with_df.build()`` or allocating O(N_aux * N_AO^2) ``_cderi`` tensors).
  2. Exact Exchange (K): O(N^2) single-pass (n_dm = 1) JoltQC FP32/FP64
     mixed-precision 4-center direct-K with calm-gated four-stage dynamic
     screening-cutoff annealing (finishing at 1e-10) and periodic/large-step
     non-incremental full Fock flushes. Automatically falls back to native
     ``gpu4pyscf.scf.jk.get_k`` when JoltQC is unavailable or ``max_l >= 4``.
  3. Variational Response & Solvent MRO Binding: Overrides ``mf.get_j``,
     ``mf.get_k``, and ``mf.get_jk`` alongside ``mf.get_veff`` (injected cleanly
     below PySCF/GPU4PySCF ``SCFWithSolvent`` when SMD/PCM implicit solvation is
     attached) so second-order SOSCF/CPHF orbital-Hessian actions and implicit
     solvent potentials share the exact same low-VRAM RIJ-MixedK Hamiltonian.
  4. Native Grid Integrity: Preserves native GPU4PySCF FP64 ``nr_rks`` and
     ``nr_nlc_vxc`` (VV10) grid layouts untouched so downstream analytic nuclear
     gradients (``gpu4pyscf.grad.rks``) execute with 100% grid compatibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Tuple

from .scf_convergence_controller import ScfController, profile_from_mf
from .uks_rij_mixedk import UKSAnnealingController


@dataclass
class RKSRIJMixedKConfig:
    """Configuration for closed-shell RKS-RIJ-MixedK SCF and dynamic annealing."""

    jk_cutoff_fp32: float = 1e-12
    coarse_cutoff_fp64: float = 1e-6
    target_cutoff_fp64: Optional[float] = None
    polish_cutoff_fp64: Optional[float] = None
    final_polish_cutoff_fp64: float = 1e-10
    enable_annealing: bool = True
    anneal_max_coarse_cycles: int = 10
    anneal_coarse_de_thresh: float = 1e-2
    anneal_coarse_grad_thresh: float = 2e-1
    max_incremental_steps: int = 12
    max_inc_dm_thresh: float = 0.25
    prefer_joltqc: bool = True
    max_l_joltqc_limit: int = 4
    enable_soscf_fallback: bool = True
    soscf_max_cycles: int = 20
    verbose_events: bool = False
    free_vram_gb_hint: float = 24.0


def configure_large_ao_diis_offload(
    mf: Any,
    free_vram_gb: float = 24.0,
    spin: int = 0,
    nao_threshold_universal: int = 7500,
    nao_threshold_constrained: int = 5500,
    reserved_vram_gb: float = 0.0,
) -> bool:
    """Offload GPU4PySCF CDIIS history buffers to Host RAM on large-AO systems.

    Verified against GPU4PySCF 1.9.3 (gpu4pyscf/scf/diis.py:41 and lib/diis.py:116):
      - Setting ``mf.diis_file`` raises ``AssertionError: assert filename is None``.
      - Setting ``CDIIS.incore = False`` (via subclassing ``mf.DIIS`` or setting
        ``mf.diis.incore = False``) stores all ``(x_k, e_k)`` DIIS history vectors
        in Host RAM while preserving ``Corth`` and native-FP64 ``eigh``, saving
        VRAM whenever DIIS storage exceeds 15% of remaining free GPU memory.
    """
    _ = (nao_threshold_universal, nao_threshold_constrained)  # accepted but unused
    mol = getattr(mf, "mol", None)
    if mol is None:
        return False
    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__
    if not is_gpu:
        return False
    n_ao = int(mol.nao_nr())
    is_open = int(spin or getattr(mol, "spin", 0) or 0) != 0
    diis_space = max(1, int(getattr(mf, "diis_space", 8) or 8))
    spin_fac = 2.0 if is_open else 1.0
    est_diis_gb = (float(diis_space) * 2.0 * spin_fac * float(n_ao * n_ao) * 8.0) / (1024.0 ** 3)
    avail_after_reserved_gb = max(1.0, float(free_vram_gb) - max(0.0, float(reserved_vram_gb)))
    needs_offload = (n_ao >= 3000) and (est_diis_gb > 0.15 * avail_after_reserved_gb)
    if not needs_offload:
        return False

    diis_inst = getattr(mf, "diis", None)
    if diis_inst is not None and not isinstance(diis_inst, bool) and hasattr(diis_inst, "incore"):
        diis_inst.incore = False
        return True

    diis_cls = getattr(mf, "DIIS", None)
    if isinstance(diis_cls, type) and hasattr(diis_cls, "incore"):
        if getattr(diis_cls, "incore", None) is False:
            return True

        class _HostOffloadCDIIS(diis_cls):  # type: ignore[valid-type,misc]
            incore = False

        _HostOffloadCDIIS.__name__ = f"HostOffload_{diis_cls.__name__}"
        mf.DIIS = _HostOffloadCDIIS
        return True
    return False


@dataclass
class RKSSolveResult:
    """Structured result for a closed-shell RKS calculation."""

    converged: bool
    e_tot_ha: float
    n_cycles: int
    t_steady_s: float
    peak_vram_gb: float
    k_backend: str
    used_soscf_fallback: bool = False
    anneal_events: List[Dict[str, Any]] = field(default_factory=list)
    route_mode: str = "RKS_RIJ_MIXEDK"
    solvent_mro_injected: bool = False
    joltqc_error: Optional[str] = None
    soscf_error: Optional[str] = None
    guard_strategy: str = "none"
    scf_control: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_rks_target_cutoff_fp64(n_ao: int) -> float:
    """Select scale-aware FP64 promotion cutoff for closed-shell 4-center K."""
    if n_ao <= 800:
        return 1e-8
    if n_ao <= 1800:
        return 3e-8
    return 1.5e-8


def compute_rks_weighted_k(
    get_k_fn: Callable[..., Any],
    mol: Any,
    dm: Any,
    hermi: int = 1,
    omega: float = 0.0,
    alpha: float = 0.0,
    hyb: float = 0.0,
    xp: Any = None,
) -> Any:
    """Compute weighted closed-shell exact exchange matrix matching GPU4PySCF 1.9.3:

        K_weighted = hyb * K(0) + (alpha - hyb) * K(omega)
    """
    if xp is None:
        import numpy as np

        xp = np

    dm_arr = xp.ascontiguousarray(dm)
    has_sr_full = abs(float(hyb)) > 1e-12
    has_lr = abs(float(omega)) > 1e-10 and abs(float(alpha) - float(hyb)) > 1e-12

    if not has_sr_full and not has_lr:
        return xp.zeros_like(dm_arr)

    vk = None
    if has_sr_full:
        vk_0 = xp.asarray(get_k_fn(mol, dm_arr, hermi=hermi))
        vk = vk_0 * float(hyb)
    if has_lr:
        vk_lr = xp.asarray(get_k_fn(mol, dm_arr, hermi=hermi, omega=float(omega)))
        term_lr = vk_lr * float(alpha - hyb)
        vk = term_lr if vk is None else (vk + term_lr)
    return vk


def _get_mol_max_l(mol: Any) -> int:
    if mol.nbas <= 0:
        return 0
    return max(int(mol.bas_angular(i)) for i in range(mol.nbas))


def _try_build_joltqc_rks_get_k(
    mol: Any,
    cutoff_fp32: float,
    cutoff_fp64: float,
) -> Tuple[Optional[Callable[..., Any]], Optional[Any], Optional[str]]:
    """Build JoltQC n_dm=1 mixed-precision 4-center get_k callable if available."""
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


def _build_native_gpu4pyscf_rks_get_k(mol: Any) -> Callable[..., Any]:
    """Fallback n_dm=1 4-center direct-K via native GPU4PySCF scf.jk."""
    from gpu4pyscf.scf import jk as gpu_jk

    vhfopt_cache: Dict[float, Any] = {}

    def _native_get_k(mol_in: Any, dm_in: Any, hermi: int = 1, omega: Optional[float] = None) -> Any:
        om_key = 0.0 if omega is None else float(omega)
        if om_key not in vhfopt_cache:
            if om_key == 0.0:
                vhfopt_cache[om_key] = gpu_jk._VHFOpt(mol_in).build()
            else:
                with mol_in.with_range_coulomb(om_key):
                    vhfopt_cache[om_key] = gpu_jk._VHFOpt(mol_in).build()
        return gpu_jk.get_k(
            mol_in,
            dm_in,
            hermi=hermi,
            vhfopt=vhfopt_cache[om_key],
            omega=omega,
        )

    return _native_get_k


def _inject_get_veff_below_solvent(mf_target: Any, custom_get_veff: Callable[..., Any]) -> bool:
    """Insert custom get_veff below PySCF/GPU4PySCF SCFWithSolvent mixin in MRO.

    Ensures ``SCFWithSolvent.get_veff`` continues to invoke ``super().get_veff``
    for the solute Hamiltonian and cleanly appends ``e_solvent`` and ``v_solvent``
    without double-counting or discarding implicit solvent cavity potentials.
    """
    cls = mf_target.__class__

    def _is_solv_cls(c: type) -> bool:
        mod = (getattr(c, "__module__", "") or "").lower()
        name = (getattr(c, "__name__", "") or "").lower()
        return ("solvent" in mod) or ("solvation" in name) or name.startswith(("pcm", "smd"))

    non_solv_bases = [b for b in cls.__bases__ if not _is_solv_cls(b)]
    if not non_solv_bases:
        return False

    base_cls = non_solv_bases[0]

    class _RIJMixedKSoluteBase(base_cls):  # type: ignore[valid-type,misc]
        def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
            return custom_get_veff(self, mol, dm, dm_last, vhf_last, hermi)

    new_bases = tuple(_RIJMixedKSoluteBase if b is base_cls else b for b in cls.__bases__)
    cdict = {k: v for k, v in cls.__dict__.items() if k not in ("__dict__", "__weakref__")}
    mf_target.__class__ = type(f"RIJMixedK_{cls.__name__}", new_bases, cdict)
    return True


def apply_rks_rij_mixedk(
    mf: Any,
    config: Optional[RKSRIJMixedKConfig] = None,
    custom_get_k_factory: Optional[Callable[[float], Callable[..., Any]]] = None,
) -> Dict[str, Any]:
    """Patch a closed-shell GPU4PySCF (or CPU PySCF) DFRKS/RKS object to run RIJ-MixedK.

    Overrides ``get_veff`` (MRO-safe under implicit solvents) as well as
    ``mf.get_j``, ``mf.get_k``, and ``mf.get_jk`` so SOSCF/CPHF orbital-Hessian
    response actions never trigger ``with_df.build()`` 3-center ``_cderi`` OOMs.
    """
    if config is None:
        config = RKSRIJMixedKConfig()

    mol = mf.mol
    if int(getattr(mol, "spin", 0)) != 0:
        raise ValueError(f"apply_rks_rij_mixedk requires closed-shell spin == 0, got spin={mol.spin}")

    n_ao = int(mol.nao_nr())
    max_l = _get_mol_max_l(mol)
    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__

    if is_gpu:
        import cupy as xp
        from gpu4pyscf.lib.cupy_helper import asarray as _asarray
        from gpu4pyscf.lib.cupy_helper import tag_array as _tag_array
        from gpu4pyscf.scf import hf as _hf_mod
    else:
        import numpy as xp
        from pyscf import lib as _pyscf_lib

        _asarray = xp.asarray
        _tag_array = _pyscf_lib.tag_array
        _hf_mod = None

    orig_mf_get_jk = mf.get_jk
    j_engine_box: Dict[str, Any] = {"opt": None, "first_j_freed": False}

    def _eval_coulomb_j(mol_in: Any, dm_in: Any, hermi: int = 1) -> Any:
        df_obj = getattr(mf, "with_df", None)
        if df_obj is not None:
            return df_obj.get_jk(dm_in, hermi=hermi, with_j=True, with_k=False)[0]
        if is_gpu:
            from gpu4pyscf.scf import j_engine as gpu_j_engine

            jopt = j_engine_box["opt"]
            if jopt is None or getattr(jopt, "mol", None) is not mol_in:
                tol = float(getattr(mf, "direct_scf_tol", 1e-13) or 1e-13)
                jopt = gpu_j_engine._VHFOpt(mol_in, tol).build()
                j_engine_box["opt"] = jopt
            return gpu_j_engine.get_j(mol_in, dm_in, hermi=hermi, vhfopt=jopt)
        return orig_mf_get_jk(mol_in, dm_in, hermi=hermi, with_j=True, with_k=False)[0]

    ni = getattr(mf, "_numint", None)
    is_pure_hf = ni is None
    is_hybrid = True if is_pure_hf else bool(ni.libxc.is_hybrid_xc(mf.xc))
    diis_offloaded = configure_large_ao_diis_offload(
        mf,
        free_vram_gb=float(getattr(config, "free_vram_gb_hint", 24.0)),
        spin=0,
    ) or (
        getattr(getattr(mf, "diis", None), "incore", None) is False
        or getattr(getattr(mf, "DIIS", None), "incore", None) is False
    )

    joltqc_layout = None
    k_backend = "none_pure_dft"
    state: Dict[str, Any] = {
        "mode": "RKS_RIJ_MIXEDK",
        "k_backend": k_backend,
        "get_k_fn": None,
        "orig_get_j": _eval_coulomb_j,
        "annealer": None,
        "n_ao": n_ao,
        "max_l": max_l,
        "solvent_mro_injected": False,
        "diis_host_offloaded": bool(diis_offloaded),
        "joltqc_error": None,
        "inc_steps_since_flush": 0,
    }

    if is_hybrid:
        if custom_get_k_factory is not None:
            k_backend = "custom_direct_k"
        elif is_gpu and config.prefer_joltqc and max_l <= config.max_l_joltqc_limit:
            test_fn, joltqc_layout, jqc_err = _try_build_joltqc_rks_get_k(
                mol,
                cutoff_fp32=config.jk_cutoff_fp32,
                cutoff_fp64=config.coarse_cutoff_fp64,
            )
            state["joltqc_error"] = jqc_err
            if test_fn is not None:
                k_backend = "joltqc_fp32_fp64_ndm1"
                state["get_k_fn"] = test_fn
            else:
                k_backend = "native_gpu4pyscf_rys_ndm1"
                state["get_k_fn"] = _build_native_gpu4pyscf_rks_get_k(mol)
        elif is_gpu:
            k_backend = "native_gpu4pyscf_rys_ndm1"
            state["get_k_fn"] = _build_native_gpu4pyscf_rks_get_k(mol)
        else:
            def _cpu_direct_k(mol_in: Any, dm_in: Any, hermi: int = 1, omega: Optional[float] = None) -> Any:
                from pyscf.scf import hf as cpu_hf

                if omega is not None and abs(float(omega)) > 1e-10:
                    with mol_in.with_range_coulomb(float(omega)):
                        return cpu_hf.get_jk(mol_in, dm_in, hermi=hermi, with_j=False, with_k=True)[1]
                return cpu_hf.get_jk(mol_in, dm_in, hermi=hermi, with_j=False, with_k=True)[1]

            k_backend = "cpu_pyscf_direct_k_ndm1"
            state["get_k_fn"] = _cpu_direct_k

    state["k_backend"] = k_backend

    def _rebind_cutoff(new_cutoff_fp64: float) -> None:
        if not is_hybrid:
            return
        if custom_get_k_factory is not None:
            state["get_k_fn"] = custom_get_k_factory(new_cutoff_fp64)
        elif k_backend == "joltqc_fp32_fp64_ndm1" and joltqc_layout is not None:
            from jqc.pyscf import jk as jqc_jk

            state["get_k_fn"] = jqc_jk.generate_get_k(
                joltqc_layout,
                cutoff_fp32=config.jk_cutoff_fp32,
                cutoff_fp64=new_cutoff_fp64,
            )
        elif k_backend == "native_gpu4pyscf_rys_ndm1":
            mf.direct_scf_tol = float(new_cutoff_fp64)

    eff_target = (
        config.target_cutoff_fp64
        if config.target_cutoff_fp64 is not None
        else compute_rks_target_cutoff_fp64(n_ao)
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

    def _rij_get_j(mol_in: Any = None, dm: Any = None, hermi: int = 1, omega: Optional[float] = None) -> Any:
        if mol_in is None:
            mol_in = mf.mol
        if dm is None:
            dm = mf.make_rdm1()
        dm_a = xp.ascontiguousarray(_asarray(dm))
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
        if lr_factor is None and sr_factor is None:
            return xp.asarray(
                state["get_k_fn"](mol_in, dm_a, hermi=hermi, omega=om_val)
                if abs(om_val) > 1e-10
                else state["get_k_fn"](mol_in, dm_a, hermi=hermi)
            )
        eff_hyb = 1.0 if sr_factor is None else float(sr_factor)
        eff_alpha = eff_hyb if lr_factor is None else float(lr_factor)
        return compute_rks_weighted_k(
            get_k_fn=state["get_k_fn"],
            mol=mol_in,
            dm=dm_a,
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

    def get_veff_rks_rij_mixedk(
        ks: Any,
        mol_in: Any = None,
        dm: Any = None,
        dm_last: Any = None,
        vhf_last: Any = None,
        hermi: int = 1,
    ) -> Any:
        if mol_in is None:
            mol_in = ks.mol
        if dm is None:
            dm = ks.make_rdm1()

        dm_arr = xp.ascontiguousarray(_asarray(dm))
        if not is_pure_hf and ks.grids.coords is None:
            if is_gpu:
                from gpu4pyscf.dft import rks as gpu_rks

                gpu_rks.initialize_grids(ks, mol_in, dm_arr)
            else:
                ks.grids.build(with_non0tab=True)

        if hermi == 2 or is_pure_hf:
            exc, vxc = 0.0, 0.0
        else:
            _, exc, vxc = ni.nr_rks(mol_in, ks.grids, ks.xc, dm_arr)
            if ks.do_nlc():
                xc_nlc = ks.xc if ni.libxc.is_nlc(ks.xc) else ks.nlc
                _, enlc, vnlc = ni.nr_nlc_vxc(mol_in, ks.nlcgrids, xc_nlc, dm_arr)
                exc = float(exc) + float(enlc)
                vxc = vxc + vnlc
            if is_gpu and n_ao >= 5500:
                try:
                    xp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

        force_flush = annealer.consume_flush_flag()
        dm_orig = dm_arr
        vj_last = None if force_flush else getattr(vhf_last, "vj", None)
        use_inc = False
        dm_last_arr = None

        if (
            vj_last is not None
            and dm_last is not None
            and not isinstance(dm_last, (int, float))
            and hermi == 1
            and dm_orig.ndim == 2
        ):
            dm_last_arr = xp.ascontiguousarray(_asarray(dm_last))
            dm_diff = xp.ascontiguousarray(dm_orig - dm_last_arr)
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
            dm_inc = dm_orig
            state["inc_steps_since_flush"] = 0

        vj = _eval_coulomb_j(mol_in, dm_inc, hermi=hermi)
        if is_gpu and n_ao >= 5500 and (not j_engine_box["first_j_freed"]):
            j_engine_box["first_j_freed"] = True
            try:
                xp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

        if is_gpu and _hf_mod is not None:
            ecoul = _hf_mod._trace_ecoul(
                vj, dm_inc, dm_last_arr, vhf_last if vj_last is not None else None
            )
        else:
            if dm_orig.ndim == 2:
                if vj_last is not None and getattr(vhf_last, "_vj_only", None) is not None:
                    vj_full = vj + getattr(vhf_last, "_vj_only")
                else:
                    vj_full = vj
                ecoul = float(xp.einsum("ij,ji->", dm_orig, vj_full).real) * 0.5
            else:
                vj_full = vj
                ecoul = None

        if is_hybrid:
            omega, alpha, hyb = (
                (0.0, 1.0, 1.0)
                if is_pure_hf
                else ni.rsh_and_hybrid_coeff(ks.xc, spin=mol_in.spin)
            )
            vk = compute_rks_weighted_k(
                get_k_fn=state["get_k_fn"],
                mol=mol_in,
                dm=dm_inc,
                hermi=hermi,
                omega=omega,
                alpha=alpha,
                hyb=hyb,
                xp=xp,
            )
            vhf = vj - 0.5 * vk
            if vj_last is not None:
                vhf = vhf + _asarray(vj_last)
            vxc = vhf if is_pure_hf else (vxc + vhf)
            if dm_orig.ndim == 2:
                e_jk = xp.einsum("ij,ji->", dm_orig, vhf).real
                e_jk_val = float(e_jk.get()) if hasattr(e_jk, "get") else float(e_jk)
                exc = float(exc) + e_jk_val * 0.5
                if ecoul is not None:
                    exc = float(exc) - float(ecoul)
        else:
            vhf = vj
            if vj_last is not None:
                vhf = vhf + _asarray(vj_last)
            vxc = vhf if is_pure_hf else (vxc + vhf)

        if is_gpu:
            if getattr(ks, "with_solvent", None) is not None:
                try:
                    xp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            vxc = _tag_array(vxc, ecoul=ecoul, exc=exc, vj=vhf)
        else:
            vxc = _tag_array(vxc, ecoul=ecoul, exc=exc, vj=vhf, _vj_only=vj_full)
        return vxc

    if getattr(mf, "with_solvent", None) is not None:
        injected = _inject_get_veff_below_solvent(mf, get_veff_rks_rij_mixedk)
        if not injected:
            raise RuntimeError(
                f"Failed to inject RKS-RIJ-MixedK below solvent mixin for {mf.__class__}."
            )
        state["solvent_mro_injected"] = True
    else:
        mf.get_veff = MethodType(get_veff_rks_rij_mixedk, mf)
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
    mf._rks_rij_mixedk_state = state
    return state


def run_rks_rij_mixedk_scf(
    mf: Any,
    config: Optional[RKSRIJMixedKConfig] = None,
    custom_get_k_factory: Optional[Callable[[float], Callable[..., Any]]] = None,
    task_spec: Optional[Dict[str, Any]] = None,
) -> RKSSolveResult:
    """Execute closed-shell RKS-RIJ-MixedK SCF under the unified convergence controller.

    The engine installs the RIJ-MixedK Fock builder and its screening annealer; the
    iteration policy (sentinels, best-iterate snapshot, level-shifted restart, polish,
    geometric direct minimization and the capped Newton tail) is owned by
    ``scf_convergence_controller.ScfController``.
    """
    if config is None:
        config = RKSRIJMixedKConfig()

    is_gpu = hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__

    def _used_vram_gb() -> float:
        if not is_gpu:
            return 0.0
        import cupy as cp

        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return max(0.0, (total_b - free_b) / (1024.0 ** 3))

    state = apply_rks_rij_mixedk(mf, config=config, custom_get_k_factory=custom_get_k_factory)

    ctl = ScfController(
        mf,
        profile_from_mf(mf, task_spec=task_spec, route_tag="RKS_RIJ_MIXEDK"),
        annealer=state["annealer"],
        vram_probe=_used_vram_gb,
    )
    ctl.cfg.newton_max_small = int(config.soscf_max_cycles)

    if is_gpu:
        import cupy as cp

        cp.cuda.Device().synchronize()

    peak_gb = _used_vram_gb()
    t0 = time.perf_counter()
    res = ctl.solve(enable_rescue=bool(config.enable_soscf_fallback))
    if is_gpu:
        cp.cuda.Device().synchronize()
    peak_gb = max(peak_gb, _used_vram_gb(), float(res.peak_vram_gb))

    t_steady = time.perf_counter() - t0
    anneal_events = list(state["annealer"].events) if state["annealer"] is not None else []
    return RKSSolveResult(
        converged=bool(res.converged),
        e_tot_ha=float(res.e_tot_ha),
        n_cycles=int(res.n_cycles),
        t_steady_s=round(t_steady, 4),
        peak_vram_gb=round(peak_gb, 3),
        k_backend=str(state["k_backend"]),
        used_soscf_fallback=bool(res.used_rescue),
        anneal_events=anneal_events,
        route_mode="RKS_RIJ_MIXEDK",
        solvent_mro_injected=bool(state["solvent_mro_injected"]),
        joltqc_error=state.get("joltqc_error"),
        soscf_error=res.soscf_error,
        guard_strategy=res.guard_strategy,
        scf_control=res.record_fields(),
    )
