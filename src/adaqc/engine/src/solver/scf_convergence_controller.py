"""Unified SCF convergence controller for every solver route.

The controller owns the iteration policy for all routes; the engines (RKS and
UKS RIJ-MixedK, annealed direct JoltQC, stock DF) only install their Fock
builders and hand over their screening annealer:

  1. Fast path: the caller's exact SCF settings plus read-only bookkeeping
     (cycle and Fock-build counting, a lowest-gradient density snapshot) and
     calibrated sentinels (strict energy alternation, stagnation, implicit-solvent
     polarization runaway). The closed-shell alternation and stagnation rules
     are armed only for N_AO >= 3000 or broken-symmetry tasks, and open-shell
     tasks use the early-oscillation rule at every size.
  2. Rescue ladders: the UKS ladder (open-shell, not broken-symmetry,
     N_AO < 3000) runs smearing, strong-shift, polish and Newton(25) tiers; the unified ladder (every other case) runs level-shifted
     CDIIS from the best snapshot, optional Fermi smearing, a zero-shift polish,
     GPU4PySCF geometric direct minimization (GDM, for N_AO >= 3000,
     broken-symmetry tasks or electronic runaways) and finally a Newton tail with
     a size-dependent macro-step cap and an early stop. The GDM iteration budget
     follows progress: a block that ends unconverged is continued from its final
     orbitals for up to ``gdm_max_extensions`` further blocks while each block
     lowers the energy and cuts the orbital gradient to at most
     ``gdm_extend_grad_ratio`` of its starting value; a block without that
     progress ends the rung.
  3. Implicit-solvent safety: after a polarization runaway the controller rolls
     back, freezes the reaction field at a sane density (native
     ``with_solvent.frozen``), relaxes the electrons under a level shift and then
     releases the field. Convergence is never declared with a frozen field
     (GPU4PySCF refuses analytic gradients of frozen solvent models). A solvent
     trip whose total energy lies more than ``solv_electronic_rise_ha`` above the
     lowest energy of the pass (or the best snapshot) is reclassified as an
     electronic runaway: a genuine polarization runaway lowers the variational
     energy, whereas an unstable Roothaan iteration drives it uphill and only
     inflates |E_solv| as a symptom. Electronic runaways skip the frozen-field
     recovery and the level-shifted CDIIS rungs and go straight to GDM. A second
     freeze whose seed has not improved resumes the electrons from the end of the
     previous frozen pass instead of replaying it.
  4. Metal-localized SAD guesses for broken-symmetry protocols: per-atom spin
     signs on transition metals only, spin-channel traces renormalized to the
     target N_alpha and N_beta.

GPU4PySCF 1.9.3 behaviour relied upon (verified in the installed wheel):
``scf.hf._kernel`` calls ``callback(locals())`` after every cycle and exposes
``cycle``, ``e_tot``, ``last_hf_e``, ``norm_gorb``, ``dm``, ``mo_coeff``,
``mo_occ`` and ``vhf`` (tagged with ``e_solvent`` under implicit solvation);
damping is never applied in cycle 0 and the cycle ``diis_start_cycle - 1``
receives neither damping nor DIIS, while a level shift applies in every cycle;
any non-None ``level_shift`` (including 0.0) triggers one loosely checked
unshifted cycle after convergence; a zero damping factor reproduces the
undamped Fock matrix bit for bit; ``scf.gdm.gdm(mf)`` wraps a GPU SCF object
(no ROHF, no callback, integer occupations only) and evaluates bare Fock
matrices through full ``get_veff`` builds; ``SCFWithSolvent.get_veff`` honours
``with_solvent.frozen``; ``damp`` and ``level_shift`` default to None, which
``get_fock`` treats as off. CPU PySCF 2.15.1 defaults both to 0 and evaluates
``abs(damp)``, ``abs(level_shift)`` and ``'%g' % damp``, so the controller writes
0.0 instead of None on CPU mean-field objects (``_backend_value``).
``scf.gdm`` converts its ``dm0`` into orbitals by one unshifted Roothaan
diagonalization (``mf.eig`` then ``mf.get_occ``) before the first step; the GDM
rung therefore makes that one call pair return the best snapshot orbitals, so the
minimization starts at the snapshot itself rather than at its Roothaan image
(CPU tests on a broken-symmetry Fe2S2 cluster: the
Roothaan image of the snapshot density lost the broken-symmetry spin pattern and
GDM did not recover within 60 iterations, while the same GDM started from the
snapshot orbitals converged in 42).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

TRANSITION_METAL_Z = frozenset(list(range(21, 31)) + list(range(39, 49)) + list(range(57, 81)))

_TRIP_PREFIX = {
    "oscillation": "early_osc_",
    "stagnation": "early_stag_",
    "solvent_runaway": "solv_runaway_",
    "electronic_runaway": "elec_runaway_",
}


class ScfSentinelStop(Exception):
    """Raised from the SCF callback when a sentinel ends the current pass."""

    def __init__(self, kind: str, cycle: int, detail: str = "") -> None:
        super().__init__(f"{kind} at cycle {cycle}: {detail}")
        self.kind = str(kind)
        self.cycle = int(cycle)
        self.detail = str(detail)


class _NewtonStall(Exception):
    """Raised from the SOSCF callback when the orbital gradient stops decreasing."""


@dataclass
class ScfControlConfig:
    """Controller thresholds; sentinel defaults are calibrated on 164 SCF traces."""

    sentinel_min_nao: int = 3000
    gdm_min_nao: int = 3000
    # S1 strict energy alternation, closed-shell rule (one-based log cycle index)
    alt_min_cycle: int = 15
    alt_window: int = 6
    alt_de_thresh: float = 1e-4
    alt_min_grad: float = 5e-2
    alt_envelope_tol: float = 5e-3
    # Open-shell alternation rule (zero-based kernel cycle index)
    uks_early_oscillation: bool = True
    uks_alt_min_cycle: int = 38
    uks_alt_window: int = 8
    uks_alt_de_thresh: float = 1e-4
    uks_alt_min_grad: float = 2e-2
    uks_alt_envelope_tol: float = 5e-3
    # S2 stagnation
    stag_min_cycle: int = 25
    stag_window: int = 20
    stag_improve_frac: float = 0.10
    stag_min_grad: float = 5e-2
    stag_min_flips: int = 2
    stag_energy_tol: float = 1e-4
    # S3 implicit-solvent polarization runaway and frozen-field recovery
    solv_abs_bound_ha: float = 2.0
    solv_step_bound_ha: float = 1.0
    solv_freeze_cycles: int = 8
    solv_release_grad: float = 1e-2
    solv_max_freezes: int = 2
    solv_proactive_min_abs_charge: int = 2
    solv_proactive_min_eps: float = 10.0
    solv_proactive_freeze_cycles: int = 3
    # A solvent trip this far above the lowest energy of the pass is an electronic runaway
    solv_electronic_rise_ha: float = 1.0
    # Unified ladder: level-shifted, damped CDIIS from the best snapshot
    r1_level_shift: float = 0.30
    r1_damp: float = 0.30
    r1_diis_start_cycle: int = 8
    r1_diis_space: int = 12
    r1_max_cycle: int = 30
    # Unified ladder: Fermi smearing when the best gradient stays large (never for broken symmetry)
    smear_sigma_ha: float = 0.005
    smear_grad_gate: float = 5e-2
    smear_level_shift: float = 0.20
    smear_damp: float = 0.30
    smear_diis_start_cycle: int = 10
    smear_max_cycle: int = 35
    # Zero-shift polish
    polish_max_cycle: int = 25
    # GPU4PySCF geometric direct minimization
    gdm_max_cycle: int = 60
    gdm_vram_fraction: float = 0.20
    gdm_min_lbfgs: int = 4
    gdm_max_lbfgs: int = 20
    # Progress-aware GDM budget: further blocks of gdm_max_cycle while each block makes progress
    gdm_max_extensions: int = 2
    gdm_extend_grad_ratio: float = 0.5
    # Newton tail
    newton_tail_grad: float = 5e-3
    newton_max_small: int = 20
    newton_max_mid: int = 6
    newton_max_large: int = 4
    newton_mid_nao: int = 6000
    newton_patience: int = 2
    # UKS ladder
    uks_smear_level_shift: float = 0.20
    uks_smear_damp: float = 0.30
    uks_smear_diis_space: int = 12
    uks_damp_diis_start_cycle: int = 10
    uks_smear_max_cycle: int = 35
    uks_strong_grad_gate: float = 5e-2
    uks_strong_level_shift: float = 0.50
    uks_strong_damp: float = 0.35
    uks_strong_max_cycle: int = 45
    uks_polish_max_cycle: int = 40
    uks_newton_max_cycle: int = 25
    verbose: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def config_from_uks(uks_config: Any, base: Optional[ScfControlConfig] = None) -> ScfControlConfig:
    """Map a UKSRIJMixedKConfig (duck-typed) onto the matching controller thresholds."""
    cfg = base if base is not None else ScfControlConfig()
    mapping = {
        "uks_alt_min_cycle": "oscillation_min_cycle",
        "uks_alt_window": "oscillation_window",
        "uks_alt_de_thresh": "oscillation_de_thresh",
        "uks_alt_min_grad": "oscillation_min_grad",
        "uks_alt_envelope_tol": "oscillation_stagnation_tol",
        "smear_sigma_ha": "smearing_sigma_ha",
        "uks_smear_max_cycle": "smearing_max_cycles",
        "uks_strong_level_shift": "level_shift_strong_ha",
        "uks_strong_damp": "damp_strong",
        "uks_damp_diis_start_cycle": "damp_diis_start_cycle",
        "uks_strong_max_cycle": "level_shift_max_cycles",
        "uks_polish_max_cycle": "polish_max_cycles",
        "uks_newton_max_cycle": "soscf_max_cycles",
    }
    for dst, src in mapping.items():
        if hasattr(uks_config, src):
            setattr(cfg, dst, type(getattr(cfg, dst))(getattr(uks_config, src)))
    cfg.uks_early_oscillation = bool(getattr(uks_config, "early_oscillation_check", True))
    return cfg


@dataclass
class ScfProblemProfile:
    """Static facts about one SCF problem that select sentinels and ladders."""

    nao: int
    is_open: bool
    has_solvent: bool = False
    solute_charge: int = 0
    solvent_eps: Optional[float] = None
    bs_active: bool = False
    route_tag: str = ""


@dataclass
class ScfControlResult:
    """Structured outcome of a controlled SCF solve."""

    converged: bool
    e_tot_ha: float
    n_cycles: int
    n_fock_builds: int
    n_gdm_cycles: int
    n_newton_macro: int
    used_rescue: bool
    guard_strategy: str
    strategy_path: List[str] = field(default_factory=list)
    sentinel_events: List[Dict[str, Any]] = field(default_factory=list)
    solvent_events: List[Dict[str, Any]] = field(default_factory=list)
    best_grad: float = float("inf")
    init_guess_policy: str = "default"
    gdm_lbfgs_records: int = 0
    peak_vram_gb: float = 0.0
    soscf_error: Optional[str] = None
    gdm_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def record_fields(self) -> Dict[str, Any]:
        """Compact JSON-safe subset for task result records."""
        best = self.best_grad if math.isfinite(self.best_grad) else None
        return {
            "scf_strategy_path": list(self.strategy_path),
            "scf_n_fock_builds": int(self.n_fock_builds),
            "scf_n_gdm_cycles": int(self.n_gdm_cycles),
            "scf_n_newton_macro": int(self.n_newton_macro),
            "scf_sentinel_events": list(self.sentinel_events),
            "scf_solvent_events": list(self.solvent_events),
            "scf_best_grad": best,
            "scf_init_guess_policy": self.init_guess_policy,
            "scf_gdm_lbfgs_records": int(self.gdm_lbfgs_records),
            "scf_gdm_error": self.gdm_error,
        }


# ---------------------------------------------------------------------------
# Array and object helpers
# ---------------------------------------------------------------------------


def _is_gpu_mf(mf: Any) -> bool:
    return hasattr(mf, "device") or "gpu4pyscf" in type(mf).__module__


def _to_host(arr: Any) -> Any:
    """Detached host copy (NumPy) of a CuPy or NumPy array."""
    if arr is None:
        return None
    if isinstance(arr, (tuple, list)):
        return np.asarray([_to_host(x) for x in arr])
    if hasattr(arr, "get"):
        return np.asarray(arr.get())
    return np.array(arr, copy=True)


def _device_copy(arr: Any) -> Any:
    if arr is None:
        return None
    if isinstance(arr, (tuple, list)):
        return tuple(_device_copy(x) for x in arr)
    if hasattr(arr, "copy"):
        return arr.copy()
    return arr


def _materialize(arr: Any, use_gpu: bool) -> Any:
    """Fresh working copy on the solver's device from a host or device snapshot."""
    if arr is None:
        return None
    if use_gpu and isinstance(arr, np.ndarray):
        import cupy as cp

        return cp.array(arr, copy=True)
    if (not use_gpu) and hasattr(arr, "get"):
        return np.asarray(arr.get())
    return _device_copy(arr)


def _orbital_energies(fock: Any, mo_coeff: Any) -> Any:
    """Diagonal of C^T F C per spin channel; NumPy or CuPy, shapes (nao, nmo) or (2, nao, nmo)."""
    return (mo_coeff.conj() * (fock @ mo_coeff)).sum(axis=-2).real


def _scalar(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        if hasattr(val, "get"):
            val = val.get()
        return float(np.asarray(val).real)
    except Exception:
        return default


def _extract_e_solvent(vhf: Any) -> Optional[float]:
    e_solv = getattr(vhf, "e_solvent", None) if vhf is not None else None
    if e_solv is None:
        return None
    val = _scalar(e_solv)
    return val if math.isfinite(val) else None


def _free_vram_bytes() -> Optional[float]:
    try:
        import cupy as cp

        free_b, _ = cp.cuda.runtime.memGetInfo()
        return float(free_b) + float(cp.get_default_memory_pool().free_bytes())
    except Exception:
        return None


def _release_gpu_pool() -> None:
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def _array_norm(arr: Any) -> float:
    if arr is None:
        return float("inf")
    if hasattr(arr, "get"):
        import cupy as cp

        return float(cp.linalg.norm(arr))
    return float(np.linalg.norm(np.asarray(arr)))


def apply_fermi_smearing_inplace(mf: Any, sigma_ha: float, is_gpu: bool) -> bool:
    """Enable spin-fixed Fermi smearing on a GPU4PySCF or CPU PySCF SCF object (RHF and UHF only)."""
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


def remove_smearing_inplace(mf: Any) -> None:
    """Restore zero-temperature integer occupations on a smeared SCF object."""
    if hasattr(mf, "sigma"):
        mf.sigma = 0.0
    if hasattr(mf, "undo_smearing"):
        try:
            clean = mf.undo_smearing()
            mf.__class__ = clean.__class__
            mf.__dict__ = clean.__dict__
        except Exception:
            pass


def profile_from_mf(mf: Any, task_spec: Optional[Dict[str, Any]] = None, route_tag: str = "") -> ScfProblemProfile:
    """Derive the controller profile from a mean-field object and its task specification."""
    mol = mf.mol
    spec = task_spec or {}
    is_open = int(getattr(mol, "spin", 0) or 0) != 0
    try:
        is_open = is_open or bool(mf.istype("UHF"))
    except Exception:
        pass
    ws = getattr(mf, "with_solvent", None)
    eps: Optional[float] = None
    if ws is not None:
        raw_eps = spec.get("solvent_eps", getattr(ws, "eps", None))
        try:
            eps = float(raw_eps) if raw_eps is not None else None
        except (TypeError, ValueError):
            eps = None
    return ScfProblemProfile(
        nao=int(mol.nao_nr()),
        is_open=is_open,
        has_solvent=ws is not None,
        solute_charge=int(getattr(mol, "charge", 0) or 0),
        solvent_eps=eps,
        bs_active=bool(spec.get("bs_flip_atoms")),
        route_tag=str(route_tag),
    )



# ---------------------------------------------------------------------------
# Implicit-solvent attachment shared by the energy and gradient runners
# ---------------------------------------------------------------------------

_PCM_METHODS = {
    "ief-pcm": "IEF-PCM",
    "iefpcm": "IEF-PCM",
    "c-pcm": "C-PCM",
    "cpcm": "C-PCM",
    "cosmo": "COSMO",
    "ss(v)pe": "SS(V)PE",
    "ssvpe": "SS(V)PE",
}
_PCM_DENSE_MATRICES = {"C-PCM": 2.0, "COSMO": 2.0, "IEF-PCM": 5.0, "SS(V)PE": 5.0}
PCM_DENSE_VRAM_FRACTION = 0.40


def normalize_solvent_model(name: Any) -> str:
    """Canonical solvent model: 'none', 'smd' or a GPU4PySCF PCM method name."""
    key = str(name or "none").lower().strip()
    if key in ("", "none"):
        return "none"
    if key == "smd":
        return "smd"
    if key in _PCM_METHODS:
        return _PCM_METHODS[key]
    raise ValueError(f"Unsupported implicit solvent model: {name}")


def attach_implicit_solvent(mf: Any, task: Dict[str, Any]) -> Any:
    """Attach implicit solvation to a CPU PySCF mean-field object (call after density_fit, before to_gpu).

    Supported task fields: solvent (ief-pcm, c-pcm, cosmo, ss(v)pe, smd), solvent_eps (PCM
    family, default 78.3553), smd_solvent (default water) and solvent_lebedev_order.
    """
    model = normalize_solvent_model(task.get("solvent"))
    if model == "none":
        return mf
    leb = task.get("solvent_lebedev_order")
    if model == "smd":
        mf = mf.SMD()
        mf.with_solvent.solvent = str(task.get("smd_solvent") or "water")
    else:
        eps = task.get("solvent_eps")
        mf = mf.PCM()
        mf.with_solvent.method = model
        mf.with_solvent.eps = float(eps) if eps is not None else 78.3553
    if leb is not None:
        mf.with_solvent.lebedev_order = int(leb)
    return mf


def _pcm_surface_points(ws: Any) -> Optional[int]:
    """Exact number of PCM surface points, generated the same way ``PCM.build`` does."""
    try:
        from gpu4pyscf.solvent.pcm import gen_surface, modified_Bondi
        from pyscf.dft.LebedevGrid import LEBEDEV_ORDER

        rad = getattr(ws, "radii_table", None)
        if rad is None:
            rad = float(ws.vdw_scale) * modified_Bondi + float(ws.r_probe)
        surface = gen_surface(
            ws.mol,
            ng=LEBEDEV_ORDER[int(ws.lebedev_order)],
            rad=rad,
            surface_discretization_method=getattr(ws, "surface_discretization_method", "SWIG"),
        )
        n_grid = int(surface["grid_coords"].shape[0])
        del surface
        return n_grid
    except Exception:
        return None


def finalize_gpu_solvent(mf: Any, task: Dict[str, Any], free_vram_gb: Optional[float]) -> Dict[str, Any]:
    """Re-apply solvent parameters after to_gpu() and choose dense or low-memory PCM storage.

    Dense PCM keeps O(N_grid^2) matrices in VRAM (two for C-PCM and COSMO, about five at the
    IEF-PCM and SS(V)PE build peak). Low-memory iterative storage is selected only when that
    exact dense estimate exceeds 40 percent of free VRAM, or when the task sets solvent_lowmem.
    """
    ws = getattr(mf, "with_solvent", None)
    if ws is None:
        return {}
    model = normalize_solvent_model(task.get("solvent"))
    plan: Dict[str, Any] = {"solvent_model": model}
    leb = task.get("solvent_lebedev_order")
    if leb is not None:
        ws.lebedev_order = int(leb)
    if model == "smd":
        plan["pcm_storage"] = "smd_dense"
        return plan
    ws.method = model
    eps = task.get("solvent_eps")
    if eps is not None:
        ws.eps = float(eps)
    plan["solvent_eps"] = float(getattr(ws, "eps", 78.3553))
    if not hasattr(ws, "lowmem_intermediate_storage"):
        return plan
    forced = task.get("solvent_lowmem")
    if forced is not None:
        ws.lowmem_intermediate_storage = bool(forced)
        plan["pcm_storage_reason"] = "task_override"
    elif free_vram_gb is not None and float(free_vram_gb) > 0.0:
        n_grid = _pcm_surface_points(ws)
        if n_grid is not None:
            dense_gb = _PCM_DENSE_MATRICES.get(model, 5.0) * float(n_grid) ** 2 * 8.0 / (1024.0 ** 3)
            plan["pcm_ngrid"] = n_grid
            plan["pcm_dense_est_gb"] = round(dense_gb, 3)
            if dense_gb > PCM_DENSE_VRAM_FRACTION * float(free_vram_gb):
                ws.lowmem_intermediate_storage = True
                plan["pcm_storage_reason"] = "dense_exceeds_vram_fraction"
    plan["pcm_storage"] = "lowmem" if bool(getattr(ws, "lowmem_intermediate_storage", False)) else "dense"
    return plan


# ---------------------------------------------------------------------------
# Metal-localized SAD guesses
# ---------------------------------------------------------------------------


def transition_metal_indices(mol: Any) -> List[int]:
    """Zero-based indices of 3d, 4d, 5d and lanthanide-row transition-metal atoms."""
    from pyscf import gto

    return [i for i in range(int(mol.natm)) if int(gto.charge(mol.atom_symbol(i))) in TRANSITION_METAL_Z]


def metal_spin_signs(mol: Any, flip_atoms: Sequence[int] = (), broken_symmetry: bool = False) -> List[int]:
    """Per-atom spin signs: +1 on transition metals (-1 on flipped atoms when broken_symmetry), 0 elsewhere."""
    signs = [0] * int(mol.natm)
    for ia in transition_metal_indices(mol):
        signs[ia] = 1
    if broken_symmetry:
        for ia in {int(a) for a in flip_atoms}:
            if 0 <= ia < len(signs):
                signs[ia] = -1
    return signs


def _numpy_spin_sad(mol: Any, signs: Sequence[int], s_np: np.ndarray) -> np.ndarray:
    """CPU mirror of GPU4PySCF ``_build_sad_dm`` applied to PySCF MINAO atom-diagonal blocks."""
    from pyscf.scf import hf as cpu_hf

    dm_tot = np.asarray(cpu_hf.init_guess_by_minao(mol), dtype=np.float64)
    nao = int(dm_tot.shape[-1])
    dm_a = np.zeros((nao, nao))
    dm_b = np.zeros((nao, nao))
    for ia, (p0, p1) in enumerate(np.asarray(mol.aoslice_by_atom())[:, 2:4]):
        p0, p1 = int(p0), int(p1)
        blk = dm_tot[p0:p1, p0:p1]
        if int(signs[ia]) == 0:
            a_blk = 0.5 * blk
            b_blk = 0.5 * blk
        else:
            w, v = np.linalg.eigh(s_np[p0:p1, p0:p1])
            w = np.maximum(w, 1e-12)
            s_half = (v * np.sqrt(w)) @ v.T
            s_ihalf = (v / np.sqrt(w)) @ v.T
            occ, u = np.linalg.eigh(s_half @ blk @ s_half)
            c = s_ihalf @ u
            occ_a = np.minimum(np.clip(occ, 0.0, None), 1.0)
            a_blk = (c * occ_a) @ c.T
            b_blk = blk - a_blk
            if int(signs[ia]) < 0:
                a_blk, b_blk = b_blk, a_blk
        dm_a[p0:p1, p0:p1] = a_blk
        dm_b[p0:p1, p0:p1] = b_blk
    return np.stack([dm_a, dm_b])


def build_metal_spin_sad_guess(
    mol: Any,
    spin_signs: Sequence[int],
    nelec_ab: Tuple[int, int],
    use_gpu: bool,
) -> Any:
    """Spin-resolved SAD guess with per-atom spin signs, renormalized so that Tr(P_s S) = N_s.

    GPU4PySCF ``init_guess_by_minao(high_spin=True)`` aligns every atom (ligand C,
    H, N, O and S included) and its UHF cast returns three-dimensional guesses
    without normalization; this builder polarizes only atoms with a non-zero sign
    and fixes both spin-channel electron counts for the requested charge and spin.
    """
    signs = [int(s) for s in spin_signs]
    if len(signs) != int(mol.natm):
        raise ValueError(f"spin_signs length {len(signs)} != natm {mol.natm}")
    s_np = np.asarray(mol.intor_symmetric("int1e_ovlp"), dtype=np.float64)
    dm: Optional[np.ndarray] = None
    if use_gpu:
        try:
            import cupy as cp
            from gpu4pyscf.scf.hf import _atomic_minao_configs, _build_sad_dm

            raw = _build_sad_dm(mol, _atomic_minao_configs(mol), signs)
            dm = np.asarray(cp.asnumpy(cp.asarray(raw)), dtype=np.float64)
        except Exception:
            dm = None
    if dm is None:
        dm = _numpy_spin_sad(mol, signs, s_np)
    for k, n_k in enumerate(nelec_ab):
        tr = float(np.einsum("ij,ji->", dm[k], s_np))
        if tr > 1e-8:
            dm[k] *= float(n_k) / tr
    dm = 0.5 * (dm + dm.transpose(0, 2, 1))
    if use_gpu:
        import cupy as cp

        return cp.asarray(dm)
    return dm


# ---------------------------------------------------------------------------
# Sentinels (pure Python, replayable on saved SCF logs)
# ---------------------------------------------------------------------------


def sentinel_arming(is_open: bool, nao: int, bs_active: bool, config: ScfControlConfig) -> Tuple[str, bool]:
    """Sentinel arming policy of the controller.

    Returns ``(alternation_mode, stagnation_armed)``. Open-shell passes use the
    early-oscillation rule at every size; closed-shell alternation and the
    stagnation rule arm only for large (nao >= sentinel_min_nao) or broken-symmetry
    problems.
    """
    large = int(nao) >= int(config.sentinel_min_nao) or bool(bs_active)
    if is_open:
        alt = "uks_early_oscillation" if config.uks_early_oscillation else "off"
    else:
        alt = "closed_shell" if large else "off"
    return alt, large


class ScfSentinel:
    """Per-pass convergence sentinel.

    ``observe`` consumes one SCF cycle (zero-based kernel cycle index, total
    energy, delta_E relative to the previous cycle exactly as GPU4PySCF logs it,
    orbital-gradient norm and optional solvent energy) and returns
    ``(kind, detail)`` when the pass should end. The class has no PySCF
    dependency, so saved logs can be replayed through the same decision logic.
    """

    def __init__(
        self,
        config: ScfControlConfig,
        alternation_mode: str = "off",
        stagnation: bool = False,
        solvent: bool = False,
        release_grad: Optional[float] = None,
    ) -> None:
        if alternation_mode not in ("off", "closed_shell", "uks_early_oscillation"):
            raise ValueError(f"Unknown alternation_mode: {alternation_mode}")
        self.cfg = config
        self.alternation_mode = alternation_mode
        self.stagnation = bool(stagnation)
        self.solvent = bool(solvent)
        self.release_grad = release_grad
        self.n_epochs = 1
        self._uks_energies: List[float] = []
        self._uks_deltas: List[float] = []
        self._prev_e_solv: Optional[float] = None
        self.new_epoch()
        self.n_epochs = 1

    def new_epoch(self) -> None:
        """Start a new energy-surface epoch after a screening-cutoff change (closed-shell and stagnation rules)."""
        self._energies: List[float] = []
        self._deltas: List[float] = []
        self._best_g = float("inf")
        self._last_imp = 0
        self.n_epochs += 1

    def _uks_alternation(self, cycle0: int, e: float, g: float) -> Optional[Tuple[str, str]]:
        """Open-shell early-oscillation tracker."""
        cfg = self.cfg
        if not math.isfinite(e):
            return None
        energies = self._uks_energies
        deltas = self._uks_deltas
        if energies:
            deltas.append(e - energies[-1])
            w = int(cfg.uks_alt_window)
            if (
                cycle0 >= int(cfg.uks_alt_min_cycle)
                and len(deltas) >= w
                and len(energies) >= 2 * w
                and g >= float(cfg.uks_alt_min_grad)
            ):
                recent = deltas[-w:]
                if all(abs(x) > float(cfg.uks_alt_de_thresh) for x in recent):
                    if all(recent[k] * recent[k - 1] < 0.0 for k in range(1, w)):
                        prev_min = min(energies[-2 * w : -w])
                        curr_min = min(energies[-w:] + [e])
                        if curr_min >= prev_min - float(cfg.uks_alt_envelope_tol):
                            return ("oscillation", f"sustained non-descending alternation over {w} cycles")
        energies.append(e)
        return None

    def observe(
        self,
        cycle0: int,
        e_tot: float,
        delta_e: float,
        norm_gorb: float,
        e_solvent: Optional[float] = None,
    ) -> Optional[Tuple[str, str]]:
        cfg = self.cfg
        c = int(cycle0) + 1
        e = float(e_tot)
        de = float(delta_e)
        g = float(norm_gorb)

        if self.release_grad is not None and math.isfinite(g) and g < float(self.release_grad):
            return ("release", f"|g|={g:.3e} below {float(self.release_grad):.1e}")

        if self.solvent and e_solvent is not None and math.isfinite(e_solvent):
            if abs(e_solvent) > float(cfg.solv_abs_bound_ha):
                return ("solvent_runaway", f"|E_solv|={abs(e_solvent):.3f} Eh exceeds {cfg.solv_abs_bound_ha:.1f} Eh")
            if self._prev_e_solv is not None and abs(e_solvent - self._prev_e_solv) > float(cfg.solv_step_bound_ha):
                return (
                    "solvent_runaway",
                    f"|dE_solv|={abs(e_solvent - self._prev_e_solv):.3f} Eh exceeds {cfg.solv_step_bound_ha:.1f} Eh",
                )
            self._prev_e_solv = e_solvent

        if self.alternation_mode == "uks_early_oscillation":
            hit = self._uks_alternation(int(cycle0), e, g)
            if hit is not None:
                return hit

        if not (math.isfinite(e) and math.isfinite(de) and math.isfinite(g)):
            return None
        energies = self._energies
        deltas = self._deltas
        energies.append(e)
        deltas.append(de)
        i = len(energies) - 1
        if g < (1.0 - float(cfg.stag_improve_frac)) * self._best_g:
            self._best_g = g
            self._last_imp = i

        if self.alternation_mode == "closed_shell":
            w = int(cfg.alt_window)
            if c >= int(cfg.alt_min_cycle) and i >= 2 * w and g >= float(cfg.alt_min_grad):
                rec = deltas[i - w + 1 : i + 1]
                if all(abs(x) > float(cfg.alt_de_thresh) for x in rec) and all(
                    rec[k] * rec[k - 1] < 0.0 for k in range(1, w)
                ):
                    prev_min = min(energies[i - 2 * w + 1 : i - w + 1])
                    if min(energies[i - w + 1 : i + 1]) >= prev_min - float(cfg.alt_envelope_tol):
                        return ("oscillation", f"strict alternation over {w} cycles with |g|={g:.3e}")

        if self.stagnation:
            win = int(cfg.stag_window)
            start = i - win + 1
            if (
                c >= int(cfg.stag_min_cycle)
                and start > 0
                and i - self._last_imp >= win
                and g >= float(cfg.stag_min_grad)
            ):
                rec = deltas[start : i + 1]
                flips = sum(1 for k in range(1, len(rec)) if rec[k] * rec[k - 1] < 0.0)
                if flips >= int(cfg.stag_min_flips) and min(energies[start : i + 1]) > min(energies[:start]) - float(
                    cfg.stag_energy_tol
                ):
                    return (
                        "stagnation",
                        f"no {cfg.stag_improve_frac:.0%} gradient improvement in {win} cycles (best {self._best_g:.3e})",
                    )
        return None


# ---------------------------------------------------------------------------
# Snapshot of the lowest-gradient iterate
# ---------------------------------------------------------------------------


class _BestSnapshot:
    """Lowest orbital-gradient iterate; kept in host RAM for large systems so it never costs VRAM."""

    def __init__(self, on_host: bool) -> None:
        self.on_host = bool(on_host)
        self.reset()

    def reset(self) -> None:
        self.best_grad = float("inf")
        self.best_e = float("inf")
        self.dm: Any = None
        self.mo_coeff: Any = None
        self.mo_occ: Any = None
        self.tag = ""
        self.version = 0

    def offer(self, dm: Any, mo_coeff: Any, mo_occ: Any, e_tot: float, grad: float, tag: str) -> bool:
        if dm is None or not math.isfinite(grad) or not (grad < self.best_grad):
            return False
        keep = _to_host if self.on_host else _device_copy
        self.best_grad = float(grad)
        self.best_e = float(e_tot)
        self.dm = keep(dm)
        self.mo_coeff = keep(mo_coeff) if mo_coeff is not None else None
        self.mo_occ = keep(mo_occ) if mo_occ is not None else None
        self.tag = tag
        self.version += 1
        return True


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class ScfController:
    """Runs fast path, sentinels, solvent recovery and rescue ladders on one mean-field object."""

    def __init__(
        self,
        mf: Any,
        profile: ScfProblemProfile,
        config: Optional[ScfControlConfig] = None,
        annealer: Any = None,
        diis_reset_fn: Optional[Callable[[], None]] = None,
        vram_probe: Optional[Callable[[], float]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.mf = mf
        self.profile = profile
        self.cfg = config or ScfControlConfig()
        self.annealer = annealer
        self.diis_reset_fn = diis_reset_fn
        self.vram_probe = vram_probe
        self.log_fn = log_fn
        self.is_gpu = _is_gpu_mf(mf)
        self._engine_cb = getattr(mf, "callback", None)
        self.snapshot = _BestSnapshot(on_host=int(profile.nao) >= int(self.cfg.sentinel_min_nao))
        self._last_dm: Any = None
        self._snapshot_enabled = True
        self._final_e = float("nan")
        self.n_cycles = 0
        self.n_fock_builds = 0
        self.n_gdm_cycles = 0
        self.n_newton_macro = 0
        self.gdm_lbfgs_records = 0
        self._gdm_end_grad: Optional[float] = None
        self.strategy_path: List[str] = []
        self.rescue_tags: List[str] = []
        self.sentinel_events: List[Dict[str, Any]] = []
        self.solvent_events: List[Dict[str, Any]] = []
        self.peak_vram_gb = 0.0
        self.soscf_error: Optional[str] = None
        self.gdm_error: Optional[str] = None
        self.init_guess_policy = "default"
        self.last_trip: Optional[ScfSentinelStop] = None
        self.fast_trip: Optional[ScfSentinelStop] = None
        self.solvent_freezes = 0
        self.electronic_runaway = False
        self._uks_strategy: Optional[str] = None
        ws = getattr(mf, "with_solvent", None)
        self._orig_frozen = bool(getattr(ws, "frozen", False)) if ws is not None else False
        self._counter_state: Optional[Tuple[bool, Any]] = None
        self._active = False

    # ----- bookkeeping -------------------------------------------------

    def _log(self, msg: str) -> None:
        if not self.cfg.verbose:
            return
        line = f"[SCF-Control] {msg}"
        if self.log_fn is not None:
            self.log_fn(line)
        else:
            print(line, flush=True)

    def _probe_vram(self) -> None:
        if self.vram_probe is None:
            return
        try:
            self.peak_vram_gb = max(self.peak_vram_gb, float(self.vram_probe()))
        except Exception:
            pass

    def _install_counter(self) -> None:
        if self._counter_state is not None:
            return
        mf = self.mf
        had_attr = "get_veff" in mf.__dict__
        prev = mf.__dict__.get("get_veff")
        bound = mf.get_veff
        ctl = self

        def _counting_get_veff(*args: Any, **kwargs: Any) -> Any:
            ctl.n_fock_builds += 1
            return bound(*args, **kwargs)

        mf.get_veff = _counting_get_veff
        self._counter_state = (had_attr, prev)

    def _remove_counter(self) -> None:
        if self._counter_state is None:
            return
        had_attr, prev = self._counter_state
        if had_attr:
            self.mf.__dict__["get_veff"] = prev
        else:
            self.mf.__dict__.pop("get_veff", None)
        self._counter_state = None

    def begin(self) -> None:
        """Install the Fock-build counter (idempotent); pair with ``end``."""
        if not self._active:
            self._install_counter()
            self._active = True

    def end(self) -> None:
        """Restore the engine callback, the solvent freeze state and the ``get_veff`` binding."""
        mf = self.mf
        ws = getattr(mf, "with_solvent", None)
        if ws is not None and bool(getattr(ws, "frozen", False)) != self._orig_frozen:
            ws.frozen = self._orig_frozen
        mf.callback = self._engine_cb
        self._remove_counter()
        self._active = False

    def reset_tracking(self) -> None:
        """Forget snapshots and sentinel trips (for example between BS-DFT steps); counters keep accumulating."""
        self.snapshot.reset()
        self._last_dm = None
        self.last_trip = None
        self.fast_trip = None
        self.electronic_runaway = False

    def _backend_value(self, key: str, val: Any) -> Any:
        """Backend-valid value for an SCF attribute override.

        None means off for damp and level_shift. GPU4PySCF accepts None (its own
        default), so GPU objects keep it unchanged; CPU PySCF needs a number, so
        CPU mean-field objects receive 0.0, which PySCF itself treats as off.
        """
        if val is None and not self.is_gpu and key in ("damp", "level_shift"):
            return 0.0
        return val

    def _apply(self, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        saved: Dict[str, Any] = {}
        for key, val in (overrides or {}).items():
            saved[key] = getattr(self.mf, key, None)
            setattr(self.mf, key, self._backend_value(key, val))
        return saved

    def _restore(self, saved: Dict[str, Any]) -> None:
        for key, val in saved.items():
            setattr(self.mf, key, val)

    def _reset_diis(self) -> None:
        mf = self.mf
        if not isinstance(getattr(mf, "diis", True), bool):
            mf.diis = True
        if self.diis_reset_fn is not None:
            try:
                self.diis_reset_fn()
            except Exception:
                pass

    def _force_stage(self, stage: int) -> None:
        if self.annealer is not None:
            self.annealer.force_stage(stage, cycle=self.n_cycles)

    def _flush(self) -> None:
        if self.annealer is not None:
            self.annealer.needs_full_flush = True

    @property
    def large_armed(self) -> bool:
        return int(self.profile.nao) >= int(self.cfg.sentinel_min_nao) or bool(self.profile.bs_active)

    def _alternation_mode(self) -> str:
        return sentinel_arming(self.profile.is_open, self.profile.nao, self.profile.bs_active, self.cfg)[0]

    def make_sentinel(
        self,
        enabled: bool = True,
        release_grad: Optional[float] = None,
        solvent: Optional[bool] = None,
    ) -> ScfSentinel:
        if not enabled:
            return ScfSentinel(self.cfg, "off", False, False, release_grad)
        solv = self.profile.has_solvent if solvent is None else bool(solvent)
        return ScfSentinel(self.cfg, self._alternation_mode(), self.large_armed, solv, release_grad)

    def best_restart_dm(self) -> Any:
        if self.snapshot.dm is not None:
            return _materialize(self.snapshot.dm, self.is_gpu)
        if self._last_dm is not None:
            return _materialize(self._last_dm, self.is_gpu)
        return self.mf.make_rdm1()

    def _resume_dm(self) -> Any:
        if self._last_dm is not None:
            return _materialize(self._last_dm, self.is_gpu)
        return self.best_restart_dm()

    # ----- single SCF pass ---------------------------------------------

    def _kernel_pass(self, dm0: Any, tag: str, sentinel: ScfSentinel, swallow: bool = False) -> bool:
        mf = self.mf
        annealer = self.annealer
        engine_cb = self._engine_cb
        cycles_before = self.n_cycles
        pass_min_e = [float("inf")]

        def _cb(envs: Dict[str, Any]) -> None:
            stage_before = getattr(annealer, "stage", None) if annealer is not None else None
            if engine_cb is not None:
                engine_cb(envs)
            self.n_cycles += 1
            if annealer is not None and getattr(annealer, "stage", None) != stage_before:
                sentinel.new_epoch()
            e_f = _scalar(envs.get("e_tot"))
            last_e = envs.get("last_hf_e")
            de = e_f - _scalar(last_e) if last_e is not None else float("nan")
            g_f = _scalar(envs.get("norm_gorb"), default=float("inf"))
            raw_cyc = envs.get("cycle", envs.get("imacro", 0))
            cyc0 = int(raw_cyc) if isinstance(raw_cyc, (int, float, np.integer)) else 0
            e_prev = _scalar(last_e) if last_e is not None else float("nan")
            if math.isfinite(e_prev):
                pass_min_e[0] = min(pass_min_e[0], e_prev)
            hit = sentinel.observe(cyc0, e_f, de, g_f, _extract_e_solvent(envs.get("vhf")))
            if hit is not None and hit[0] == "solvent_runaway":
                hit = self._classify_runaway(hit, e_f, min(pass_min_e[0], float(self.snapshot.best_e)))
            if math.isfinite(e_f):
                pass_min_e[0] = min(pass_min_e[0], e_f)
            if hit is None or hit[0] not in ("solvent_runaway", "electronic_runaway"):
                dm_cur = envs.get("dm")
                if dm_cur is not None:
                    self._last_dm = dm_cur
                if self._snapshot_enabled:
                    self.snapshot.offer(dm_cur, envs.get("mo_coeff"), envs.get("mo_occ"), e_f, g_f, tag)
            if hit is not None:
                raise ScfSentinelStop(hit[0], cyc0 + 1, hit[1])

        mf.callback = _cb
        conv = False
        self.last_trip = None
        try:
            if dm0 is not None:
                mf.kernel(dm0=dm0)
            else:
                mf.kernel()
            conv = bool(getattr(mf, "converged", False))
            self._final_e = _scalar(getattr(mf, "e_tot", None))
        except ScfSentinelStop as stop:
            mf.converged = False
            self.last_trip = stop
            if stop.kind == "electronic_runaway":
                self.electronic_runaway = True
            self._final_e = float("nan")
            best = self.snapshot.best_grad
            self.sentinel_events.append(
                {
                    "pass": tag,
                    "kind": stop.kind,
                    "cycle": stop.cycle,
                    "detail": stop.detail,
                    "best_grad": best if math.isfinite(best) else None,
                    "total_cycles": int(self.n_cycles),
                }
            )
            if stop.kind != "release":
                self._log(f"{tag}: sentinel {stop.kind} at cycle {stop.cycle} ({stop.detail}); best |g|={best:.3e}")
        except Exception as exc:
            if not swallow:
                raise
            self._final_e = float("nan")
            self._log(f"{tag}: pass raised {type(exc).__name__}: {exc}")
        finally:
            mf.callback = engine_cb
            if self._last_dm is not None and self.snapshot.on_host:
                self._last_dm = _to_host(self._last_dm)
            self._probe_vram()
        self.strategy_path.append(f"{tag}:{self.n_cycles - cycles_before}{'*' if conv else ''}")
        return conv

    def _classify_runaway(self, hit: Tuple[str, str], e_tot: float, e_ref: float) -> Tuple[str, str]:
        """Split an S3 trip into a polarization runaway and an electronic runaway.

        A polarization runaway lowers the variational total energy because the
        reaction-field term dominates. When the total energy instead lies more than
        ``solv_electronic_rise_ha`` above the lowest energy seen in the pass (or the
        best snapshot), the Roothaan iteration itself is diverging and |E_solv| only
        grows because the density is already unphysical; freezing the field cannot help.
        """
        rise = e_tot - e_ref if (math.isfinite(e_tot) and math.isfinite(e_ref)) else float("nan")
        if math.isfinite(rise) and rise > float(self.cfg.solv_electronic_rise_ha):
            return ("electronic_runaway", f"{hit[1]}; E_tot {rise:.3f} Eh above the pass minimum")
        return hit

    def run_pass(
        self,
        dm0: Any = None,
        overrides: Optional[Dict[str, Any]] = None,
        tag: str = "fast",
        sentinels: bool = True,
        release_grad: Optional[float] = None,
        solvent_sentinel: Optional[bool] = None,
        swallow: bool = False,
    ) -> bool:
        """One ``kernel`` call with temporary attribute overrides and the configured sentinels."""
        saved = self._apply(overrides)
        try:
            sentinel = self.make_sentinel(enabled=sentinels, release_grad=release_grad, solvent=solvent_sentinel)
            return self._kernel_pass(dm0, tag, sentinel, swallow=swallow)
        finally:
            self._restore(saved)

    # ----- implicit solvent --------------------------------------------

    def _frozen_relax(
        self,
        dm_seed: Any,
        max_cycle: int,
        tag: str,
        release_grad: Optional[float],
        electrons_dm: Any = None,
    ) -> None:
        """Relax the electrons in a reaction field frozen at ``dm_seed``; never counts as convergence.

        ``electrons_dm`` (default ``dm_seed``) is the density the electrons start from.
        """
        ws = getattr(self.mf, "with_solvent", None)
        if ws is None:
            return
        ws.kernel(dm_seed)
        ws.frozen = True
        e_frozen = _scalar(getattr(ws, "e", None))
        self.solvent_events.append(
            {"pass": tag, "action": "freeze", "e_solvent_frozen": e_frozen if math.isfinite(e_frozen) else None}
        )
        self._log(f"{tag}: reaction field frozen at E_solv={e_frozen:.6f} Eh for up to {max_cycle} cycles")
        self._snapshot_enabled = False
        try:
            self.run_pass(
                dm0=dm_seed if electrons_dm is None else electrons_dm,
                overrides={"level_shift": float(self.cfg.r1_level_shift), "max_cycle": max(2, int(max_cycle))},
                tag=tag,
                sentinels=False,
                release_grad=release_grad,
                swallow=True,
            )
        finally:
            self._snapshot_enabled = True
            ws.frozen = self._orig_frozen
            self.solvent_events.append({"pass": tag, "action": "release"})

    def _fast_path(self, dm0: Any, overrides: Optional[Dict[str, Any]], sentinels: bool) -> bool:
        cfg = self.cfg
        prof = self.profile
        mf = self.mf
        ws = getattr(mf, "with_solvent", None) if sentinels else None
        rollback_dm = None
        if ws is not None:
            if dm0 is None and getattr(mf, "mo_coeff", None) is None:
                # The same guess the kernel would build itself, kept so a runaway can roll back to it.
                dm0 = mf.get_init_guess(mf.mol, mf.init_guess)
            if dm0 is not None:
                rollback_dm = _to_host(dm0)
            eps = prof.solvent_eps if prof.solvent_eps is not None else 0.0
            if abs(int(prof.solute_charge)) >= int(cfg.solv_proactive_min_abs_charge) and eps >= float(
                cfg.solv_proactive_min_eps
            ):
                if dm0 is None:
                    dm0 = mf.make_rdm1()
                self._frozen_relax(dm0, int(cfg.solv_proactive_freeze_cycles), "solvent_frozen_start", None)
                self.rescue_tags.append("solvent_frozen_start")
                dm0 = self._resume_dm()

        conv = self.run_pass(dm0=dm0, overrides=overrides, tag="fast", sentinels=sentinels)
        self.fast_trip = self.last_trip
        if self.last_trip is not None and self.last_trip.kind == "electronic_runaway":
            self._log("fast: electronic runaway; frozen-field recovery skipped")
        seed_version: Optional[int] = None
        frozen_end_host: Any = None
        while (
            (not conv)
            and ws is not None
            and self.last_trip is not None
            and self.last_trip.kind == "solvent_runaway"
            and self.solvent_freezes < int(cfg.solv_max_freezes)
        ):
            self.solvent_freezes += 1
            seed_host = self.snapshot.dm if self.snapshot.dm is not None else rollback_dm
            seed = _materialize(seed_host, self.is_gpu) if seed_host is not None else mf.make_rdm1()
            first = self.solvent_freezes == 1
            # Without a new best iterate the seed and the frozen field are those of the previous
            # freeze; restarting the electrons there would replay that pass cycle for cycle, so
            # they resume from where it ended.
            electrons = None
            if (not first) and seed_version == self.snapshot.version and frozen_end_host is not None:
                electrons = _materialize(frozen_end_host, self.is_gpu)
                self._log(f"solvent_frozen_{self.solvent_freezes}: seed unchanged; electrons resume from the previous frozen pass")
            seed_version = self.snapshot.version
            self._frozen_relax(
                seed,
                int(cfg.solv_freeze_cycles) if first else int(cfg.r1_max_cycle),
                f"solvent_frozen_{self.solvent_freezes}",
                None if first else float(cfg.solv_release_grad),
                electrons_dm=electrons,
            )
            frozen_end_host = _to_host(self._last_dm) if self._last_dm is not None else None
            del electrons
            if "solvent_freeze" not in self.rescue_tags:
                self.rescue_tags.append("solvent_freeze")
            conv = self.run_pass(
                dm0=self._resume_dm(),
                overrides=overrides,
                tag=f"solvent_released_{self.solvent_freezes}",
                sentinels=sentinels,
            )
        return conv

    # ----- rescue rungs -------------------------------------------------

    def _gdm_lbfgs_records(self) -> int:
        cfg = self.cfg
        mol = self.mf.mol
        nao = int(self.profile.nao)
        if self.profile.is_open:
            nelec = getattr(self.mf, "nelec", None) or mol.nelec
            na, nb = int(nelec[0]), int(nelec[1])
            pairs = na * max(0, nao - na) + nb * max(0, nao - nb)
        else:
            nocc = int(mol.nelectron) // 2
            pairs = nocc * max(0, nao - nocc)
        pair_bytes = max(1.0, 2.0 * float(pairs) * 8.0)
        free_b = _free_vram_bytes()
        if free_b is None:
            return int(cfg.gdm_min_lbfgs)
        n_rec = int(float(cfg.gdm_vram_fraction) * free_b / pair_bytes)
        return max(int(cfg.gdm_min_lbfgs), min(int(cfg.gdm_max_lbfgs), n_rec))

    def _install_orbital_start(self, mo_coeff: Any, mo_occ: Any) -> Callable[[], None]:
        """Make the next ``eig`` and ``get_occ`` calls on mf return the given orbitals; returns a restorer.

        GDM turns its ``dm0`` into orbitals by one unshifted Roothaan diagonalization;
        answering that single call pair with the snapshot orbitals starts the
        minimization at the snapshot instead of at its Roothaan image.
        """
        mf = self.mf
        saved = {key: mf.__dict__[key] for key in ("eig", "get_occ") if key in mf.__dict__}
        bound_eig = mf.eig
        bound_occ = mf.get_occ
        # Handed over on first use, so no device copy outlives the start of the minimization
        held = {"mo": mo_coeff, "occ": mo_occ}
        del mo_coeff, mo_occ

        def _eig_once(fock: Any, s1e: Any) -> Any:
            if "mo" in held:
                mo = held.pop("mo")
                try:
                    return _orbital_energies(fock, mo), mo
                except Exception:
                    return bound_eig(fock, s1e)[0], mo
            return bound_eig(fock, s1e)

        def _occ_once(mo_energy: Any = None, mo_coeff_arg: Any = None) -> Any:
            if "occ" in held:
                return held.pop("occ")
            return bound_occ(mo_energy, mo_coeff_arg)

        mf.eig = _eig_once
        mf.get_occ = _occ_once

        def _restore_start() -> None:
            for key in ("eig", "get_occ"):
                if key in saved:
                    mf.__dict__[key] = saved[key]
                else:
                    mf.__dict__.pop(key, None)

        return _restore_start

    def _snapshot_orbitals(self) -> Optional[Tuple[Any, Any]]:
        """Best-snapshot orbitals with integer occupations (GDM accepts no fractional occupations)."""
        snap = self.snapshot
        if snap.dm is None or snap.mo_coeff is None or snap.mo_occ is None:
            return None
        occ_h = np.asarray(_to_host(snap.mo_occ), dtype=np.float64)
        if occ_h.size == 0 or float(np.max(np.abs(occ_h - np.rint(occ_h)))) > 1e-8:
            return None
        return _materialize(snap.mo_coeff, self.is_gpu), _materialize(snap.mo_occ, self.is_gpu)

    def _run_gdm(self, dm0: Any) -> Tuple[bool, bool]:
        """GPU4PySCF geometric direct minimization; returns (ran_to_completion, converged).

        When ``dm0`` is the best snapshot, GDM starts from the snapshot orbitals.
        """
        mf = self.mf
        cfg = self.cfg
        try:
            from gpu4pyscf.scf.gdm import gdm as gdm_wrap
        except Exception as exc:
            self.gdm_error = f"{type(exc).__name__}: {exc}"
            self.strategy_path.append("gdm:unavailable")
            return (False, False)
        self._force_stage(3)
        remove_smearing_inplace(mf)
        n_rec = self._gdm_lbfgs_records()
        self.gdm_lbfgs_records = n_rec
        saved = self._apply({"level_shift": None, "damp": None, "max_cycle": max(2, int(cfg.gdm_max_cycle))})
        saved_cb = mf.callback
        mf.callback = None
        ran = False
        conv = False
        builds_before = self.n_fock_builds
        self._gdm_end_grad = None
        restore_start: Optional[Callable[[], None]] = None
        orbitals = self._snapshot_orbitals() if dm0 is not None else None
        if orbitals is not None:
            restore_start = self._install_orbital_start(orbitals[0], orbitals[1])
        del orbitals
        start = "orbitals" if restore_start is not None else "density"
        # Progress reference of the first block: the snapshot energy and gradient (exact for an orbital start)
        e_start = float(self.snapshot.best_e) if start == "orbitals" else float("nan")
        g_start = float(self.snapshot.best_grad) if start == "orbitals" else float("nan")
        self._log(
            f"gdm: geometric direct minimization from the best snapshot {start} (|g|={self.snapshot.best_grad:.3e}) "
            f"with {n_rec} L-BFGS pairs"
        )
        block = 0
        label = "gdm"
        try:
            opt = gdm_wrap(mf)
            opt.max_n_lbfgs_record = int(n_rec)
            while True:
                e_tot = float(opt.kernel(dm0=dm0))
                ran = True
                conv = bool(getattr(mf, "converged", False))
                n_it = int(getattr(mf, "cycles", 0) or 0)
                self.n_gdm_cycles += n_it
                self.n_cycles += n_it
                self._final_e = e_tot
                self.strategy_path.append(f"{label}:{n_it}{'*' if conv else ''}")
                if restore_start is not None:
                    restore_start()
                    restore_start = None
                if conv or block >= int(cfg.gdm_max_extensions):
                    break
                # The block used its whole budget; continue only while it made real progress.
                g_end = self._current_grad_norm()
                self._gdm_end_grad = g_end
                progress = (
                    math.isfinite(g_start)
                    and math.isfinite(e_start)
                    and math.isfinite(g_end)
                    and math.isfinite(e_tot)
                    and e_tot < e_start
                    and g_end <= float(cfg.gdm_extend_grad_ratio) * g_start
                )
                self._log(
                    f"{label}: unconverged after {n_it} iterations; E {e_start:.8f} -> {e_tot:.8f} Eh, "
                    f"|g| {g_start:.3e} -> {g_end:.3e}; {'extending' if progress else 'no further block'}"
                )
                if not progress:
                    break
                block += 1
                label = f"gdm_extend_{block}"
                if block == 1:
                    self.rescue_tags.append("gdm_extend")
                mo_end, occ_end = mf.mo_coeff, mf.mo_occ
                dm0 = mf.make_rdm1(mo_end, occ_end)
                restore_start = self._install_orbital_start(mo_end, occ_end)
                del mo_end, occ_end
                e_start, g_start = e_tot, g_end
                self._gdm_end_grad = None
        except Exception as exc:
            self.gdm_error = f"{type(exc).__name__}: {exc}"
            self._final_e = float("nan")
            self._gdm_end_grad = None
            _release_gpu_pool()
            self.strategy_path.append(f"{label}:error")
        finally:
            if restore_start is not None:
                restore_start()
            mf.callback = saved_cb
            self._restore(saved)
            self._probe_vram()
        self._log(f"gdm: converged={conv} after {self.n_fock_builds - builds_before} Fock builds")
        return (ran, conv)

    def _current_grad_norm(self) -> float:
        """Orbital gradient of the orbitals currently stored on mf (one full Fock build); feeds the snapshot."""
        mf = self.mf
        mo, occ = getattr(mf, "mo_coeff", None), getattr(mf, "mo_occ", None)
        if mo is None or occ is None:
            return float("inf")
        try:
            dm = mf.make_rdm1(mo, occ)
            vhf = mf.get_veff(mf.mol, dm)
            fock = mf.get_fock(vhf=vhf, dm=dm)
            g = _array_norm(mf.get_grad(mo, occ, fock))
            self.snapshot.offer(dm, mo, occ, _scalar(getattr(mf, "e_tot", None)), g, "gdm_final")
            return g
        except Exception:
            return float("inf")

    def _newton_cap(self) -> int:
        nao = int(self.profile.nao)
        if nao < int(self.cfg.gdm_min_nao):
            return int(self.cfg.newton_max_small)
        if nao < int(self.cfg.newton_mid_nao):
            return int(self.cfg.newton_max_mid)
        return int(self.cfg.newton_max_large)

    def _run_newton(
        self,
        max_macro: int,
        patience: Optional[int],
        tag: str,
        level_shift_value: Optional[float],
        damp_value: Optional[float],
        prefer_snapshot: bool,
    ) -> bool:
        mf = self.mf
        self._force_stage(3)
        saved = self._apply({"level_shift": level_shift_value, "damp": damp_value})
        saved_cb = mf.callback
        mf.callback = None
        self._remove_counter()
        snap_mo = _materialize(self.snapshot.mo_coeff, self.is_gpu)
        snap_occ = _materialize(self.snapshot.mo_occ, self.is_gpu)
        if prefer_snapshot and snap_mo is not None and snap_occ is not None:
            mo_c, mo_o = snap_mo, snap_occ
        else:
            mo_c = mf.mo_coeff if getattr(mf, "mo_coeff", None) is not None else snap_mo
            mo_o = mf.mo_occ if getattr(mf, "mo_occ", None) is not None else snap_occ
        # GPU4PySCF SOSCF calls the callback once per macro step and once more after the loop;
        # ``norm_gorb`` at macro step k is the gradient of the orbitals entering that step, so the
        # tracker pairs each gradient with the previous step's orbitals and energy.
        keep = _to_host if self.snapshot.on_host else (lambda arr: arr)
        track: Dict[str, Any] = {
            "best": float("inf"),
            "stall": 0,
            "mo": None,
            "occ": None,
            "e": None,
            "prev_mo": keep(mo_c) if mo_c is not None else None,
            "prev_e": None,
            "last_imacro": None,
        }
        macro_before = self.n_newton_macro
        conv = False
        try:
            mf_newton = mf.newton()
            mf_newton.max_cycle = int(max_macro)

            def _newton_cb(envs: Dict[str, Any]) -> None:
                imacro = envs.get("imacro")
                duplicate = imacro is not None and imacro == track["last_imacro"]
                track["last_imacro"] = imacro
                if duplicate:
                    return
                self.n_cycles += 1
                self.n_newton_macro += 1
                if patience is None:
                    return
                g = _scalar(envs.get("norm_gorb"), default=float("inf"))
                if g < track["best"]:
                    track.update(best=g, stall=0, mo=track["prev_mo"], occ=keep(envs.get("mo_occ")), e=track["prev_e"])
                elif not bool(envs.get("scf_conv", False)):
                    track["stall"] += 1
                track["prev_mo"] = keep(envs.get("mo_coeff"))
                track["prev_e"] = envs.get("e_tot")
                if track["stall"] >= int(patience) and not bool(envs.get("scf_conv", False)):
                    raise _NewtonStall()

            mf_newton.callback = _newton_cb
            try:
                e_tot = float(mf_newton.kernel(mo_c, mo_o))
                conv = bool(getattr(mf_newton, "converged", False))
                mf.converged = conv
                mf.e_tot = e_tot
                mf.mo_coeff = mf_newton.mo_coeff
                mf.mo_occ = mf_newton.mo_occ
                mf.mo_energy = mf_newton.mo_energy
                self._final_e = e_tot
            except _NewtonStall:
                mf.converged = False
                if track["mo"] is not None and track["occ"] is not None:
                    mf.mo_coeff = _materialize(track["mo"], self.is_gpu)
                    mf.mo_occ = _materialize(track["occ"], self.is_gpu)
                self._final_e = _scalar(track["e"])
                self.sentinel_events.append(
                    {
                        "pass": tag,
                        "kind": "newton_stall",
                        "cycle": int(self.n_newton_macro - macro_before),
                        "detail": f"|g| did not improve for {patience} macro steps",
                        "best_grad": track["best"] if math.isfinite(track["best"]) else None,
                        "total_cycles": int(self.n_cycles),
                    }
                )
                self._log(f"{tag}: |g| stopped decreasing for {patience} macro steps; stopping Newton")
        except Exception as exc:
            self.soscf_error = f"{type(exc).__name__}: {exc}"
            self._final_e = float("nan")
        finally:
            mf.callback = saved_cb
            self._restore(saved)
            if self._active:
                self._install_counter()
            self._probe_vram()
        self.strategy_path.append(f"{tag}:{self.n_newton_macro - macro_before}{'*' if conv else ''}")
        return conv

    # ----- rescue ladders -----------------------------------------------

    def _use_uks_ladder(self) -> bool:
        prof = self.profile
        return bool(prof.is_open) and (not prof.bs_active) and int(prof.nao) < int(self.cfg.sentinel_min_nao)

    def _uks_ladder(self) -> bool:
        """Open-shell rescue tiers; damping is reset to None after each tier.

        On CPU mean-field objects the reset value is 0.0 (see _backend_value).
        """
        cfg = self.cfg
        mf = self.mf
        prefix = "early_osc_" if (self.fast_trip is not None and self.fast_trip.kind == "oscillation") else ""
        keys = ("level_shift", "damp", "max_cycle", "diis_start_cycle", "diis_space")
        saved = {k: getattr(mf, k, None) for k in keys}
        orig_max_cycle = int(getattr(mf, "max_cycle", 100))
        orig_dsc = int(getattr(mf, "diis_start_cycle", 1))
        orig_space = int(getattr(mf, "diis_space", 8))
        off = self.make_sentinel(enabled=False)
        try:
            # Tier 1A: spin-fixed Fermi smearing with damped level shift
            self._force_stage(2)
            dm_seed = self.best_restart_dm()
            if apply_fermi_smearing_inplace(mf, cfg.smear_sigma_ha, self.is_gpu):
                mf.level_shift = float(cfg.uks_smear_level_shift)
                mf.damp = float(cfg.uks_smear_damp)
                mf.diis_start_cycle = int(cfg.uks_damp_diis_start_cycle)
                mf.diis_space = int(cfg.uks_smear_diis_space)
                mf.max_cycle = int(cfg.uks_smear_max_cycle)
                self._flush()
                try:
                    self._kernel_pass(dm_seed, "uks_smear", off, swallow=True)
                finally:
                    remove_smearing_inplace(mf)
            # Tier 1B: strong shift when the gradient is still large, otherwise straight to polish
            self._force_stage(3)
            dm_after = self.best_restart_dm()
            if self.snapshot.best_grad > float(cfg.uks_strong_grad_gate):
                strategy = f"{prefix}smear_lshift_{cfg.uks_strong_level_shift:.2f}"
                mf.level_shift = float(cfg.uks_strong_level_shift)
                mf.damp = float(cfg.uks_strong_damp)
                mf.diis_start_cycle = int(cfg.uks_damp_diis_start_cycle)
                mf.diis_space = int(cfg.uks_smear_diis_space)
                mf.max_cycle = int(cfg.uks_strong_max_cycle)
                self._flush()
                self._kernel_pass(dm_after, "uks_strong_shift", off)
                dm_pol = mf.make_rdm1() if bool(getattr(mf, "converged", False)) else self.best_restart_dm()
            else:
                strategy = f"{prefix}smear_polish"
                dm_pol = mf.make_rdm1() if getattr(mf, "mo_coeff", None) is not None else dm_after
            # Zero-shift polish; level_shift stays 0.0 (not None) so GPU4PySCF runs an
            # unshifted verification cycle.
            mf.level_shift = 0.0
            mf.damp = self._backend_value("damp", None)
            mf.diis_start_cycle = orig_dsc
            mf.diis_space = max(orig_space, 10)
            mf.max_cycle = int(cfg.uks_polish_max_cycle)
            self._force_stage(3)
            conv = self._kernel_pass(dm_pol, "uks_polish", off)
            mf.max_cycle = orig_max_cycle
            mf.diis_start_cycle = orig_dsc
            mf.diis_space = orig_space
            # Tier 2: Newton SOSCF
            if not conv:
                strategy = f"{prefix}smear_newton_soscf"
                conv = self._run_newton(int(cfg.uks_newton_max_cycle), None, "uks_newton", 0.0, 0.0, False)
            self._uks_strategy = strategy
            self.rescue_tags.append(strategy)
            return conv
        finally:
            for key, val in saved.items():
                setattr(mf, key, val)

    def _unified_ladder(self) -> bool:
        cfg = self.cfg
        mf = self.mf
        prof = self.profile
        if self.electronic_runaway:
            # Shifted and damped Roothaan iterations are what diverged; go straight to GDM.
            self._log("unified ladder: electronic runaway; level-shifted CDIIS and smearing skipped")
            return self._second_order_rungs()
        # Rung 1: level-shifted, damped CDIIS restarted from the lowest-gradient iterate
        self._force_stage(2)
        self._reset_diis()
        conv = self.run_pass(
            dm0=self.best_restart_dm(),
            overrides={
                "level_shift": float(cfg.r1_level_shift),
                "damp": float(cfg.r1_damp),
                "diis_start_cycle": int(cfg.r1_diis_start_cycle),
                "diis_space": int(cfg.r1_diis_space),
                "max_cycle": int(cfg.r1_max_cycle),
            },
            tag="stab_cdiis",
        )
        self.rescue_tags.append("stab_cdiis")
        needs_polish = conv
        dm_pol = _materialize(_to_host(mf.make_rdm1()), self.is_gpu) if conv else None
        # Rung 1b: Fermi smearing for near-degenerate frontiers (skipped for broken symmetry)
        if (not conv) and (not prof.bs_active) and self.snapshot.best_grad > float(cfg.smear_grad_gate):
            if apply_fermi_smearing_inplace(mf, cfg.smear_sigma_ha, self.is_gpu):
                self.rescue_tags.append("smear_cdiis")
                self._flush()
                self._reset_diis()
                self._snapshot_enabled = False
                try:
                    self.run_pass(
                        dm0=self.best_restart_dm(),
                        overrides={
                            "level_shift": float(cfg.smear_level_shift),
                            "damp": float(cfg.smear_damp),
                            "diis_start_cycle": int(cfg.smear_diis_start_cycle),
                            "diis_space": int(cfg.r1_diis_space),
                            "max_cycle": int(cfg.smear_max_cycle),
                        },
                        tag="smear_cdiis",
                        sentinels=False,
                        swallow=True,
                    )
                finally:
                    self._snapshot_enabled = True
                    remove_smearing_inplace(mf)
                needs_polish = True
                dm_pol = mf.make_rdm1() if getattr(mf, "mo_coeff", None) is not None else self.best_restart_dm()
        # Rung 2: zero-shift, zero-damp polish at the final screening cutoff
        if needs_polish:
            self._force_stage(3)
            self._reset_diis()
            conv = self.run_pass(
                dm0=dm_pol,
                overrides={"level_shift": None, "damp": None, "max_cycle": int(cfg.polish_max_cycle)},
                tag="polish",
            )
            self.rescue_tags.append("polish")
            if conv:
                return True
        return self._second_order_rungs()

    def _second_order_rungs(self) -> bool:
        """Rungs 3 and 4 of the unified ladder: GDM, then the Newton tail."""
        cfg = self.cfg
        prof = self.profile
        # Rung 3: geometric direct minimization (variational, VRAM-bounded L-BFGS history)
        if int(prof.nao) >= int(cfg.gdm_min_nao) or bool(prof.bs_active) or self.electronic_runaway:
            self.rescue_tags.append("gdm")
            ran, gdm_conv = self._run_gdm(self.best_restart_dm())
            if gdm_conv:
                return True
            if ran:
                # Reuse the gradient the progress check already evaluated at the final GDM orbitals.
                g_now = self._gdm_end_grad if self._gdm_end_grad is not None else self._current_grad_norm()
                if not (g_now < float(cfg.newton_tail_grad)):
                    self._log(
                        f"newton_tail skipped: |g|={g_now:.3e} lies outside the quadratic basin ({cfg.newton_tail_grad:.0e})"
                    )
                    return False
        # Rung 4: Newton tail with a size-dependent macro-step cap and early stop
        patience = int(cfg.newton_patience) if int(prof.nao) >= int(cfg.sentinel_min_nao) else None
        self.rescue_tags.append("newton_tail")
        return self._run_newton(self._newton_cap(), patience, "newton_tail", None, None, True)

    def rescue(self) -> bool:
        """Run the rescue ladder that matches the problem profile."""
        if self._use_uks_ladder():
            return self._uks_ladder()
        return self._unified_ladder()

    # ----- public entry points ------------------------------------------

    def solve(
        self,
        dm0: Any = None,
        first_pass_overrides: Optional[Dict[str, Any]] = None,
        enable_rescue: bool = True,
        polish_after_shifted_first_pass: bool = False,
        sentinels: Optional[bool] = None,
    ) -> ScfControlResult:
        """Fast path, optional zero-shift polish of a shifted first pass, then the rescue ladder."""
        use_sentinels = bool(enable_rescue) if sentinels is None else bool(sentinels)
        self.begin()
        conv = False
        try:
            conv = self._fast_path(dm0, first_pass_overrides, use_sentinels)
            shifted = any((first_pass_overrides or {}).get(k) not in (None, 0, 0.0) for k in ("level_shift", "damp"))
            if conv and polish_after_shifted_first_pass and shifted:
                dm_pol = _materialize(_to_host(self.mf.make_rdm1()), self.is_gpu)
                self._reset_diis()
                self._force_stage(3)
                conv = self.run_pass(
                    dm0=dm_pol,
                    overrides={"max_cycle": min(int(getattr(self.mf, "max_cycle", 100)), int(self.cfg.polish_max_cycle))},
                    tag="shift_polish",
                    sentinels=use_sentinels,
                )
            if (not conv) and enable_rescue:
                conv = self.rescue()
        finally:
            self.end()
        return self.result(conv)

    def guard_strategy(self) -> str:
        if self._uks_strategy is not None:
            return self._uks_strategy
        if not self.rescue_tags:
            return "none"
        prefix = _TRIP_PREFIX.get(self.fast_trip.kind, "") if self.fast_trip is not None else ""
        return prefix + "+".join(self.rescue_tags)

    def result(self, converged: bool) -> ScfControlResult:
        mf = self.mf
        if converged:
            e_tot = _scalar(getattr(mf, "e_tot", None))
        else:
            e_tot = self._final_e if math.isfinite(self._final_e) else self.snapshot.best_e
            if not math.isfinite(e_tot):
                e_tot = float("nan")
        mf.converged = bool(converged)
        return ScfControlResult(
            converged=bool(converged),
            e_tot_ha=float(e_tot),
            n_cycles=int(self.n_cycles),
            n_fock_builds=int(self.n_fock_builds),
            n_gdm_cycles=int(self.n_gdm_cycles),
            n_newton_macro=int(self.n_newton_macro),
            used_rescue=bool(self.rescue_tags) or self._uks_strategy is not None,
            guard_strategy=self.guard_strategy(),
            strategy_path=list(self.strategy_path),
            sentinel_events=list(self.sentinel_events),
            solvent_events=list(self.solvent_events),
            best_grad=float(self.snapshot.best_grad),
            init_guess_policy=self.init_guess_policy,
            gdm_lbfgs_records=int(self.gdm_lbfgs_records),
            peak_vram_gb=round(float(self.peak_vram_gb), 3),
            soscf_error=self.soscf_error,
            gdm_error=self.gdm_error,
        )


def run_controlled_scf(
    mf: Any,
    enable_rescue: bool = True,
    annealer: Any = None,
    task_spec: Optional[Dict[str, Any]] = None,
    config: Optional[ScfControlConfig] = None,
    route_tag: str = "",
    vram_probe: Optional[Callable[[], float]] = None,
    diis_reset_fn: Optional[Callable[[], None]] = None,
    dm0: Any = None,
) -> ScfControlResult:
    """Convenience entry point for routes whose engine needs no extra orchestration."""
    profile = profile_from_mf(mf, task_spec=task_spec, route_tag=route_tag)
    ctl = ScfController(
        mf,
        profile,
        config=config,
        annealer=annealer,
        diis_reset_fn=diis_reset_fn,
        vram_probe=vram_probe,
    )
    return ctl.solve(dm0=dm0, enable_rescue=enable_rescue)


__all__ = [
    "sentinel_arming",
    "ScfControlConfig",
    "ScfControlResult",
    "ScfController",
    "ScfProblemProfile",
    "ScfSentinel",
    "ScfSentinelStop",
    "TRANSITION_METAL_Z",
    "apply_fermi_smearing_inplace",
    "attach_implicit_solvent",
    "build_metal_spin_sad_guess",
    "config_from_uks",
    "finalize_gpu_solvent",
    "metal_spin_signs",
    "normalize_solvent_model",
    "profile_from_mf",
    "remove_smearing_inplace",
    "run_controlled_scf",
    "transition_metal_indices",
]
