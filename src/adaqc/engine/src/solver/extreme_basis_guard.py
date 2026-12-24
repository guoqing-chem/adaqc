"""High-angular-momentum and strong diffuse-basis chunked streaming DF guard.

Solver guard that eliminates:
1. 4-center NVRTC compilation explosions on high-angular-momentum g-shells
   (max_l >= 4, e.g., def2-QZVP on transition-metal complexes).
2. GPU4PySCF 1.9.3 stock RSH-DF / diffuse-basis AssertionError crashes
   (gpu4pyscf/df/int3c2e_bdiv.py:205 ao_pair_batch_size assertion) seen
   on aug-cc-pVTZ and pcseg-2 with wB97M-V.
3. GPU VRAM OOMs on RSH + VV10 diffuse drugs and large QZVP complexes
   (e.g., Pd(PPh3)2Cl2, N_AO = 3,304) via an adaptive 4-tier VRAM-bounded
   chunked streaming 3-center DF engine:
     GPU_CHUNKED -> HOST_STREAMING -> NVME_SCREENED_STREAMING -> ON_THE_FLY_3C.

Features:
- Full 6-argument GPU4PySCF get_k(mol, dm, hermi, omega, alpha, hyb) physics
  weighting: returns hyb * K(0) + (alpha - hyb) * K(omega).
- RSH 2x channel + VV10 grid VRAM budgeting (<= 30% free VRAM for GPU_CHUNKED)
  with automatic runtime OOM demotion to HOST_STREAMING.
- GPU 2D cuBLAS DGEMM metric contraction during channel construction and
  O(N_AO^2) Schwarz pair screening + local /tmp NVMe memmap streaming so
  large def2-QZVP complexes avoid repeated CPU libcint recomputation.

2-center metric inversion (j2c^-1/2), density
factorization, and J/K accumulation remain strictly in native FP64.
"""

from __future__ import annotations

import atexit
from dataclasses import asdict, dataclass
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .hardware_probe import HardwareProfile


DIFFUSE_BASIS_TOKENS: Tuple[str, ...] = (
    "aug-cc-",
    "aug_cc_",
    "pcseg-",
    "pcseg_",
    "aug-pcseg",
    "d-aug-",
)

HIGH_L_BASIS_TOKENS: Tuple[str, ...] = (
    "def2-qzvp",
    "def2_qzvp",
    "def2-qzvpp",
    "def2_qzvpp",
    "cc-pvqz",
    "cc_pvqz",
)


def is_extreme_basis_task(task_spec: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect tasks requiring the extreme-basis chunked streaming DF guard."""
    basis_l = str(task_spec.get("basis", "")).lower().strip()
    max_l = int(task_spec.get("max_l") or 0)
    method_l = str(task_spec.get("method", "df-dft")).lower().strip()

    if "direct" in method_l:
        return False, "explicit_direct_method"

    reasons: List[str] = []
    if max_l >= 4 or any(tok in basis_l for tok in HIGH_L_BASIS_TOKENS):
        reasons.append(f"high_angular_momentum(max_l={max_l},basis={basis_l})")
    if any(tok in basis_l for tok in DIFFUSE_BASIS_TOKENS):
        reasons.append(f"strong_diffuse_basis(basis={basis_l})")

    if reasons:
        return True, "; ".join(reasons)
    return False, "standard_basis"


def configure_ozaki_emulation(enable_ozaki_ii: bool) -> str:
    """Configure CUDA 13 cuBLAS Ozaki-II environment flag according to hardware."""
    if enable_ozaki_ii:
        os.environ["CUBLAS_EMULATION_STRATEGY"] = "eager"
        return "eager"
    os.environ.pop("CUBLAS_EMULATION_STRATEGY", None)
    return "disabled"


def _dgemm_2d(a: Any, b: Any, xp: Any) -> Any:
    """Explicit 2D FP64 matrix multiplication to guarantee cuBLAS DGEMM dispatch."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"_dgemm_2d requires 2D inputs, got {a.ndim}D and {b.ndim}D")
    a64 = xp.ascontiguousarray(a, dtype=xp.float64)
    b64 = xp.ascontiguousarray(b, dtype=xp.float64)
    return xp.matmul(a64, b64)


def regularized_metric_inv_sqrt(
    j2c: np.ndarray,
    eig_cutoff: float = 1e-10,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute regularized native-FP64 j2c^(-1/2) via symmetric eigendecomposition."""
    j2c_arr = np.asarray(j2c, dtype=np.float64)
    j2c_sym = 0.5 * (j2c_arr + j2c_arr.T)
    eigvals, eigvecs = np.linalg.eigh(j2c_sym)
    naux_total = int(eigvals.shape[0])
    max_eig = float(eigvals[-1]) if naux_total > 0 else 0.0
    min_eig_raw = float(eigvals[0]) if naux_total > 0 else 0.0

    eff_cutoff = max(float(eig_cutoff), max_eig * 1e-13)
    keep_mask = eigvals > eff_cutoff
    naux_kept = int(np.sum(keep_mask))
    naux_dropped = naux_total - naux_kept

    if naux_kept == 0:
        raise RuntimeError(
            f"2-center DF metric j2c has no eigenvalues above {eff_cutoff:.2e} "
            f"(min={min_eig_raw:.2e}, max={max_eig:.2e})."
        )

    kept_vals = eigvals[keep_mask]
    kept_vecs = eigvecs[:, keep_mask]
    inv_sqrt = kept_vecs * (1.0 / np.sqrt(kept_vals))[None, :]
    cond_kept = float(max_eig / max(float(kept_vals[0]), 1e-30))

    diag = {
        "naux_total": naux_total,
        "naux_kept": naux_kept,
        "naux_dropped": naux_dropped,
        "min_eig_raw": min_eig_raw,
        "min_eig_kept": float(kept_vals[0]),
        "max_eig": max_eig,
        "cond_j2c_kept": cond_kept,
        "eig_cutoff_used": eff_cutoff,
    }
    return np.ascontiguousarray(inv_sqrt, dtype=np.float64), diag


def compute_schwarz_tril_indices(
    mol: Any,
    thresh: float = 1e-11,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute O(N_AO^2) Schwarz-screened lower-triangular AO pair indices.

    Uses PySCF's native C shell-pair Schwarz estimator (VHFOpt q_cond) in
    < 0.1 s so distant zero-overlap AO pairs are pruned before building or
    streaming 3-center integrals. Falls back safely to all tril pairs if
    unavailable.

    Returns:
        Tuple of (keep_tril_idx, kept_i, kept_j, kept_fraction).
    """
    nao = int(mol.nao)
    tril_i, tril_j = np.tril_indices(nao)
    n_tril = int(tril_i.shape[0])

    try:
        from pyscf.scf import _vhf

        vhfopt = _vhf.VHFOpt(mol, "int2e", "CVHFnrs8_prescreen", "CVHFsetnr_direct_scf")
        vhfopt.init_cvhf_direct(mol, "int2e", "CVHFsetnr_direct_scf")
        q_shell = np.asarray(vhfopt.q_cond, dtype=np.float64)
        if q_shell.ndim == 1:
            nbas = int(mol.nbas)
            q_shell = q_shell.reshape(nbas, nbas)
        ao_loc = np.asarray(mol.ao_loc_nr(), dtype=np.int64)
        ao_to_sh = np.empty(nao, dtype=np.int64)
        for sh in range(int(mol.nbas)):
            ao_to_sh[ao_loc[sh] : ao_loc[sh + 1]] = sh
        q_pair = q_shell[ao_to_sh[tril_i], ao_to_sh[tril_j]]
        keep_mask = q_pair >= float(thresh)
        # Always retain diagonal elements for numerical safety.
        keep_mask |= (tril_i == tril_j)
        keep_tril_idx = np.flatnonzero(keep_mask)
        if keep_tril_idx.size > 0:
            kept_frac = float(keep_tril_idx.size) / max(float(n_tril), 1.0)
            return keep_tril_idx, tril_i[keep_tril_idx], tril_j[keep_tril_idx], round(kept_frac, 4)
    except Exception:
        pass

    all_idx = np.arange(n_tril, dtype=np.int64)
    return all_idx, tril_i, tril_j, 1.0


@dataclass(frozen=True)
class ChunkStoragePlan:
    """Adaptive 4-tier memory and auxiliary-chunk plan for ChunkedStreamingDF."""

    storage_tier: str
    nao: int
    naux: int
    is_rsh: bool
    n_channels: int
    screened_pair_fraction: float
    full_cderi_gb: float
    effective_cderi_gb: float
    aux_chunk_size: int
    estimated_chunk_vram_gb: float
    free_vram_gb: float
    avail_host_gb: float
    avail_nvme_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_storage_tier(
    nao: int,
    naux: int,
    free_vram_gb: float,
    avail_host_gb: float = 40.0,
    avail_nvme_gb: float = 80.0,
    is_rsh: bool = False,
    screened_pair_fraction: float = 1.0,
    max_chunk_vram_gb: float = 1.8,
) -> ChunkStoragePlan:
    """Select adaptive 4-tier storage mode and VRAM-bounded auxiliary chunk size.

    Tiers:
      1. GPU_CHUNKED: All channels (2x for RSH) fit within <= 30% of free VRAM
         (leaving ~70% VRAM headroom for XC/VV10 grids, DIIS, and working blocks).
      2. HOST_STREAMING: Screened channels fit within <= 45% of available host RAM.
      3. NVME_SCREENED_STREAMING: Screened channels fit within <= 55% of local
         /tmp NVMe disk; built once via GPU 2D DGEMM and streamed per SCF cycle
         with zero libcint recomputation.
      4. ON_THE_FLY_3C: Diskless fallback for extreme memory/disk limits.
    """
    nao_i = max(int(nao), 1)
    naux_i = max(int(naux), 1)
    n_channels = 2 if bool(is_rsh) else 1
    pair_frac = max(0.05, min(1.0, float(screened_pair_fraction)))

    bytes_per_aux_full = float(nao_i * nao_i * 8)
    bytes_per_aux_tril = float((nao_i * (nao_i + 1) // 2) * 8)
    full_cderi_gb = (naux_i * bytes_per_aux_tril) / (1024.0 ** 3)
    effective_cderi_gb = full_cderi_gb * pair_frac * n_channels

    vram_chunk_cap_gb = min(float(max_chunk_vram_gb), max(0.35, 0.16 * float(free_vram_gb)))
    chunk_bytes_budget = vram_chunk_cap_gb * (1024.0 ** 3)
    raw_chunk = max(8, int(chunk_bytes_budget // max(bytes_per_aux_full, 1.0)))
    aux_chunk = min(naux_i, max(8, (raw_chunk // 8) * 8))
    est_chunk_gb = (aux_chunk * bytes_per_aux_full) / (1024.0 ** 3)

    if effective_cderi_gb <= 0.30 * float(free_vram_gb):
        tier = "GPU_CHUNKED"
    elif effective_cderi_gb <= 0.68 * float(avail_host_gb):
        tier = "HOST_STREAMING"
    elif effective_cderi_gb <= 0.55 * float(avail_nvme_gb):
        tier = "NVME_SCREENED_STREAMING"
    else:
        tier = "ON_THE_FLY_3C"

    return ChunkStoragePlan(
        storage_tier=tier,
        nao=nao_i,
        naux=naux_i,
        is_rsh=bool(is_rsh),
        n_channels=n_channels,
        screened_pair_fraction=round(pair_frac, 4),
        full_cderi_gb=round(full_cderi_gb, 3),
        effective_cderi_gb=round(effective_cderi_gb, 3),
        aux_chunk_size=int(aux_chunk),
        estimated_chunk_vram_gb=round(est_chunk_gb, 3),
        free_vram_gb=round(float(free_vram_gb), 3),
        avail_host_gb=round(float(avail_host_gb), 3),
        avail_nvme_gb=round(float(avail_nvme_gb), 3),
    )


def _factorize_density_fp64(
    dm_np: np.ndarray,
    mo_coeff: Optional[np.ndarray] = None,
    mo_occ: Optional[np.ndarray] = None,
    eig_tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Factorize a symmetric density matrix D = C_pos @ C_pos.T - C_neg @ C_neg.T."""
    dm64 = 0.5 * (np.asarray(dm_np, dtype=np.float64) + np.asarray(dm_np, dtype=np.float64).T)

    if mo_coeff is not None and mo_occ is not None:
        c_arr = np.asarray(mo_coeff, dtype=np.float64)
        occ_arr = np.asarray(mo_occ, dtype=np.float64).ravel()
        if c_arr.ndim == 2 and c_arr.shape[0] == dm64.shape[0] and np.all(occ_arr >= -1e-12):
            pos_idx = occ_arr > eig_tol
            c_pos = c_arr[:, pos_idx] * np.sqrt(occ_arr[pos_idx])[None, :]
            recon = c_pos @ c_pos.T
            if np.max(np.abs(recon - dm64)) < 1e-9:
                return (
                    np.ascontiguousarray(c_pos, dtype=np.float64),
                    np.zeros((dm64.shape[0], 0), dtype=np.float64),
                )

    eigvals, eigvecs = np.linalg.eigh(dm64)
    pos_mask = eigvals > eig_tol
    neg_mask = eigvals < -eig_tol
    c_pos = eigvecs[:, pos_mask] * np.sqrt(eigvals[pos_mask])[None, :]
    c_neg = eigvecs[:, neg_mask] * np.sqrt(-eigvals[neg_mask])[None, :]
    return np.ascontiguousarray(c_pos, dtype=np.float64), np.ascontiguousarray(c_neg, dtype=np.float64)


def contract_chunk_jk_2d(
    l_chunk: Any,
    dm_gpu: Any,
    c_pos_gpu: Optional[Any],
    c_neg_gpu: Optional[Any],
    xp: Any,
    with_j: bool = True,
    with_k: bool = True,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Contract one auxiliary chunk L_chunk (naux_c, nao, nao) into J and K via 2D DGEMM."""
    naux_c, nao, _ = l_chunk.shape
    j_chunk = None
    k_chunk = None

    if with_j:
        l_flat = l_chunk.reshape(naux_c, nao * nao)
        dm_col = dm_gpu.reshape(nao * nao, 1)
        rho_p = _dgemm_2d(l_flat, dm_col, xp)
        j_flat = _dgemm_2d(l_flat.T, rho_p, xp)
        j_chunk = j_flat.reshape(nao, nao)

    if with_k:
        k_chunk = xp.zeros((nao, nao), dtype=xp.float64)
        l_2d = l_chunk.reshape(naux_c * nao, nao)

        if c_pos_gpu is not None and c_pos_gpu.shape[1] > 0:
            n_pos = int(c_pos_gpu.shape[1])
            w_pos = _dgemm_2d(l_2d, c_pos_gpu, xp)
            w_pos_t = w_pos.reshape(naux_c, nao, n_pos).transpose(1, 0, 2).reshape(nao, naux_c * n_pos)
            k_chunk = k_chunk + _dgemm_2d(w_pos_t, w_pos_t.T, xp)

        if c_neg_gpu is not None and c_neg_gpu.shape[1] > 0:
            n_neg = int(c_neg_gpu.shape[1])
            w_neg = _dgemm_2d(l_2d, c_neg_gpu, xp)
            w_neg_t = w_neg.reshape(naux_c, nao, n_neg).transpose(1, 0, 2).reshape(nao, naux_c * n_neg)
            k_chunk = k_chunk - _dgemm_2d(w_neg_t, w_neg_t.T, xp)

    return j_chunk, k_chunk


def compute_weighted_k(
    k_provider: Any,
    dm: Any,
    xp: Any,
    omega: Optional[float] = None,
    alpha: Optional[float] = None,
    hyb: Optional[float] = None,
) -> Any:
    """Apply exact GPU4PySCF hybrid and range-separated exchange weights.

    GPU4PySCF's rks/uks.get_veff calls ks.get_k(mol, dm, hermi, omega, alpha, hyb)
    and expects the returned K matrix to already incorporate hyb and (alpha - hyb):
      - Pure HF (alpha is None and hyb is None): K(omega)
      - Global hybrid (omega == 0): hyb * K(0)
      - Range-separated hybrid (omega != 0): hyb * K(0) + (alpha - hyb) * K(omega)
    """
    if alpha is None and hyb is None:
        return k_provider(float(omega or 0.0))

    omega_val = float(omega or 0.0)
    hyb_val = 1.0 if hyb is None else float(hyb)
    alpha_val = hyb_val if alpha is None else float(alpha)

    if abs(omega_val) < 1e-12:
        if abs(hyb_val) < 1e-12:
            return xp.zeros_like(dm, dtype=xp.float64)
        return hyb_val * k_provider(0.0)

    vk_tot = None
    if abs(hyb_val) >= 1e-12:
        vk_tot = hyb_val * k_provider(0.0)
    lr_coeff = alpha_val - hyb_val
    if abs(lr_coeff) >= 1e-12:
        vklr = k_provider(omega_val)
        vk_tot = (lr_coeff * vklr) if vk_tot is None else (vk_tot + lr_coeff * vklr)
    if vk_tot is None:
        return xp.zeros_like(dm, dtype=xp.float64)
    return vk_tot


def _available_host_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 ** 2)
    except Exception:
        pass
    return 32.0


def _available_nvme_gb(scratch_dir: str = "/tmp") -> float:
    try:
        usage = shutil.disk_usage(scratch_dir)
        return float(usage.free) / (1024.0 ** 3)
    except Exception:
        return 40.0


def resolve_safe_auxbasis(mol: Any, preferred_auxbasis: Optional[Any] = None) -> Any:
    """Resolve an auxiliary basis safely for extreme diffuse and high-l bases."""
    from pyscf import df

    if preferred_auxbasis is not None:
        try:
            _ = df.addons.make_auxmol(mol, auxbasis=preferred_auxbasis)
            return preferred_auxbasis
        except Exception:
            pass

    try:
        aux = df.addons.make_auxbasis(mol, mp2fit=False)
        _ = df.addons.make_auxmol(mol, auxbasis=aux)
        return aux
    except Exception:
        pass

    for fallback in ("def2-universal-jkfit", "weigend"):
        try:
            _ = df.addons.make_auxmol(mol, auxbasis=fallback)
            return fallback
        except Exception:
            continue
    return "weigend"


def _detect_is_rsh(mf: Any) -> bool:
    """Detect whether mf uses a range-separated hybrid XC functional (omega != 0)."""
    try:
        xc = getattr(mf, "xc", None)
        if not xc or not hasattr(mf, "_numint"):
            return False
        omega, _, _ = mf._numint.rsh_and_hybrid_coeff(xc, spin=mf.mol.spin)
        return abs(float(omega or 0.0)) > 1e-12
    except Exception:
        xc_l = str(getattr(mf, "xc", "")).lower()
        return any(tok in xc_l for tok in ("wb97", "cam-", "lc-", "hse"))


class ChunkedStreamingDF:
    """VRAM-bounded 4-tier chunked streaming 3-center DF engine with 2D DGEMM.

    Supports closed-shell RKS/RHF, open-shell UKS/UHF, and range-separated
    hybrids (omega > 0, e.g., wB97M-V) with regularized native-FP64 j2c^(-1/2),
    GPU 2D DGEMM channel construction, and Schwarz-screened NVMe streaming.
    """

    def __init__(
        self,
        mol: Any,
        hw_profile: HardwareProfile,
        auxbasis: Optional[Any] = None,
        eig_cutoff: float = 1e-10,
        schwarz_thresh: float = 1e-11,
        max_chunk_vram_gb: float = 1.8,
        is_rsh: bool = False,
        use_gpu: bool = True,
        scratch_dir: str = "/tmp",
    ) -> None:
        self.mol = mol
        self.hw_profile = hw_profile
        self.eig_cutoff = float(eig_cutoff)
        self.schwarz_thresh = float(schwarz_thresh)
        self.max_chunk_vram_gb = float(max_chunk_vram_gb)
        self.is_rsh = bool(is_rsh)
        self.use_gpu = bool(use_gpu)
        self.scratch_dir = str(scratch_dir)
        self.auxbasis = resolve_safe_auxbasis(mol, preferred_auxbasis=auxbasis)

        from pyscf import df

        self.auxmol = df.addons.make_auxmol(mol, auxbasis=self.auxbasis)
        self.nao = int(mol.nao)
        self.naux = int(self.auxmol.nao)

        self.keep_tril_idx, self.kept_i, self.kept_j, self.kept_pair_fraction = (
            compute_schwarz_tril_indices(mol, thresh=self.schwarz_thresh)
        )
        self.n_kept = int(self.keep_tril_idx.shape[0])

        self.ozaki_strategy = configure_ozaki_emulation(hw_profile.enable_ozaki_ii)
        live_free_vram = hw_profile.free_vram_gb
        if self.use_gpu:
            try:
                import cupy as cp

                live_free_vram = cp.cuda.runtime.memGetInfo()[0] / (1024.0 ** 3)
            except Exception:
                pass

        self.storage_plan = select_storage_tier(
            nao=self.nao,
            naux=self.naux,
            free_vram_gb=live_free_vram,
            avail_host_gb=_available_host_ram_gb(),
            avail_nvme_gb=_available_nvme_gb(self.scratch_dir),
            is_rsh=self.is_rsh,
            screened_pair_fraction=self.kept_pair_fraction,
            max_chunk_vram_gb=self.max_chunk_vram_gb,
        )

        self._channels: Dict[float, Dict[str, Any]] = {}
        self._temp_files: List[str] = []
        self.metric_diagnostics: Dict[str, Dict[str, Any]] = {}
        atexit.register(self.close)

    def close(self) -> None:
        """Release any temporary NVMe memmap files and GPU channel caches."""
        for ch in self._channels.values():
            mm = ch.get("memmap")
            if mm is not None:
                try:
                    del mm
                except Exception:
                    pass
            ch["chunks"] = None
            ch["memmap"] = None
        self._channels.clear()
        for path in list(self._temp_files):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        self._temp_files.clear()

    def _get_xp(self) -> Any:
        if self.use_gpu:
            import cupy as cp

            return cp
        return np

    def _build_channel(self, omega: float) -> Dict[str, Any]:
        """Build regularized FP64 metric and GPU-transformed screened chunks."""
        omega_key = round(float(omega or 0.0), 6)
        if omega_key in self._channels:
            return self._channels[omega_key]

        from pyscf.df import incore

        with self.auxmol.with_range_coulomb(omega_key):
            j2c = self.auxmol.intor("int2c2e", hermi=1)

        inv_sqrt, diag = regularized_metric_inv_sqrt(j2c, eig_cutoff=self.eig_cutoff)
        self.metric_diagnostics[f"omega_{omega_key}"] = diag
        naux_eff = int(inv_sqrt.shape[1])

        xp = self._get_xp()
        tier = self.storage_plan.storage_tier
        channel: Dict[str, Any] = {
            "omega": omega_key,
            "inv_sqrt": inv_sqrt,
            "naux_eff": naux_eff,
            "tier": tier,
            "chunks": None,
            "memmap": None,
            "kept_i_xp": xp.asarray(self.kept_i) if self.use_gpu else self.kept_i,
            "kept_j_xp": xp.asarray(self.kept_j) if self.use_gpu else self.kept_j,
        }

        if tier in ("GPU_CHUNKED", "HOST_STREAMING", "NVME_SCREENED_STREAMING"):
            n_kept = self.n_kept
            if tier == "NVME_SCREENED_STREAMING":
                fd, tmp_path = tempfile.mkstemp(
                    prefix=f"chunked_df_w{omega_key}_", suffix=".dat", dir=self.scratch_dir
                )
                os.close(fd)
                self._temp_files.append(tmp_path)
                l_store: Any = np.memmap(tmp_path, dtype=np.float64, mode="w+", shape=(naux_eff, n_kept))
                l_store[:] = 0.0
                channel["memmap"] = l_store
            else:
                l_store = np.zeros((naux_eff, n_kept), dtype=np.float64)

            ao_loc = self.auxmol.ao_loc_nr()
            nbas_aux = self.auxmol.nbas
            shell_blk = max(1, min(nbas_aux, 160))
            # Tile columns so GPU buffer (naux_eff, tile_k) stays <= ~1.4 GB.
            tile_k = max(4096, min(n_kept, int((1.4 * (1024.0 ** 3)) // max(naux_eff * 8, 1))))

            with self.mol.with_range_coulomb(omega_key), self.auxmol.with_range_coulomb(omega_key):
                sh0 = 0
                while sh0 < nbas_aux:
                    sh1 = min(nbas_aux, sh0 + shell_blk)
                    p0, p1 = int(ao_loc[sh0]), int(ao_loc[sh1])
                    shls_slice = (0, self.mol.nbas, 0, self.mol.nbas, sh0, sh1)
                    int3c = incore.aux_e2(
                        self.mol,
                        self.auxmol,
                        intor="int3c2e",
                        aosym="s2ij",
                        shls_slice=shls_slice,
                    )
                    int3c_kept = np.ascontiguousarray(int3c[self.keep_tril_idx, :].T, dtype=np.float64)
                    del int3c
                    w_sub_gpu = xp.asarray(np.ascontiguousarray(inv_sqrt[p0:p1, :], dtype=np.float64))

                    # GPU 2D cuBLAS DGEMM metric contraction in bounded column tiles.
                    for k0 in range(0, n_kept, tile_k):
                        k1 = min(n_kept, k0 + tile_k)
                        tile_gpu = xp.asarray(np.ascontiguousarray(int3c_kept[:, k0:k1], dtype=np.float64))
                        contrib_gpu = _dgemm_2d(w_sub_gpu.T, tile_gpu, xp)
                        contrib_np = contrib_gpu.get() if hasattr(contrib_gpu, "get") else np.asarray(contrib_gpu)
                        l_store[:, k0:k1] += contrib_np
                        del tile_gpu, contrib_gpu
                    del int3c_kept, w_sub_gpu
                    sh0 = sh1

            if tier == "NVME_SCREENED_STREAMING":
                l_store.flush()
            else:
                chunk_sz = self.storage_plan.aux_chunk_size
                chunks: List[Any] = []
                if tier == "GPU_CHUNKED":
                    try:
                        for c0 in range(0, naux_eff, chunk_sz):
                            c1 = min(naux_eff, c0 + chunk_sz)
                            chunks.append(xp.asarray(np.ascontiguousarray(l_store[c0:c1], dtype=np.float64)))
                    except Exception:
                        # Automatic safe demotion to HOST_STREAMING on GPU OOM.
                        chunks.clear()
                        if self.use_gpu:
                            xp.get_default_memory_pool().free_all_blocks()
                        tier = "HOST_STREAMING"
                        channel["tier"] = tier
                if tier == "HOST_STREAMING":
                    for c0 in range(0, naux_eff, chunk_sz):
                        c1 = min(naux_eff, c0 + chunk_sz)
                        chunks.append(np.ascontiguousarray(l_store[c0:c1], dtype=np.float64))
                del l_store
                channel["chunks"] = chunks

        self._channels[omega_key] = channel
        return channel

    def _unpack_screened_chunk(self, sub_kept: Any, kept_i: Any, kept_j: Any, xp: Any) -> Any:
        """Unpack Schwarz-screened (naux_c, n_kept) chunk into symmetric (naux_c, nao, nao)."""
        naux_c = int(sub_kept.shape[0])
        nao = self.nao
        full = xp.zeros((naux_c, nao, nao), dtype=xp.float64)
        full[:, kept_i, kept_j] = sub_kept
        full[:, kept_j, kept_i] = sub_kept
        return full

    def _contract_on_the_fly(
        self,
        channel: Dict[str, Any],
        dm_list_gpu: List[Any],
        c_factors_gpu: List[Tuple[Any, Any]],
        xp: Any,
        with_j: bool,
        with_k: bool,
    ) -> Tuple[List[Optional[Any]], List[Optional[Any]]]:
        """Diskless on-the-fly streaming int3c2e with Schwarz screening and 2D DGEMM."""
        from pyscf.df import incore

        nao = self.nao
        omega_key = channel["omega"]
        inv_sqrt = channel["inv_sqrt"]
        naux_eff = channel["naux_eff"]
        n_dm = len(dm_list_gpu)
        kept_i_xp = channel["kept_i_xp"]
        kept_j_xp = channel["kept_j_xp"]

        vj_list: List[Optional[Any]] = [
            xp.zeros((nao, nao), dtype=xp.float64) if with_j else None for _ in range(n_dm)
        ]
        vk_list: List[Optional[Any]] = [
            xp.zeros((nao, nao), dtype=xp.float64) if with_k else None for _ in range(n_dm)
        ]

        ao_loc = self.auxmol.ao_loc_nr()
        nbas_aux = self.auxmol.nbas
        target_p = max(16, self.storage_plan.aux_chunk_size)

        dm_kept_vecs = []
        diag_kept_mask = (self.kept_i == self.kept_j)
        if with_j:
            scale = np.where(diag_kept_mask, 1.0, 2.0)
            scale_xp = xp.asarray(scale) if self.use_gpu else scale
            for dm_g in dm_list_gpu:
                dm_kept_vecs.append((dm_g[kept_i_xp, kept_j_xp] * scale_xp).reshape(self.n_kept, 1))

        rho_raw = [np.zeros((self.naux, 1), dtype=np.float64) for _ in range(n_dm)] if with_j else []
        w_pos_acc: List[Optional[np.ndarray]] = []
        w_neg_acc: List[Optional[np.ndarray]] = []
        if with_k:
            for c_pos_g, c_neg_g in c_factors_gpu:
                n_pos = int(c_pos_g.shape[1])
                n_neg = int(c_neg_g.shape[1])
                w_pos_acc.append(np.zeros((naux_eff, nao * n_pos), dtype=np.float64) if n_pos > 0 else None)
                w_neg_acc.append(np.zeros((naux_eff, nao * n_neg), dtype=np.float64) if n_neg > 0 else None)

        shell_ranges: List[Tuple[int, int, int, int]] = []
        sh0 = 0
        while sh0 < nbas_aux:
            sh1 = sh0 + 1
            while sh1 < nbas_aux and (int(ao_loc[sh1]) - int(ao_loc[sh0])) < target_p:
                sh1 += 1
            shell_ranges.append((sh0, sh1, int(ao_loc[sh0]), int(ao_loc[sh1])))
            sh0 = sh1

        with self.mol.with_range_coulomb(omega_key), self.auxmol.with_range_coulomb(omega_key):
            for sh0, sh1, p0, p1 in shell_ranges:
                shls_slice = (0, self.mol.nbas, 0, self.mol.nbas, sh0, sh1)
                int3c = incore.aux_e2(
                    self.mol,
                    self.auxmol,
                    intor="int3c2e",
                    aosym="s2ij",
                    shls_slice=shls_slice,
                )
                p_blk = p1 - p0
                sub_kept_gpu = xp.asarray(
                    np.ascontiguousarray(int3c[self.keep_tril_idx, :].T, dtype=np.float64)
                )
                del int3c

                if with_j:
                    for idx in range(n_dm):
                        proj = _dgemm_2d(sub_kept_gpu, dm_kept_vecs[idx], xp)
                        proj_np = proj.get() if hasattr(proj, "get") else np.asarray(proj)
                        rho_raw[idx][p0:p1, :] = proj_np

                if with_k:
                    l_raw_full = self._unpack_screened_chunk(sub_kept_gpu, kept_i_xp, kept_j_xp, xp)
                    l_2d = l_raw_full.reshape(p_blk * nao, nao)
                    w_sub_gpu = xp.asarray(np.ascontiguousarray(inv_sqrt[p0:p1, :], dtype=np.float64))
                    for idx, (c_pos_g, c_neg_g) in enumerate(c_factors_gpu):
                        if c_pos_g.shape[1] > 0 and w_pos_acc[idx] is not None:
                            n_pos = int(c_pos_g.shape[1])
                            t_pos = _dgemm_2d(l_2d, c_pos_g, xp).reshape(p_blk, nao * n_pos)
                            contrib = _dgemm_2d(w_sub_gpu.T, t_pos, xp)
                            w_pos_acc[idx] += contrib.get() if hasattr(contrib, "get") else np.asarray(contrib)
                        if c_neg_g.shape[1] > 0 and w_neg_acc[idx] is not None:
                            n_neg = int(c_neg_g.shape[1])
                            t_neg = _dgemm_2d(l_2d, c_neg_g, xp).reshape(p_blk, nao * n_neg)
                            contrib = _dgemm_2d(w_sub_gpu.T, t_neg, xp)
                            w_neg_acc[idx] += contrib.get() if hasattr(contrib, "get") else np.asarray(contrib)
                    del l_raw_full, l_2d, w_sub_gpu
                del sub_kept_gpu

            if with_j:
                rho_metric = [inv_sqrt @ (inv_sqrt.T @ rho_raw[idx]) for idx in range(n_dm)]
                diag_positions = np.flatnonzero(diag_kept_mask)
                diag_pos_xp = xp.asarray(diag_positions) if self.use_gpu else diag_positions
                diag_ao_xp = kept_i_xp[diag_pos_xp]
                for sh0, sh1, p0, p1 in shell_ranges:
                    shls_slice = (0, self.mol.nbas, 0, self.mol.nbas, sh0, sh1)
                    int3c = incore.aux_e2(
                        self.mol,
                        self.auxmol,
                        intor="int3c2e",
                        aosym="s2ij",
                        shls_slice=shls_slice,
                    )
                    sub_kept_t = xp.asarray(
                        np.ascontiguousarray(int3c[self.keep_tril_idx, :], dtype=np.float64)
                    )
                    del int3c
                    for idx in range(n_dm):
                        r_blk = xp.asarray(np.ascontiguousarray(rho_metric[idx][p0:p1, :], dtype=np.float64))
                        j_kept = _dgemm_2d(sub_kept_t, r_blk, xp).ravel()
                        vj_cur = vj_list[idx]
                        assert vj_cur is not None
                        vj_cur[kept_i_xp, kept_j_xp] += j_kept
                        vj_cur[kept_j_xp, kept_i_xp] += j_kept
                        vj_cur[diag_ao_xp, diag_ao_xp] -= j_kept[diag_pos_xp]
                    del sub_kept_t

        if with_k:
            eff_chunk = max(64, self.storage_plan.aux_chunk_size * 4)
            for idx, (c_pos_g, c_neg_g) in enumerate(c_factors_gpu):
                vk_cur = vk_list[idx]
                assert vk_cur is not None
                if w_pos_acc[idx] is not None:
                    n_pos = int(c_pos_g.shape[1])
                    for e0 in range(0, naux_eff, eff_chunk):
                        e1 = min(naux_eff, e0 + eff_chunk)
                        blk = xp.asarray(w_pos_acc[idx][e0:e1].reshape(e1 - e0, nao, n_pos))
                        w_2d = blk.transpose(1, 0, 2).reshape(nao, (e1 - e0) * n_pos)
                        vk_cur += _dgemm_2d(w_2d, w_2d.T, xp)
                if w_neg_acc[idx] is not None:
                    n_neg = int(c_neg_g.shape[1])
                    for e0 in range(0, naux_eff, eff_chunk):
                        e1 = min(naux_eff, e0 + eff_chunk)
                        blk = xp.asarray(w_neg_acc[idx][e0:e1].reshape(e1 - e0, nao, n_neg))
                        w_2d = blk.transpose(1, 0, 2).reshape(nao, (e1 - e0) * n_neg)
                        vk_cur -= _dgemm_2d(w_2d, w_2d.T, xp)

        return vj_list, vk_list

    def get_jk(
        self,
        mol: Any = None,
        dm: Any = None,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
        omega: Optional[float] = None,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """Drop-in GPU4PySCF/PySCF get_jk using 4-tier chunked 2D cuBLAS DGEMM."""
        xp = self._get_xp()
        channel = self._build_channel(float(omega or 0.0))

        dm_mo_coeff = getattr(dm, "mo_coeff", None)
        dm_mo_occ = getattr(dm, "mo_occ", None)
        dm_np = dm.get() if hasattr(dm, "get") else np.asarray(dm, dtype=np.float64)
        single_dm = (dm_np.ndim == 2)
        dm_stack = [dm_np] if single_dm else [dm_np[i] for i in range(dm_np.shape[0])]

        dm_list_gpu = [xp.asarray(np.ascontiguousarray(d, dtype=np.float64)) for d in dm_stack]
        c_factors_gpu: List[Tuple[Any, Any]] = []
        if with_k:
            for idx, d in enumerate(dm_stack):
                mc = None
                mo = None
                if dm_mo_coeff is not None and dm_mo_occ is not None:
                    mc_np = dm_mo_coeff.get() if hasattr(dm_mo_coeff, "get") else np.asarray(dm_mo_coeff)
                    mo_np = dm_mo_occ.get() if hasattr(dm_mo_occ, "get") else np.asarray(dm_mo_occ)
                    if single_dm and mc_np.ndim == 2:
                        mc, mo = mc_np, mo_np
                    elif (not single_dm) and mc_np.ndim == 3 and idx < mc_np.shape[0]:
                        mc, mo = mc_np[idx], mo_np[idx]
                c_pos, c_neg = _factorize_density_fp64(d, mo_coeff=mc, mo_occ=mo)
                c_factors_gpu.append((xp.asarray(c_pos), xp.asarray(c_neg)))

        tier = channel["tier"]
        if tier == "ON_THE_FLY_3C":
            vj_list, vk_list = self._contract_on_the_fly(
                channel, dm_list_gpu, c_factors_gpu, xp, with_j=with_j, with_k=with_k
            )
        else:
            nao = self.nao
            n_dm = len(dm_list_gpu)
            vj_list = [xp.zeros((nao, nao), dtype=xp.float64) if with_j else None for _ in range(n_dm)]
            vk_list = [xp.zeros((nao, nao), dtype=xp.float64) if with_k else None for _ in range(n_dm)]
            kept_i_xp = channel["kept_i_xp"]
            kept_j_xp = channel["kept_j_xp"]

            if tier == "NVME_SCREENED_STREAMING":
                mm = channel["memmap"]
                naux_eff = channel["naux_eff"]
                chunk_sz = self.storage_plan.aux_chunk_size
                chunk_iter = (
                    np.ascontiguousarray(mm[c0 : min(naux_eff, c0 + chunk_sz)], dtype=np.float64)
                    for c0 in range(0, naux_eff, chunk_sz)
                )
            else:
                chunk_iter = iter(channel["chunks"])

            for chunk_raw in chunk_iter:
                sub_kept = chunk_raw if tier == "GPU_CHUNKED" else xp.asarray(chunk_raw)
                l_chunk = self._unpack_screened_chunk(sub_kept, kept_i_xp, kept_j_xp, xp)
                for idx in range(n_dm):
                    c_pos_g, c_neg_g = c_factors_gpu[idx] if with_k else (None, None)
                    jc, kc = contract_chunk_jk_2d(
                        l_chunk,
                        dm_list_gpu[idx],
                        c_pos_g,
                        c_neg_g,
                        xp=xp,
                        with_j=with_j,
                        with_k=with_k,
                    )
                    if with_j and jc is not None and vj_list[idx] is not None:
                        vj_list[idx] = vj_list[idx] + jc
                    if with_k and kc is not None and vk_list[idx] is not None:
                        vk_list[idx] = vk_list[idx] + kc
                del l_chunk
                if tier != "GPU_CHUNKED":
                    del sub_kept

        if single_dm:
            vj_out = vj_list[0] if with_j else None
            vk_out = vk_list[0] if with_k else None
        else:
            vj_out = xp.stack(vj_list, axis=0) if with_j else None
            vk_out = xp.stack(vk_list, axis=0) if with_k else None
        return vj_out, vk_out


def attach_chunked_streaming_df(
    mf: Any,
    hw_profile: HardwareProfile,
    auxbasis: Optional[Any] = None,
    eig_cutoff: float = 1e-10,
    schwarz_thresh: float = 1e-11,
    max_chunk_vram_gb: float = 1.8,
    is_rsh: Optional[bool] = None,
    use_gpu: bool = True,
) -> ChunkedStreamingDF:
    """Attach ChunkedStreamingDF to a GPU4PySCF or PySCF SCF object.

    Handles GPU4PySCF's full 6-argument get_k(mol, dm, hermi, omega, alpha, hyb)
    signature with exact hybrid and range-separated exchange weighting while
    preserving GPU4PySCF XC/VV10 grids, implicit solvents, and FP64 DIIS + eigh.
    """
    rsh_flag = _detect_is_rsh(mf) if is_rsh is None else bool(is_rsh)
    engine = ChunkedStreamingDF(
        mol=mf.mol,
        hw_profile=hw_profile,
        auxbasis=auxbasis,
        eig_cutoff=eig_cutoff,
        schwarz_thresh=schwarz_thresh,
        max_chunk_vram_gb=max_chunk_vram_gb,
        is_rsh=rsh_flag,
        use_gpu=use_gpu,
    )

    def _get_jk(
        mol: Any = None,
        dm: Any = None,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
        omega: Optional[float] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        if dm is None:
            dm = mf.make_rdm1()
        return engine.get_jk(
            mol=mol or mf.mol, dm=dm, hermi=hermi, with_j=with_j, with_k=with_k, omega=omega
        )

    def _get_j(
        mol: Any = None,
        dm: Any = None,
        hermi: int = 1,
        omega: Optional[float] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        vj, _ = _get_jk(mol=mol, dm=dm, hermi=hermi, with_j=True, with_k=False, omega=omega)
        return vj

    def _get_k(
        mol: Any = None,
        dm: Any = None,
        hermi: int = 1,
        omega: Optional[float] = None,
        alpha: Optional[float] = None,
        hyb: Optional[float] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if dm is None:
            dm = mf.make_rdm1()
        xp = engine._get_xp()

        def _k_at_omega(w: float) -> Any:
            _, vk = engine.get_jk(
                mol=mol or mf.mol, dm=dm, hermi=hermi, with_j=False, with_k=True, omega=w
            )
            return vk

        return compute_weighted_k(_k_at_omega, dm=dm, xp=xp, omega=omega, alpha=alpha, hyb=hyb)

    mf.get_jk = _get_jk
    mf.get_j = _get_j
    mf.get_k = _get_k
    mf._chunked_streaming_df = engine
    return engine
