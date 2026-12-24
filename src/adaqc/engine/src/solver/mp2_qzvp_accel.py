"""Hardware-aware 2D-DGEMM DF-MP2 and fifth-rung double-hybrid accelerator.

This module reformulates DF-MP2 MO three-center half-transformation and
pair-correlation tensor contractions into explicit 2D blocked cuBLAS DGEMM
operations so that 1:64 / 1:32 consumer and inference GPUs (e.g. NVIDIA L4,
RTX 4090, RTX 5090) activate Ozaki-II tensor-core FP64 emulation, while native
1:2 datacenter GPUs (e.g. A100, H100) automatically bypass to stock GPU4PySCF
DF-MP2 to preserve peak native cuTENSOR performance.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import inspect
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Tuple

from .hardware_probe import HardwareProfile, probe_gpu_hardware

HARTREE_TO_KCAL = 627.5094740631

DOUBLE_HYBRID_SPECS: Dict[str, Dict[str, Any]] = {
    "b2plyp": {"scf_xc": "0.53*HF + 0.47*B88, 0.73*LYP", "pt2_c": 0.27},
    "pbe0-dh": {"scf_xc": "0.5*HF + 0.5*PBE, 0.875*PBE", "pt2_c": 0.125},
    "b2gp-plyp": {"scf_xc": "0.65*HF + 0.35*B88, 0.64*LYP", "pt2_c": 0.36},
}


def _resolve_frozen_core_count(mol: Any, frozen: Any = None) -> int:
    """Resolve number of frozen core spatial orbitals (default 0 for all-electron parity)."""
    if frozen is None or frozen is False or frozen == 0 or str(frozen).strip().lower() in ("", "0", "false", "none"):
        return 0
    if frozen is True or str(frozen).strip().lower() in ("true", "auto", "chemcore"):
        from pyscf.data import elements

        return max(0, int(elements.chemcore(mol)))
    return max(0, int(frozen))


def _detect_effective_avail_host_ram_gb() -> float:
    """Detect effective available container/host RAM (GiB) honoring cgroup v1/v2 quotas."""
    mem_avail_bytes: Optional[int] = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_bytes = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass

    cgroup_rem_bytes: Optional[int] = None
    cg2_max = Path("/sys/fs/cgroup/memory.max")
    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    if cg2_max.is_file() and cg2_cur.is_file():
        try:
            raw_max = cg2_max.read_text(encoding="utf-8").strip()
            if raw_max.isdigit():
                lim = int(raw_max)
                cur = int(cg2_cur.read_text(encoding="utf-8").strip())
                if 0 < lim < (1 << 60):
                    cgroup_rem_bytes = max(0, lim - cur)
        except OSError:
            pass
    else:
        cg1_lim = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cg1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if cg1_lim.is_file() and cg1_cur.is_file():
            try:
                lim = int(cg1_lim.read_text(encoding="utf-8").strip())
                cur = int(cg1_cur.read_text(encoding="utf-8").strip())
                if 0 < lim < (1 << 60):
                    cgroup_rem_bytes = max(0, lim - cur)
            except OSError:
                pass

    candidates = [x for x in (mem_avail_bytes, cgroup_rem_bytes) if x is not None]
    if not candidates:
        return 32.0
    return max(1.0, min(candidates) / (1024.0 ** 3))


def _resolve_streaming_scratch_dir() -> Path:
    """Choose best local scratch directory for optional NVMe memmap overflow."""
    for env_key in ("QC_MP2_SCRATCH_DIR", "QC_WORK_BASE"):
        val = os.environ.get(env_key, "").strip()
        if val and os.path.isdir(val) and os.access(val, os.W_OK):
            return Path(val)
    if os.path.isdir("/workspace") and os.access("/workspace", os.W_OK):
        return Path("/workspace")
    return Path(tempfile.gettempdir())


@dataclass
class MP2AccelResult:
    """Structured result for accelerated or bypassed DF-MP2 correlation."""

    e_corr: float
    e_corr_os: float
    e_corr_ss: float
    backend: str
    n_occ: int
    n_virt: int
    n_aux: int
    occ_blk: int
    homo_lumo_gap_ha: float
    t_df_build_s: float
    t_contract_s: float
    t_total_s: float
    peak_vram_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_occ_block_size(
    n_occ: int,
    n_virt: int,
    n_aux: int,
    free_vram_gb: float,
    safety_fraction: float = 0.30,
    max_blk: int = 12,
    include_operand_vram: bool = False,
) -> int:
    """Select an occupied-orbital block size that maximizes 2D DGEMM density safely.

    Each block pair (bi, bj) holds up to six (bi, n_virt, bj, n_virt) float64
    arrays at peak inside contract_mp2_energy_2d. When ``include_operand_vram``
    is True (host-streaming mode), the budget also accounts for the two uploaded
    ``(blk, n_virt, n_aux)`` 2D DGEMM operand tiles ``mat_i`` and ``mat_j``.
    """
    if n_occ <= 0 or n_virt <= 0:
        return 1
    budget_bytes = max(free_vram_gb * safety_fraction, 0.5) * (1024.0 ** 3)
    bytes_per_pair = 6.0 * (n_virt ** 2) * 8.0
    max_feasible = int((budget_bytes / max(bytes_per_pair, 1.0)) ** 0.5)
    if include_operand_vram and n_aux > 0:
        # Enforce: 2 * blk * n_virt * n_aux * 8 + 6 * blk^2 * n_virt^2 * 8 <= budget_bytes
        while max_feasible > 1:
            op_bytes = 2.0 * max_feasible * n_virt * n_aux * 8.0
            work_bytes = 6.0 * (max_feasible ** 2) * (n_virt ** 2) * 8.0
            if (op_bytes + work_bytes) <= budget_bytes:
                break
            max_feasible -= 1
    blk = max(1, min(n_occ, max_blk, max_feasible))
    return blk


def unpack_tril_chunk(chunk_tril: Any, n_ao: int, xp: Any) -> Any:
    """Unpack a (n_blk, n_ao*(n_ao+1)//2) lower-triangular 3-center chunk to (n_blk, n_ao, n_ao)."""
    n_blk = chunk_tril.shape[0]
    full = xp.empty((n_blk, n_ao, n_ao), dtype=xp.float64)
    idx_i, idx_j = xp.tril_indices(n_ao)
    full[:, idx_i, idx_j] = chunk_tril
    full[:, idx_j, idx_i] = chunk_tril
    return full


def half_transform_ov_2d(
    cderi_chunks: Iterable[Any],
    c_occ: Any,
    c_virt: Any,
    n_aux_total: int,
    xp: Any,
    return_aov: bool = False,
) -> Any:
    """Transform AO 3-center integrals into MO 3-center integrals via explicit 2D DGEMM.

    When ``return_aov=False`` (default), returns a C-contiguous array of shape
    ``(n_occ, n_virt, n_aux)``. When ``return_aov=True``, accumulates contiguously
    into ``(n_aux, n_occ, n_virt)`` to avoid strided last-axis writes inside the
    chunk loop, allowing the caller to transpose once after releasing AO DF buffers.
    """
    n_ao, n_occ = c_occ.shape
    n_virt = c_virt.shape[1]
    n_tril = n_ao * (n_ao + 1) // 2

    c_occ = xp.ascontiguousarray(c_occ, dtype=xp.float64)
    c_virt = xp.ascontiguousarray(c_virt, dtype=xp.float64)
    lov_aov = xp.empty((n_aux_total, n_occ, n_virt), dtype=xp.float64)

    p0 = 0
    for raw_chunk in cderi_chunks:
        chunk = xp.asarray(raw_chunk, dtype=xp.float64)
        if chunk.ndim == 2 and chunk.shape[1] == n_tril:
            chunk = unpack_tril_chunk(chunk, n_ao, xp)
        elif chunk.ndim == 2 and chunk.shape[0] == n_tril:
            chunk = unpack_tril_chunk(xp.ascontiguousarray(chunk.T), n_ao, xp)
        elif chunk.ndim == 3 and chunk.shape[1] == n_ao and chunk.shape[2] == n_ao:
            pass
        elif chunk.ndim == 3 and chunk.shape[0] == n_ao and chunk.shape[1] == n_ao:
            chunk = xp.ascontiguousarray(chunk.transpose(2, 0, 1))
        else:
            raise ValueError(
                f"Unexpected 3-center chunk shape {chunk.shape} for n_ao={n_ao}."
            )

        n_blk = chunk.shape[0]
        p1 = p0 + n_blk

        # Step 1: (n_blk * n_ao, n_ao) @ (n_ao, n_occ) -> (n_blk, n_ao, n_occ)
        chunk_2d = xp.ascontiguousarray(chunk).reshape(n_blk * n_ao, n_ao)
        del chunk
        tmp = xp.matmul(chunk_2d, c_occ)
        del chunk_2d
        tmp = tmp.reshape(n_blk, n_ao, n_occ)

        # Transpose to (n_blk, n_occ, n_ao) for contiguous Step 2 2D DGEMM
        tmp_t = xp.ascontiguousarray(tmp.transpose(0, 2, 1))
        del tmp

        # Step 2: (n_blk * n_occ, n_ao) @ (n_ao, n_virt) -> (n_blk, n_occ, n_virt)
        lov_blk = xp.matmul(tmp_t.reshape(n_blk * n_occ, n_ao), c_virt)
        del tmp_t
        lov_blk = lov_blk.reshape(n_blk, n_occ, n_virt)

        # Contiguous slice write along leading auxiliary axis
        lov_aov[p0:p1] = lov_blk
        del lov_blk
        p0 = p1

    if p0 != n_aux_total:
        lov_aov = xp.ascontiguousarray(lov_aov[:p0])
    if return_aov:
        return lov_aov
    return xp.ascontiguousarray(lov_aov.transpose(1, 2, 0))


def contract_mp2_energy_2d(
    lov_ova: Any,
    mo_energy_occ: Any,
    mo_energy_virt: Any,
    occ_blk: int = 16,
    xp: Any = None,
) -> Tuple[float, float]:
    """Contract closed-shell DF-MP2 OS and SS energies via blocked 2D DGEMM.

    Computes:
      E_OS = sum_{i,j,a,b} (ia|jb)^2 / (e_i + e_j - e_a - e_b)
      E_SS = sum_{i,j,a,b} (ia|jb) * [(ia|jb) - (ib|ja)] / (e_i + e_j - e_a - e_b)
    without ever materializing the full 4D O(o^2 v^2) amplitude tensor.
    """
    if xp is None:
        import numpy as np

        xp = np

    n_occ, n_virt, n_aux = lov_ova.shape
    e_occ = xp.asarray(mo_energy_occ, dtype=xp.float64)
    e_virt = xp.asarray(mo_energy_virt, dtype=xp.float64)
    e_ab = e_virt[:, None] + e_virt[None, :]  # (n_virt, n_virt)

    e_os = 0.0
    e_ss = 0.0
    blk = max(1, min(int(occ_blk), n_occ))

    for i0 in range(0, n_occ, blk):
        i1 = min(i0 + blk, n_occ)
        bi = i1 - i0
        mat_i = xp.ascontiguousarray(lov_ova[i0:i1], dtype=xp.float64).reshape(bi * n_virt, n_aux)

        for j0 in range(i0, n_occ, blk):
            j1 = min(j0 + blk, n_occ)
            bj = j1 - j0
            if j0 == i0:
                mat_j = mat_i
                sym_weight = 1.0
            else:
                mat_j = xp.ascontiguousarray(lov_ova[j0:j1], dtype=xp.float64).reshape(bj * n_virt, n_aux)
                sym_weight = 2.0

            # Explicit 2D DGEMM: (bi * n_virt, n_aux) @ (n_aux, bj * n_virt)
            g_2d = xp.matmul(mat_i, mat_j.T)
            g = g_2d.reshape(bi, n_virt, bj, n_virt)

            # Native FP64 orbital energy denominators (e_i + e_j - e_a - e_b < 0)
            e_ij = e_occ[i0:i1, None] + e_occ[None, j0:j1]  # (bi, bj)
            denom = e_ij[:, None, :, None] - e_ab[None, :, None, :]

            t2 = g / denom
            e_os_blk = float(xp.sum(g * t2))
            e_ss_blk = float(xp.sum(g * (t2 - t2.swapaxes(1, 3))))

            e_os += sym_weight * e_os_blk
            e_ss += sym_weight * e_ss_blk

            del g_2d, g, denom, t2
            if j0 != i0:
                del mat_j

        del mat_i

    return e_os, e_ss


def _run_stock_dfmp2_bypass(
    mf: Any,
    mol: Any,
    ri_aux: Any,
    scs: bool = False,
    n_frozen: int = 0,
) -> Tuple[float, float, float]:
    """Run stock GPU4PySCF DFMP2 on native 1:2 datacenter GPUs."""
    from gpu4pyscf.mp import dfmp2 as gpu_dfmp2

    frozen_arg: Any = int(n_frozen) if int(n_frozen) > 0 else None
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

    e_corr = (
        float(pt.e_corr)
        if getattr(pt, "e_corr", None) is not None
        else float(res[0] if isinstance(res, tuple) else res)
    )
    e_os = float(getattr(pt, "e_corr_os", float("nan")))
    e_ss = float(getattr(pt, "e_corr_ss", float("nan")))
    if scs and (e_os == e_os) and (e_ss == e_ss):
        e_corr = 1.2 * e_os + (1.0 / 3.0) * e_ss
    return e_corr, e_os, e_ss


def _resolve_ri_auxbasis(mol: Any, ri_aux: Any = None) -> Any:
    if ri_aux is not None:
        return ri_aux
    from pyscf import df as pyscf_df

    try:
        return pyscf_df.addons.make_auxbasis(mol, mp2fit=True)
    except Exception:
        return "def2-universal-jkfit"


def _iter_gpu_cderi_chunks(with_df: Any, blksize: int, cp: Any) -> Tuple[int, Iterable[Any]]:
    """Yield unpacked (n_blk, n_ao, n_ao) GPU 3-center chunks from a built GPU4PySCF DF object.

    Verified against GPU4PySCF 1.9.3 (gpu4pyscf/df/df.py):
      - DF.build() sets ``naux`` and stores Cholesky-whitened ``_cderi`` per device.
      - DF.loop(blksize, unpack=True) yields tuples ``(Lij, cderi_packed)`` where
        ``Lij`` is a (n_blk, n_ao, n_ao) view into a reused work buffer. Each chunk
        must therefore be fully consumed before advancing the generator.
    Older PySCF-style objects that yield a single packed array are also accepted.
    """
    n_aux = None
    cderi_store = getattr(with_df, "_cderi", None)
    dev_id = cp.cuda.Device().id
    try:
        dev_cderi = cderi_store[dev_id] if cderi_store is not None else None
    except (KeyError, IndexError, TypeError):
        dev_cderi = None
    if dev_cderi is not None and hasattr(dev_cderi, "shape") and len(dev_cderi.shape) == 2:
        n_aux = int(dev_cderi.shape[0])
    if n_aux is None and getattr(with_df, "naux", None) is not None:
        n_aux = int(with_df.naux)
    if n_aux is None and hasattr(with_df, "get_naoaux"):
        n_aux = int(with_df.get_naoaux())
    if n_aux is None and getattr(with_df, "auxmol", None) is not None:
        n_aux = int(with_df.auxmol.nao_nr())
    if n_aux is None:
        raise AttributeError("Cannot determine n_aux from the density-fitting object.")

    def _gen() -> Iterable[Any]:
        for item in with_df.loop(blksize=blksize):
            chunk = item[0] if isinstance(item, tuple) else item
            yield chunk

    return n_aux, _gen()


@contextmanager
def _managed_out_of_core_buffer_1d(
    total_elems: int,
    force_nvme: bool = False,
    host_ram_fraction: float = 0.52,
) -> Iterator[Tuple[Any, str]]:
    """Allocate a flat 1D float64 buffer in Host RAM (with automatic NVMe memmap overflow)."""
    import numpy as np

    req_gb = (float(total_elems) * 8.0) / (1024.0 ** 3)
    avail_host_gb = _detect_effective_avail_host_ram_gb()
    use_memmap = bool(force_nvme or (req_gb > host_ram_fraction * avail_host_gb))

    mmap_path: Optional[Path] = None
    buf_1d: Any = None
    try:
        if not use_memmap:
            try:
                buf_1d = np.empty(int(total_elems), dtype=np.float64)
                tier = "host_stream"
            except MemoryError:
                use_memmap = True

        if use_memmap:
            scratch_dir = _resolve_streaming_scratch_dir()
            free_disk_gb = shutil.disk_usage(str(scratch_dir)).free / (1024.0 ** 3)
            if req_gb > 0.88 * free_disk_gb:
                raise MemoryError(
                    f"Out-of-core MP2 L_ov requires {req_gb:.2f} GiB, exceeding both safe Host RAM "
                    f"({host_ram_fraction * avail_host_gb:.2f} GiB of {avail_host_gb:.2f} GiB) and "
                    f"scratch disk ({free_disk_gb:.2f} GiB free in {scratch_dir})."
                )
            fd, raw_p = tempfile.mkstemp(prefix="qc_mp2_lov_", suffix=".mmap", dir=str(scratch_dir))
            os.close(fd)
            mmap_path = Path(raw_p)
            buf_1d = np.memmap(str(mmap_path), dtype=np.float64, mode="w+", shape=(int(total_elems),))
            tier = "nvme_stream"

        yield buf_1d, tier
    finally:
        del buf_1d
        if mmap_path is not None:
            try:
                mmap_path.unlink(missing_ok=True)
            except OSError:
                pass


def half_transform_ov_2d_out_of_core_from_chunks(
    cderi_chunks: Iterable[Any],
    c_occ: Any,
    c_virt: Any,
    n_aux_total: int,
    buf_1d: Any,
    xp: Any,
    xform_occ_blk: int = 16,
) -> Tuple[Any, int]:
    """Single-buffer out-of-core half-transform from whitened 3-center chunks into (n_occ, n_virt, n_aux).

    Accumulates Pass 1 into layout ``(n_occ, n_aux_actual, n_virt)`` inside ``buf_1d``
    and performs Pass 2 blockwise in-place transpose into ``(n_occ, n_virt, n_aux_actual)``
    with zero duplicate ``2 x L_ov`` allocation.
    """
    import numpy as np

    n_ao, n_occ = int(c_occ.shape[0]), int(c_occ.shape[1])
    n_virt = int(c_virt.shape[1])
    n_tril = n_ao * (n_ao + 1) // 2

    c_occ_g = xp.ascontiguousarray(c_occ, dtype=xp.float64)
    c_virt_g = xp.ascontiguousarray(c_virt, dtype=xp.float64)

    def _to_host(arr: Any) -> np.ndarray:
        return arr.get() if hasattr(arr, "get") else np.asarray(arr, dtype=np.float64)

    n_lead = int(n_aux_total)
    host_ian = buf_1d[: n_occ * n_lead * n_virt].reshape(n_occ, n_lead, n_virt)

    p0 = 0
    for raw_chunk in cderi_chunks:
        chunk = xp.asarray(raw_chunk, dtype=xp.float64)
        if chunk.ndim == 2 and chunk.shape[1] == n_tril:
            chunk = unpack_tril_chunk(chunk, n_ao, xp)
        elif chunk.ndim == 2 and chunk.shape[0] == n_tril:
            chunk = unpack_tril_chunk(xp.ascontiguousarray(chunk.T), n_ao, xp)
        elif chunk.ndim == 3 and chunk.shape[1] == n_ao and chunk.shape[2] == n_ao:
            pass
        elif chunk.ndim == 3 and chunk.shape[0] == n_ao and chunk.shape[1] == n_ao:
            chunk = xp.ascontiguousarray(chunk.transpose(2, 0, 1))
        else:
            raise ValueError(f"Unexpected 3-center chunk shape {chunk.shape} for n_ao={n_ao}.")

        nb = int(chunk.shape[0])
        p1 = p0 + nb
        chunk_2d = xp.ascontiguousarray(chunk).reshape(nb * n_ao, n_ao)
        del chunk
        tmp = xp.matmul(chunk_2d, c_occ_g).reshape(nb, n_ao, n_occ)
        del chunk_2d
        tmp_t = xp.ascontiguousarray(tmp.transpose(0, 2, 1))
        del tmp
        lov_blk = xp.matmul(tmp_t.reshape(nb * n_occ, n_ao), c_virt_g).reshape(nb, n_occ, n_virt)
        del tmp_t
        lov_ibv = xp.ascontiguousarray(lov_blk.transpose(1, 0, 2))
        del lov_blk
        host_ian[:, p0:p1, :] = _to_host(lov_ibv)
        del lov_ibv
        p0 = p1

    n_aux_actual = int(p0)
    blk_i = max(1, min(int(xform_occ_blk), n_occ))
    for i0 in range(0, n_occ, blk_i):
        i1 = min(i0 + blk_i, n_occ)
        bi = i1 - i0
        ian_slice = np.ascontiguousarray(host_ian[i0:i1, :n_aux_actual, :])
        iva_slice = np.ascontiguousarray(ian_slice.transpose(0, 2, 1))
        del ian_slice
        w0 = i0 * n_virt * n_aux_actual
        w1 = i1 * n_virt * n_aux_actual
        buf_1d[w0:w1] = iva_slice.reshape(bi * n_virt * n_aux_actual)
        del iva_slice

    lov_ova_host = buf_1d[: n_occ * n_virt * n_aux_actual].reshape(n_occ, n_virt, n_aux_actual)
    return lov_ova_host, n_aux_actual


def _run_out_of_core_2d_dgemm_dfmp2(
    mol: Any,
    ri_aux_resolved: Any,
    c_occ: Any,
    c_virt: Any,
    e_occ_gpu: Any,
    e_virt_gpu: Any,
    occ_blk: Optional[int],
    enable_ozaki: bool,
    force_nvme: bool,
    cp: Any,
    sample_peak_fn: Callable[[], None],
) -> Tuple[float, float, int, int, float, float, str]:
    """Execute zero-AO-cderi, single-buffer out-of-core Host/NVMe-streaming 2D-DGEMM DF-MP2."""
    import numpy as np
    from pyscf import df as pyscf_df

    t_df0 = time.perf_counter()
    mempool = cp.get_default_memory_pool()
    n_ao = int(mol.nao_nr())
    n_occ = int(c_occ.shape[1])
    n_virt = int(c_virt.shape[1])

    # Attempt direct GPU Int3c2eOpt block-divergent on-the-fly streaming first (zero AO cderi!).
    bdiv_ready = False
    intopt = None
    eval_j3c = None
    aux_offsets_np = None
    rows = None
    cols = None
    aux_coef = None
    nao_sorted = 0
    naux_sorted = 0
    naux_whitened = 0

    try:
        from gpu4pyscf.df import df as gpu_df_mod
        from gpu4pyscf.df import int3c2e_bdiv
        from gpu4pyscf.lib.cupy_helper import ndarray as gpu_ndarray

        if hasattr(int3c2e_bdiv, "Int3c2eOpt") and hasattr(gpu_df_mod, "_decompose_j2c"):
            auxmol_raw = pyscf_df.addons.make_auxmol(mol, ri_aux_resolved)
            intopt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol_raw).build()
            nao_sorted = int(intopt.mol.p_ao_loc[-1])
            naux_sorted = int(intopt.auxmol.p_ao_loc[-1])

            free_b0, _ = cp.cuda.runtime.memGetInfo()
            work_budget_b = max(0.35 * (1024.0 ** 3), 0.16 * float(free_b0))
            raw_aux_b = int(work_budget_b // max(2.0 * nao_sorted * nao_sorted * 8.0, 1.0))
            aux_batch_sz = min(naux_sorted, max(32, min(256, (max(32, raw_aux_b) // 16) * 16)))
            aux_batch_arg = aux_batch_sz if aux_batch_sz < naux_sorted else None

            eval_j3c, aux_sorting, ao_pair_offsets, aux_offsets = intopt.int3c2e_evaluator(
                cart=True,
                reorder_aux=True,
                aux_batch_size=aux_batch_arg,
            )
            ao_pair_offsets_np = cp.asnumpy(ao_pair_offsets) if hasattr(ao_pair_offsets, "get") else np.asarray(ao_pair_offsets)
            if len(ao_pair_offsets_np) == 2:
                aux_offsets_np = cp.asnumpy(aux_offsets) if hasattr(aux_offsets, "get") else np.asarray(aux_offsets)
                pair_idx = intopt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
                rows, cols = divmod(pair_idx, nao_sorted)
                aux_coef_raw, _ = gpu_df_mod._decompose_j2c(intopt.auxmol, aux_sorting)
                aux_coef = cp.ascontiguousarray(aux_coef_raw, dtype=cp.float64)
                del aux_coef_raw
                naux_whitened = int(aux_coef.shape[1])
                bdiv_ready = True
                sample_peak_fn()
    except Exception:
        bdiv_ready = False
        intopt = eval_j3c = aux_offsets_np = rows = cols = aux_coef = None
        mempool.free_all_blocks()

    if bdiv_ready:
        n_lead = max(int(naux_sorted), int(naux_whitened))
        total_elems = n_occ * n_lead * n_virt
        with _managed_out_of_core_buffer_1d(total_elems=total_elems, force_nvme=force_nvme) as (buf_1d, tier_tag):
            host_ian = buf_1d[: n_occ * n_lead * n_virt].reshape(n_occ, n_lead, n_virt)

            occ_cart = cp.ascontiguousarray(intopt.mol.C_dot_mat(c_occ), dtype=cp.float64)
            vir_cart = cp.ascontiguousarray(intopt.mol.C_dot_mat(c_virt), dtype=cp.float64)
            occ_cart_t = cp.ascontiguousarray(occ_cart.T)
            del occ_cart

            max_nb = int(max(int(b1 - b0) for b0, b1 in zip(aux_offsets_np[:-1], aux_offsets_np[1:])))
            cache_raw = cp.empty(nao_sorted * nao_sorted * max_nb, dtype=cp.float64)
            cache_exp = cp.empty(nao_sorted * nao_sorted * max_nb, dtype=cp.float64)
            sample_peak_fn()

            for ibatch_aux, (p0_r, p1_r) in enumerate(zip(aux_offsets_np[:-1], aux_offsets_np[1:])):
                p0 = int(p0_r)
                p1 = int(p1_r)
                nb = p1 - p0
                j3c_raw = eval_j3c(aux_batch_id=ibatch_aux, out=cache_raw)
                j3c_exp = gpu_ndarray((nao_sorted, nao_sorted, nb), dtype=cp.float64, buffer=cache_exp)
                j3c_exp[:] = 0.0
                j3c_exp[rows, cols] = j3c_raw
                j3c_exp[cols, rows] = j3c_raw

                # Step 1 explicit 2D DGEMM: (n_occ, nao_sorted) @ (nao_sorted, nao_sorted * nb)
                tmp_i = cp.matmul(occ_cart_t, j3c_exp.reshape(nao_sorted, nao_sorted * nb)).reshape(
                    n_occ, nao_sorted, nb
                )
                tmp_it = cp.ascontiguousarray(tmp_i.transpose(0, 2, 1))
                del tmp_i
                # Step 2 explicit 2D DGEMM: (n_occ * nb, nao_sorted) @ (nao_sorted, n_virt)
                lov_ibv = cp.matmul(tmp_it.reshape(n_occ * nb, nao_sorted), vir_cart).reshape(n_occ, nb, n_virt)
                del tmp_it
                host_ian[:, p0:p1, :] = cp.asnumpy(lov_ibv)
                del lov_ibv

            cp.cuda.Device().synchronize()
            sample_peak_fn()
            del cache_raw, cache_exp, occ_cart_t, vir_cart, rows, cols, eval_j3c, intopt
            mempool.free_all_blocks()

            # Pass 2: In-place blockwise 2D DGEMM metric whitening -> (n_occ, n_virt, naux_whitened)
            free_b1, _ = cp.cuda.runtime.memGetInfo()
            bytes_per_occ_row = max(1.0, 3.0 * float(n_lead) * float(n_virt) * 8.0)
            xform_blk = max(1, min(16, n_occ, int((0.40 * float(free_b1)) // bytes_per_occ_row)))

            for i0 in range(0, n_occ, xform_blk):
                i1 = min(i0 + xform_blk, n_occ)
                bi = i1 - i0
                ian_g = cp.asarray(np.ascontiguousarray(host_ian[i0:i1, :naux_sorted, :]), dtype=cp.float64)
                iva_cart = cp.ascontiguousarray(ian_g.transpose(0, 2, 1)).reshape(bi * n_virt, naux_sorted)
                del ian_g
                # Step 3 explicit 2D DGEMM metric whitening: (bi * n_virt, naux_sorted) @ (naux_sorted, naux_whitened)
                iva_white = cp.matmul(iva_cart, aux_coef)
                del iva_cart
                sample_peak_fn()
                w0 = i0 * n_virt * naux_whitened
                w1 = i1 * n_virt * naux_whitened
                buf_1d[w0:w1] = cp.asnumpy(iva_white).reshape(bi * n_virt * naux_whitened)
                del iva_white

            cp.cuda.Device().synchronize()
            del aux_coef
            mempool.free_all_blocks()
            t_df_build = time.perf_counter() - t_df0

            lov_ova_host = buf_1d[: n_occ * n_virt * naux_whitened].reshape(n_occ, n_virt, naux_whitened)
            free_b2, _ = cp.cuda.runtime.memGetInfo()
            free_gb_post = float(free_b2) / (1024.0 ** 3)
            blk = (
                int(occ_blk)
                if occ_blk is not None
                else select_occ_block_size(
                    n_occ, n_virt, naux_whitened, free_gb_post, include_operand_vram=True
                )
            )

            t_c0 = time.perf_counter()
            e_os, e_ss = contract_mp2_energy_2d(
                lov_ova=lov_ova_host,
                mo_energy_occ=e_occ_gpu,
                mo_energy_virt=e_virt_gpu,
                occ_blk=blk,
                xp=cp,
            )
            cp.cuda.Device().synchronize()
            sample_peak_fn()
            t_contract = time.perf_counter() - t_c0
            mempool.free_all_blocks()

            prec_tag = "ozaki" if enable_ozaki else "fp64"
            return e_os, e_ss, naux_whitened, blk, t_df_build, t_contract, f"2d_dgemm_{prec_tag}_{tier_tag}"

    # Fallback chunked DF.loop streaming (used by local CPU/mock shim verification or older gpu4pyscf)
    from gpu4pyscf import df as gpu_df

    with_df = gpu_df.DF(mol, auxbasis=ri_aux_resolved)
    with_df.build()
    sample_peak_fn()
    aux_blk = max(64, min(512, int((1.0 * (1024.0 ** 3)) / max(n_ao * n_ao * 8.0, 1.0))))
    n_aux_est, chunk_iter = _iter_gpu_cderi_chunks(with_df, blksize=aux_blk, cp=cp)

    with _managed_out_of_core_buffer_1d(
        total_elems=n_occ * n_aux_est * n_virt, force_nvme=force_nvme
    ) as (buf_1d, tier_tag):
        lov_ova_host, n_aux_act = half_transform_ov_2d_out_of_core_from_chunks(
            cderi_chunks=chunk_iter,
            c_occ=c_occ,
            c_virt=c_virt,
            n_aux_total=n_aux_est,
            buf_1d=buf_1d,
            xp=cp,
        )
        cp.cuda.Device().synchronize()
        sample_peak_fn()
        del chunk_iter, with_df
        mempool.free_all_blocks()
        t_df_build = time.perf_counter() - t_df0

        free_b2, _ = cp.cuda.runtime.memGetInfo()
        free_gb_post = float(free_b2) / (1024.0 ** 3)
        blk = (
            int(occ_blk)
            if occ_blk is not None
            else select_occ_block_size(
                n_occ, n_virt, n_aux_act, free_gb_post, include_operand_vram=True
            )
        )
        t_c0 = time.perf_counter()
        e_os, e_ss = contract_mp2_energy_2d(
            lov_ova=lov_ova_host,
            mo_energy_occ=e_occ_gpu,
            mo_energy_virt=e_virt_gpu,
            occ_blk=blk,
            xp=cp,
        )
        cp.cuda.Device().synchronize()
        sample_peak_fn()
        t_contract = time.perf_counter() - t_c0
        mempool.free_all_blocks()

        prec_tag = "ozaki" if enable_ozaki else "fp64"
        return e_os, e_ss, n_aux_act, blk, t_df_build, t_contract, f"2d_dgemm_{prec_tag}_{tier_tag}"


def run_accelerated_dfmp2(
    mf: Any,
    mol: Any,
    ri_aux: Any = None,
    profile: Optional[HardwareProfile] = None,
    scs: bool = False,
    force_backend: Optional[str] = None,
    occ_blk: Optional[int] = None,
    frozen_core: Any = False,
) -> MP2AccelResult:
    """Execute hardware-aware DF-MP2 correlation on a converged closed-shell mean-field object.

    Routes across three memory-aware execution tiers:
      1. ``stock_dfmp2_bypass``: Native 1:2 datacenter GPUs (e.g. A100/H100) when
         ``cderi_ovl_gpu`` and bdiv workspaces fit comfortably in free VRAM, with
         automatic clean-VRAM fallback to out-of-core 2D-DGEMM on any pre-check or runtime OOM.
      2. ``2d_dgemm_ozaki``: Fast in-VRAM 2D-blocked cuBLAS DGEMM when both AO ``cderi``
         and ``2 x L_ov`` fit safely within GPU VRAM.
      3. ``2d_dgemm_{ozaki,fp64}_{host_stream,nvme_stream}``: Zero-AO-cderi, single-buffer
         out-of-core Host-RAM (or NVMe memmap) streaming 2D-DGEMM eliminating the ``2 x L_ov``
         VRAM ceiling on large molecules (e.g., 2,200-3,500+ AO Taxol / Valinomycin).
    """
    import cupy as cp
    import numpy as np
    from pyscf import df as pyscf_df

    if profile is None:
        profile = probe_gpu_hardware()

    ri_aux_resolved = _resolve_ri_auxbasis(mol, ri_aux=ri_aux)
    n_frozen = _resolve_frozen_core_count(mol, frozen=frozen_core)

    mo_occ_np = cp.asnumpy(mf.mo_occ) if hasattr(mf.mo_occ, "get") else np.asarray(mf.mo_occ)
    mo_energy_np = cp.asnumpy(mf.mo_energy) if hasattr(mf.mo_energy, "get") else np.asarray(mf.mo_energy)
    occ_indices = np.flatnonzero(mo_occ_np > 0)
    if n_frozen > 0:
        if n_frozen >= occ_indices.size:
            raise ValueError(f"frozen_core={n_frozen} leaves zero active occupied orbitals (total occ={occ_indices.size}).")
        occ_indices = occ_indices[n_frozen:]
    occ_mask = np.zeros_like(mo_occ_np, dtype=bool)
    occ_mask[occ_indices] = True
    virt_mask = mo_occ_np == 0
    n_occ = int(np.sum(occ_mask))
    n_virt = int(np.sum(virt_mask))
    homo_lumo_gap = (
        float(mo_energy_np[virt_mask][0] - mo_energy_np[occ_mask][-1])
        if (n_occ > 0 and n_virt > 0)
        else 0.0
    )

    n_ao = int(mol.nao_nr())
    try:
        aux_probe = pyscf_df.addons.make_auxmol(mol, ri_aux_resolved)
        n_aux_est = int(aux_probe.nao_nr())
        n_aux_cart_est = int(aux_probe.nao_cart())
    except Exception:
        n_aux_est = max(n_ao * 3, 128)
        n_aux_cart_est = int(n_aux_est * 1.25)

    def _used_vram_gb() -> float:
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return max(0.0, (total_b - free_b) / (1024.0 ** 3))

    t_total0 = time.perf_counter()
    cp.cuda.Device().synchronize()
    mempool = cp.get_default_memory_pool()
    peak_gb = _used_vram_gb()

    def _sample_peak() -> None:
        nonlocal peak_gb
        peak_gb = max(peak_gb, _used_vram_gb())

    free_b_init, _ = cp.cuda.runtime.memGetInfo()
    free_vram_gb = float(free_b_init) / (1024.0 ** 3)

    s_lov_gb = (float(n_occ) * float(n_virt) * float(n_aux_est) * 8.0) / (1024.0 ** 3)
    s_lov_cart_gb = (float(n_occ) * float(n_virt) * float(n_aux_cart_est) * 8.0) / (1024.0 ** 3)
    s_cderi_tril_gb = (float(n_aux_est) * float(n_ao * (n_ao + 1) // 2) * 8.0) / (1024.0 ** 3)
    nao_cart_est = int(mol.nao_cart()) if hasattr(mol, "nao_cart") else int(n_ao * 1.15)
    min_bdiv_work_gb = (2.0 * float(nao_cart_est ** 2) * 32.0 * 8.0) / (1024.0 ** 3)

    fb_mode = (force_backend or "").strip().lower()
    force_host_stream = fb_mode in ("2d_dgemm_host_stream", "2d_dgemm_ozaki_host_stream", "host_stream")
    force_nvme_stream = fb_mode in ("2d_dgemm_nvme_stream", "2d_dgemm_ozaki_nvme_stream", "nvme_stream")
    use_2d_dgemm = (
        fb_mode in ("2d_dgemm_ozaki", "2d_dgemm_fp64")
        or force_host_stream
        or force_nvme_stream
        or (force_backend is None and profile.enable_ozaki_ii)
    )

    if not use_2d_dgemm:
        # Native 1:2 datacenter GPU (e.g. A100/H100): run stock DFMP2 only if cderi_ovl_gpu + bdiv caches fit,
        # and catch any runtime OOM seamlessly into out-of-core FP64 2D-DGEMM host streaming.
        stock_fits = (s_lov_cart_gb + min_bdiv_work_gb) <= (0.72 * free_vram_gb)
        if stock_fits or fb_mode == "stock_dfmp2_bypass":
            try:
                e_corr, e_os, e_ss = _run_stock_dfmp2_bypass(
                    mf, mol, ri_aux_resolved, scs=scs, n_frozen=n_frozen
                )
                cp.cuda.Device().synchronize()
                t_total = time.perf_counter() - t_total0
                _sample_peak()
                return MP2AccelResult(
                    e_corr=e_corr,
                    e_corr_os=e_os,
                    e_corr_ss=e_ss,
                    backend="stock_dfmp2_bypass",
                    n_occ=n_occ,
                    n_virt=n_virt,
                    n_aux=n_aux_est,
                    occ_blk=0,
                    homo_lumo_gap_ha=round(homo_lumo_gap, 6),
                    t_df_build_s=0.0,
                    t_contract_s=round(t_total, 6),
                    t_total_s=round(t_total, 6),
                    peak_vram_gb=round(peak_gb, 3),
                )
            except Exception as exc_stock:
                msg_low = f"{type(exc_stock).__name__}: {exc_stock}".lower()
                is_mem = isinstance(exc_stock, MemoryError) or any(
                    k in msg_low for k in ("out of memory", "outofmemory", "insufficient", "bad_alloc", "memory")
                )
                if not is_mem or fb_mode == "stock_dfmp2_bypass":
                    raise
                mempool.free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                cp.cuda.Device().synchronize()
        # Seamless out-of-core native-FP64 2D-DGEMM rescue on 1:2 GPUs when L_ov exceeds VRAM!
        force_host_stream = True

    # Ensure cuBLAS 13.x FP64 fixed-point emulation env vars are set when Ozaki-II is enabled
    if profile.enable_ozaki_ii and fb_mode != "2d_dgemm_fp64":
        if os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") != "1":
            os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
        if os.environ.get("CUBLAS_EMULATION_STRATEGY") != "eager":
            os.environ["CUBLAS_EMULATION_STRATEGY"] = "eager"

    mo_coeff_gpu = cp.asarray(mf.mo_coeff, dtype=cp.float64)
    c_occ = cp.ascontiguousarray(mo_coeff_gpu[:, occ_mask])
    c_virt = cp.ascontiguousarray(mo_coeff_gpu[:, virt_mask])
    e_occ_gpu = cp.asarray(mo_energy_np[occ_mask], dtype=cp.float64)
    e_virt_gpu = cp.asarray(mo_energy_np[virt_mask], dtype=cp.float64)
    del mo_coeff_gpu

    needs_out_of_core = (
        force_host_stream
        or force_nvme_stream
        or (2.0 * s_lov_gb > 0.46 * free_vram_gb)
        or ((s_cderi_tril_gb + s_lov_gb) > 0.55 * free_vram_gb and s_lov_gb > 1.5)
    )

    if needs_out_of_core:
        e_os, e_ss, n_aux_act, blk, t_df_build, t_contract, backend_name = _run_out_of_core_2d_dgemm_dfmp2(
            mol=mol,
            ri_aux_resolved=ri_aux_resolved,
            c_occ=c_occ,
            c_virt=c_virt,
            e_occ_gpu=e_occ_gpu,
            e_virt_gpu=e_virt_gpu,
            occ_blk=occ_blk,
            enable_ozaki=bool(profile.enable_ozaki_ii and fb_mode != "2d_dgemm_fp64"),
            force_nvme=force_nvme_stream,
            cp=cp,
            sample_peak_fn=_sample_peak,
        )
        t_total = time.perf_counter() - t_total0
        e_corr = (1.2 * e_os + (1.0 / 3.0) * e_ss) if scs else (e_os + e_ss)
        return MP2AccelResult(
            e_corr=float(e_corr),
            e_corr_os=float(e_os),
            e_corr_ss=float(e_ss),
            backend=backend_name,
            n_occ=n_occ,
            n_virt=n_virt,
            n_aux=n_aux_act,
            occ_blk=blk,
            homo_lumo_gap_ha=round(homo_lumo_gap, 6),
            t_df_build_s=round(t_df_build, 6),
            t_contract_s=round(t_contract, 6),
            t_total_s=round(t_total, 6),
            peak_vram_gb=round(peak_gb, 3),
        )

    from gpu4pyscf import df as gpu_df

    t_df0 = time.perf_counter()
    with_df = gpu_df.DF(mol, auxbasis=ri_aux_resolved)
    with_df.build()
    _sample_peak()

    # Choose auxiliary chunk size to keep unpacked (blk, n_ao, n_ao) under ~1.0 GB
    aux_blk = max(64, min(512, int((1.0 * (1024.0 ** 3)) / max(n_ao * n_ao * 8.0, 1.0))))

    n_aux, chunk_iter = _iter_gpu_cderi_chunks(with_df, blksize=aux_blk, cp=cp)
    lov_aov = half_transform_ov_2d(
        cderi_chunks=chunk_iter,
        c_occ=c_occ,
        c_virt=c_virt,
        n_aux_total=n_aux,
        xp=cp,
        return_aov=True,
    )
    # Release AO-basis 3-center integrals before single contiguous transpose
    cp.cuda.Device().synchronize()
    _sample_peak()
    del chunk_iter, with_df
    mempool.free_all_blocks()

    lov_ova = cp.ascontiguousarray(lov_aov.transpose(1, 2, 0))
    del lov_aov
    cp.cuda.Device().synchronize()
    _sample_peak()
    mempool.free_all_blocks()
    t_df_build = time.perf_counter() - t_df0

    free_bytes_post, _ = cp.cuda.runtime.memGetInfo()
    free_gb_post = free_bytes_post / (1024.0 ** 3)
    blk = (
        int(occ_blk)
        if occ_blk is not None
        else select_occ_block_size(n_occ, n_virt, n_aux, free_gb_post)
    )

    t_c0 = time.perf_counter()
    e_os, e_ss = contract_mp2_energy_2d(
        lov_ova=lov_ova,
        mo_energy_occ=e_occ_gpu,
        mo_energy_virt=e_virt_gpu,
        occ_blk=blk,
        xp=cp,
    )
    cp.cuda.Device().synchronize()
    t_contract = time.perf_counter() - t_c0
    t_total = time.perf_counter() - t_total0
    _sample_peak()

    del lov_ova
    mempool.free_all_blocks()

    e_corr = (1.2 * e_os + (1.0 / 3.0) * e_ss) if scs else (e_os + e_ss)
    return MP2AccelResult(
        e_corr=float(e_corr),
        e_corr_os=float(e_os),
        e_corr_ss=float(e_ss),
        backend="2d_dgemm_ozaki" if (profile.enable_ozaki_ii and fb_mode != "2d_dgemm_fp64") else "2d_dgemm_fp64",
        n_occ=n_occ,
        n_virt=n_virt,
        n_aux=n_aux,
        occ_blk=blk,
        homo_lumo_gap_ha=round(homo_lumo_gap, 6),
        t_df_build_s=round(t_df_build, 6),
        t_contract_s=round(t_contract, 6),
        t_total_s=round(t_total, 6),
        peak_vram_gb=round(peak_gb, 3),
    )


def run_accelerated_double_hybrid(
    mol: Any,
    xc_name: str,
    profile: Optional[HardwareProfile] = None,
    conv_tol: float = 1e-9,
    max_cycle: int = 100,
    grids_level: int = 3,
    force_backend: Optional[str] = None,
    frozen_core: Any = False,
) -> Dict[str, Any]:
    """Run a fifth-rung double-hybrid DFT calculation (B2PLYP, PBE0-DH, or B2GP-PLYP) with accelerated DF-MP2."""
    from pyscf import df as pyscf_df
    from pyscf import dft as pyscf_dft

    xc_low = xc_name.strip().lower().replace("_", "-")
    if xc_low not in DOUBLE_HYBRID_SPECS:
        raise ValueError(
            f"Unsupported double-hybrid functional '{xc_name}'. "
            f"Supported: {sorted(DOUBLE_HYBRID_SPECS.keys())}"
        )

    spec = DOUBLE_HYBRID_SPECS[xc_low]
    jk_aux = pyscf_df.addons.make_auxbasis(mol, mp2fit=False)
    ri_aux = pyscf_df.addons.make_auxbasis(mol, mp2fit=True)

    t_scf0 = time.perf_counter()
    mf = pyscf_dft.RKS(mol, xc=spec["scf_xc"]).density_fit(auxbasis=jk_aux).to_gpu()
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.grids.level = grids_level
    e_scf = float(mf.kernel())
    t_scf = time.perf_counter() - t_scf0

    mp2_res = run_accelerated_dfmp2(
        mf=mf,
        mol=mol,
        ri_aux=ri_aux,
        profile=profile,
        scs=False,
        force_backend=force_backend,
        frozen_core=frozen_core,
    )
    e_corr_scaled = spec["pt2_c"] * mp2_res.e_corr
    e_tot = e_scf + e_corr_scaled
    return {
        "xc": xc_low,
        "pt2_c": spec["pt2_c"],
        "converged": bool(mf.converged),
        "e_scf_ha": e_scf,
        "e_corr_raw_ha": mp2_res.e_corr,
        "e_corr_scaled_ha": e_corr_scaled,
        "e_tot_ha": e_tot,
        "t_scf_s": round(t_scf, 6),
        "t_mp2_s": mp2_res.t_total_s,
        "t_total_s": round(t_scf + mp2_res.t_total_s, 6),
        "mp2_detail": mp2_res.to_dict(),
    }
