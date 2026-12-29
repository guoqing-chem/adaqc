"""Persistent access to the AdaQC 1.0 GPU solvers."""
from dataclasses import dataclass, replace
from functools import lru_cache
import gc
import sys
from time import perf_counter

import numpy as np
from dispersion import Correction


@dataclass(frozen=True)
class Settings:
    xc: str = "b3lyp"
    basis: str = "def2-tzvp"
    grid: int = 3
    tol: float = 1e-9
    cycles: int = 100
    solvent: str = "none"
    eps: float = 78.3553
    reuse: bool = True
    warmup: str = "hess"
    threads: int = 8
    routing: str = "auto"
    disp: str = "none"
    wavefunction: str = "mwfn"


def pack_hessian(raw, n):
    """Convert H[atom_i,atom_j,axis_i,axis_j] to Gaussian Cartesian order."""
    h = np.asarray(raw, dtype=np.float64)
    if h.shape != (n, n, 3, 3):
        raise ValueError(f"Unexpected Hessian shape {h.shape}")
    h = h.transpose(0, 2, 1, 3).reshape(3*n, 3*n)
    if not np.isfinite(h).all() or not np.allclose(h, h.T, atol=1e-6, rtol=1e-6):
        raise ValueError("Non-finite or asymmetric Cartesian Hessian")
    return ((h + h.T) * 0.5)[np.tril_indices(3*n)]


@dataclass
class Point:
    key: tuple
    coords: np.ndarray
    mf: object
    energy: float
    gradient: np.ndarray | None = None
    hessian: np.ndarray | None = None
    plan: object = None
    disp_energy: float | None = None

    def export(self, paths):
        """Publish the converged electronic solution without copying DF or grid data."""
        from wavefunction import write_wavefunctions
        write_wavefunctions(self.mf, paths, self.energy + (self.disp_energy or 0.), self.energy)


class AdaEngine:
    def __init__(self, cfg):
        try:
            import adaqc
        except ModuleNotFoundError as exc:
            if exc.name != "adaqc":
                raise
            raise SystemExit("AdaQC is missing. Activate the Python environment with AdaQC installed.") from exc
        from adaqc._launcher import ENGINE, cache_folder
        if adaqc.__version__ != "1.0":
            raise RuntimeError("This adapter targets AdaQC 1.0. Check the internal solver API before upgrading.")
        sys.path.insert(0, str(ENGINE / "src"))
        from harness.task_pack_runner import verify_module_checksums
        verify_module_checksums(ENGINE)
        sys.path.insert(0, str(ENGINE / "third_party/JoltQC"))
        from solver import unified_runner as solver
        import routing
        import cupy as cp
        cp.cuda.Device(0).use()
        self.cache_dir = cache_folder() / "kernels" / ("sm_" + cp.cuda.Device(0).compute_capability)
        solver.configure_local_jit_cache(self.cache_dir)
        from gpu4pyscf.lib import cutensor
        from pyscf import gto, lib
        from pyscf.data import elements
        from baseline.run_traditional_task import HEAVY_ELEMENTS_GT36

        lib.num_threads(cfg.threads)
        name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        print(f"AdaQC {adaqc.__version__} | {name} | cuTENSOR={cutensor.cutensor is not None}"
              f" | CPU threads={lib.num_threads()}", flush=True)
        self.cp, self.gto, self.solver = cp, gto, solver
        self.symbols, self.heavy = elements.ELEMENTS, HEAVY_ELEMENTS_GT36
        self.cfg = cfg
        self.correction = Correction(cfg)
        self.routing = routing
        self.bound = {}
        self.hw = None
        if cfg.routing == "auto":
            # A persistent CUDA context cannot toggle per-process Ozaki emulation.
            self.hw = replace(solver.probe_gpu_hardware(), enable_ozaki_ii=False)
            print(f"AdaQC auto | FP64/FP32={self.hw.fp64_to_fp32_ratio:.4f} | "
                  f"{self.hw.free_vram_gb:.2f} GiB available", flush=True)
        self.point = None

    def clear(self):
        self.point = None
        gc.collect()
        self.cp.get_default_memory_pool().free_all_blocks()
        self.cp.get_default_pinned_memory_pool().free_all_blocks()

    @lru_cache(maxsize=16)
    def ecp(self, numbers):
        heavy = {self.symbols[z] for z in numbers if z > 36}
        if not heavy:
            return {}
        basis = self.cfg.basis
        if (not basis.startswith(("def2-", "ma-def2-")) or not heavy <= self.heavy
                or not all(self.gto.basis.load_ecp(basis, sym) for sym in heavy)):
            raise ValueError(f"No verified ECP mapping for {sorted(heavy)} with {basis}")
        # Same element-specific def2 names as AdaQC's XYZ resolver, without an XYZ file.
        return {symbol: basis for symbol in sorted(heavy)}

    def _scf(self, key, xyz, dm0, order, streaming=False):
        numbers, charge, mult = key
        c = self.cfg
        mol = self.gto.M(atom=[(self.symbols[z], r) for z, r in zip(numbers, xyz)],
                         unit="Bohr", basis=c.basis, ecp=self.ecp(numbers),
                         charge=charge, spin=mult-1, verbose=0)
        task = dict(method="df-dft", basis=c.basis, xc=self.correction.base, spin=mol.spin,
                    charge=charge, grids_level=c.grid, conv_tol=c.tol, max_cycle=c.cycles,
                    solvent=c.solvent, solvent_eps=c.eps, nao=mol.nao, natoms=mol.natm,
                    max_l=int(mol._bas[:, self.gto.ANG_OF].max()),
                    hessian=order == 2, grad=order == 1)
        free = self.cp.cuda.runtime.memGetInfo()[0] / 2**30
        hw = replace(self.hw, free_vram_gb=free) if self.hw is not None else None
        if hw is not None:
            plan = self.routing.choose(mol, task, hw, self.bound.get(key), streaming=streaming)
        else:
            plan = self.routing.Plan(("IN_MEMORY_DF","IN_MEMORY_DF_GRAD","IN_MEMORY_DF_HESS")[order])
        mf, _, _ = self.solver._build_mean_field(
            mol, task, use_df=plan.family != "DIRECT_4C_K", has_gpu=True,
            free_vram_gb=free, reserved_vram_gb=plan.reserve, auxbasis_override=plan.aux)
        mf.chkfile = None
        if "_" in self.correction.base:
            # AdaQC normalizes underscores to dashes. LibXC names such as GGA_X_PBE need underscores.
            mf.xc = self.correction.base
        if self.correction.disable_vv10:
            mf.nlc = 0
            if mf.do_nlc():
                raise RuntimeError("Failed to disable VV10 for the D4 replacement")
        if getattr(mf, "disp", None):
            raise ValueError("Numerical dispersion Hessians are disabled")
        energy, cycles, ok = self.routing.solve(mf, task, hw, plan, dm0)
        if not ok or not np.isfinite(energy):
            raise RuntimeError(f"SCF did not converge after {cycles} cycles")
        return Point(key, xyz.copy(), mf, energy, plan=plan), cycles

    def evaluate(self, numbers, charge, mult, xyz, order):
        start = perf_counter()
        numbers = tuple(numbers)
        n = len(numbers)
        xyz = np.asarray(xyz, dtype=np.float64)
        if order not in (0, 1, 2) or not n or min(numbers) < 1 or max(numbers) > 118:
            raise ValueError("Invalid derivative order or atomic numbers")
        if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid nuclear coordinates")
        ne = sum(numbers) - charge
        if ne < 1 or mult < 1 or mult > ne + 1 or (ne - mult + 1) % 2:
            raise ValueError("Incompatible charge and multiplicity")
        key = (numbers, charge, mult)
        p = self.point
        cycles = 0
        same = p is not None and p.key == key
        if order == 2 and self.cfg.routing == "auto" and key in self.bound and self.bound[key][0] != "RI_K":
            raise ValueError("Previous steps used direct exchange. For an analytic Hessian "
                             "restart the optimization with --routing df.")
        if same and np.array_equal(xyz, p.coords) and not (
                p.plan and p.plan.streaming and order == 2):
            mode = "cached SCF"
        else:
            dm0 = None
            if same and self.cfg.reuse and np.linalg.norm(xyz-p.coords, axis=1).max() <= 0.5:
                dm0 = p.mf.make_rdm1().copy()
            mode = "warm DM" if dm0 is not None else "new SCF"
            free_old = n >= 20 or (p is not None and (not same or len(p.coords) >= 20))
            self.point = p = None
            # Release a large previous job even when the next request is for a tiny molecule.
            if free_old:
                self.clear()
            try:
                p, cycles = self._scf(key, xyz, dm0, order)
            except Exception as exc:
                if (self.cfg.routing != "auto" or order == 2 or
                        self.bound.get(key, ("RI_K",))[0] != "RI_K" or
                        not self.routing.gradients._is_cuda_or_host_oom(exc)):
                    raise
            if p is None:
                self.clear()
                print("SCF ran out of memory. Retrying with streaming DF.", flush=True)
                p, cycles = self._scf(key, xyz, dm0, order, streaming=True)
            del dm0
        extra_g = extra_h = None
        if self.correction.kind != "none" and (p.disp_energy is None or (order == 1 and p.gradient is None)
                                               or (order == 2 and p.hessian is None)):
            p.disp_energy, extra_g, extra_h = self.correction.compute(p.mf.mol, order)
        if order >= 1 and p.gradient is None:
            if p.plan and self.cfg.routing == "auto" and order == 1:
                grad = self.routing.gradient(p.mf, p.plan)
            else:
                grad = self.solver._to_numpy_fp64(p.mf.nuc_grad_method().kernel())
            if grad.shape != (n, 3) or not np.isfinite(grad).all():
                raise ValueError("Invalid analytic gradient")
            p.gradient = grad if extra_g is None else grad + extra_g
        if order == 2 and p.hessian is None:
            # Stay on the same converged DF solution, before AdaQC's frequency projection.
            raw = self.solver._to_numpy_fp64(p.mf.Hessian().kernel())
            p.hessian = pack_hessian(raw if extra_h is None else raw + extra_h, n)
            del raw
            self.cp.get_default_memory_pool().free_all_blocks()
        self.point = p
        route = ""
        if p.plan:
            self.bound[key] = (p.plan.family, p.plan.tier)
            route = " ".join(filter(None, (p.plan.mode, p.plan.backend, p.plan.tier))) + " "
            if order:
                route += f"d1_fp32={p.plan.fp32_calls} "
        energy = p.energy + (p.disp_energy or 0.)
        print(f"{('E','G','H')[order]} N={n} Q={charge} M={mult} AO={p.mf.mol.nao} "
              f"{route}{mode} cycles={cycles} E={energy:.12f} Eh {perf_counter()-start:.4f} s", flush=True)
        return energy, p.gradient if order else None, p.hessian if order == 2 else None

    def warmup(self):
        mode = self.cfg.warmup
        order = 1 if mode == "grad" else 2
        print("Warming up the selected model...", flush=True)
        with self.routing.gradients._NvrtcCompileTimer() as jit:
            self.evaluate((8, 1, 1), 0, 1, [[0,0,0], [0,1.43,1.11], [0,-1.43,1.11]], order)
            if mode == "both":
                self.evaluate((8, 1), 0, 2, [[0,0,0], [0,0,1.83]], 2)
        print(f"Warm-up | {jit.compile_calls} CuPy compilations in {jit.total_compile_s:.3f} s", flush=True)
        self.clear()
        self.bound.clear()
