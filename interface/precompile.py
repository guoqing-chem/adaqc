"""Prepare AdaQC 1.0's GPU kernel cache once on the target machine."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def sizes(folder):
    files = [p for p in folder.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files) / 2**20


def check_mixed_k(gradients, hw):
    print("H2SO | DF, RI-J and direct exchange", flush=True)
    probe = gradients.execute_grad_warmup_probe(hw)
    print(probe, flush=True)
    if not all(probe[k] for k in ("df_converged", "rij_converged", "f_shell_warmed")) or (
            probe["rij_joltqc_error"] or not probe["rij_k_backend"].startswith("joltqc")
            or not probe["f_shell_direct_backend"].startswith("joltqc")):
        raise RuntimeError("H2SO probe failed. Check the convergence flags and backends above.")


def water(solver, hw):
    """Warm up the default DF gradient and Hessian in the current CUDA context."""
    import numpy as np
    from pyscf import gto
    mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", unit="Bohr",
                basis="def2-tzvp", verbose=0)
    task = dict(method="df-dft", xc="b3lyp", basis=mol.basis, spin=0, charge=0,
                grids_level=3, conv_tol=1e-9, max_cycle=100, solvent="none",
                nao=mol.nao, natoms=mol.natm, hessian=True, grad=False)
    mf, _, _ = solver._build_mean_field(mol, task, use_df=True, has_gpu=True,
                                        free_vram_gb=hw.free_vram_gb)
    mf.chkfile = None
    energy = mf.kernel()
    if not mf.converged or not np.isfinite(energy):
        raise RuntimeError("Water SCF failed")
    for op in (mf.nuc_grad_method, mf.Hessian):
        if not np.isfinite(solver._to_numpy_fp64(op().kernel())).all():
            raise RuntimeError("Non-finite water derivative")
    print(f"H2O | B3LYP/def2-TZVP | E={energy:.12f} Eh | gradient and Hessian OK", flush=True)


def prepare_probe(spec, cluster):
    # AdaQC 1.0's input check rejects a 0.951 A S-H contact in w08-w12.
    # Adjust only the synthetic probe, preserving the shell tuples and input checks.
    if spec.atom_spec == cluster and "H 1.05 0.95 -0.62" in spec.atom_spec:
        spec = replace(spec, atom_spec=spec.atom_spec.replace("H 1.05 0.95 -0.62", "H 2.90 1.80 -0.12"))
        print(f"{spec.probe_id} | Adjusted synthetic S-H distance to 1.334 A", flush=True)
    return replace(spec, enable_ozaki_ii=False)


def check_result(spec, rec):
    state = rec.get("status")
    # The short probes intentionally stop after two or three SCF iterations.
    if state != "CONVERGED" and not (state == "SCF_NOT_CONVERGED" and not spec.require_converged):
        raise RuntimeError(f"{spec.probe_id} {state}: {rec.get('error_msg')}")
    return state


def gpu_suite(solver, hw, project, tmp):
    """Exercise the distribution's full probe list without a duplicate archive."""
    from harness import warmup_jit_cache as cache
    ref = project / "src/harness/reference_set_cover"
    bench = tmp / "benchmarks"
    (bench / "initial_benchmark").mkdir(parents=True)
    (bench / "initial_benchmark/initial_benchmark.json").symlink_to(ref / "initial_benchmark.json")
    (bench / "molecule_catalog.json").symlink_to(ref / "molecule_catalog.json")
    audit = cache.verify_benchmark_shell_set_cover(tmp)
    if not audit["full_100pct_set_cover"]:
        raise RuntimeError(f"Incomplete reference shell coverage: {audit}")
    probes = cache.build_synthetic_warmup_suite()
    for i, spec in enumerate(probes, 1):
        spec = prepare_probe(spec, cache.CLUSTER_FERUPTCOSH2)
        task, decision = cache._materialize_probe_task(spec, tmp / "xyz")
        rec = solver.execute_single_unified_task(
            task, decision, hw, project, "precompile", tmp / "art", tmp / "out")
        state = check_result(spec, rec)
        print(f"{i:2}/{len(probes)}  {spec.probe_id}  {state}  "
              f"JIT={rec.get('t_jit_compile_s', 0):.3f} s", flush=True)
    print(cache._execute_soscf_newton_micro_probe(has_gpu=True), flush=True)
    cache._prepopulate_cupy_preprocess_banners(has_gpu=True)


def prepare_cache(args, project, cache_base):
    sys.path.insert(0, str(project / "src"))
    from harness.task_pack_runner import verify_module_checksums
    verify_module_checksums(project)
    os.environ["ADAQC_NO_INSTALL"] = "1"
    os.environ["ADAQC_JOLTQC_DIR"] = str(project / "third_party/JoltQC")
    sys.path.insert(0, os.environ["ADAQC_JOLTQC_DIR"])
    from solver import unified_runner as solver, mixed_grad_engine as gradients
    from pyscf import lib
    import cupy as cp
    lib.num_threads(8)
    device = cp.cuda.Device(0)
    device.use()
    root = cache_base / "kernels" / ("sm_" + device.compute_capability)
    solver.configure_local_jit_cache(root)
    hw = replace(solver.probe_gpu_hardware(), enable_ozaki_ii=False)
    print(f"{hw.gpu_name} | Cache directory {root}", flush=True)
    before = sizes(root)
    start = perf_counter()
    if not (args.check or args.gpu_only):
        from harness.parallel_nvrtc_precompiler import probe_cpu_compile_budget, run_parallel_nvrtc_precompile
        os.environ.pop("QC_NVRTC_WORKERS", None)
        budget = probe_cpu_compile_budget(root, max_workers_cap=args.workers)
        os.environ["QC_NVRTC_WORKERS"] = str(budget.selected_workers)
        os.nice(8)
        report = run_parallel_nvrtc_precompile(
            project_root=project, work_base=root, local_cache_root=root,
            prefers_fp32_mixed=hw.prefers_fp32_mixed_kernels)
        print(f"Processed {report['harvested_unique_specs']} templates in {report['total_wall_s']} s", flush=True)
    with gradients._NvrtcCompileTimer() as timer:
        water(solver, hw)
        if args.check:
            check_mixed_k(gradients, hw)
        else:
            with TemporaryDirectory(prefix="adaqc-probes-") as tmp:
                gpu_suite(solver, hw, project, Path(tmp))
    after = sizes(root)
    print(f"Elapsed {perf_counter()-start:.2f} s | GPU probes triggered {timer.compile_calls} "
          f"CuPy compilations in {timer.total_compile_s:.3f} s")
    print(f"Cache {after[1]:.2f} MiB | Change {after[0]-before[0]:+d} files, "
          f"{after[1]-before[1]:+.2f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20, help="CPU worker limit (default 20)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gpu-only", action="store_true", help="Run only the GPU probe suite")
    modes.add_argument("--check", action="store_true", help="Run only the water and H2SO cache checks")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    import adaqc
    if adaqc.__version__ != "1.0":
        parser.error("This script targets the internal solver API of AdaQC 1.0.")
    from adaqc._launcher import ENGINE, cache_folder, lock_cache
    with lock_cache(print):
        prepare_cache(args, ENGINE, cache_folder())


if __name__ == "__main__":
    main()
