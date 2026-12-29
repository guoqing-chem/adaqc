# Prepare the AdaQC 1.0 kernel cache

Use this optional command once on the target GPU after installing AdaQC 1.0. Activate the existing environment, stop calculations sharing this cache and run from the repository root.

```bash
python interface/precompile.py
```

The script uses AdaQC's own cache location, architecture tag, file lock and kernel compiler. It does not require an interface server. The default worker limit is 20, subject to the engine's CPU and available memory checks. Use `--workers 8` for a smaller limit. Allow several GiB of local disk space.

The CPU phase enumerates the full JoltQC template set for the installed package. The GPU phase evaluates a water gradient and Hessian, checks coverage against the bundled benchmark metadata, runs the small synthetic probes, then exercises the O2 Newton solver. No large benchmark molecule is run. Probe artifacts are temporary. Compiled kernels stay in the architecture cache without a duplicate compressed archive.

The stock 1.0 synthetic cluster in w08 through w12 has a 0.951 angstrom S-H contact that fails AdaQC's input check. The script moves that hydrogen in the temporary probe to give a 1.334 angstrom separation. Atom order, basis functions and the input check are preserved. The short SCF probes deliberately stop after two or three iterations. Every probe that requires convergence must converge.

## When precompilation helps

A service can finish its water warm-up and still encounter new kernels on the first large gradient. AdaQC selects a route for the actual molecule and available memory. The small-system path, in-memory DF and RI-J with mixed-precision exchange can each need different kernels.

For repeated small jobs, the ordinary on-demand cache may be enough. On an RTX 5080, the default B3LYP/def2-TZVP service took 11.00 s to start with an empty cache, 1.68 s after warming just water and 1.73 s with the prepared cache (median of three launches).

Consider the full pass for a workstation that handles varied jobs. With on-demand compilation, the first gradient of `tasks/scale_water_032.xyz` took 199.69 s and a fresh process reusing that cache took 46.16 s. With the shared cache prepared, a single Gaussian External service handled water, aspirin and the 32-water cluster in sequence. The cluster gradient took 46.18 s and no request triggered CuPy compilation. These are single-run examples of first-use latency on CUDA 13.2. Timing will vary with hardware and the kernels already present.

Run the command during setup, before starting the service. The CLI and a service using the same AdaQC cache directory and GPU architecture can reuse the compiled files across processes. Keeping the server running also allows it to reuse the last converged density for nearby geometries.

## Verify reuse

```bash
python interface/test_precompile.py
python interface/precompile.py --check
python interface/precompile.py --gpu-only
```

The CPU tests validate the synthetic geometries and failure handling. The shorter GPU check uses water and H2SO, including mixed and direct exchange. The full GPU suite skips the parallel template pass when run with `--gpu-only`. Run the original command again to check both phases. The output separates elapsed time, CuPy compiler calls during GPU tests and net changes to disk usage.

Coverage is bounded by the package's benchmark set. New shell combinations, other GPU architectures and software upgrades can require more compilation. A cache hit still requires a process to initialize CUDA, load modules and execute the calculation.
