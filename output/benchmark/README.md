# Benchmark results: notes

This folder contains 164 tasks on five GPUs, calculated with unmodified GPU4PySCF (`gpu4pyscf/`) and with AdaQC (`this_work/`). Failed tasks are included. In the whole folder, 62 failed calculations ended before their PySCF output was saved, and their logs contain only the result. The tasks have 24 to 5,504 basis functions.

The [main README](../../README.md#benchmark-results) summarizes them. Mean speedups are geometric means over the tasks completed by both programs on the same GPU. When both programs use the same exchange algorithm, their energies agree within 3.5 × 10⁻⁸ hartree.

## Large molecules

`large_molecules/` contains five larger calculations. Times are in seconds.

| Molecule | Atoms | Basis functions | RTX 4090, GPU4PySCF | RTX 4090, AdaQC | A100, GPU4PySCF | A100, AdaQC |
|---|---|---|---|---|---|---|
| Taxol, energy and gradient | 113 | 2,228 | 1,071 | 626 | not run | 132 |
| Maitotoxin | 492 | 4,574 | out of memory | 943 | out of memory | 214 |
| Semaglutide | 582 | 5,529 | out of memory | 1,269 | out of memory | 294 |
| Human insulin | 788 | 7,609 | out of memory | 2,502 | out of memory | 677 |
| Ubiquitin | 1,231 | 11,577 | out of memory | out of memory | out of memory | 1,634 |

Taxol uses ωB97M-V/def2-TZVP, and its GPU4PySCF time is with density fitting. The other four are single-point energies with M06-2X/def2-SVP. The Taxol folder also contains two calculations without density fitting, one with GPU4PySCF on the RTX 4090 and one with PySCF on 30 vCPUs as a reference.

## Before you compare numbers

- Times and energies exclude kernel compilation, except for 22 to 28 of the completed GPU4PySCF tasks on each of the L4, RTX 3090, and RTX 4090. Leaving these tasks out changes the mean speedups by at most 4%. For AdaQC on the same three GPUs, the energy used by compilation was estimated and subtracted. The remaining energy is too high for about ten RTX 4090 tasks that spent most of their time on compilation.
- On the A100, only AdaQC used the cuTENSOR library, so part of the speedup there comes from that library.

The files and columns are described in the [guide](../../GUIDE.md#result-files). The structures and the task list are in [tasks](../../tasks). Most of the structures are force-field conformers or model geometries that were not optimized with DFT, so do not use them as reference geometries.

These are the results reported in the article. Your own times will vary with the hardware and driver.
