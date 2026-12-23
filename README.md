# AdaQC: Hardware-adaptive quantum chemistry on GPUs

> **Status:** this repository is being prepared for its first release (1.0). `run.sh` has been tested on a simulated computer, but not yet on a GPU.

AdaQC runs Kohn-Sham DFT, DF-MP2, and double-hybrid calculations on a single NVIDIA GPU. It is built on [PySCF](https://github.com/pyscf/pyscf) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). Before each run it measures the double-precision speed and the free memory of your GPU, then chooses the arithmetic precision, the exchange algorithm, and the memory placement for each task. The functional and the orbital basis set you ask for are never changed.

You list your molecules and methods in one file, run one script, and read the results in one folder.

## Benchmark results

We compared AdaQC with unmodified GPU4PySCF on 164 tasks and five GPUs.

- **It completes every task.** AdaQC finishes all 164 tasks on each GPU, and GPU4PySCF finishes 120 to 147.
- **It is faster.** On the tasks that both programs complete, AdaQC is 1.3 to 1.7 times faster on average and up to 18.9 times faster. The gain grows with molecular size, and some small tasks run slower.
- **It handles larger molecules.** An energy of human insulin (788 atoms) takes 42 minutes on an RTX 4090, and one of ubiquitin (1,231 atoms) takes 27 minutes on an A100. GPU4PySCF runs out of memory on both.

| GPU | Completed, GPU4PySCF | Completed, AdaQC | Mean speedup | Largest speedup |
|---|---|---|---|---|
| L4 | 120 / 164 | 164 / 164 | 1.29 | 11.1 |
| RTX 3090 | 131 / 164 | 164 / 164 | 1.43 | 11.3 |
| RTX 4090 | 138 / 164 | 164 / 164 | 1.44 | 11.2 |
| RTX 5090 | 139 / 164 | 164 / 164 | 1.28 | 12.2 |
| A100 | 147 / 164 | 164 / 164 | 1.68 | 18.9 |

On the A100, only AdaQC used the cuTENSOR library, so part of the speedup there comes from that library. More results and notes are under [Benchmark details](#benchmark-details).

![Time and energy of the Taxol calculation](figures/taxol.png)

*Energy and gradient of Taxol with ωB97M-V/def2-TZVP, where "This work" is AdaQC. (a) Structure, (b) total time, (c) SCF time per cycle, and (d) energy use. Numbers in parentheses are speedups over PySCF on the CPU. The CPU energy is estimated from the thermal design power.*

## How it works

![Workflow of AdaQC](figures/workflow.png)

*How AdaQC works. The router reads the task and the measured speed and memory of the GPU, then chooses the arithmetic and how the three-index tensor is handled.*

## Quick start

```bash
bash run.sh
```

On the first run, the script installs the software into its own environment, the hidden folder `.adaqc/` (a download of about 2 GB). It then detects your GPU, compiles the GPU kernels that your tasks need, and runs every task that is switched on in `tasks/task.json`. A few small tasks are switched on by default.

To run the same tasks with unmodified GPU4PySCF for comparison:

```bash
bash run.sh --engine stock
```

Each result is saved as soon as its task has finished. You can stop a run with Ctrl+C and start it again later: tasks that have already converged are skipped, and failed tasks are tried again. A task is also calculated again when you change its settings or its structure. Results of tasks you remove from `task.json` are kept.

| Option | Effect |
|---|---|
| `--engine stock` | use unmodified GPU4PySCF |
| `--force_rerun` | calculate converged tasks again |
| `--force_input_gate` | calculate structures that fail the input check, for example because atoms are too close |
| `--force_slow_host` | run on a computer below the minimum requirements |
| `--gate_override <check>` | ignore one requirement: `vram`, `ram`, `vcpu`, `disk`, `cpu`, or `pcie` |

For long calculations on a remote computer, keep the run alive after you log out:

```bash
nohup bash run.sh > run.log 2>&1 &
```

Stop such a run with `kill` and the process number that the shell printed. The finished tasks are saved in this case as well.

## Requirements

| Item | Minimum | Recommended |
|---|---|---|
| Operating system | Linux, x86-64 | |
| Python | 3.10 to 3.14, with the `venv` module | |
| GPU | NVIDIA Ampere or newer, 12 GB | 24 GB or more |
| NVIDIA driver | CUDA 12 | CUDA 13 |
| Host memory | 24 GiB | 48 GiB or more |
| CPU | 8 cores | 12 cores or more |
| Free disk space | 40 GB | 70 GB or more |

AdaQC has been tested on the L4, RTX 3090, RTX 4090, RTX 5090, and A100 (80 GB). Other GPUs have not been tested. The script installs PySCF 2.15.1, GPU4PySCF 1.9.3, CuPy 14.0.1, and the CUDA libraries, so you do not need to install CUDA yourself. It uses one GPU, the first one listed by `nvidia-smi`.

## Folders

```text
run.sh                      starts everything
algorithm/
  adaqc-1.0.tar.gz          algorithm package, unpacked by run.sh
tasks/                      your input
  task.json                 list of tasks
  *.xyz                     one structure per file
kernels/                    compiled GPU kernels, one folder per GPU architecture
output/
  benchmark/                our published results, never modified by the program
  results/                  your results
figures/                    images used in this README
LICENSE, NOTICE             terms of use, and the parts written by others
CITATION.cff                how to cite AdaQC
```

## Running your own calculations

1. Put your structure in `tasks/` as an `.xyz` file.
2. Add one line to the `tasks` list in `tasks/task.json`.
3. Run `bash run.sh`.

```json
{
  "tasks": [
    {"run": true,  "xyz": "my_molecule.xyz", "method": "df-dft", "xc": "b3lyp", "basis": "def2-tzvp"},
    {"run": true,  "xyz": "drug_paracetamol.xyz", "method": "df-mp2", "xc": "hf", "basis": "def2-tzvp"},
    {"run": false, "xyz": "taxol.xyz", "method": "df-dft", "xc": "wb97m-v", "basis": "def2-tzvp", "grad": true}
  ]
}
```

`task.json` contains the 169 tasks we ran, on 104 structures. The first five are small examples and are switched on. Set `run` to `true` for the others you want to repeat, or delete the ones you do not need. The `help` block at the top of the file describes every setting.

The second line of each `.xyz` file names the molecule and the source of its coordinates. Most of these structures are force-field conformers or model geometries that were not optimized with DFT, so use them to test the program and not as reference geometries.

### Task settings

Only `xyz` is required.

| Setting | Values | Default |
|---|---|---|
| `run` | `true` to calculate, `false` to skip | `true` |
| `xyz` | structure file in `tasks/` | |
| `task_id` | name of the task in the results; set it when two tasks differ only in charge or spin | generated from the settings |
| `method` | `df-dft` (density fitting), `direct-dft` (no density fitting), `df-mp2`, `dh-dft` (double hybrid) | `df-dft` |
| `xc` | `b3lyp`, `pbe`, `pbe0`, `r2scan`, `wb97m-v`, `m06-2x`; use `hf` with `df-mp2`, and `b2plyp` or `pbe0-dh` with `dh-dft` | `b3lyp` |
| `basis` | `def2-svp`, `def2-tzvp`, `def2-tzvpp`, `def2-tzvpd`, `def2-qzvp`, `aug-cc-pvtz`, `pcseg-2` | `def2-tzvp` |
| `charge` | total charge | `0` |
| `spin` | number of unpaired electrons (0 singlet, 1 doublet, 2 triplet) | `0` |
| `solvent` | `none`, `smd`, `ief-pcm` (the solvent is water) | `none` |
| `grad` | `true` for the analytic gradient | `false` |
| `hessian` | `true` for the vibrational frequencies; use separate tasks for `grad` and `hessian` | `false` |
| `group` | the same name for all species of one reaction | |
| `grids_level` | DFT integration grid | `3` |
| `conv_tol` | SCF convergence in hartree | `1e-9` |
| `max_cycle` | maximum number of SCF cycles | `100` |
| `timeout_s` | time limit in seconds for `--engine stock`; AdaQC sets its own limits | depends on the size |

The def2 effective core potentials are added automatically for heavy elements. The table lists the functionals, basis sets, and solvent models we have run. Other functionals and basis sets known to PySCF are accepted but have not been tested. Basis sets that need a different core potential, such as LANL2DZ, are refused.

### Tested combinations

| Method | Energy | Gradient | Frequencies |
|---|---|---|---|
| `df-dft` | closed and open shell | closed and open shell | closed shell |
| `direct-dft` | closed shell | closed shell | not available |
| `df-mp2`, `dh-dft` | closed shell | not available | not available |

Geometry optimization is not included.

### Comparing energies

To save memory, AdaQC can replace density-fitted exchange with exact exchange. The total energy then differs from a density-fitted calculation, by up to 0.0025 hartree in our benchmark. This is a difference between two models and not a numerical error. The choice depends on the GPU and its free memory, so a task close to the limit can use a different exchange algorithm in your run than in our benchmark. For the largest molecules, the Coulomb fitting basis also depends on the free GPU memory, so total energies can differ between GPUs (by about 0.01 hartree for semaglutide and insulin).

When you need a reaction or relative energy, give all species the same `group` name. They are then calculated with the same exchange algorithm. When you add a species later, the whole group is calculated again.

## Output

Your results are written to `output/results/<GPU>/<engine>/`, in the same layout as `output/benchmark/`.

| File or folder | Content |
|---|---|
| `results.csv` | one row per task, with status, total energy, run time, GPU memory, and GPU energy use |
| `gradients/` | nuclear gradients in hartree/bohr, one NumPy file per converged gradient task |
| `hessians/` | vibrational frequencies and zero-point energies, one JSON file per converged frequency task |
| `logs/` | one text file per task with the output of PySCF, followed by the result. Your own runs also have `run.log`, the screen output of the last run |

PySCF starts its output with the source code of the program and the name of the computer. Both are left out of the logs.

In `results.csv`, a blank cell means that the value does not apply or was not recorded.

| Column | Meaning |
|---|---|
| `task_id` to `hessian` | the task, with the same names as in `task.json` |
| `atoms`, `basis_functions` | size of the calculation |
| `status`, `failure` | `converged`, `out_of_memory`, `time_limit`, `scf_not_converged`, or `error`, and the reason for a failure |
| `exchange` | how exact exchange was calculated: `density-fitted`, `exact` (without density fitting), or `none` (the functional has no exact exchange) |
| `energy_hartree` | total energy; MP2 and double hybrids also list the SCF and correlation parts |
| `spin_squared` | expectation value of S² for open-shell tasks |
| `time_s` | run time without kernel compilation; for a failed task, the time until it failed |
| `scf_time_s` to `hessian_time_s` | run time of each stage |
| `compile_time_s`, `kernels_compiled` | time and number of kernels compiled during the task |
| `gpu_memory_gb` | largest sampled GPU memory, in GiB. Samples were taken at the end of each stage, and in AdaQC also during some stages, so the true peak can be higher, especially for GPU4PySCF |
| `average_power_w`, `peak_power_w`, `gpu_energy_j` | power and energy of the graphics card. They include the setup of the calculation, which `time_s` does not |
| `gradient_rms`, `gradient_max` | size of the gradient in hartree/bohr |
| `imaginary_frequencies`, `lowest_frequency_cm1` | imaginary frequencies are written as negative numbers and counted below -10 cm⁻¹ |
| `zero_point_energy_hartree` | zero-point energy |

Back up `output/results/` before you delete the `output/` folder, which also holds our benchmark results.

## Kernels

GPU kernels are small programs that are compiled for your GPU. `run.sh` compiles the ones your tasks need, so the first run takes much longer than later runs. The kernels are saved in `kernels/`, and later runs in the same folder use them again. A new type of task can need kernels that are not there yet, and these are then added.

Each GPU architecture has its own folder. These are the ones we tested:

| Folder | GPUs |
|---|---|
| `kernels/sm_80/` | A100 |
| `kernels/sm_86/` | RTX 3090 |
| `kernels/sm_89/` | RTX 4090, L4 |
| `kernels/sm_120/` | RTX 5090 |

The folder for any other GPU is created automatically.

## Benchmark details

`output/benchmark/` contains 164 tasks on five GPUs, calculated with unmodified GPU4PySCF (`gpu4pyscf/`) and with AdaQC (`this_work/`). Failed tasks are included. In the whole folder, 62 failed calculations ended before their PySCF output was saved, and their logs contain only the result. The tasks have 24 to 5,504 basis functions.

The table under [Benchmark results](#benchmark-results) summarizes them. Mean speedups are geometric means over the tasks completed by both programs on the same GPU. The gain grows with molecular size, and some small tasks run slower than with GPU4PySCF. When both programs use the same exchange algorithm, their energies agree within 3.5 × 10⁻⁸ hartree.

![Runtime of GPU4PySCF and AdaQC on five GPUs](figures/runtime.png)

*Runtime on five GPUs, where "This work" is AdaQC. (a) Total time of the 164 tasks, (b) time by number of basis functions, and (c) speedup of each task completed by both programs. Numbers inside the bars are task counts. Dark blue and solid gray are the tasks completed by both programs. Light blue is the time AdaQC needs for the tasks that GPU4PySCF does not complete, and hatched gray is the time GPU4PySCF spends on them before it fails. The AdaQC total is therefore higher on the L4 and RTX 3090, although AdaQC is faster on the tasks that both complete.*

`output/benchmark/large_molecules/` contains five larger calculations. Times are in seconds.

| Molecule | Atoms | Basis functions | RTX 4090, GPU4PySCF | RTX 4090, AdaQC | A100, GPU4PySCF | A100, AdaQC |
|---|---|---|---|---|---|---|
| Taxol, energy and gradient | 113 | 2,228 | 1,071 | 626 | not run | 132 |
| Maitotoxin | 492 | 4,574 | out of memory | 943 | out of memory | 214 |
| Semaglutide | 582 | 5,529 | out of memory | 1,269 | out of memory | 294 |
| Human insulin | 788 | 7,609 | out of memory | 2,502 | out of memory | 677 |
| Ubiquitin | 1,231 | 11,577 | out of memory | out of memory | out of memory | 1,634 |

Taxol uses ωB97M-V/def2-TZVP, and its GPU4PySCF time is with density fitting. The other four are single-point energies with M06-2X/def2-SVP. The Taxol folder also contains two calculations without density fitting, one with GPU4PySCF on the RTX 4090 and one with PySCF on 30 vCPUs as a reference.

Two points matter when you compare these results:

- Times and energies exclude kernel compilation, except for 22 to 28 of the completed GPU4PySCF tasks on each of the L4, RTX 3090, and RTX 4090. Leaving these tasks out changes the mean speedups by at most 4%. For AdaQC on the same three GPUs, the energy used by compilation was estimated and subtracted. The remaining energy is too high for about ten RTX 4090 tasks that spent most of their time on compilation.
- On the A100, only AdaQC used the cuTENSOR library, so part of the speedup there comes from that library.

These are the results reported in the article. Your own times will vary with the hardware and driver.

## Citation

The article is in preparation. The reference will be added here when it is available.

## License

AdaQC is free for academic and other noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Companies need a paid license for commercial use. To get one, contact the author, Guoqing Zhang, at [z.guoqing@outlook.com](mailto:z.guoqing@outlook.com).

Parts by others keep their own licenses, which are listed in [NOTICE](NOTICE). The algorithm package includes a modified copy of [JoltQC](https://github.com/ByteDance-Seed/joltqc), which is distributed under the Apache License 2.0. The coordinates of ubiquitin are from Williams-Young et al., *Front. Chem.* 2020, 8, 581058 (CC BY 4.0).
