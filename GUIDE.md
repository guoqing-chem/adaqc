# AdaQC guide

The [README](README.md) gives a short introduction. This guide holds the details.

- [Python package](#python-package)
- [Running](#running)
- [Requirements](#requirements)
- [Folders](#folders)
- [Running your own calculations](#running-your-own-calculations), with all [task settings](#task-settings)
- [Output](#output)
- [Kernels](#kernels)
- [Benchmark notes](#benchmark-notes)

## Python package

This section is about `pip install adaqc`. The [README](README.md#option-1-python-package) shows the first steps. The later sections on running, folders, and output are about `run.sh`, but the [task settings](#task-settings), [tested combinations](#tested-combinations), and [notes on comparing energies](#comparing-energies) apply to both.

### Installation

Install AdaQC in a new Python environment, because it needs exact versions of PySCF, GPU4PySCF, and CuPy.

| CUDA version shown by `nvidia-smi` | Install | In Python |
|---|---|---|
| 13 | `pip install adaqc` | `import adaqc` |
| 12 | `pip install adaqc-cuda12` | `import adaqc` |

Install only one of the two. They contain the same code.

To use the environment in a Jupyter notebook, run these lines once with the environment active. Then refresh the page and choose the kernel **AdaQC**:

```bash
pip install ipykernel
python -m ipykernel install --user --name adaqc --display-name "AdaQC"
```

If Python says `No module named 'adaqc'`, it is using another environment.

### One calculation

`adaqc.run` takes the [task settings](#task-settings) as arguments, except `run`, `group`, and `timeout_s`. In Python, write `True` and `False` with a capital letter. The structure is one of these:

```python
adaqc.run("my_molecule.xyz", basis="def2-svp")                          # a file
adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24", basis="def2-svp")  # text, in angstrom
adaqc.run(atom=[("O", (0, 0, 0)), ("H", (0, 0, 0.96)), ("H", (0.93, 0, -0.24))], basis="def2-svp")
```

To keep the settings outside the script, write them into a file such as `settings.json`:

```json
{"xyz": "my_molecule.xyz", "xc": "pbe0", "basis": "def2-svp"}
```

```python
import json

result = adaqc.run(**json.load(open("settings.json")))
```

### The result

| Value | Meaning |
|---|---|
| `result.converged` | `True` or `False` |
| `result.failure` | the reason when the calculation failed |
| `result.energy` | total energy in hartree |
| `result.gradient` | NumPy array in hartree/bohr, with `grad=True` |
| `result.frequencies` | list in cm⁻¹, with `hessian=True`; imaginary frequencies are negative |
| `result.exchange` | `density-fitted`, `exact`, or `none` |
| `result.time` | seconds, without kernel compilation |
| `result.log` | path of the PySCF output |
| `result.data` | all values of the row in `results.csv` |

Values that were not calculated are `None`. Wrong input raises `adaqc.InputError`, and a problem with the computer or the installation raises `adaqc.AdaQCError`.

### Many calculations

`adaqc.run_many` takes a list of tasks and returns the results in the same order. Use it instead of a loop with `adaqc.run`: each call needs about 20 seconds to start, and `run_many` starts only once.

By default, all tasks of one call use the same exchange algorithm, so that you can subtract their energies. Tasks with a `group` are only matched within that group. Use `same_exchange=False` for molecules you do not compare.

### Options

These work with `run` and `run_many`.

| Option | Effect |
|---|---|
| `output="folder"` | save the results in another folder than `adaqc_results` |
| `force=True` | calculate converged tasks again |
| `engine="stock"` | use unmodified GPU4PySCF |
| `verbose=False` | show no progress |
| `force_input_gate=True` | calculate structures that fail the input check |
| `force_slow_host=True` | run on a computer below the minimum requirements |
| `gate_override="disk"` | ignore one requirement: `vram`, `ram`, `vcpu`, `disk`, `cpu`, or `pcie` |

### Terminal

```bash
adaqc run my_molecule.xyz --xc pbe0 --basis def2-svp --grad
adaqc run task.json
```

The second line runs the tasks that are switched on in a [`task.json`](#running-your-own-calculations) file. It looks for the structures in the folder of that file. `adaqc run --help` lists all options.

### Files

- Results are saved in `adaqc_results/<GPU>/<engine>/` in the current folder, with the same [files](#output) as those of `run.sh`. A calculation that has already converged is not repeated.
- Two different structures with the same file name and settings replace each other in this folder. Give them different names with `task_id`.
- Compiled kernels are kept in `~/.cache/adaqc`. Set the environment variable `ADAQC_CACHE` to use another folder.
- Temporary files go to the temporary folder of the system. Set `TMPDIR` if it has less than 40 GB of free space.
- When one user starts two runs, the second waits for the first, also on a computer with several GPUs.

## Running

This section is about `run.sh`, which you use after downloading this repository.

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

AdaQC has been tested on the L4, RTX 3090, RTX 4090, RTX 5090, and A100 (80 GB). Other GPUs have not been tested. Both the Python package and `run.sh` install PySCF 2.15.1, GPU4PySCF 1.9.3, CuPy 14.0.1, and the CUDA libraries, so you do not need to install CUDA yourself. It uses one GPU, the first one listed by `nvidia-smi`.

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
figures/                    images used in the README
GUIDE.md                    this guide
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

## Benchmark notes

`output/benchmark/` contains 164 tasks on five GPUs, calculated with unmodified GPU4PySCF (`gpu4pyscf/`) and with AdaQC (`this_work/`). Failed tasks are included. In the whole folder, 62 failed calculations ended before their PySCF output was saved, and their logs contain only the result. The tasks have 24 to 5,504 basis functions.

The [README](README.md#benchmark-results) summarizes them. Mean speedups are geometric means over the tasks completed by both programs on the same GPU. When both programs use the same exchange algorithm, their energies agree within 3.5 × 10⁻⁸ hartree.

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
