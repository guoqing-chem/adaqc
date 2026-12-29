# AdaQC user guide

This guide shows how to install AdaQC and use it in Python. For a short introduction and our benchmark results, see the [README](README.md).

**Getting started**

1. [Install AdaQC](#1-install-adaqc)
2. [Run your first calculation](#2-run-your-first-calculation)
3. [Use your own molecule](#3-use-your-own-molecule)
4. [Choose what to calculate](#4-choose-what-to-calculate)
5. [Read the results](#5-read-the-results)
6. [Calculate many molecules](#6-calculate-many-molecules)
7. [Use the terminal instead of Python](#7-use-the-terminal-instead-of-python)

**Reference**

- [All settings](#all-settings)
- [Comparing energies](#comparing-energies)
- [Options](#options)
- [Result files](#result-files)
- [Requirements](#requirements)
- [Problems and solutions](#problems-and-solutions)

## 1. Install AdaQC

You need a Linux computer with an NVIDIA GPU. See the [requirements](#requirements).

Open a terminal and create a new Python environment. AdaQC needs exact versions of PySCF, GPU4PySCF, and CuPy, and a new environment keeps them apart from your other programs.

```bash
python3 -m venv adaqc_env
source adaqc_env/bin/activate
```

Run `nvidia-smi` and look for the CUDA version at the top. Then install **one** of these packages. The download is about 2 GB.

| CUDA version | Install with | Use in Python with |
|---|---|---|
| 13 | `pip install adaqc` | `import adaqc` |
| 12 | `pip install adaqc-cuda12` | `import adaqc` |

Check that everything works:

```bash
adaqc check
```

The last line should be `AdaQC is ready.`

You install AdaQC only once. When you open a new terminal later, run `source adaqc_env/bin/activate` again before you use it.

## 2. Run your first calculation

### In a Python script

Create a file named `water.py` with this content:

```python
import adaqc

result = adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24", xc="b3lyp", basis="def2-svp")

print("Converged:", result.converged)
print("Energy (hartree):", result.energy)
```

Run it in the terminal:

```bash
python water.py
```

AdaQC shows its progress and then prints the energy, about -76 hartree. The first calculation takes longer because AdaQC compiles programs for your GPU, called kernels. It keeps them for later calculations.

### In a Jupyter notebook

Run these lines once in the terminal, with the environment active:

```bash
pip install ipykernel
python -m ipykernel install --user --name adaqc --display-name "AdaQC"
```

Refresh the notebook page and choose the kernel **AdaQC**. Then use the same Python code in a cell.

## 3. Use your own molecule

There are three ways to give AdaQC a molecule. Coordinates are always in angstrom.

**A structure file.** Put the `.xyz` file in the same folder as your script:

```python
result = adaqc.run("my_molecule.xyz", xc="b3lyp", basis="def2-tzvp")
```

**Text in the script.** Separate the atoms with semicolons:

```python
result = adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24", xc="b3lyp", basis="def2-tzvp")
```

**A Python list**, for example from another program:

```python
atoms = [("O", (0, 0, 0)), ("H", (0, 0, 0.96)), ("H", (0.93, 0, -0.24))]
result = adaqc.run(atom=atoms, xc="b3lyp", basis="def2-tzvp")
```

For an ion or a radical, also give the charge and the number of unpaired electrons:

```python
cation = adaqc.run("my_molecule.xyz", charge=1, spin=1)
```

## 4. Choose what to calculate

| You want | Write |
|---|---|
| DFT energy | `adaqc.run("my_molecule.xyz", xc="pbe0", basis="def2-tzvp")` |
| Energy and gradient | `adaqc.run("my_molecule.xyz", xc="pbe0", basis="def2-tzvp", grad=True)` |
| Vibrational frequencies | `adaqc.run("my_molecule.xyz", xc="pbe0", basis="def2-tzvp", hessian=True)` |
| Energy in water | `adaqc.run("my_molecule.xyz", xc="pbe0", basis="def2-tzvp", solvent="smd")` |
| MP2 energy | `adaqc.run("my_molecule.xyz", method="df-mp2", basis="def2-tzvp")` |
| Double-hybrid energy | `adaqc.run("my_molecule.xyz", method="dh-dft", xc="b2plyp", basis="def2-tzvp")` |
| DFT without density fitting | `adaqc.run("my_molecule.xyz", method="direct-dft", xc="pbe0", basis="def2-tzvp")` |

Without any settings, AdaQC uses `df-dft`, `b3lyp`, and `def2-tzvp`. Calculate the gradient and the frequencies in separate runs. Geometry optimization is not included. [All settings](#all-settings) lists every method, functional, and basis set.

You can also keep the settings in a separate file, `settings.json`, and leave the script unchanged:

```json
{"xyz": "my_molecule.xyz", "xc": "pbe0", "basis": "def2-svp"}
```

```python
import json

result = adaqc.run(**json.load(open("settings.json")))
```

## 5. Read the results

`adaqc.run` returns one object with all results:

```python
result = adaqc.run("my_molecule.xyz", xc="b3lyp", basis="def2-svp", grad=True)

if result.converged:
    print(result.energy)
    print(result.gradient)
else:
    print("Failed:", result.failure)
```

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

The results are also saved as files in the folder `adaqc_results`. See [Result files](#result-files). When you run the same calculation again, AdaQC returns the saved result. Add `force=True` to calculate it again.

## 6. Calculate many molecules

Put all calculations in one list and use `adaqc.run_many`. Each one has its own settings:

```python
results = adaqc.run_many([
    {"xyz": "my_molecule.xyz", "xc": "b3lyp", "basis": "def2-tzvp"},
    {"xyz": "hcn.xyz", "xc": "pbe0", "basis": "def2-svp", "grad": True},
], same_exchange=False)

for r in results:
    print(r.task_id, r.converged, r.energy)
```

The calculations run one after another, and the results come back in the same order. If one fails, the others still run. Do not use a loop with `adaqc.run`: every call needs about 20 seconds to start, but `run_many` starts only once.

**For a reaction or an energy difference**, leave out `same_exchange=False`. All molecules then use the same exchange algorithm, so that you can subtract their energies:

```python
hcn, hnc = adaqc.run_many([
    {"xyz": "hcn.xyz", "xc": "wb97m-v", "basis": "def2-tzvpp"},
    {"xyz": "hnc.xyz", "xc": "wb97m-v", "basis": "def2-tzvpp"},
])
print((hnc.energy - hcn.energy) * 627.5095, "kcal/mol")
```

Use the same functional and basis set for all of them. [Comparing energies](#comparing-energies) explains why this matters.

## 7. Use the terminal instead of Python

One molecule:

```bash
adaqc run my_molecule.xyz --xc pbe0 --basis def2-svp --grad
```

Many molecules, listed in a file named `task.json`:

```json
{
  "tasks": [
    {"run": true,  "xyz": "hcn.xyz", "xc": "b3lyp", "basis": "def2-tzvp", "group": "isomers"},
    {"run": true,  "xyz": "hnc.xyz", "xc": "b3lyp", "basis": "def2-tzvp", "group": "isomers"},
    {"run": false, "xyz": "my_molecule.xyz", "xc": "wb97m-v", "basis": "def2-tzvp", "grad": true}
  ]
}
```

```bash
adaqc run task.json
```

AdaQC looks for the structures in the folder of `task.json`. Tasks with the same `group` use the same exchange algorithm. `adaqc run --help` lists all options.

To keep a long calculation running on a remote computer after you log out:

```bash
nohup adaqc run task.json > run.log 2>&1 &
```

## All settings

These work in `adaqc.run`, `adaqc.run_many`, and `task.json`. In Python, write `True` and `False` with a capital letter. `run`, `group`, and `timeout_s` are only for lists of tasks.

Only the structure is required.

| Setting | Values | Default |
|---|---|---|
| `run` | `true` to calculate, `false` to skip | `true` |
| `xyz` | structure file | |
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
| `timeout_s` | time limit in seconds for unmodified GPU4PySCF; AdaQC sets its own limits | depends on the size |

The def2 effective core potentials are added automatically for heavy elements. The table lists the functionals, basis sets, and solvent models we have run. Other functionals and basis sets known to PySCF are accepted but have not been tested. Basis sets that need a different core potential, such as LANL2DZ, are refused.

### Tested combinations

| Method | Energy | Gradient | Frequencies |
|---|---|---|---|
| `df-dft` | closed and open shell | closed and open shell | closed shell |
| `direct-dft` | closed shell | closed shell | not available |
| `df-mp2`, `dh-dft` | closed shell | not available | not available |

## Comparing energies

To save memory, AdaQC can replace density-fitted exchange with exact exchange. The total energy then differs from a density-fitted calculation, by up to 0.0025 hartree in our benchmark. This is a difference between two models and not a numerical error. The choice depends on the GPU and its free memory, so a task close to the limit can use a different exchange algorithm in your run than in our benchmark. For the largest molecules, the Coulomb fitting basis also depends on the free GPU memory, so total energies can differ between GPUs (by about 0.01 hartree for semaglutide and insulin).

When you need a reaction or relative energy, calculate all species in one `run_many` call, or give them the same `group` name in a list of tasks. They are then calculated with the same exchange algorithm. When you add a species later, the whole group is calculated again.

## Options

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

## Result files

Your results are written to `adaqc_results/<GPU>/<engine>/` in the current folder. Each result is saved as soon as its task has finished, so you can stop a list of tasks and start it again later. Converged tasks are not repeated unless you change their settings or structure. Two different structures with the same file name and settings replace each other, so give them different names with `task_id`.

When one user starts two runs, the second waits for the first, also on a computer with several GPUs.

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

## Requirements

| Item | Minimum | Recommended |
|---|---|---|
| Operating system | Linux, x86-64 | |
| Python | 3.10 to 3.14 | |
| GPU | NVIDIA Ampere or newer, 12 GB | 24 GB or more |
| NVIDIA driver | CUDA 12 | CUDA 13 |
| Host memory | 24 GiB | 48 GiB or more |
| CPU | 8 cores | 12 cores or more |
| Free disk space | 40 GB | 70 GB or more |

AdaQC has been tested on the L4, RTX 3090, RTX 4090, RTX 5090, and A100 (80 GB). Other GPUs have not been tested. `pip` installs PySCF 2.15.1, GPU4PySCF 1.9.3, CuPy 14.0.1, and the CUDA libraries, so you do not need to install CUDA yourself. It uses one GPU, the first one listed by `nvidia-smi`.

Compiled kernels are kept in `~/.cache/adaqc`. Set the environment variable `ADAQC_CACHE` to use another folder.

## Problems and solutions

| Problem | Solution |
|---|---|
| `No module named 'adaqc'` | Python is using another environment. Run `source adaqc_env/bin/activate`, or choose the kernel **AdaQC** in the notebook. |
| `adaqc check` reports a problem | Read its message. If `nvidia-smi` shows CUDA 12, install `adaqc-cuda12` in a new environment. |
| `adaqc.InputError` | A setting or the structure is wrong. The message says which one. |
| `adaqc.AdaQCError` | There is a problem with the computer or the installation, for example too little disk space. |
| `result.converged` is `False` | Read `result.failure`, and `result.log` for the full PySCF output. |
| Too little space for temporary files | Set the environment variable `TMPDIR` to a folder with at least 40 GB of free space. |
| The first calculation is slow | This is normal, because the GPU kernels are being compiled. |
| A second run does not start | Runs of one user wait for each other, also on a computer with several GPUs. |
