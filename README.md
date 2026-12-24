# AdaQC: Hardware-adaptive quantum chemistry on GPUs

AdaQC runs DFT, DF-MP2, and double-hybrid calculations on NVIDIA GPU. It is built on [PySCF](https://github.com/pyscf/pyscf) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). It measures the speed and free memory of your GPU, then chooses the precision, exchange algorithm, and memory use for each task. Your functional and basis set are never changed.

```bash
pip install adaqc
```

```python
import adaqc

result = adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24", xc="b3lyp", basis="def2-svp")
print(result.energy)
```

See [Get started](#get-started) for the full steps.

## Benchmark results

AdaQC completes all 164 benchmark tasks on every GPU we tested. The gain grows with molecular size, and some small tasks run slower than with GPU4PySCF.

| GPU | Completed, GPU4PySCF | Completed, AdaQC | Mean speedup | Largest speedup |
|---|---|---|---|---|
| L4 | 120 / 164 | 164 / 164 | 1.29 | 11.1 |
| RTX 3090 | 131 / 164 | 164 / 164 | 1.43 | 11.3 |
| RTX 4090 | 138 / 164 | 164 / 164 | 1.44 | 11.2 |
| RTX 5090 | 139 / 164 | 164 / 164 | 1.28 | 12.2 |
| A100 | 147 / 164 | 164 / 164 | 1.68 | 18.9 |

Speedups are over the tasks that both programs complete. On the A100, part of the speedup comes from the cuTENSOR library, which only AdaQC used.

![Runtime of GPU4PySCF and AdaQC on five GPUs](figures/runtime.png)

*Runtime on five GPUs ("This work" is AdaQC). Light blue is the time for tasks that GPU4PySCF does not complete, so the AdaQC total is higher on the L4 and RTX 3090.*

![Time and energy of the Taxol calculation](figures/taxol.png)

*Energy and gradient of Taxol with ωB97M-V/def2-TZVP. Speedups in parentheses are over PySCF on the CPU, whose energy use is estimated.*

### Extreme tasks

We also calculated four molecules with 492 to 1,231 atoms (M06-2X/def2-SVP energies). GPU4PySCF runs out of memory on all of them. AdaQC completes all four on an A100, and all except ubiquitin on an RTX 4090.

![Time, memory, and energy for four large molecules](figures/large_molecules.png)

*(a) Time, (b) peak GPU memory, and (c) GPU energy. "This work" is AdaQC. Hatched bars are runs that ran out of memory, and those without a number were not measured.*

All results are in `output/benchmark/`. See the [notes on the benchmark](GUIDE.md#benchmark-notes) before you compare numbers.

## How it works

![Workflow of AdaQC](figures/workflow.png)

## Get started

You need Linux, Python 3.10 to 3.14, and an NVIDIA GPU (Ampere or newer) with at least 12 GB of memory. See the [full requirements](GUIDE.md#requirements).

There are two ways to use AdaQC. Both use the same algorithm, and you need only one of them.

| | Option 1: Python package | Option 2: this folder |
|---|---|---|
| Best for | your own Python scripts and notebooks | running a list of tasks without writing Python, or repeating our benchmark |
| Install | `pip install adaqc` | download this repository |
| Start | `import adaqc` | `bash run.sh` |
| Choose molecules and settings | in your script | in `tasks/task.json` |
| Results | returned to your script, and saved in `adaqc_results/` | saved in `output/results/` |

Either way, the first use downloads about 2 GB of software and compiles the GPU kernels, so it takes longer than later runs.

### Option 1: Python package

**1. Install it once**, in a new Python environment:

```bash
python3 -m venv adaqc_env
source adaqc_env/bin/activate
pip install adaqc
adaqc check
```

`adaqc check` tests your GPU and should end with `AdaQC is ready.` If `nvidia-smi` shows CUDA 12, install `adaqc-cuda12` instead of `adaqc`. In a new terminal, run the `source` line again before you use AdaQC.

**2. Calculate one molecule** in a Python script or notebook:

```python
import adaqc

result = adaqc.run("my_molecule.xyz", method="df-dft", xc="b3lyp", basis="def2-tzvp", grad=True)

print(result.converged)
print(result.energy)      # hartree
print(result.gradient)    # hartree/bohr
```

You can also write the coordinates in the script, in angstrom: `adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24")`.

**3. Calculate many molecules**, each with its own settings:

```python
results = adaqc.run_many([
    {"xyz": "hcn.xyz", "xc": "wb97m-v", "basis": "def2-tzvpp"},
    {"xyz": "hnc.xyz", "xc": "wb97m-v", "basis": "def2-tzvpp"},
])
for r in results:
    print(r.task_id, r.converged, r.energy)
```

All molecules in one `run_many` call use the same exchange algorithm, so you can subtract their energies. For molecules you do not compare, add `same_exchange=False`.

**4. Or use the terminal**, without a script:

```bash
adaqc run my_molecule.xyz --xc b3lyp --basis def2-tzvp
```

The [Python guide](GUIDE.md#python-package) explains notebooks, settings, results, and errors.

### Option 2: this folder

**1. Download this repository** and open a terminal in its folder.

**2. Run the examples:**

```bash
bash run.sh
```

The script installs everything into this folder and calculates five small examples.

**3. Add your own molecule.** Put an `.xyz` file in `tasks/` and add a line to the `tasks` list in `tasks/task.json`:

```json
{"run": true, "xyz": "my_molecule.xyz", "method": "df-dft", "xc": "b3lyp", "basis": "def2-tzvp"}
```

**4. Run `bash run.sh` again.** Finished tasks are skipped. For reaction energies, give all species the same `group` name, so that they use the same exchange algorithm.

The [guide](GUIDE.md#running) explains all options, settings, and output files.

### What has been tested

Both options were tested on an RTX 4090 with CUDA 13, where the five example tasks agree with our published results. The CUDA 12 package has not been tested on a GPU yet.

## Citation

The article is in preparation. The reference will be added here when it is available.

## License

AdaQC is free for academic and other noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Companies need a paid license for commercial use. To get one, contact the author, Guoqing Zhang, at [z.guoqing@outlook.com](mailto:z.guoqing@outlook.com).

Parts by others keep their own licenses, which are listed in [NOTICE](NOTICE). The algorithm package includes a modified copy of [JoltQC](https://github.com/ByteDance-Seed/joltqc), which is distributed under the Apache License 2.0. The coordinates of ubiquitin are from Williams-Young et al., *Front. Chem.* 2020, 8, 581058 (CC BY 4.0).
