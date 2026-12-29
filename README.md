# AdaQC: Hardware-adaptive quantum chemistry on GPUs

AdaQC is a GPU-accelerated quantum chemistry framework for DFT, DF-MP2, and double-hybrid calculations, built on [PySCF](https://github.com/pyscf/pyscf) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). 

AdaQC 1.0 is just a proof of concept for the tech and the workflow. Version 1.1 is coming soon, and it'll be free as well. It's 3x faster than 1.0, which will make it the fastest quantum chemistry software out there.

It adapts precision, exchange algorithm, and memory use to your GPU, without changing the functional or basis set. It completed all 164 benchmark tasks on five GPUs without running out of memory, 1.6 to 2.8 times as fast as GPU4PySCF and with 35 to 50% less energy on the tasks that both complete. **Its advantage is greatest for large and complex molecules**, up to human insulin (7,609 basis functions) on one RTX 4090 (24 GB) and ubiquitin (11,577 basis functions) on one A100 (80 GB).

## Get started

You need Linux, Python 3.10 to 3.14, and an NVIDIA GPU (Ampere or newer) with at least 12 GB of memory. See the [full requirements](GUIDE.md#requirements).

**1. Install it once**, in a new Python environment:

```bash
python3 -m venv adaqc_env
source adaqc_env/bin/activate
pip install adaqc
adaqc check
```

The download is about 2 GB. `adaqc check` tests your GPU and should end with `AdaQC is ready.` If `nvidia-smi` shows CUDA 12, install `adaqc-cuda12` instead of `adaqc`. In a new terminal, run the `source` line again before you use AdaQC.

**2. Calculate one molecule** in a Python script or notebook. The first calculation also compiles GPU kernels, so it takes longer than later ones:

```python
import adaqc

result = adaqc.run(atom="O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24", xc="b3lyp", basis="def2-svp")
print(result.energy)      # hartree
```

You can also use a structure file, and calculate the gradient as well:

```python
result = adaqc.run("my_molecule.xyz", method="df-dft", xc="b3lyp", basis="def2-tzvp", grad=True)
print(result.converged)
print(result.gradient)    # hartree/bohr
```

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

The [user guide](GUIDE.md) explains every step, with examples for all kinds of calculations.

## Benchmark results

We compared AdaQC with unmodified GPU4PySCF on 164 tasks and five GPUs, and then on larger molecules. In short:

- **Completion:** AdaQC completes all 164 tasks on every GPU. GPU4PySCF completes 120 to 147.
- **Speed:** on the tasks that both programs complete, GPU4PySCF takes 1.6 to 2.8 times as long in total. The largest speedup of a single task is 18.9.
- **Memory:** AdaQC never runs out of memory in the benchmark, so a 24 GB card is enough for all 164 tasks.
- **Energy use:** AdaQC uses 35 to 50% less GPU energy on the tasks that both programs complete.
- **Accuracy:** with the same exchange algorithm, total energies agree within 3.5 × 10⁻⁸ hartree.
- **Large molecules:** AdaQC calculates ubiquitin, with 1,231 atoms, on one A100.

In the figures, "This work" is AdaQC, and "shared tasks" are the tasks that both programs complete. All results are in `output/benchmark/`. See the [notes on the benchmark](output/benchmark/README.md) before you compare numbers.

### Speedup

AdaQC completes all 164 tasks on every GPU. GPU4PySCF leaves 17 to 44 of them unfinished, mostly because it runs out of memory. The speedup grows with the size of the molecule. It is 1.0 to 1.7 on average below 1,200 basis functions and 2.0 to 3.9 above 2,000. Some small tasks run slower than with GPU4PySCF.

| GPU | Completed, GPU4PySCF | Completed, AdaQC | Mean speedup | Largest speedup |
|---|---|---|---|---|
| L4 (24 GB) | 120 / 164 | **164 / 164** | 1.29 | 11.1 |
| RTX 3090 (24 GB) | 131 / 164 | **164 / 164** | 1.43 | 11.3 |
| RTX 4090 (24 GB) | 138 / 164 | **164 / 164** | 1.44 | 11.2 |
| RTX 5090 (32 GB) | 139 / 164 | **164 / 164** | 1.28 | 12.2 |
| A100 (80 GB) | 147 / 164 | **164 / 164** | 1.68 | 18.9 |

*Completed tasks, and speedup of AdaQC over GPU4PySCF on the shared tasks (geometric mean). On the A100, part of the speedup probably comes from the cuTENSOR library, which only AdaQC used.*

![Runtime of GPU4PySCF and AdaQC on five GPUs](output/figures/runtime.png)

*(a) Total time of the 164 tasks, (b) time by number of basis functions, and (c) speedup of each shared task. Light blue is the time for tasks that GPU4PySCF does not complete, so the AdaQC total is higher on the L4 and RTX 3090.*

### Memory

AdaQC completes 82 to 90% of the tasks within a quarter of the GPU memory, compared with 59 to 71% for GPU4PySCF. GPU4PySCF runs out of memory on 7 to 33 tasks per GPU.

![Number of tasks by peak GPU memory](output/figures/memory.png)

*Number of tasks by peak GPU memory.*

### Energy use

AdaQC uses 35 to 50% less GPU energy on the shared tasks because it finishes sooner. The saving also grows with the size of the molecule.

![GPU energy of GPU4PySCF and AdaQC](output/figures/energy.png)

*(a) GPU energy of the 164 tasks and (b) energy of each shared task relative to GPU4PySCF. The AdaQC totals in (a) are higher because they include the tasks that GPU4PySCF does not complete.*

### Accuracy

The gain in speed does not reduce the accuracy. With the same exchange algorithm, total energies agree within 3.5 × 10⁻⁸ hartree. When AdaQC calculates the exchange exactly instead of fitting it, the total energy is lower by at most 6.5 × 10⁻⁶ hartree per atom. Forces agree within 2.0 × 10⁻⁵ hartree/bohr.

![Energy differences between AdaQC and GPU4PySCF](output/figures/accuracy.png)

*Total-energy differences between AdaQC and GPU4PySCF on the shared tasks. The upper group of points are the tasks with exact exchange.*

### Taxol

We calculated the energy and gradient of Taxol (113 atoms, 2,228 basis functions) with ωB97M-V/def2-TZVP. PySCF needs 308 minutes on 30 vCPUs, and GPU4PySCF needs 17.9 minutes on an RTX 4090. AdaQC needs 10.4 minutes on the same card and 2.2 minutes on an A100. It also uses 24% less GPU energy than GPU4PySCF on the RTX 4090.

![Time and energy of the Taxol calculation](output/figures/taxol.png)

*(a) Structure of Taxol, (b) total time, (c) SCF time per cycle, and (d) energy. Speedups in parentheses are over PySCF on the CPU, whose energy use is estimated.*

### Extreme tasks

We also calculated four molecules with 492 to 1,231 atoms (M06-2X/def2-SVP energies). GPU4PySCF runs out of memory on all of them. AdaQC completes all four on an A100, and all except ubiquitin on an RTX 4090. Ubiquitin takes 27 minutes on the A100.

![Time, memory, and energy for four large molecules](output/figures/large_molecules.png)

*(a) Time, (b) peak GPU memory, and (c) GPU energy. Hatched bars are runs that ran out of memory, and those without a number were not measured.*

## How it works

![Workflow of AdaQC](output/figures/workflow.png)

## Run our benchmark tasks

`tasks/` contains the 104 structures and the task list of our benchmark. Download this repository, open a terminal in its folder, and run the five small examples that are switched on:

```bash
adaqc run tasks/task.json
```

To run other tasks, set `run` to `true` in `tasks/task.json`. Our own results are in `output/benchmark/`.

## Citation

Please cite AdaQC as: *AdaQC*, version 1.0; 2026. https://github.com/guoqing-chem/adaqc, and/or Guoqing, Zhang. Adaptively Breaking the FP64 and Memory Walls for Quantum Chemistry on GPUs. *ChemRxiv* **2026**. https://doi.org/10.26434/chemrxiv.15014946/v1

When you use AdaQC, please also give sincere respect to the contributors of [PySCF](https://github.com/pyscf/pyscf), [GPU4PySCF](https://github.com/pyscf/gpu4pyscf), [JoltQC](https://github.com/ByteDance-Seed/joltqc) and the other projects it builds on by citing their work.

## License

AdaQC is free for academic and other noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Companies need a paid license for commercial use. To get one, contact the author, Guoqing Zhang, at [z.guoqing@outlook.com](mailto:z.guoqing@outlook.com).

Parts by others keep their own licenses, which are listed in [NOTICE](NOTICE). AdaQC includes a modified copy of [JoltQC](https://github.com/ByteDance-Seed/joltqc), which is distributed under the Apache License 2.0. The coordinates of ubiquitin are from Williams-Young et al., *Front. Chem.* 2020, 8, 581058 (CC BY 4.0).
