# AdaQC: Hardware-adaptive quantum chemistry on GPUs

AdaQC runs DFT, DF-MP2, and double-hybrid calculations on NVIDIA GPUs. It is built on [PySCF](https://github.com/pyscf/pyscf) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). It measures the speed and free memory of your GPU, then chooses the precision, exchange algorithm, and memory use for each task. Your functional and basis set are never changed.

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

The [guide](GUIDE.md) explains notebooks, settings, results, and errors.

## Benchmark results

We compared AdaQC with unmodified GPU4PySCF on 164 tasks and five GPUs, and then on larger molecules. In short:

- **Completion:** AdaQC completes all 164 tasks on every GPU. GPU4PySCF completes 120 to 147.
- **Speed:** on the tasks that both programs complete, GPU4PySCF takes 1.6 to 2.8 times as long in total. The largest speedup of a single task is 18.9.
- **Memory:** AdaQC never runs out of memory in the benchmark, so a 24 GB card is enough for all 164 tasks.
- **Energy use:** AdaQC uses 35 to 50% less GPU energy on the tasks that both programs complete.
- **Accuracy:** with the same exchange algorithm, total energies agree within 3.5 × 10⁻⁸ hartree.
- **Large molecules:** AdaQC calculates ubiquitin, with 1,231 atoms, on one A100.

In the figures, "This work" is AdaQC, and "shared tasks" are the tasks that both programs complete. All results are in `output/benchmark/`. See the [notes on the benchmark](GUIDE.md#benchmark-notes) before you compare numbers.

### Completion

GPU4PySCF leaves 17 to 44 tasks unfinished on each GPU, mostly because it runs out of memory. AdaQC completes every one of them.

| GPU | Completed, GPU4PySCF | Out of memory | Time limit | SCF not converged | Completed, AdaQC |
|---|---|---|---|---|---|
| L4 (24 GB) | 120 / 164 | 33 | 7 | 4 | **164 / 164** |
| RTX 3090 (24 GB) | 131 / 164 | 21 | 9 | 3 | **164 / 164** |
| RTX 4090 (24 GB) | 138 / 164 | 10 | 10 | 6 | **164 / 164** |
| RTX 5090 (32 GB) | 139 / 164 | 13 | 6 | 6 | **164 / 164** |
| A100 (80 GB) | 147 / 164 | 7 | 2 | 8 | **164 / 164** |

*Tasks completed on each GPU. The three columns in the middle are the reasons why GPU4PySCF failed. Out of memory includes seven runs that are listed as `error` in the result files.*

### Time

The speedup grows with the size of the molecule. It is 1.0 to 1.7 on average below 1,200 basis functions and 2.0 to 3.9 above 2,000. Some small tasks run slower than with GPU4PySCF.

| GPU | Mean speedup | Largest speedup |
|---|---|---|
| L4 | 1.29 | 11.1 |
| RTX 3090 | 1.43 | 11.3 |
| RTX 4090 | 1.44 | 11.2 |
| RTX 5090 | 1.28 | 12.2 |
| A100 | 1.68 | 18.9 |

*Speedup of AdaQC over GPU4PySCF on the shared tasks (geometric mean). On the A100, part of it probably comes from the cuTENSOR library, which only AdaQC used.*

![Runtime of GPU4PySCF and AdaQC on five GPUs](figures/runtime.png)

*(a) Total time of the 164 tasks, (b) time by number of basis functions, and (c) speedup of each shared task. Light blue is the time for tasks that GPU4PySCF does not complete, so the AdaQC total is higher on the L4 and RTX 3090.*

### Origin of the speedup

Three changes make AdaQC faster. Most of the gain on the L4 and RTX cards comes from not storing the large three-index tensor, which makes extended molecules 6.4 to 7.6 times faster on average. Mixed-precision integrals make hybrid functionals without density fitting 2.7 to 3.2 times faster on these cards. FP64 emulation raises the speed of the MP2 step above the native FP64 peak of these cards.

![Sources of the speedup on five GPUs](figures/speedup_origin.png)

*Effect of (a) avoiding the stored tensor, (b) mixed-precision integrals, and (c) FP64 emulation. Compact molecules gain nothing from (a), and the A100 gains nothing from (b) because its FP64 units are fast.*

### Memory

AdaQC completes 82 to 90% of the tasks within a quarter of the GPU memory, compared with 59 to 71% for GPU4PySCF. GPU4PySCF runs out of memory on 7 to 33 tasks per GPU.

![Number of tasks by peak GPU memory](figures/memory.png)

*Number of tasks by peak GPU memory.*

### Energy use

AdaQC uses 35 to 50% less GPU energy on the shared tasks because it finishes sooner. The saving also grows with the size of the molecule.

![GPU energy of GPU4PySCF and AdaQC](figures/energy.png)

*(a) GPU energy of the 164 tasks and (b) energy of each shared task relative to GPU4PySCF. The AdaQC totals in (a) are higher because they include the tasks that GPU4PySCF does not complete.*

### Accuracy

The gain in speed does not reduce the accuracy. With the same exchange algorithm, total energies agree within 3.5 × 10⁻⁸ hartree. When AdaQC calculates the exchange exactly instead of fitting it, the total energy is lower by at most 6.5 × 10⁻⁶ hartree per atom. Forces agree within 2.0 × 10⁻⁵ hartree/bohr.

![Energy differences between AdaQC and GPU4PySCF](figures/accuracy.png)

*Total-energy differences between AdaQC and GPU4PySCF on the shared tasks. The upper group of points are the tasks with exact exchange.*

These differences largely cancel in reaction energies. The 21 reactions that GPU4PySCF completes on at least one GPU agree within 0.023 kcal/mol. The other six are completed only by AdaQC.

| Reaction | GPU4PySCF (kcal/mol) | AdaQC (kcal/mol) | GPUs on which GPU4PySCF completes it |
|---|---|---|---|
| CH₃NC → CH₃CN Barrier (r²SCAN) | 42.82 | 42.82 | 5 of 5 |
| Diels–Alder Barrier (B3LYP) | 51.04 | 51.04 | 5 of 5 |
| HCN → HNC Barrier (ωB97M-V) | 42.38 | 42.38 | 5 of 5 |
| Malonaldehyde H-Transfer Barrier (PBE0) | −1.46 | −1.46 | 5 of 5 |
| SN2 CN⁻ + CH₃Cl Barrier (ωB97M-V) | −0.50 | −0.50 | 5 of 5 |
| Alanine Dipeptide C7eq → αR Conformer (B2PLYP) | −1.60 | −1.60 | 5 of 5 |
| Benzoic Acid Deprotonation (ωB97M-V) | 345.67 | 345.67 | 5 of 5 |
| CH₃NC → CH₃CN Isomerization (r²SCAN) | −24.71 | −24.71 | 5 of 5 |
| HCN → HNC Isomerization (ωB97M-V) | 12.27 | 12.27 | 5 of 5 |
| Diels–Alder Reaction Energy (B3LYP) | −34.79 | −34.79 | 5 of 5 |
| Transplatin → Cisplatin Isomerization (B3LYP) | 17.86 | 17.86 | 5 of 5 |
| 18-Crown-6 + K⁺ Binding (ωB97M-V) | −96.74 | −96.74 | 5 of 5 |
| Coronene@C₆₀ Complexation (ωB97M-V) | −17.23 | −17.22 | 4 of 5 |
| Coronene Dimer Binding (B3LYP) | 10.43 | 10.45 | 5 of 5 |
| Coronene Dimer π–π Binding (ωB97M-V) | −22.48 | −22.46 | 5 of 5 |
| \[10]CPP@C₆₀ Saturn Binding (ωB97M-V) | not completed | −44.87 | 0 of 5 |
| Adenine–Thymine WC Binding (ωB97M-V) | −16.43 | −16.43 | 5 of 5 |
| 18-Crown-6 / K⁺(H₂O)₄ Exchange (ωB97M-V) | −35.29 | −35.29 | 5 of 5 |
| \[Fe(H₂O)₆]²⁺ HS–LS Spin Gap (ωB97M-V) | −64.86 | −64.86 | 5 of 5 |
| P450 Cpd I Quartet–Doublet Gap (B3LYP) | not completed | 0.75 | 0 of 5 |
| \[Ru(bpy)₃]²⁺ S₀–T₁ Gap (B3LYP) | not completed | 10.97 | 0 of 5 |
| \[Fe₄S₄(SCH₃)₄]²⁻/³⁻ Redox EA (PBE0) | not completed | 80.79 | 0 of 5 |
| Lopinavir Vertical IP (B3LYP/def2-TZVPP) | 174.17 | 174.17 | 3 of 5 |
| PolyAla-16 Vertical IP (B3LYP/def2-TZVPP) | not completed | 177.58 | 0 of 5 |
| PolyAla-24 Vertical IP (B3LYP/def2-TZVP) | not completed | 172.86 | 0 of 5 |
| Valsartan Solvation (IEF-PCM, ωB97M-V) | −22.79 | −22.79 | 5 of 5 |
| Valsartan Solvation (SMD, ωB97M-V) | −22.44 | −22.44 | 4 of 5 |

*The 27 reaction energies on the RTX 4090. AdaQC completes all of them on all five GPUs.*

### Taxol

We calculated the energy and gradient of Taxol (113 atoms, 2,228 basis functions) with ωB97M-V/def2-TZVP. PySCF needs 308 minutes on 30 vCPUs, and GPU4PySCF needs 17.9 minutes on an RTX 4090. AdaQC needs 10.4 minutes on the same card and 2.2 minutes on an A100. It also uses 24% less GPU energy than GPU4PySCF on the RTX 4090.

![Time and energy of the Taxol calculation](figures/taxol.png)

*(a) Structure of Taxol, (b) total time, (c) SCF time per cycle, and (d) energy. Speedups in parentheses are over PySCF on the CPU, whose energy use is estimated.*

### Extreme tasks

We also calculated four molecules with 492 to 1,231 atoms (M06-2X/def2-SVP energies). GPU4PySCF runs out of memory on all of them. AdaQC completes all four on an A100, and all except ubiquitin on an RTX 4090. Ubiquitin takes 27 minutes on the A100.

![Time, memory, and energy for four large molecules](figures/large_molecules.png)

*(a) Time, (b) peak GPU memory, and (c) GPU energy. Hatched bars are runs that ran out of memory, and those without a number were not measured.*

## How it works

![Workflow of AdaQC](figures/workflow.png)

## Run our benchmark tasks

`tasks/` contains the 104 structures and the task list of our benchmark. Download this repository, open a terminal in its folder, and run the five small examples that are switched on:

```bash
adaqc run tasks/task.json
```

To run other tasks, set `run` to `true` in `tasks/task.json`. Our own results are in `output/benchmark/`.

## Citation

The article is in preparation. The reference will be added here when it is available.

## License

AdaQC is free for academic and other noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Companies need a paid license for commercial use. To get one, contact the author, Guoqing Zhang, at [z.guoqing@outlook.com](mailto:z.guoqing@outlook.com).

Parts by others keep their own licenses, which are listed in [NOTICE](NOTICE). AdaQC includes a modified copy of [JoltQC](https://github.com/ByteDance-Seed/joltqc), which is distributed under the Apache License 2.0. The coordinates of ubiquitin are from Williams-Young et al., *Front. Chem.* 2020, 8, 581058 (CC BY 4.0).
