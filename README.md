# AdaQC: Hardware-adaptive quantum chemistry on GPUs

> **Status:** this repository is being prepared for its first release (1.0). `run.sh` has been tested on a simulated computer, but not yet on a GPU.

AdaQC runs DFT, DF-MP2, and double-hybrid calculations on a single NVIDIA GPU. It is built on [PySCF](https://github.com/pyscf/pyscf) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf). It measures the speed and free memory of your GPU, then chooses the precision, exchange algorithm, and memory use for each task. Your functional and basis set are never changed.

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

### Large molecules

We also calculated four molecules with 492 to 1,231 atoms (M06-2X/def2-SVP energies). GPU4PySCF runs out of memory on all of them. AdaQC completes all four on an A100, and all except ubiquitin on an RTX 4090.

![Time, memory, and energy for four large molecules](figures/large_molecules.png)

*(a) Time, (b) peak GPU memory, and (c) GPU energy. "This work" is AdaQC. Hatched bars are runs that ran out of memory, and those without a number were not measured.*

All results are in `output/benchmark/`. See the [notes on the benchmark](GUIDE.md#benchmark-notes) before you compare numbers.

## How it works

![Workflow of AdaQC](figures/workflow.png)

## Quick start

You need Linux, Python 3.10 or newer, and an NVIDIA GPU (Ampere or newer) with at least 12 GB of memory. See the [full requirements](GUIDE.md#requirements).

```bash
bash run.sh
```

The first run downloads about 2 GB of software, compiles the GPU kernels, and calculates a few small examples. Results are written to `output/results/`.

## Your own molecules

1. Put an `.xyz` file in `tasks/`.
2. Add a line to the `tasks` list in `tasks/task.json`:

   ```json
   {"run": true, "xyz": "my_molecule.xyz", "method": "df-dft", "xc": "b3lyp", "basis": "def2-tzvp"}
   ```

3. Run `bash run.sh` again. Finished tasks are skipped.

For reaction energies, give all species the same `group` name, so that they use the same exchange algorithm. The [guide](GUIDE.md) explains all settings, options, and output files.

## Citation

The article is in preparation. The reference will be added here when it is available.

## License

AdaQC is free for academic and other noncommercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE). Companies need a paid license for commercial use. To get one, contact the author, Guoqing Zhang, at [z.guoqing@outlook.com](mailto:z.guoqing@outlook.com).

Parts by others keep their own licenses, which are listed in [NOTICE](NOTICE). The algorithm package includes a modified copy of [JoltQC](https://github.com/ByteDance-Seed/joltqc), which is distributed under the Apache License 2.0. The coordinates of ubiquitin are from Williams-Young et al., *Front. Chem.* 2020, 8, 581058 (CC BY 4.0).
