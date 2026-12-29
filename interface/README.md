# Gaussian External and ORCA ExtOpt with AdaQC

One local Python process owns the CUDA context. Each geometry goes through a small C client over a Linux abstract Unix socket. The service serializes requests and accepts only clients with the same user ID. Use one service per electronic model and keep it running across molecules.

## Start

Use an environment with AdaQC 1.0 and a working GPU. This adapter uses internal functions from the installed package and checks their bundled checksums. It requires little-endian Linux, a C11 compiler and Make. Activate the environment before launching the server. No separate precompilation step is required.

```bash
cd interface
python AdaQC_server.py
```

The service builds the clients when needed. Select a method, basis, optional dispersion and solvent. Enter accepts the bracketed default and `-1` exits. On the summary screen, enter `0` to start, `1` to change a setting or `2` to reselect the model. Wait for **Server ready**. Ctrl+C stops the server.

| Method | Input sequence in the gas phase with def2-TZVP |
|---|---|
| wB97X-D4 | 1, 2, 1, 0 |
| wB97M-V | 2, 2, 1, 0 |
| B3LYP | Press Enter at each prompt |
| B3LYP-D3(BJ) | 3, 2, 2, 1, 0 |

The dispersion choices depend on installed packages and available parameters. D4 and D3 require the optional components below. Use `0` at the method or basis prompt for PySCF names, including custom combinations such as `B88,LYP`. Only methods with the required derivative support can be used. Check basis availability for your elements as well as the water warm-up molecule.

Advanced settings let you edit one item at a time. The DFT grid choices are Standard (PySCF level 3), Fine (4) and Very fine (5). Use a finer grid to check sensitive gradients or frequencies. Raw levels remain available with `--grid`. HF skips the grid menu. Warm-up can include an OH radical or just the water gradient.

```bash
python AdaQC_server.py --defaults --xc pbe0 --basis def2-svp --grid 4
python AdaQC_server.py --defaults --xc b3lyp --disp d3bj --routing df
python AdaQC_server.py --help
```

## Run a job

For Gaussian 16, run the following commands from the interface directory. The blank line at the end of the geometry is required.

```bash
wrapper="$PWD/gau_adaqc_wrapper"
mkdir -p water-job
cd water-job
cat > water.gjf <<EOF
%NProcShared=1
%Mem=1GB
#p External='$wrapper' Opt=(NoMicro,CalcFC) Freq NoSymm

AdaQC water optimization and analytic frequencies

0 1
O  0.000000  0.000000  0.000000
H  0.758602  0.000000  0.504284
H -0.758602  0.000000  0.504284

EOF
g16 < water.gjf > water.log
```

For ORCA, copy [the ORCA 6 input](examples/water.inp) or [the ORCA 7 input](examples/water-orca7.inp) to a separate job directory and replace the wrapper path with the absolute path printed at startup. Run the host in a second terminal on the same machine and in the same network namespace. The clients do not require Python. For a separate service use `--name jobA` and set `ADAQC_INSTANCE=jobA` in the client environment.

The service receives coordinates, charge and multiplicity from the host. With identical atom order, charge and multiplicity, a maximum displacement of 0.5 bohr or less allows the last converged density to seed the new SCF. Use `--no-reuse` to disable this initial guess. Exact geometry matches can reuse the SCF and add missing derivatives. Use separate instances for different states with identical atom labels, charge and multiplicity.

### Wavefunction output

The default is `adaqc.mwfn` in the **client working directory**. Use one directory per job. Named instances such as `--name jobA` use the prefix `adaqc-jobA`. The server uses the verified client's Linux process ID to resolve its working directory via `/proc`. Disable export if the directory is inaccessible.

| Advanced settings → Wavefunction output | Command line | Contents |
|---|---|---|
| 1 | `--wavefunction mwfn` | Multiwfn text (default) |
| 2 | `--wavefunction bmwfn` | Multiwfn binary v1 |
| 3 | `--wavefunction chk` | PySCF HDF5 checkpoint, `.pyscf.chk` |
| 4 | `--wavefunction all` | All three |
| 5 | `--wavefunction off` | No orbital files |

Each successful evaluation stages all selected files and atomically replaces each filename. Warm-up and failed calculations leave existing files alone. The host may reject a trial step. Check that the last evaluated geometry is the one you want to analyze. File output never seeds the next SCF. The service uses the previous solution in memory.

Multiwfn files include the total energy and both occupied and virtual orbitals. They support real spherical bases through h shells. The PySCF checkpoint stores the SCF energy before the separate dispersion correction and can be loaded with `pyscf.scf.chkfile.load_scf("adaqc.pyscf.chk")`. Gaussian checkpoint files have a different format.

### Routes and derivatives

The default adaptive route uses AdaQC's GPU probe, available memory and molecular parameters. The first successful request for an atom sequence, charge and multiplicity fixes the exchange approximation for that key. The solver can move between in-memory and streaming DF while preserving that approximation. Persistent processes keep Ozaki emulation disabled.

For optimization followed by frequencies, request an initial Hessian (e.g. Gaussian CalcFC) or start with `--routing df`. The AdaQC 1.0 analytic Hessian needs in-memory DF. A Hessian request following direct exchange fails explicitly to avoid mixing approximations. Large Hessians may exceed available memory.

The service returns energies in hartree, gradients in hartree/bohr and Cartesian force constants in hartree/bohr². Gaussian receives the packed lower triangle and ORCA receives a full matrix. No finite-difference fallback is used. Gaussian dipole, polarizability and dipole derivative slots contain zeros. Do not use those slots to interpret IR or Raman intensities. External point charges, ghost atoms, periodic jobs and formatted checkpoint export are unsupported. For elements above Kr use a supported def2 or ma-def2 basis with a corresponding ECP.

## Optional dispersion

For D3 and native D4 energies and gradients, install the following in the AdaQC environment.

```bash
python -m pip install --no-deps pyscf-dispersion==1.7.0
```

For D4, use Python 3.11 or later with compatible CPU wheels (tested on 3.12). Install the following into an isolated directory under the active environment. Keep the directory off PYTHONPATH.

```bash
prefix=$(python -c 'import sys; print(sys.prefix)')
python -m pip install --only-binary=:all: --ignore-installed \
  --target "$prefix/opt/adaqc-d4" --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.9.1+cpu' 'tad-dftd4==0.8.0' 'numpy==1.26.4'
```

D3(BJ) and D3(0) use native analytic derivatives with ATM off. D4 uses BJ damping, EEQ and ATM. An isolated CPU worker differentiates the D4 energy twice on demand. The service checks its energy and gradient against the native library before combining the D4 Hessian with the electronic Hessian. The wB97X-D4 preset disables VV10 on the wB97X-V parent and applies the [D4 parameters](https://github.com/dftd4/dftd4/blob/main/assets/parameters.toml) for wb97x. The revised parameter set has a separate preset.

## Performance

The benchmark uses the Gaussian wrapper and includes default `.mwfn` output. Run `python benchmark_service.py --output timings.csv` on an otherwise idle GPU with a populated kernel cache. The script rotates the three modes across three repetitions and fails if CuPy reports new compilations. The output path must be unused.

| Median time for a complete sequence on one RTX 5080 | Fresh process per point | Resident with `--no-reuse` | Resident with reuse |
|---|---:|---:|---:|
| Water, 9 points | 12.229 s | 3.661 s | 3.425 s |
| Aspirin, 4 points | 21.365 s | 18.652 s | 12.876 s |

These short B3LYP/def2-TZVP gradient scans move the first H by 0.0005 bohr along y per step. The totals include launch and serial client calls. The fresh-process control skips dummy warm-up. Each resident process warms up once. Shutdown time is excluded. After the first point, reuse reduced median client latency by 14.5% for water and 45.7% for aspirin. Results depend on the displacement, solver route and hardware.

## Check

Run `make test` in this directory for CPU tests including real client processes. Optional dependency tests require their respective packages. For end-to-end validation, start a default server and run `python verify_cisplatin.py` in another terminal in the same environment. This compares 27 frequencies with the repository's RTX 5090 reference.
