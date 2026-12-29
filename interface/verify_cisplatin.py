"""End-to-end regression for a running server using its default method and basis."""
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from pyscf import gto
from pyscf.data.elements import charge
from pyscf.hessian import thermo

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "output/benchmark/RTX5090/this_work/hessians"
NAME = "tm_cisplatin_df_dft_b3lyp_def2_tzvp_hess.json"


def main():
    mol = gto.M(atom=str(HERE.parent / "tasks/tm_cisplatin.xyz"), basis="def2-tzvp",
                ecp={"Pt": "def2-tzvp"}, verbose=0)
    n = mol.natm
    d = 3 * n
    with TemporaryDirectory() as tmp:
        job, out = Path(tmp) / "job.in", Path(tmp) / "job.out"
        job.write_text(f"{n} 2 0 1\n" + "".join(
            f"{charge(mol.atom_symbol(i))} {x:.16e} {y:.16e} {z:.16e}\n"
            for i, (x, y, z) in enumerate(mol.atom_coords())))
        start = perf_counter()
        run([HERE / "gau_adaqc_wrapper", "R", job, out], cwd=tmp, check=True)
        print(f"End to end {perf_counter()-start:.3f} s")
        data = np.array(out.read_text().split(), dtype=float)
    assert data.size == 4 + d + 6 + 3*d + d*(d+1)//2 and np.isfinite(data).all()
    np.testing.assert_allclose(data[0], -1153.147646877137, atol=1e-8, rtol=0)
    matrix = np.zeros((d, d))
    i, j = np.tril_indices(d)
    matrix[i, j] = matrix[j, i] = data[-i.size:]
    hess = matrix.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    freq = thermo.harmonic_analysis(mol, hess)["freq_wavenumber"]
    signed = np.sort(np.where(abs(freq.imag) > 1e-6, -abs(freq.imag), freq.real))
    expected = np.array(json.loads((REF / NAME).read_text())["frequencies_cm1"])
    print(f"Modes {len(signed)}, max error {max(abs(signed-expected)):.6f} cm^-1")
    np.testing.assert_allclose(signed, expected, atol=1e-3, rtol=0)


if __name__ == "__main__":
    main()
