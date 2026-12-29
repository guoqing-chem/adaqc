"""CPU regression tests for the AdaQC 1.0 orbital export patch."""
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pyscf import gto, lib, scf

from adaqc import _launcher as launcher

sys.path.insert(0, str(launcher.ENGINE / "src"))
from baseline.task_records import save_wavefunction
from baseline.wavefunction import output_paths, write_wavefunctions
from harness.task_pack_runner import verify_module_checksums


def check_density(executable, path, mol, dm):
    """Use Multiwfn's point analysis to check actual orbitals and the AO permutation."""
    xyz = np.array([[0.2, -0.3, 0.4], [-1.1, 0.6, 0.82]])
    ao = mol.eval_gto("GTOval_sph", xyz)
    ref = np.einsum("pi,...ij,pj->...p", ao, dm, ao)
    inputs = "".join(",".join(map(str, r)) + "\n1\n" for r in xyz)
    executable = Path(executable).resolve()
    with TemporaryDirectory() as work:
        # Compare valence density only. Multiwfn otherwise adds an ECP core model.
        settings = executable.with_name("settings.ini").read_bytes()
        settings = re.sub(rb"(isupplyEDF=\s*)\d+", rb"\g<1>0", settings)
        (Path(work) / "settings.ini").write_bytes(settings)
        run = subprocess.run([executable, path.resolve(), "-nt", "1"], cwd=work, text=True,
                             input="1\n" + inputs + "q\nq\n", capture_output=True,
                             env=dict(os.environ, Multiwfnpath=str(executable.parent)),
                             check=True, timeout=30)
    def density(spin):
        values = re.findall(rf"Density of {spin} electrons:\s*([\d.Ee+-]+)", run.stdout)
        assert len(values) == len(xyz), run.stdout[-1000:]
        return np.array(values, dtype=float)
    actual = density("all") if ref.ndim == 1 else np.stack([density("Alpha"), density("Beta")])
    np.testing.assert_allclose(actual, ref, rtol=2e-8, atol=1e-10)
    return float(np.max(np.abs(actual - ref)))


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_roundtrip(self):
        verify_module_checksums(launcher.ENGINE)
        cases = [
            ("O 0 0 0; H 0 0 .96; H .93 0 -.24", 0, "cc-pvdz", {}),
            ("O 0 0 0; H 0 0 .97", 1, "def2-tzvp", {}),
            ("I 0 0 0; H 0 0 1.61", 0, "def2-tzvp", {"I": "def2-tzvp"}),
        ]
        paths = output_paths(self.root / "job.1", "all")
        with lib.with_omp_threads(1):
            for atom, spin, basis, ecp in cases:
                mol = gto.M(atom=atom, spin=spin, basis=basis, ecp=ecp, verbose=0)
                mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run()
                self.assertTrue(mf.converged)
                write_wavefunctions(mf, paths, mf.e_tot, mf.e_tot)
                text, binary, chk = paths
                self.assertIn("Index=         1\n", text.read_text())
                self.assertEqual(text.read_text().count("$Coeff"), mf.mo_occ.size)
                raw = binary.read_bytes()
                self.assertEqual(raw[:8], b"BMWFN001")
                offset, labels = 24, []
                while offset < len(raw):
                    labels.append(raw[offset:offset+16].strip())
                    offset += 24 + int.from_bytes(raw[offset+16:offset+24], "little")
                self.assertEqual(offset, len(raw))
                self.assertEqual(labels, [b"SYSTEM", b"ATOMS", b"BASIS", b"ORBITALS", b"END"])
                restored, data = scf.chkfile.load_scf(str(chk))
                self.assertEqual(restored.nelec, mol.nelec)
                np.testing.assert_array_equal(restored.atom_charges(), mol.atom_charges())
                self.assertEqual(data["e_tot"], mf.e_tot)
                for field in ("mo_coeff", "mo_occ", "mo_energy"):
                    np.testing.assert_array_equal(data[field], getattr(mf, field))
                if "MULTIWFN_EXE" in os.environ:
                    for path in paths[:2]:
                        error = check_density(os.environ["MULTIWFN_EXE"], path, mol, mf.make_rdm1())
                        print(atom.split(";")[0], path.suffix, "max density error", error)
            last = [p.read_bytes() for p in paths]
            with patch.object(scf.chkfile, "dump_scf", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_wavefunctions(mf, paths, mf.e_tot, mf.e_tot)
            self.assertEqual(last, [p.read_bytes() for p in paths])
            self.assertEqual(set(paths), set(self.root.iterdir()))

    def test_cache(self):
        t = launcher.check_task(dict(atom="He 0 0 0", task_id="a.1", wavefunction="mwfn"))
        def todo():
            return launcher.select([t], saved, "adaqc", False, self.root)[0]
        saved = {}
        self.assertTrue(todo())
        record = {"status": "CONVERGED"}
        saved[t["task_id"]] = dict(record=record, key=t["key"], **{"with": t["with"]})
        self.assertTrue(todo())
        record["wavefunction_files"] = ["wavefunctions/a.1.mwfn"]
        self.assertTrue(todo())
        file = self.root / record["wavefunction_files"][0]
        file.parent.mkdir()
        file.touch()
        self.assertTrue(todo())
        file.write_text("cached")
        self.assertFalse(todo())
        t["wavefunction"] = "all"
        self.assertTrue(todo())
        t["wavefunction"] = "off"
        self.assertFalse(todo())

    def test_failed_and_disabled_tasks(self):
        save_wavefunction(None, {"wavefunction": "mwfn"}, {"status": "SCF_NOT_CONVERGED"}, self.root)
        save_wavefunction(None, {"wavefunction": "off"}, {"status": "CONVERGED"}, self.root)
        self.assertFalse(list(self.root.iterdir()))
        with self.assertRaises(launcher.InputError):
            launcher.check_tasks([dict(atom="He 0 0 0", wavefunction="invalid")])


if __name__ == "__main__":
    unittest.main()
