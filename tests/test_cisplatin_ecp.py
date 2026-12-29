"""Check AdaQC input preparation with real PySCF. Run from the repository root."""
from pathlib import Path
import unittest
from unittest.mock import patch

from pyscf import gto

from adaqc.engine.src.harness.task_pack_runner import _autocomplete_task_metadata


class TestDef2Ecp(unittest.TestCase):
    def check_input(self, name, **settings):
        task = {"task_id": name, "xyz": name + ".xyz", "basis": "def2-tzvp", **settings}
        # Observe the molecule built during preflight, including the actual ECP.
        build = gto.M
        molecules = []

        def capture(**kwargs):
            mol = build(**kwargs)
            molecules.append(mol)
            return mol

        with patch.object(gto, "M", side_effect=capture):
            metadata = _autocomplete_task_metadata(task, Path("tasks").resolve())
        return metadata, molecules[0]

    def test_cisplatin(self):
        for settings in ({"grad": True}, {"hessian": True}, {"ecp": "def2-ecp"}):
            with self.subTest(settings=settings):
                metadata, mol = self.check_input("tm_cisplatin", **settings)
                self.assertEqual(metadata["ecp"], "def2-ecp")
                self.assertEqual(metadata["nao"], 212)
                self.assertEqual(mol.ecp, {"Pt": "def2-tzvp"})
                self.assertEqual(mol.nelectron, 72)

    def test_aspirin(self):
        metadata, mol = self.check_input("aspirin", grad=True)
        self.assertEqual(metadata["ecp"], "")
        self.assertEqual(metadata["nao"], 451)
        self.assertFalse(mol.ecp)


if __name__ == "__main__":
    unittest.main()
