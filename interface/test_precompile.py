"""CPU checks for the standalone precompiler against the installed AdaQC 1.0 probes."""
from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import numpy as np
from adaqc._launcher import ENGINE

from precompile import check_result, prepare_probe

with patch.object(sys, "path", [str(ENGINE / "src"), *sys.path]):
    from harness.warmup_jit_cache import CLUSTER_FERUPTCOSH2, build_synthetic_warmup_suite
    from solver.input_physics_gate import evaluate_geometry


class PrecompileTests(unittest.TestCase):
    def test_geometry_and_basis_coverage(self):
        changed = []
        for probe in build_synthetic_warmup_suite():
            with redirect_stdout(StringIO()):
                adjusted = prepare_probe(probe, CLUSTER_FERUPTCOSH2)
            if adjusted.atom_spec != probe.atom_spec:
                changed.append(probe.probe_id.split("_")[0])
            self.assertEqual(adjusted.basis, probe.basis)
            self.assertFalse(adjusted.enable_ozaki_ii)
            rows = [line.split() for line in adjusted.atom_spec.split(";")]
            atoms = [row[0] for row in rows]
            self.assertEqual(atoms, [line.split()[0] for line in probe.atom_spec.split(";")])
            xyz = np.array([row[1:] for row in rows], dtype=float)
            report = evaluate_geometry(atoms, xyz, probe.charge, probe.spin)
            self.assertFalse(report.blocking, probe.probe_id)
        self.assertEqual(changed, ["w08", "w09", "w10", "w11", "w12"])

    def test_probe_convergence_requirements(self):
        for probe in build_synthetic_warmup_suite():
            self.assertEqual(check_result(probe, {"status": "CONVERGED"}), "CONVERGED")
            short = {"status": "SCF_NOT_CONVERGED"}
            if probe.require_converged:
                with self.assertRaises(RuntimeError):
                    check_result(probe, short)
            else:
                self.assertEqual(check_result(probe, short), "SCF_NOT_CONVERGED")
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                check_result(probe, {"status": "ERROR", "error_msg": "probe failed"})


if __name__ == "__main__":
    unittest.main()
