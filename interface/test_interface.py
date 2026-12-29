"""CPU tests. Exercise the compiled clients with a deterministic local response."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from pyscf.lib import param

from AdaQC_server import advanced, menu, model_name, receive, respond, wavefunction_paths
from dispersion import Correction, D4_TABLE, choices
from engine import AdaEngine, Point, Settings, pack_hessian

HERE = Path(__file__).resolve().parent


class SolverTests(unittest.TestCase):
    def select(self, *inputs):
        with patch("builtins.input", side_effect=inputs), \
             redirect_stdout(StringIO()):
            return menu(Settings())

    def test_numeric_menu(self):
        self.assertEqual(self.select("", "", "", "", ""), Settings())
        c = self.select("x", "1", "50", "2", "1", "0")
        self.assertEqual((c.xc, c.basis, c.disp), ("wb97x-d4", "def2-tzvp", "none"))
        c = self.select("2", "1", "2", "3", "0")
        self.assertEqual((c.xc, c.basis, c.solvent, c.eps), ("wb97m-v", "def2-svp", "ief-pcm", 35.688))
        with patch("AdaQC_server.dispersion.choices", return_value=("none", "d3bj")):
            c = self.select("3", "2", "2", "1", "0")
        self.assertEqual((c.xc, c.disp, c.routing), ("b3lyp", "d3bj", "auto"))

    def test_custom_menu(self):
        c = self.select("0", "badxcname", "0", "B88,LYP", "0", "pc-1", "1", "0")
        self.assertEqual((c.xc, c.basis), ("b88,lyp", "pc-1"))
        c = self.select("0", "GGA_X_PBE,GGA_C_PBE", "12", "1", "0")
        self.assertEqual((c.xc, c.basis), ("gga_x_pbe,gga_c_pbe", "def2-tzvpd"))
        with self.assertRaises(ValueError):
            model_name("xc", "b3lyp-d4")
        with self.assertRaises(SystemExit):
            self.select("-1")

    def test_advanced_menu(self):
        cfg = self.select("2", "1", "1", "1", "2", "2", "1", "2", "4", "4",
                          "5", "1", "6", "2", "3", "3", "0", "0")
        self.assertEqual(cfg, Settings(xc="wb97m-v", basis="def2-svp", routing="df", grid=4,
                                       tol=1e-10, cycles=50, reuse=False, warmup="grad"))

    def test_grid_presets_change_only_the_grid(self):
        for index, level in enumerate((3, 4, 5), 1):
            output = StringIO()
            with patch("builtins.input", side_effect=["1", "0", str(index), "0"]), redirect_stdout(output):
                cfg = advanced(Settings())
            self.assertEqual(cfg, Settings(grid=level))
            self.assertIn("Enter one of the listed numbers.", output.getvalue())
            self.assertNotIn("level 0", output.getvalue())
            self.assertIn("Very fine", output.getvalue())
            self.assertTrue(output.getvalue().isascii())

    def test_hf_skips_grid(self):
        output = StringIO()
        with patch("builtins.input", return_value="0"), redirect_stdout(output):
            self.assertEqual(advanced(Settings(xc="hf")), Settings(xc="hf"))
        self.assertNotIn("grid", output.getvalue().lower())

    def test_wavefunction_options(self):
        for i, fmt in enumerate(("mwfn", "bmwfn", "chk", "all", "off"), 1):
            with patch("builtins.input", side_effect=["7", str(i), "0"]), redirect_stdout(StringIO()):
                self.assertEqual(advanced(Settings()), Settings(wavefunction=fmt))
        self.assertEqual(wavefunction_paths(-1, "default", "off"), [])
        self.assertEqual(wavefunction_paths(os.getpid(), "default", "mwfn"), [Path.cwd()/"adaqc.mwfn"])
        self.assertEqual(wavefunction_paths(os.getpid(), "job", "chk"), [Path.cwd()/"adaqc-job.pyscf.chk"])

    def test_wavefunction_roundtrip(self):
        from pyscf import gto, lib, scf
        from wavefunction import output_paths
        with tempfile.TemporaryDirectory() as td, lib.with_omp_threads(1):
            paths = output_paths(Path(td)/"adaqc", "all")
            text, binary, chk = paths
            for spin, atom in [(0, "H 0 0 0; H 0 0 0.74"), (1, "O 0 0 0; H 0 0 0.97")]:
                mol = gto.M(atom=atom, spin=spin, basis="def2-svp", verbose=0)
                mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run()
                self.assertTrue(mf.converged)
                point = Point((), mol.atom_coords(), mf, mf.e_tot)
                point.export(paths)
                saved_mol, data = scf.chkfile.load_scf(str(chk))
                self.assertEqual(saved_mol.nelec, mol.nelec)
                self.assertEqual(data["e_tot"], mf.e_tot)
                for key in ("mo_coeff", "mo_occ", "mo_energy"):
                    np.testing.assert_array_equal(data[key], getattr(mf, key))
                self.assertEqual(binary.read_bytes()[:8], b"BMWFN001")
                self.assertIn("Index=         1\n", text.read_text())
                self.assertEqual(text.read_text().count("$Coeff"), mf.mo_occ.size)
            last = [p.read_bytes() for p in paths]
            with patch.object(scf.chkfile, "dump_scf", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    point.export(paths)
            self.assertEqual([p.read_bytes() for p in paths], last)
            self.assertEqual(set(Path(td).iterdir()), set(paths))

    def test_dispersion(self):
        for name in ("wb97x-d4", "wb97m-v", "b97m-v", "wb97x-v"):
            self.assertEqual(choices(name), ("none",))
            with self.assertRaises(ValueError):
                Correction(Settings(xc=name, disp="d3bj"))
    @unittest.skipUnless(D4_TABLE.is_file(), "Requires the optional D4 worker")
    def test_d4_preset(self):
        c = Correction(Settings(xc="wb97x-d4"))
        self.assertTrue(c.disable_vv10)
        self.assertEqual(c.base, "wb97x-v")
        self.assertIsNone(c.worker)

    @unittest.skipUnless("d3bj" in choices("b3lyp"), "Requires pyscf-dispersion")
    def test_dispersion_derivatives(self):
        from pyscf import gto, lib
        mol = gto.M(atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11", unit="Bohr", verbose=0)
        with lib.with_omp_threads(1), redirect_stdout(StringIO()):
            for kind in ("d3bj", "d3zero") + (("d4",) if D4_TABLE.is_file() else ()):
                c = Correction(Settings(disp=kind))
                self.addCleanup(c.close)
                e, g, _ = c.compute(mol, 1)
                self.assertIsNone(c.worker)
                e2, g2, h = c.compute(mol, 2)
                self.assertAlmostEqual(e, e2, places=12)
                np.testing.assert_allclose(g, g2)
                self.assertEqual(pack_hessian(h, 3).size, 45)
                # Independent test of one Cartesian column. The service never differences gradients.
                delta = np.zeros((3, 3))
                delta[1, 1] = 1e-4
                gs = [c.compute(mol.set_geom_(mol.atom_coords()+s*delta, unit="Bohr", inplace=False),
                                1)[1] for s in (1, -1)]
                np.testing.assert_allclose((gs[0]-gs[1])/2e-4, h[:,1,:,1], atol=2e-8, rtol=1e-4)

    def test_no_change_of_exchange_for_hessian(self):
        engine = AdaEngine.__new__(AdaEngine)
        engine.cfg = Settings()
        engine.point = None
        engine.bound = {((1,1),0,1): ("RIJ_DIRECT_K", "jkfit")}
        with self.assertRaisesRegex(ValueError, "routing df"):
            engine.evaluate((1,1), 0, 1, [[0,0,0], [0,0,1.4]], 2)

    def test_real_router_with_memory_limits(self):
        from adaqc._launcher import ENGINE
        from pyscf import gto
        with patch.object(sys, "path", [str(ENGINE / "src"), *sys.path]):
            import routing
            from solver.hardware_probe import _mock_profile
        mol = gto.M(atom=str(HERE.parent / "tasks/scale_water_032.xyz"), basis="def2-tzvp", verbose=0)
        task = dict(method="df-dft", basis="def2-tzvp", xc="b3lyp", spin=0, charge=0, grids_level=3,
                    solvent="none", nao=mol.nao, natoms=mol.natm, max_l=3, hessian=False, grad=True)
        with redirect_stdout(StringIO()):
            low = _mock_profile(free_vram_gb=14.5)
            high = _mock_profile(free_vram_gb=37, total_vram_gb=40)
            self.assertEqual(routing.choose(mol, task, low, None).mode, "RIJ_MIXEDK_GRAD")
            self.assertEqual(routing.choose(mol, task, high, None).mode, "IN_MEMORY_DF_GRAD")
            self.assertTrue(routing.choose(mol, task, low, ("RI_K", "")).streaming)
            task.update(hessian=True, grad=False)
            self.assertEqual(routing.choose(mol, task, low, None).mode, "IN_MEMORY_DF_HESS")

    def test_order_and_symmetry(self):
        h = np.empty((2, 2, 3, 3))
        expected = []
        for i in range(6):
            for j in range(i+1):
                h[i//3,j//3,i%3,j%3] = h[j//3,i//3,j%3,i%3] = 10*i+j
                expected.append(10*i+j)
        np.testing.assert_array_equal(pack_hessian(h, 2), expected)
        h[1,0,0,1] += 1
        with self.assertRaises(ValueError):
            pack_hessian(h, 2)
        with self.assertRaises(ValueError):
            pack_hessian(np.full_like(h, np.nan), 2)

    def test_reuse_scope_and_derivative_upgrade(self):
        engine = AdaEngine.__new__(AdaEngine)
        engine.cfg = Settings(routing="df")
        engine.correction = Correction(engine.cfg)
        engine.point = None
        engine.cp = Mock()
        engine.solver = Mock()
        engine.solver._to_numpy_fp64.side_effect = np.asarray
        mf = Mock()
        mf.make_rdm1.return_value = np.eye(2)
        mf.nuc_grad_method.return_value.kernel.return_value = np.ones((2,3))
        mf.Hessian.return_value.kernel.return_value = np.zeros((2,2,3,3))
        engine._scf = Mock(side_effect=lambda key, xyz, dm, order: (Point(key, xyz.copy(), mf, -1.), 5))

        def run(x, q=0, mult=1, order=0):
            with redirect_stdout(StringIO()):
                engine.evaluate((1,1), q, mult, [[0,0,0],[0,0,x]], order)

        run(1.4)
        run(1.4, order=1)
        run(1.4, order=2)
        run(1.4, order=2)
        self.assertEqual(engine._scf.call_count, 1)
        mf.Hessian.return_value.kernel.assert_called_once_with()
        mf.nuc_grad_method.return_value.kernel.assert_called_once_with()
        run(1.401)
        np.testing.assert_array_equal(engine._scf.call_args.args[2], np.eye(2))
        run(1.401, 1, 2)
        self.assertIsNone(engine._scf.call_args.args[2])
        run(2.5, 1, 2)
        self.assertIsNone(engine._scf.call_args.args[2])
        with self.assertRaises(ValueError):
            run(1.4, 0, 2)


class ClientTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.server = socket.socket(socket.AF_UNIX)
        self.addCleanup(self.server.close)
        self.server.settimeout(4)
        self.name = f"test-{os.getpid()}"
        self.server.bind(f"\0adaqc-{os.getuid()}-{self.name}")
        self.server.listen()
        self.h = np.arange(21, dtype=float) + 0.125
        self.g = np.array([[0.,1.,2.],[-3.,-4.,-5.]])

    def request(self, command, level):
        proc = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=dict(os.environ, ADAQC_INSTANCE=self.name))
        try:
            with self.server.accept()[0] as sock:
                sock.settimeout(4)
                z, q, m, coords, order = receive(sock)
                self.assertEqual(wavefunction_paths(proc.pid, "default", "mwfn"), [self.root/"adaqc.mwfn"])
                self.assertEqual((z, q, m, order), ((1, 8), -1, 1, level))
                respond(sock, (-75., self.g if order else None, self.h if order==2 else None))
            _, err = proc.communicate(timeout=4)
            self.assertEqual(proc.returncode, 0, err)
            return coords
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

    def test_gaussian(self):
        for level in range(3):
            (self.root/"in").write_text(f"2 {level} -1 1\n1 0 0 0 0\n8 0 0 1.234567891234D+00 0\n")
            xyz = self.request([HERE/"gau_adaqc_wrapper","R","in","out","msg","fchk","matel"], level)
            self.assertEqual(xyz[1,2], 1.234567891234)
            expected = [-75., 0., 0., 0.]
            if level:
                expected.extend(self.g.ravel())
            if level==2:
                expected.extend([0.] * (6 + 18))
                expected.extend(self.h)
            np.testing.assert_array_equal(np.fromstring((self.root/"out").read_text(), sep=" "), expected)

    def test_orca(self):
        (self.root/"mol.xyz").write_text("2\ntest\nH 0 0 0\nO 0 0 1.0\n")
        for flags, level in [("0\n",0), ("1\n",1), ("1\n # empty charge file\n1 # Hessian\n",2)]:
            (self.root/"input").write_text("mol.xyz # path\n-1\n1\n1\n"+flags)
            xyz = self.request([HERE/"orca_adaqc_wrapper","input"], level)
            self.assertAlmostEqual(xyz[1,2], 1/param.BOHR, places=14)
            rows = (self.root/"mol.engrad").read_text().splitlines()
            numbers = [float(v) for v in rows if v and not v.startswith("#")]
            np.testing.assert_array_equal(numbers, [2., -75.]+(list(self.g.ravel()) if level else []))
        lines = iter((self.root/"mol.hess").read_text().split("$hessian\n")[1].splitlines())
        self.assertEqual(next(lines), "6")
        h = np.empty((6,6))
        for _ in range(2):
            cols = list(map(int, next(lines).split()))
            for row in range(6):
                r, *values = next(lines).split()
                self.assertEqual(row, int(r))
                h[row, cols] = values
        np.testing.assert_array_equal(h, h.T)
        np.testing.assert_array_equal(h[np.tril_indices(6)], self.h)

    def test_bad_order(self):
        (self.root/"bad").write_text("2 3 -1 1\n")
        p = subprocess.run([HERE/"gau_adaqc_wrapper","R","bad","out"],
                           cwd=self.root, capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.root/"out").exists())


if __name__ == "__main__":
    unittest.main()
