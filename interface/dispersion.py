"""Position-dependent dispersion separate from the GPU SCF and its electronic derivatives."""
import atexit
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

# D4 4.x wb97x and wb97m refer to the respective -V parents without VV10.
# Pin explicit damping coefficients because tad-dftd4's bundled table predates the rename.
PRESETS = {"wb97x-d4": ("wb97x-v", "wb97x"), "wb97m-d4": ("wb97m-v", "wb97m"),
           "b97m-d4": ("b97m-v", "b97m"), "wb97x-d4-rev": ("wb97x-v", "wb97x-rev")}
D4_ROOT = Path(sys.prefix) / "opt/adaqc-d4"
D4_TABLE = D4_ROOT / "tad_dftd4/damping/parameters/d4.toml"
D4_NAMES = {"bp86":"bp", "cam-b3lyp":"camb3lyp", "m06-l":"m06l"}
D4_SUPPORTED = {"b3lyp","pbe0","pbe","blyp","bp86","tpss","tpssh","scan","r2scan",
                "revtpss","revpbe","cam-b3lyp","m06-l","hf"}


@lru_cache(maxsize=128)
def choices(xc):
    # Damping parameters are fitted to a particular electronic functional. Never guess
    # parameters for an arbitrary LibXC mixture or add dispersion on top of VV10.
    if xc in PRESETS or xc.endswith("-v") or xc == "wb97x":
        return ("none",)
    from pyscf import gto
    from pyscf.dft import libxc
    if libxc.is_nlc(xc) or any(ch in xc for ch in ",*+"):
        return ("none",)
    versions = ["none"]
    try:
        from pyscf.dispersion import dftd3
    except ImportError:
        return ("none",)
    probe = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
    for kind in ("d3bj", "d3zero"):
        try:
            dftd3.DFTD3Dispersion(probe, xc=xc, version=kind, atm=False)
        except RuntimeError:
            continue
        versions.append(kind)
    if xc in D4_SUPPORTED and D4_TABLE.is_file():
        versions.append("d4")
    return tuple(versions)


@lru_cache
def d4_params(name):
    import tomllib
    if name == "wb97x":
        return dict(s8=0.5093, a1=0.0662, a2=5.4487)
    with D4_TABLE.open("rb") as fp:
        section = tomllib.load(fp)["parameter"][name]["d4"]["bj-eeq-atm"]
    return {k: float(v) for k,v in section.items() if k in ("s6","s8","s9","a1","a2","alp")}


class Correction:
    def __init__(self, cfg):
        if cfg.disp != "none" and cfg.disp not in choices(cfg.xc):
            raise ValueError(f"Unsupported or duplicate dispersion for {cfg.xc}: {cfg.disp}")
        self.base, self.name = PRESETS.get(cfg.xc, (cfg.xc, D4_NAMES.get(cfg.xc, cfg.xc)))
        self.kind = "d4" if cfg.xc in PRESETS else cfg.disp
        if self.kind == "d4" and not D4_TABLE.is_file():
            raise RuntimeError("Missing D4 dependencies. See interface/README.md or select a method without D4.")
        self.disable_vv10 = cfg.xc in PRESETS
        self.worker = None
        self.params = d4_params(self.name) if self.kind == "d4" else None

    def close(self):
        if self.worker:
            self.worker.stdin.close()
            self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

    def _autodiff(self, mol):
        from pyscf import gto
        if self.worker is None:
            script = Path(__file__).with_name("d4_derivatives.py")
            # Before Python 3.14, -S can change sys.prefix inside a virtual environment.
            self.worker = subprocess.Popen([sys.executable, "-IBS", script, D4_ROOT], text=True,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            atexit.register(self.close)
        z = [int(gto.charge(mol.atom_symbol(i))) for i in range(mol.natm)]
        payload = [z, mol.atom_coords().tolist(), int(mol.charge), self.params]
        print(json.dumps(payload, allow_nan=False), file=self.worker.stdin, flush=True)
        line = self.worker.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError("D4 autodiff worker exited before sending a Hessian")
        answer = json.loads(line)
        if isinstance(answer, dict):
            raise RuntimeError(answer["error"])
        return answer

    def compute(self, mol, order):
        start = perf_counter()
        from pyscf.dispersion import dftd3, dftd4
        if self.kind == "d4":
            model = dftd4.DFTD4Dispersion(mol, xc="hf", atm=True)
            model.set_param(**self.params)
        else:
            model = dftd3.DFTD3Dispersion(mol, xc=self.base, version=self.kind, atm=False)
        result = model.get_dispersion(grad=order >= 1)
        energy = float(result["energy"])
        grad = result.get("gradient")
        hess = None
        if order == 2:
            if self.kind == "d4":
                e, g, hess = self._autodiff(mol)
                if abs(energy-e) > 1e-7 or not np.allclose(g, grad, atol=2e-7, rtol=1e-5):
                    raise ValueError("D4 autodiff and native D4 disagree. Refusing inconsistent Hessian.")
            else:
                hess = model.get_hessian()["hessian"]
            hess = np.asarray(hess).reshape(mol.natm,3,mol.natm,3).transpose(0,2,1,3)
        if not all(np.isfinite(x).all() for x in (energy,grad,hess) if x is not None):
            raise ValueError("Non-finite dispersion response")
        print(f"{self.kind} Edisp={energy:.12f} Eh  {perf_counter()-start:.4f} s", flush=True)
        return energy, grad, hess
