"""Export molecular SCF orbitals to Multiwfn text, BMWFN001 or PySCF HDF5."""
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile

import numpy as np

SUFFIXES = {"mwfn": ".mwfn", "bmwfn": ".bmwfn", "chk": ".pyscf.chk"}
FORMATS = (*SUFFIXES, "all", "off")


def output_paths(base, fmt):
    if fmt == "off":
        return []
    # Append the extension. Task IDs can contain dots.
    return [Path(str(base) + SUFFIXES[k]) for k in (SUFFIXES if fmt == "all" else (fmt,))]


def _host(value):
    if isinstance(value, (list, tuple)):
        return np.stack([_host(x) for x in value])
    return np.asarray(value.get() if hasattr(value, "get") else value)


class _Multiwfn:
    """Real spherical AOs, one record per contracted shell, all SCF orbitals."""

    def __init__(self, mol, energy, coeff, ene, occ):
        from pyscf import gto

        if mol.cart:
            raise ValueError("Cartesian basis requires --wavefunction chk")
        self.energy, self.charge = energy, mol.charge
        self.na, self.nb = mol.nelec
        self.names = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        self.numbers = [gto.charge(s) for s in self.names]
        self.charges = mol.atom_charges()  # effective charge when an ECP is present
        self.coords = mol.atom_coords() * 0.529177210903  # Multiwfn b2a, angstrom
        self.nao, self.nind = coeff.shape[-2:]
        self.kind = 1 if coeff.ndim == 3 else (2 if mol.spin else 0)
        self.shells, self.centers, self.degrees = [], [], []
        self.exps, self.weights, order = [], [], []
        self.nprim = 0
        for i in range(mol.nbas):
            l = mol.bas_angular(i)
            if l > 5:
                raise ValueError("Multiwfn supports shells through h. Use --wavefunction chk.")
            exps = mol.bas_exp(i)
            for col in mol.bas_ctr_coeff(i).T:
                self.shells.append(-l if l >= 2 else l)
                self.centers.append(mol.bas_atom(i) + 1)
                self.degrees.append(len(exps))
                self.exps.extend(exps)
                self.weights.extend(col)
                # Multiwfn expands spherical shells to Cartesian primitives on input.
                self.nprim += len(exps) * ((l+1)*(l+2)//2)
                start = len(order)
                if l < 2:
                    order.extend(range(start, start+2*l+1))
                else:
                    # PySCF -l,...,+l to Multiwfn 0,+1,-1,...,+l,-l.
                    order.append(start+l)
                    for m in range(1, l+1):
                        order.extend((start+l+m, start+l-m))
        if len(order) != self.nao:
            raise ValueError("AO count does not match the molecular basis")
        self.types = np.repeat([1, 2] if self.kind == 1 else [0], self.nind)
        self.ene, self.occ = ene.ravel(), occ.ravel()
        # One contiguous AO vector per MO, all alpha orbitals before beta.
        self.mo = coeff.reshape(-1, self.nao, self.nind).transpose(0, 2, 1).reshape(-1, self.nao)
        self.order = np.asarray(order)

    def binary(self, out):
        def block(name, size):
            out.write(pack("<16sq", name.ljust(16), size))

        def array(values, dtype="<f8"):
            out.write(np.ascontiguousarray(values, dtype=dtype))

        out.write(pack("<8s4i", b"BMWFN001", 0x01020304, 1, 0, 0))
        block(b"SYSTEM", 128)
        out.write(pack("<80sii5d", b"AdaQC SCF orbitals".ljust(80), self.kind, 0,
                       self.charge, self.na, self.nb, self.energy, 0.))
        n = len(self.names)
        block(b"ATOMS", 8+40*n)
        out.write(pack("<ii", n, 0))
        out.write(b"".join(s.encode("ascii").ljust(4) for s in self.names))
        array(self.numbers, "<i4")
        array(self.charges)
        array(self.coords)
        ns, np_ = len(self.shells), len(self.exps)
        block(b"BASIS", 24+12*ns+16*np_)
        out.write(pack("<6i", self.nao, self.nind, self.nprim, ns, np_, 0))
        for values in (self.shells, self.centers, self.degrees):
            array(values, "<i4")
        array(self.exps)
        array(self.weights)
        nmo = len(self.types)
        block(b"ORBITALS", 8+nmo*(24+8*self.nao))
        out.write(pack("<ii", nmo, 0))
        array(self.types, "<i4")
        out.write(b"?   "*nmo)
        array(self.ene)
        array(self.occ)
        for start in range(0, nmo, 128):
            array(np.take(self.mo[start:start+128], self.order, axis=1))
        block(b"END", 0)

    def text(self, out):
        def section(label, values, spec=".16E", count=5):
            out.write("$" + label + "\n")
            for i in range(0, len(values), count):
                out.write(" ".join(format(x, spec) for x in values[i:i+count]) + "\n")

        out.write(f"# AdaQC SCF orbitals\nWfntype= {self.kind}\nCharge= {self.charge}\n"
                  f"Naelec= {self.na}\nNbelec= {self.nb}\nE_tot= {self.energy:.16E}\nVT_ratio= 0.0\n"
                  f"\nNcenter= {len(self.names)}\n$Centers\n")
        for i, name in enumerate(self.names):
            coords = " ".join(f"{x:.16E}" for x in self.coords[i])
            out.write(f"{i+1} {name} {self.numbers[i]} {self.charges[i]:.8f} {coords}\n")
        out.write(f"\nNbasis= {self.nao}\nNindbasis= {self.nind}\nNprims= {self.nprim}\n"
                  f"Nshell= {len(self.shells)}\nNprimshell= {len(self.exps)}\n")
        section("Shell types", self.shells, "d", 20)
        section("Shell centers", self.centers, "d", 10)
        section("Shell contraction degrees", self.degrees, "d", 20)
        section("Primitive exponents", self.exps)
        section("Contraction coefficients", self.weights)
        # Multiwfn searches for the literal first Index record with Fortran I10.
        for i, kind in enumerate(self.types):
            out.write(f"\nIndex={i+1:10d}\nType= {kind}\nEnergy= {self.ene[i]:.16E}\n"
                      f"Occ= {self.occ[i]:.16E}\nSym= ?\n")
            section("Coeff", self.mo[i, self.order])


def write_wavefunctions(mf, paths, energy, scf_energy):
    """Transfer orbitals once, stage all formats, then atomically replace each file."""
    if not paths:
        return
    coeff, ene, occ = map(_host, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    if (coeff.ndim not in (2, 3) or coeff.shape[-2] != mf.mol.nao or
            (coeff.ndim == 3 and coeff.shape[0] != 2) or
            ene.shape != occ.shape or occ.shape != coeff.shape[:-2] + coeff.shape[-1:] or
            not all(np.isrealobj(x) and np.isfinite(x).all() for x in (coeff, ene, occ, energy, scf_energy))):
        raise ValueError("Invalid SCF orbitals or energy for export")
    staged, data = [], None
    try:
        for dest in paths:
            with NamedTemporaryFile(dir=dest.parent, prefix=".adaqc-", delete=False) as f:
                tmp = Path(f.name)
                staged.append((tmp, dest))
            if dest.suffix == ".chk":
                from pyscf.scf import chkfile
                chkfile.dump_scf(mf.mol, str(tmp), scf_energy, ene, coeff, occ)
            else:
                if data is None:
                    data = _Multiwfn(mf.mol, energy, coeff, ene, occ)
                if dest.suffix == ".bmwfn":
                    with tmp.open("wb") as out:
                        data.binary(out)
                elif dest.suffix == ".mwfn":
                    with tmp.open("w", encoding="ascii") as out:
                        data.text(out)
                else:
                    raise ValueError(f"Unsupported wavefunction format {dest.suffix}")
        for tmp, dest in staged:
            tmp.replace(dest)
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
