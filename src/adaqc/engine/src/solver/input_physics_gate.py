"""Input plausibility check for every task.

Numerical methods cannot rescue a physically implausible input: a protein prepared for
classical force fields (hydrogen positions from a structure fixer, charged side chains
left unscreened in vacuum) or a multi-metal cluster with an inconsistent broken-symmetry
specification can waste hours of GPU time before the SCF fails. The check runs in
milliseconds before any integral work and classifies findings as INFO, WARN or ERROR:

  1. X-H bond lengths against reference values (C-H 1.09, N-H 1.01, O-H 0.96,
     S-H 1.34 Angstrom): ERROR when the median deviation over all such bonds
     exceeds 0.08 Angstrom in magnitude, WARN when one bond type deviates by more
     than 0.12 Angstrom.
  2. Bond angles at hydrogen-bearing centres: WARN below 90 degrees (and above
     145 degrees at centres with three or more neighbours).
  3. Steric clashes: ERROR for hydrogen pairs closer than 0.75 Angstrom whose
     hydrogens are both bonded to heavy atoms, and for any atom pair closer than
     0.7 times the sum of covalent radii (always for pairs below 0.5 Angstrom).
  4. Electrostatics in vacuum: WARN for zwitterions (six or more charged groups)
     and for total charge magnitude of three or more without implicit solvent.
  5. Spin and broken symmetry: ERROR for electron-count and spin parity
     mismatches and invalid broken-symmetry parameters; INFO for multi-metal
     systems launched without a broken-symmetry protocol.
  6. Implicit solvent: INFO on the dielectric constant, highly charged solutes in
     low-dielectric media, and large cavities that select low-memory PCM storage.

An ERROR aborts the task with status ERROR unless QC_FORCE_INPUT_GATE=1 is set,
in which case the report records overridden = true. The core works on element symbols and
Cartesian coordinates in Angstrom and needs only NumPy, so inputs can be
checked offline; ``evaluate_mole`` adapts a PySCF Mole.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GATE_VERSION = "1.0"

# Cordero et al., Dalton Trans. 2008, 2832 (Angstrom); unlisted elements default to 1.50.
COVALENT_RADII: Dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05,
    "Cl": 1.02, "Ar": 1.06, "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20,
    "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75,
    "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44, "Ba": 2.15,
    "La": 2.07, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36,
    "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48,
}
XH_REFERENCE: Dict[str, float] = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}
XH_MEDIAN_ERROR = 0.08
XH_TYPE_WARN = 0.12
XH_BOND_CUTOFF = 1.60
ANGLE_MIN_DEG = 90.0
ANGLE_MAX_DEG = 145.0
HH_CLASH = 0.75
CLASH_FRACTION = 0.70
HARD_CLASH = 0.50
ZWITTERION_MIN_GROUPS = 6
VACUUM_CHARGE_WARN = 3
TRANSITION_METAL_Z = frozenset(list(range(21, 31)) + list(range(39, 49)) + list(range(57, 81)))

_SYMBOLS = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
]
_Z_OF = {s.lower(): z for z, s in enumerate(_SYMBOLS)}


def element_symbol(label: str) -> str:
    """Normalize an atom label such as 'FE', 'Fe1' or 'fe' to its element symbol."""
    raw = "".join(ch for ch in str(label) if ch.isalpha())
    if len(raw) >= 2 and raw[:2].lower() in _Z_OF:
        return _SYMBOLS[_Z_OF[raw[:2].lower()]]
    if raw[:1].lower() in _Z_OF:
        return _SYMBOLS[_Z_OF[raw[:1].lower()]]
    raise ValueError(f"Unknown element label: {label!r}")


def atomic_number(symbol: str) -> int:
    return int(_Z_OF[element_symbol(symbol).lower()])


@dataclass
class GateFinding:
    level: str
    code: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InputGateReport:
    """Structured outcome of the input check, persisted under the task record key input_gate."""

    gate_version: str
    status: str
    n_error: int
    n_warn: int
    n_info: int
    overridden: bool
    findings: List[GateFinding] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def blocking(self) -> bool:
        return self.n_error > 0 and not self.overridden

    def error_summary(self) -> str:
        return "; ".join(f"{f.code}: {f.message}" for f in self.findings if f.level == "ERROR")

    def to_record(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def read_xyz(path: str) -> Tuple[List[str], np.ndarray]:
    """Read element symbols and Cartesian coordinates (Angstrom) from an XYZ file."""
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    natm = int(lines[0].split()[0])
    symbols: List[str] = []
    coords = np.zeros((natm, 3), dtype=np.float64)
    for i in range(natm):
        parts = lines[2 + i].split()
        symbols.append(element_symbol(parts[0]))
        coords[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return symbols, coords


def _neighbor_pairs(coords: np.ndarray, cutoff: float, block: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs i < j closer than ``cutoff`` (blocked, O(N) memory per block)."""
    n = int(coords.shape[0])
    ii: List[np.ndarray] = []
    jj: List[np.ndarray] = []
    dd: List[np.ndarray] = []
    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)
        diff = coords[b0:b1, None, :] - coords[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        rows, cols = np.nonzero(dist < cutoff)
        rows = rows + b0
        keep = cols > rows
        ii.append(rows[keep])
        jj.append(cols[keep])
        dd.append(dist[rows[keep] - b0, cols[keep]])
    if not ii:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)


def _angle_deg(a: np.ndarray, center: np.ndarray, b: np.ndarray) -> float:
    u = a - center
    v = b - center
    cosang = float(np.dot(u, v) / max(1e-12, np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def _solvent_key(task: Dict[str, Any]) -> str:
    return str(task.get("solvent", "none") or "none").lower().strip()


def _override_requested(task: Dict[str, Any]) -> bool:
    env = str(os.environ.get("QC_FORCE_INPUT_GATE", "")).strip().lower() in ("1", "true", "yes")
    return env or bool(task.get("input_gate_override", False))


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------


def evaluate_geometry(
    symbols: Sequence[str],
    coords_angstrom: Any,
    charge: int,
    spin: int,
    task: Optional[Dict[str, Any]] = None,
) -> InputGateReport:
    """Check element symbols and Cartesian coordinates in Angstrom."""
    spec = task or {}
    syms = [element_symbol(s) for s in symbols]
    xyz = np.asarray(coords_angstrom, dtype=np.float64).reshape(-1, 3)
    natm = len(syms)
    if xyz.shape[0] != natm:
        raise ValueError(f"symbols ({natm}) and coordinates ({xyz.shape[0]}) disagree")
    zs = np.array([atomic_number(s) for s in syms], dtype=np.int64)
    rad = np.array([COVALENT_RADII.get(s, 1.50) for s in syms], dtype=np.float64)
    is_h = zs == 1
    findings: List[GateFinding] = []
    metrics: Dict[str, Any] = {"natm": natm}

    def add(level: str, code: str, message: str, **data: Any) -> None:
        findings.append(GateFinding(level=level, code=code, message=message, data=data))

    # --- connectivity and steric clashes ---
    pi, pj, pd = _neighbor_pairs(xyz, cutoff=3.2)
    rsum = rad[pi] + rad[pj]
    # Heavy-atom bonds use the covalent-radius criterion; each hydrogen is bonded to its nearest
    # heavy atom within XH_BOND_CUTOFF so that stretched X-H bonds are still assigned and audited.
    heavy_pair = (~is_h[pi]) & (~is_h[pj])
    bonded = heavy_pair & (pd < 1.15 * rsum)
    adj: List[List[int]] = [[] for _ in range(natm)]
    for a, b in zip(pi[bonded].tolist(), pj[bonded].tolist()):
        adj[a].append(b)
        adj[b].append(a)
    h_best: Dict[int, Tuple[float, int]] = {}
    mixed = np.nonzero(is_h[pi] ^ is_h[pj])[0]
    for k in mixed.tolist():
        d_k = float(pd[k])
        if d_k > XH_BOND_CUTOFF:
            continue
        h, x = (int(pi[k]), int(pj[k])) if is_h[int(pi[k])] else (int(pj[k]), int(pi[k]))
        if h not in h_best or d_k < h_best[h][0]:
            h_best[h] = (d_k, x)
    for h, (_, x) in h_best.items():
        adj[h].append(x)
        adj[x].append(h)
    for k in np.nonzero(is_h[pi] & is_h[pj] & (pd < 1.0))[0].tolist():
        a, b = int(pi[k]), int(pj[k])
        if a not in h_best and b not in h_best:
            adj[a].append(b)
            adj[b].append(a)
    heavy_nb = [[k for k in adj[a] if not is_h[k]] for a in range(natm)]

    hard = np.nonzero(pd < HARD_CLASH)[0]
    frac = np.nonzero((pd < CLASH_FRACTION * rsum) & (pd >= HARD_CLASH))[0]
    hh_idx = np.nonzero(is_h[pi] & is_h[pj] & (pd < HH_CLASH))[0]
    hh_clash = [k for k in hh_idx.tolist() if heavy_nb[int(pi[k])] and heavy_nb[int(pj[k])]]
    clash_pairs = sorted(set(hard.tolist()) | set(frac.tolist()) | set(hh_clash))
    metrics["n_clash_pairs"] = len(clash_pairs)
    if clash_pairs:
        examples = [
            f"{syms[int(pi[k])]}{int(pi[k])}-{syms[int(pj[k])]}{int(pj[k])} {float(pd[k]):.3f} A" for k in clash_pairs[:5]
        ]
        add("ERROR", "steric_clash", f"{len(clash_pairs)} atom pairs overlap", examples=examples)

    # --- X-H bond lengths ---
    devs: Dict[str, List[float]] = {k: [] for k in XH_REFERENCE}
    h_partner: Dict[int, int] = {}
    n_orphan_h = 0
    for h in np.nonzero(is_h)[0].tolist():
        if h not in h_best:
            if not adj[h]:
                n_orphan_h += 1
            continue
        d_min, k_min = h_best[h]
        h_partner[h] = k_min
        x_sym = syms[k_min]
        if x_sym in XH_REFERENCE:
            devs[x_sym].append(d_min - XH_REFERENCE[x_sym])
    all_devs = [d for v in devs.values() for d in v]
    xh_metrics: Dict[str, Any] = {"n_xh": len(all_devs), "n_orphan_h": n_orphan_h}
    if n_orphan_h:
        add("WARN", "orphan_hydrogen", f"{n_orphan_h} hydrogens have no heavy-atom partner within {XH_BOND_CUTOFF:.2f} A")
    if len(all_devs) >= 3:
        med = float(np.median(all_devs))
        xh_metrics["median_dev_a"] = round(med, 4)
        xh_metrics["max_abs_dev_a"] = round(float(np.max(np.abs(all_devs))), 4)
        if abs(med) > XH_MEDIAN_ERROR:
            add(
                "ERROR",
                "xh_bond_length",
                f"median X-H deviation {med:+.3f} A exceeds {XH_MEDIAN_ERROR:.2f} A (hydrogen placement not relaxed)",
                median_dev_a=round(med, 4),
            )
    for x_sym, vals in devs.items():
        if len(vals) >= 3:
            med_x = float(np.median(vals))
            xh_metrics[f"median_dev_{x_sym}H_a"] = round(med_x, 4)
            xh_metrics[f"n_{x_sym}H"] = len(vals)
            if abs(med_x) > XH_TYPE_WARN:
                add("WARN", "xh_bond_type", f"median {x_sym}-H deviation {med_x:+.3f} A exceeds {XH_TYPE_WARN:.2f} A")
    metrics["xh"] = xh_metrics

    # --- bond angles at hydrogen-bearing main-group centres ---
    main_group = {"B", "C", "N", "O", "Si", "P", "S"}
    bad_angles: List[str] = []
    n_angles = 0
    for h, x in h_partner.items():
        if syms[x] not in main_group:
            continue
        coord_n = len(adj[x])
        for y in adj[x]:
            if y == h:
                continue
            ang = _angle_deg(xyz[h], xyz[x], xyz[y])
            n_angles += 1
            if ang < ANGLE_MIN_DEG or (coord_n >= 3 and ang > ANGLE_MAX_DEG):
                bad_angles.append(f"H{h}-{syms[x]}{x}-{syms[y]}{y} {ang:.1f} deg")
    metrics["n_h_angles"] = n_angles
    metrics["n_bad_h_angles"] = len(bad_angles)
    if bad_angles:
        add("WARN", "h_bond_angle", f"{len(bad_angles)} H-X-Y angles outside the physical range", examples=bad_angles[:5])

    # --- electrostatics in vacuum ---
    solvent = _solvent_key(spec)
    vacuum = solvent in ("", "none")
    n_pos = 0
    n_neg = 0
    for a in range(natm):
        if syms[a] == "N" and len(adj[a]) == 4:
            n_pos += 1
        elif syms[a] == "C":
            nbs = adj[a]
            n_nb = [k for k in nbs if syms[k] == "N"]
            o_term = [k for k in nbs if syms[k] == "O" and len(adj[k]) == 1]
            if len(nbs) == 3 and len(n_nb) == 3:
                n_h = sum(1 for k in n_nb for m in adj[k] if is_h[m])
                if n_h >= 5:
                    n_pos += 1
            elif len(nbs) == 3 and len(o_term) == 2:
                n_neg += 1
    metrics["charged_groups"] = {"positive": n_pos, "negative": n_neg}
    if vacuum and (n_pos + n_neg) >= ZWITTERION_MIN_GROUPS:
        add(
            "WARN",
            "vacuum_zwitterion",
            f"{n_pos} cationic and {n_neg} anionic groups without implicit solvent (unscreened salt bridges)",
            positive=n_pos,
            negative=n_neg,
        )
    if vacuum and abs(int(charge)) >= VACUUM_CHARGE_WARN:
        add("WARN", "vacuum_high_charge", f"total charge {int(charge):+d} without implicit solvent")

    # --- electron count, spin and broken symmetry ---
    nelec = int(zs.sum()) - int(charge)
    metrics["nelectron_all_electron"] = nelec
    if int(spin) < 0 or (nelec + int(spin)) % 2 != 0:
        add("ERROR", "spin_parity", f"spin {int(spin)} is incompatible with {nelec} electrons")
    metals = [a for a in range(natm) if int(zs[a]) in TRANSITION_METAL_Z]
    metrics["n_transition_metals"] = len(metals)
    bs_raw = spec.get("bs_flip_atoms")
    if bs_raw:
        try:
            flips = sorted({int(a) for a in bs_raw})
        except (TypeError, ValueError):
            flips = []
            add("ERROR", "bs_parameters", "bs_flip_atoms must be a list of integer atom indices")
        out_of_range = [a for a in flips if a < 0 or a >= natm]
        if out_of_range:
            add("ERROR", "bs_parameters", f"bs_flip_atoms out of range [0, {natm - 1}]: {out_of_range}")
        non_metal = [a for a in flips if 0 <= a < natm and int(zs[a]) not in TRANSITION_METAL_Z]
        if non_metal:
            add("WARN", "bs_flip_non_metal", f"bs_flip_atoms include non-metal atoms {non_metal}")
        if flips and metals and set(flips) >= set(metals):
            add("WARN", "bs_flip_all_metals", "every transition metal is flipped; no broken-symmetry pattern remains")
        hs_raw = spec.get("bs_high_spin")
        protocol = str(spec.get("bs_protocol", "hs_flip")).strip().lower()
        if protocol not in ("hs_flip", "direct_sad"):
            add("ERROR", "bs_parameters", f"bs_protocol {protocol!r} is not one of hs_flip, direct_sad")
        if hs_raw is None:
            add("ERROR", "bs_parameters", "bs_high_spin is required when bs_flip_atoms is set")
        else:
            hs = int(hs_raw)
            if hs <= int(spin) or (nelec + hs) % 2 != 0:
                add("ERROR", "bs_parameters", f"bs_high_spin {hs} is invalid for target spin {int(spin)} and {nelec} electrons")
    elif len(metals) >= 2:
        add("INFO", "multi_metal_without_bs", f"{len(metals)} transition metals without a broken-symmetry protocol")

    # --- implicit solvent ---
    if not vacuum:
        eps_raw = spec.get("solvent_eps")
        eps = float(eps_raw) if eps_raw is not None else (None if solvent == "smd" else 78.3553)
        metrics["solvent"] = {"model": solvent, "eps": eps}
        add("INFO", "solvent_model", f"implicit solvent {solvent} with eps={eps}")
        if eps is not None and eps < 1.0:
            add("ERROR", "solvent_dielectric", f"dielectric constant {eps} is below vacuum (1.0)")
        if eps is not None and abs(int(charge)) >= 2 and eps < 10.0:
            add("INFO", "low_dielectric_charged", f"charge {int(charge):+d} in a low-dielectric medium (eps={eps})")
        if natm > 400:
            add("INFO", "large_cavity", f"{natm} atoms: dense PCM matrices may select low-memory storage")

    n_error = sum(1 for f in findings if f.level == "ERROR")
    n_warn = sum(1 for f in findings if f.level == "WARN")
    n_info = sum(1 for f in findings if f.level == "INFO")
    overridden = bool(n_error > 0 and _override_requested(spec))
    if n_error > 0:
        status = "OVERRIDDEN" if overridden else "ERROR"
    elif n_warn > 0:
        status = "WARN"
    else:
        status = "PASS"
    return InputGateReport(
        gate_version=GATE_VERSION,
        status=status,
        n_error=n_error,
        n_warn=n_warn,
        n_info=n_info,
        overridden=overridden,
        findings=findings,
        metrics=metrics,
    )


def evaluate_mole(mol: Any, task: Optional[Dict[str, Any]] = None) -> InputGateReport:
    """Check a PySCF Mole (coordinates converted to Angstrom)."""
    symbols = [mol.atom_pure_symbol(i) for i in range(int(mol.natm))]
    coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    return evaluate_geometry(symbols, coords, int(mol.charge), int(mol.spin), task)


def format_gate_line(task_id: str, report: InputGateReport) -> str:
    """One fixed-width log line per task for the verdict of the input check."""
    codes = ",".join(sorted({f.code for f in report.findings if f.level in ("ERROR", "WARN")})) or "-"
    return f"[Input check] {task_id:<60s} {report.status:<10s} E={report.n_error} W={report.n_warn} I={report.n_info} {codes}"


__all__ = [
    "GATE_VERSION",
    "GateFinding",
    "InputGateReport",
    "evaluate_geometry",
    "evaluate_mole",
    "format_gate_line",
    "read_xyz",
]
