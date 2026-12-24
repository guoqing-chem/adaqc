"""Checks the input, runs the engine in a separate process and collects the results.

Every run works on a copy of the engine in a temporary folder, so the installed package is never
changed. Compiled kernels are kept in the cache folder, results in the folder chosen by the user.
"""
from __future__ import annotations

import csv
import fcntl
import glob
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import site
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

ENGINE = Path(__file__).resolve().parent / "engine"

# engine: (mode of the engine, name of the result folder)
ENGINES = {"adaqc": ("adaptive_accelerated", "this_work"), "stock": ("traditional_baseline", "gpu4pyscf")}

# The software versions used for the benchmark. pyproject.toml lists the same ones.
PYSCF, GPU4PYSCF, CUPY = "2.15.1", "1.9.3", "14.0.1"

# The name of this package on PyPI for each CUDA version. Both contain the same code.
PACKAGES = {13: "adaqc", 12: "adaqc-cuda12"}

DEFAULTS = {
    "method": "df-dft", "xc": "b3lyp", "basis": "def2-tzvp", "charge": 0, "spin": 0, "solvent": "none",
    "grad": False, "hessian": False, "grids_level": 3, "conv_tol": 1e-9, "max_cycle": 100,
}
OTHER_SETTINGS = ("xyz", "atom", "task_id", "group", "timeout_s")
METHODS = ("df-dft", "direct-dft", "df-mp2", "dh-dft")
SOLVENTS = ("none", "smd", "ief-pcm")
DOUBLE_HYBRIDS = ("b2plyp", "pbe0-dh", "b2gp-plyp")

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()
NUMBER = {symbol: i + 1 for i, symbol in enumerate(ELEMENTS)}

COLUMNS = [
    "task_id", "xyz", "method", "xc", "basis", "charge", "spin", "solvent", "grad", "hessian", "atoms", "basis_functions",
    "status", "failure", "exchange", "scf_cycles", "energy_hartree", "scf_energy_hartree", "correlation_energy_hartree",
    "spin_squared", "time_s", "scf_time_s", "mp2_time_s", "gradient_time_s", "hessian_time_s", "compile_time_s",
    "kernels_compiled", "gpu_memory_gb", "average_power_w", "peak_power_w", "gpu_energy_j", "gradient_rms", "gradient_max",
    "imaginary_frequencies", "lowest_frequency_cm1", "zero_point_energy_hartree",
]
STATUS = {"CONVERGED": "converged", "OOM": "out_of_memory", "TIMEOUT": "time_limit", "SCF_NOT_CONVERGED": "scf_not_converged"}


class AdaQCError(RuntimeError):
    """The computer, the installation or the run has a problem."""


class InputError(ValueError):
    """A setting or a structure is wrong."""


def cache_folder():
    """Compiled kernels are kept here. Set ADAQC_CACHE to choose another folder."""
    chosen = os.environ.get("ADAQC_CACHE")
    if chosen:
        return Path(chosen).expanduser().resolve()
    return Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser().resolve() / "adaqc"


def write_text(path, text):
    """Replace a file in one step, so that an interruption never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


# ---------------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------------

def read_atom(parts, where):
    """Return one atom as [symbol, x, y, z], all strings. The symbol may also be an atomic number."""
    try:
        good = len(parts) >= 4 and all(math.isfinite(float(v)) for v in parts[1:4])
    except ValueError:
        good = False
    if not good:
        raise ValueError(f"{where} must be an element symbol and three coordinates")
    label = parts[0]
    if label.isdigit() and 1 <= int(label) <= len(ELEMENTS):
        symbol = ELEMENTS[int(label) - 1]
    else:
        symbol = re.sub(r"\d+$", "", label).capitalize()
    if symbol not in NUMBER:
        raise ValueError(f"{where}: unknown element {label!r}")
    return [symbol] + parts[1:4]


def read_text_atoms(atom):
    """Read coordinates written in the script: "O 0 0 0; H 0 0 0.96" or [("O", (0, 0, 0)), ("H", (0, 0, 0.96))]."""
    if isinstance(atom, str):
        listed = [entry.replace(",", " ").split() for entry in re.split(r"[;\n]", atom)]
        listed = [parts for parts in listed if parts]
        if any(len(parts) != 4 for parts in listed):
            number = next(i for i, parts in enumerate(listed, 1) if len(parts) != 4)
            raise ValueError(f"atom {number} must be an element symbol and three coordinates")
    else:
        try:
            listed = []
            for symbol, *position in atom:
                position = position[0] if len(position) == 1 else position
                listed.append([str(symbol)] + [repr(float(v)) for v in position])
                if len(position) != 3:
                    raise ValueError
        except (TypeError, ValueError):
            raise ValueError('atom must be a text such as "O 0 0 0; H 0 0 0.96" or a list of symbols and coordinates')
    if not listed:
        raise ValueError("atom contains no atoms")
    return [read_atom(parts, f"atom {number}") for number, parts in enumerate(listed, 1)]


def label_atoms(atoms):
    """A name for coordinates without a file: the formula and a short code that changes with the geometry."""
    symbols = [a[0] for a in atoms]
    order = sorted(set(symbols), key=lambda x: (x != "C", x != "H", x) if "C" in symbols else (False, False, x))
    formula = "".join(x + (str(symbols.count(x)) if symbols.count(x) > 1 else "") for x in order)
    return f"{formula}-{hashlib.sha256(json.dumps(atoms).encode()).hexdigest()[:6]}"


def read_xyz(path):
    """Return the atoms of the first structure in the file as [symbol, x, y, z], all strings."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    try:
        count = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError("the first line must be the number of atoms")
    atoms = []
    for number, line in enumerate(lines[2:2 + count], 3):
        atoms.append(read_atom(line.split(), f"line {number}"))
    if count < 1 or len(atoms) != count:
        raise ValueError(f"the first line says {count} atoms, but {len(atoms)} were found")
    return atoms


def automatic_name(t):
    def word(s):
        return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

    name = "_".join([re.sub(r"[^A-Za-z0-9._+-]+", "_", Path(t["xyz"]).stem), word(t["method"]), word(t["xc"]), word(t["basis"])])
    if t["charge"]:
        name += f"_charge{t['charge']:+d}"
    if t["spin"]:
        name += f"_spin{t['spin']}"
    if t["solvent"] != "none":
        name += "_" + t["solvent"].replace("-", "")
    return name + ("_grad" if t["grad"] else "") + ("_hess" if t["hessian"] else "")


def check_task(raw):
    """Fill in the defaults of one task and return it. Raises ValueError with a message for the user."""
    unknown = [k for k in raw if k not in DEFAULTS and k not in OTHER_SETTINGS]
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]!r}")
    t = {**DEFAULTS, **raw}
    for key in ("method", "xc", "basis", "solvent"):
        if not isinstance(t[key], str) or not t[key].strip():
            raise ValueError(f'{key} must be a text in quotes, for example "{DEFAULTS[key]}"')
        t[key] = t[key].strip().lower()
    for key in ("grad", "hessian"):
        if not isinstance(t[key], bool):
            raise ValueError(f"{key} must be true or false")
    for key, low in (("charge", None), ("spin", 0), ("grids_level", 0), ("max_cycle", 1), ("timeout_s", 1)):
        value = t.get(key)
        if key in t and (isinstance(value, bool) or not isinstance(value, int) or (low is not None and value < low)):
            raise ValueError(f"{key} must be a whole number" + ("" if low is None else f", {low} or larger"))
    if t["grids_level"] > 9:
        raise ValueError("grids_level must be between 0 and 9")
    if isinstance(t["conv_tol"], bool) or not isinstance(t["conv_tol"], (int, float)) or not 0 < t["conv_tol"] < 1:
        raise ValueError("conv_tol must be a small positive number, for example 1e-9")
    for key in ("task_id", "group"):
        if key in t and (not isinstance(t[key], str) or not t[key].strip()):
            raise ValueError(f"{key} must be a text in quotes")

    if t["method"] not in METHODS:
        raise ValueError(f"method {t['method']!r} is not available; use one of " + ", ".join(METHODS))
    if t["solvent"] not in SOLVENTS:
        raise ValueError(f"solvent {t['solvent']!r} is not available; use one of " + ", ".join(SOLVENTS))
    if t["method"] == "df-mp2":
        t["xc"] = raw.get("xc", "hf").strip().lower()
        if t["xc"] != "hf":
            raise ValueError('df-mp2 needs "xc": "hf"')
    if t["method"] == "dh-dft" and t["xc"] not in DOUBLE_HYBRIDS:
        raise ValueError("dh-dft needs a double hybrid as xc: " + ", ".join(DOUBLE_HYBRIDS))
    if t["method"] in ("df-mp2", "dh-dft") and (t["grad"] or t["hessian"]):
        raise ValueError(f"{t['method']} calculates energies only; remove grad and hessian")
    if t["method"] == "direct-dft" and t["hessian"]:
        raise ValueError("frequencies are only available with df-dft")
    if t["grad"] and t["hessian"]:
        raise ValueError("grad and hessian cannot be combined; write two tasks")
    # The core potentials are added by the name of the basis set, so def2svp has to become def2-svp.
    t["basis"] = re.sub(r"^def2[-_ ]*(?=\w)", "def2-", t["basis"])
    if re.search(r"lanl|stuttgart|sdd|crenb|ccecp|bfd|-pp$", t["basis"]):
        raise ValueError(f"basis {t['basis']!r} needs a core potential that AdaQC does not add; use a def2 basis set")

    name, text = t.get("xyz"), t.pop("atom", None)
    if name is not None and text is not None:
        raise ValueError("give either xyz or atom, not both")
    if text is not None:
        atoms = read_text_atoms(text)
        t["xyz"] = label_atoms(atoms)
    else:
        if not isinstance(name, (str, Path)) or not str(name).strip():
            raise ValueError("the structure is missing: give xyz (a file) or atom (coordinates)")
        path = Path(name).expanduser()
        if not path.is_file():
            raise ValueError(f"the file {name} does not exist")
        try:
            atoms = read_xyz(path)
        except ValueError as error:
            raise ValueError(f"{name}: {error}")
        t["xyz"] = path.name
    electrons = sum(NUMBER[a[0]] for a in atoms) - t["charge"]
    if electrons < 1 or t["spin"] > electrons or (electrons - t["spin"]) % 2:
        raise ValueError(
            f"charge {t['charge']} and spin {t['spin']} do not fit: the molecule has {electrons} electrons, "
            f"so spin must be {'odd' if electrons % 2 else 'even'}"
        )
    t.setdefault("task_id", automatic_name(t))
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", t["task_id"]):
        raise ValueError(f"task_id {t['task_id']!r} may only contain letters, digits and . _ + -")

    # A result is reused only while everything that affects it is unchanged.
    physics = {k: t[k] for k in DEFAULTS if k != "max_cycle"}
    t["key"] = hashlib.sha256(json.dumps([physics, atoms], sort_keys=True).encode()).hexdigest()[:20]
    t["atoms"] = atoms
    return t


def check_tasks(listed):
    """Check a list of tasks. Raises InputError that names every wrong task."""
    tasks, errors, used = [], [], {}
    for number, raw in enumerate(listed, 1):
        try:
            if not isinstance(raw, dict):
                raise ValueError("must be a dictionary of settings")
            t = check_task(raw)
            if t["task_id"] in used:
                raise ValueError(f"has the same name as task {used[t['task_id']]} ({t['task_id']}); give one of them a task_id")
            used[t["task_id"]] = number
            tasks.append(t)
        except ValueError as error:
            where = f"task {number}: " if len(listed) > 1 else ""
            errors.append(f"{where}{error}")
    if errors:
        raise InputError("\n".join(errors))
    if not tasks:
        raise InputError("there is no task to calculate")
    return tasks


# ---------------------------------------------------------------------------------------------
# Computer and installed software
# ---------------------------------------------------------------------------------------------

def detect_gpu():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise AdaQCError("AdaQC runs on 64-bit Linux (x86-64) only.")
    if not shutil.which("nvidia-smi"):
        raise AdaQCError("nvidia-smi was not found. AdaQC needs an NVIDIA GPU with its driver installed.")
    query = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]
    answer = subprocess.run(query, capture_output=True, text=True)
    lines = answer.stdout.strip().splitlines()
    parts = [p.strip() for p in lines[0].split(",")] if lines else []
    if answer.returncode or len(parts) != 3 or not re.fullmatch(r"\d+\.\d", parts[2]):
        raise AdaQCError("nvidia-smi could not read the GPU:\n" + (answer.stdout + answer.stderr).strip())
    name, memory, capability = parts
    text = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)", text)  # newer drivers write CUDA UMD Version
    cuda = int(found.group(1)) if found else 13
    if cuda < 12:
        raise AdaQCError(f"The NVIDIA driver supports CUDA {cuda} only. Please install a driver with CUDA 12 or newer.")
    notes = []
    if float(capability) < 8.0:
        notes.append(f"Note: {name} is older than the Ampere generation. AdaQC has not been tested on it.")
    if len(lines) > 1 and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        notes.append("Note: AdaQC reads the GPU model and the power from the first GPU, but CUDA_VISIBLE_DEVICES selects another one.")
    folder = re.sub(r"\b(NVIDIA|GeForce|Tesla)\b", "", name).strip().replace("RTX ", "RTX")
    folder = re.sub(r"[^A-Za-z0-9]+", "-", folder).strip("-")
    return {
        "name": name, "memory_mib": float(memory), "cuda": min(cuda, 13), "notes": notes,
        "kernels": "sm_" + capability.replace(".", ""),
        "folder": "A100" if folder == "A100-SXM4-80GB" else folder,
    }


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_software(cuda):
    """Check the installed libraries against the driver. Raises AdaQCError with the command that helps."""
    repair = f"pip install {PACKAGES[cuda]}"
    found = [v for v in (13, 12) if installed_version(f"gpu4pyscf-cuda{v}x")]
    if not found:
        raise AdaQCError(f"The GPU libraries are not installed. Run: {repair}")
    others = sorted({
        d.metadata["Name"] for d in metadata.distributions()
        if re.fullmatch(r"(cupy|gpu4pyscf)(-cuda\d+x)?", (d.metadata["Name"] or "").lower())
    } - {f"cupy-cuda{found[0]}x", f"gpu4pyscf-cuda{found[0]}x"})
    if others:
        raise AdaQCError(
            f"Libraries for different CUDA versions are installed together: {', '.join(others)}. "
            f"Create a new Python environment, then run: {repair}"
        )
    if found[0] > cuda:
        raise AdaQCError(
            f"The installed libraries need CUDA {found[0]}, but the NVIDIA driver supports CUDA {cuda}. "
            f"Create a new Python environment, then run: {repair}"
        )
    versions = {"pyscf": PYSCF, f"gpu4pyscf-cuda{found[0]}x": GPU4PYSCF, f"cupy-cuda{found[0]}x": CUPY}
    for name, wanted in versions.items():
        have = installed_version(name)
        if have != wanted:
            raise AdaQCError(f"AdaQC needs {name} {wanted}, but {have or 'none'} is installed. Run: pip install {name}=={wanted}")
    if not installed_version(f"cutensor-cu{found[0]}"):
        raise AdaQCError(f"cuTENSOR is not installed. Run: pip install cutensor-cu{found[0]}")
    place = Path(metadata.distribution("pyscf").locate_file("")).resolve()
    if place not in [Path(p).resolve() for p in site.getsitepackages()]:
        raise AdaQCError(
            "The GPU libraries are installed in the user folder, where the engine cannot find them. "
            f"Create a Python environment (python3 -m venv adaqc_env), activate it, then run: {repair}"
        )
    return versions


def environment(temporary):
    """Environment variables for every program started from here."""
    env = dict(os.environ)
    libraries = []
    for folder in site.getsitepackages():
        libraries += sorted(glob.glob(f"{glob.escape(folder)}/nvidia/**/lib", recursive=True))
        libraries += sorted(glob.glob(f"{glob.escape(folder)}/cutensor/lib"))
    env["LD_LIBRARY_PATH"] = ":".join(libraries + [p for p in [env.get("LD_LIBRARY_PATH")] if p])
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(temporary / "engine" / "src" / "harness" / "runtime_shims")
    env["PYTHONNOUSERSITE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.pop("PYTHONHOME", None)
    env["ADAQC_NO_INSTALL"] = "1"
    env["ADAQC_JOLTQC_DIR"] = str(ENGINE / "third_party" / "JoltQC")
    env["ADAQC_SCRATCH"] = str(temporary / "scratch")
    env["ADAQC_STOCK_KERNELS"] = str(cache_folder() / "stock_kernels")
    return env


# ---------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------

def read_lines(path):
    """Read a file with one JSON object per line. Lines cut off by an interruption are left out."""
    found = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                pass
    return found


def load_saved(folder):
    return {s["task"]["task_id"]: s for s in read_lines(folder / ".records.jsonl")}


def reason(r):
    """Why a task failed, in one line."""
    status, message = r["status"], str(r.get("error_msg") or "").strip()
    if status == "CONVERGED":
        return ""
    if re.search(r"exited with code -9\b", message):
        return "process killed by the operating system, out of host memory"
    if status == "OOM":
        return "out of GPU memory"
    limit = re.search(r"timeout of (\d+)s", message)
    if status == "TIMEOUT" and limit:
        return f"stopped at the time limit of {limit.group(1)} s"
    if status == "SCF_NOT_CONVERGED":
        cycles = re.search(r"within (\d+) cycles", message)
        return f"SCF not converged in {cycles.group(1)} cycles" if cycles else "SCF not converged"
    first = (message.splitlines() or ["unknown error"])[0].strip(" :")
    return first[:200] if " " in first else f"{first}, see logs/{r['task_id']}.log"


def table_row(saved):
    r, t = saved["record"], saved["task"]
    ok = r["status"] == "CONVERGED"
    mp2 = t["method"] in ("df-mp2", "dh-dft")
    if saved["engine"] == "adaqc":
        exchange = {"RI_K": "density-fitted", "RIJ_DIRECT_K": "exact", "DIRECT_4C_K": "exact"}.get(r.get("exchange_family"), "")
    else:
        exchange = "exact" if t["method"] == "direct-dft" else "density-fitted"
    row = {k: t[k] for k in ("task_id", "xyz", "method", "xc", "basis", "charge", "spin", "solvent")}
    row.update({
        "grad": "true" if t["grad"] else "false", "hessian": "true" if t["hessian"] else "false",
        "atoms": r.get("natoms"), "basis_functions": r.get("nao"),
        "status": STATUS.get(r["status"], "error"), "failure": reason(r),
        "exchange": exchange if saved["hybrid"] else "none", "scf_cycles": r.get("scf_cycles") or None,
        "time_s": r.get("t_steady_s"), "compile_time_s": r.get("t_jit_compile_s"), "kernels_compiled": r.get("new_cubins_compiled"),
        "gpu_memory_gb": r.get("peak_mem_gb") or None, "average_power_w": r.get("avg_power_w") or None,
        "peak_power_w": r.get("peak_power_w") or None, "gpu_energy_j": r.get("energy_joules") or None,
    })
    if ok:
        row.update({
            "energy_hartree": r.get("e_tot_eh"), "spin_squared": r.get("s_squared"),
            "scf_energy_hartree": r.get("e_scf_eh") if mp2 else None, "correlation_energy_hartree": r.get("e_corr_eh") if mp2 else None,
            "scf_time_s": r.get("t_scf_s"), "mp2_time_s": r.get("t_mp2_s"),
            "gradient_time_s": r.get("t_grad_s"), "hessian_time_s": r.get("t_hess_s"),
            "gradient_rms": r.get("grad_rms_eh_bohr"), "gradient_max": r.get("grad_max_eh_bohr"),
            "imaginary_frequencies": r.get("n_imag"), "lowest_frequency_cm1": r.get("lowest_freq_cm1"),
            "zero_point_energy_hartree": r.get("zpe_eh"),
        })
    return {k: "" if v is None else v for k, v in row.items()}


def clean_log(text):
    """PySCF starts its output with the source code of the program and the computer name. Leave both out."""
    text = re.sub(r"(?s)\A.*\n#INFO: \*+ input file end \*+\n\s*", "", text)
    return re.sub(r"(?m)^(System: .*?)node='[^']*', ", r"\1", text)


def log_text(row, output, frequencies):
    """The log of one task: the output of PySCF, followed by the row of results.csv."""
    if output:
        text = clean_log(output).rstrip("\n")
    else:
        text = "The PySCF output of this calculation was not saved, because the calculation ended early."
    values = {k: str(v) for k, v in row.items() if str(v) != ""}
    if "failure" in values:
        values["failure"] = values["failure"].split(", see logs/")[0]
    if frequencies:
        values["frequencies_cm1"] = ", ".join(str(f) for f in frequencies)
    lines = [f"{k} = {v}" for k, v in values.items()]
    return "\n".join([text, "", "", "******** Result (added after the calculation, same values as in results.csv) ********", *lines, ""])


def collect(plan):
    """Copy every new result from the temporary folder into the result folder. Safe to call at any time."""
    source, target = plan["source"], plan["target"]
    saved, changed = load_saved(target), False
    for r in read_lines(source / "results.jsonl"):
        name = r.get("task_id")
        if name not in plan["tasks"] or (name in saved and saved[name]["record"] == r):
            continue
        changed = True
        plan["done"].add(name)
        for folder in ("gradients", "hessians", "logs"):
            (target / folder).mkdir(parents=True, exist_ok=True)
        gradient, frequencies = target / "gradients" / f"{name}.npy", target / "hessians" / f"{name}.json"
        log, output, values = source / "logs" / f"{name}.log", "", []
        gradient.unlink(missing_ok=True)
        frequencies.unlink(missing_ok=True)
        if r.get("grad_file") and (source / r["grad_file"]).is_file():
            shutil.copyfile(source / r["grad_file"], gradient)
        if r.get("hess_file") and (source / r["hess_file"]).is_file():
            h = json.loads((source / r["hess_file"]).read_text(encoding="utf-8"))
            public = {
                "task_id": name, "imaginary_frequencies": h["n_imag"],
                "zero_point_energy_hartree": h["zpe_eh"], "frequencies_cm1": h["freqs_cm1"],
            }
            write_text(frequencies, json.dumps(public, indent=1) + "\n")
            values = h["freqs_cm1"]
        if log.is_file():
            output = log.read_text(encoding="utf-8", errors="replace")
        saved[name] = {**plan["tasks"][name], "engine": plan["engine"], "record": r}
        write_text(target / "logs" / f"{name}.log", log_text(table_row(saved[name]), output, values))
    if changed:
        write_text(target / ".records.jsonl", "".join(json.dumps(s) + "\n" for s in saved.values()))
        temporary = target / "results.csv.tmp"
        with open(temporary, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, COLUMNS, restval="", lineterminator="\n")
            writer.writeheader()
            writer.writerows(table_row(s) for s in saved.values())
        temporary.replace(target / "results.csv")


# ---------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------

def select(tasks, saved, engine, force):
    """Return the tasks to calculate, and the converged tasks that are passed on with them.

    The species of a group must use the same exchange algorithm. It is chosen for the whole group, so
    AdaQC is always given the complete group, and a group with a new species is calculated again."""
    for t in tasks:
        same = [m for m in tasks if t.get("group") and m.get("group") == t["group"]] if engine == "adaqc" else []
        t["with"] = sorted(m["task_id"] + ":" + m["key"] for m in same or [t])

    def converged(t):
        s = saved.get(t["task_id"])
        return bool(s) and s["record"]["status"] == "CONVERGED" and s["key"] == t["key"] and set(t["with"]) <= set(s["with"])

    todo = [t for t in tasks if force or not converged(t)]
    waiting = {t["group"] for t in todo if t.get("group")} if engine == "adaqc" else set()
    ready = [t for t in tasks if t not in todo and t.get("group") in waiting]
    return todo, ready


def write_pack(tasks, pack):
    """Write the task folder that is read by the engine."""
    pack.mkdir()
    listed, groups = [], {}
    for t in tasks:
        name = t["task_id"] + ".xyz"
        lines = [str(len(t["atoms"])), Path(t["xyz"]).stem] + ["  ".join(a) for a in t["atoms"]]
        (pack / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        listed.append({**{k: t[k] for k in ("task_id", *DEFAULTS, "timeout_s") if k in t}, "xyz": name})
        if t.get("group"):
            groups.setdefault(t["group"], []).append([t["task_id"], 1.0])
    reactions = [{"rxn_id": g, "category": "user", "stoichiometry": m} for g, m in groups.items() if len(m) > 1]
    (pack / "tasks.json").write_text(json.dumps({"benchmark_name": "my_tasks", "tasks": listed}), encoding="utf-8")
    (pack / "reactions.json").write_text(json.dumps({"reactions": reactions}), encoding="utf-8")


def check_pack(PACK):
    """Runs in a separate process: look up basis sets and functionals before the calculation starts."""
    import task_pack_runner
    from pyscf.dft import libxc

    data, errors, hybrid = json.loads((PACK / "tasks.json").read_text(encoding="utf-8")), [], {}
    for i, t in enumerate(data["tasks"]):
        try:
            full = task_pack_runner._autocomplete_task_metadata({**t, "xyz": str(PACK / t["xyz"])}, PACK)
            heavy = [a for a in (line.split()[0] for line in (PACK / t["xyz"]).read_text().splitlines()[2:]) if NUMBER[a] > 36]
            if heavy and t["basis"].startswith("def2") and not full.get("ecp"):
                raise ValueError(f"no core potential is available for {heavy[0]}")
            data["tasks"][i] = {**full, "xyz": t["xyz"]}
        except Exception as error:
            errors.append(f"{t['task_id']}: {str(error).strip() or type(error).__name__}")
        hybrid[t["task_id"]] = True
        if t["method"] in ("df-dft", "direct-dft"):
            try:
                hybrid[t["task_id"]] = bool(libxc.is_hybrid_xc(t["xc"]))
            except Exception:
                pass  # an unknown functional is reported by the task itself
    (PACK / "tasks.json").write_text(json.dumps(data), encoding="utf-8")
    (PACK / "check.json").write_text(json.dumps({"errors": errors, "hybrid": hybrid}), encoding="utf-8")


def stop_program(process):
    """End a program and everything it started. Each task runs in a session of its own, so the
    process group is not enough and the children are looked up one by one."""
    parent = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            parent[int(path.split("/")[2])] = int(Path(path).read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            pass
    if not parent:
        for line in subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines():
            parent[int(line.split()[0])] = int(line.split()[1])
    family = [process.pid]
    for pid in family:
        family += [child for child, p in parent.items() if p == pid]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in family:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def calculate(command, env, work, log_path, plan, verbose):
    """Run the engine, show and record its output, and save every result as it appears."""
    results = plan["source"] / "results.jsonl"
    seen, held, hidden = results.stat().st_mtime_ns, "", not verbose
    process = subprocess.Popen(
        command, env=env, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    )
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                # The closing report of the engine lists temporary files, so it is only kept in the log.
                hidden = hidden or "AUDIT COMPLETE" in line
                if not hidden:
                    if line.strip() and not line.strip("=\n"):
                        held += line
                    else:
                        print(held + line, end="", flush=True)
                        held = ""
                now = results.stat().st_mtime_ns if results.is_file() else seen
                if now != seen:
                    seen = now
                    collect(plan)
        print("" if hidden else held, end="", flush=True)
        return process.wait()
    finally:
        if process.poll() is None:  # interrupted: end the engine and everything it started
            stop_program(process)
        collect(plan)


def lock_cache(say):
    """Two runs never use the kernel folder at the same time. Returns the open lock file."""
    folder = cache_folder()
    folder.mkdir(parents=True, exist_ok=True)
    lock = open(folder / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say("Another AdaQC run is active. Waiting until it has finished.")
        fcntl.flock(lock, fcntl.LOCK_EX)
    except OSError:
        pass  # some network file systems have no locks
    return lock


def identify(gpu):
    """Names of the GPU that are used by the engine."""
    spec = importlib.util.spec_from_file_location("_adaqc_capability_probe", ENGINE / "src" / "harness" / "capability_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.identify_gpu(gpu["name"], gpu["memory_mib"])


def run_tasks(listed, engine="adaqc", output="adaqc_results", force=False, force_input_gate=False,
              force_slow_host=False, gate_override="", verbose=True):
    """Calculate a list of tasks. Returns the checked tasks, the result folder and the saved results."""
    def say(text=""):
        if verbose:
            print(text, flush=True)

    if engine not in ENGINES:
        raise InputError(f"engine {engine!r} is not available; use one of " + ", ".join(ENGINES))
    mode, engine_folder = ENGINES[engine]
    tasks = check_tasks(listed)
    gpu = detect_gpu()
    for note in gpu["notes"]:
        say(note)
    target = Path(output).expanduser().resolve() / gpu["folder"] / engine_folder
    lock = lock_cache(say)
    try:
        todo, ready = select(tasks, load_saved(target), engine, force)
        if not todo:
            say(f"Already calculated, taken from {target}")
            return tasks, target, load_saved(target)
        check_software(gpu["cuda"])
        temporary = Path(tempfile.mkdtemp(prefix="adaqc_"))
        try:
            code, done = start(tasks, todo, ready, gpu, engine, mode, engine_folder, target, temporary,
                         force_input_gate, force_slow_host, gate_override, verbose)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
    finally:
        lock.close()
    saved = load_saved(target)
    missing = [t["task_id"] for t in todo if t["task_id"] not in done]
    if missing:
        log_path = target / "logs" / "run.log"
        lines = [re.sub(r"\033\[[0-9;]*m", "", line).strip() for line in log_path.read_text(encoding="utf-8").splitlines()]
        why = [line for line in lines if re.search(r"FAIL|Error\b|ABORT", line)][-5:]
        raise AdaQCError("\n".join([f"The run ended early (code {code}). Not calculated: {', '.join(missing)}.", *why, f"Full output: {log_path}"]))
    groups = {}
    for t in tasks:
        s = saved[t["task_id"]]
        if t.get("group") and s["record"]["status"] == "CONVERGED":
            groups.setdefault(t["group"], set()).add(table_row(s)["exchange"])
    for kinds in groups.values():
        if len(kinds - {"none"}) > 1:
            print("Note: these results mix exact and density-fitted exchange. Do not subtract the energies; calculate them again with force.", flush=True)
    return tasks, target, saved


def start(tasks, todo, ready, gpu, engine, mode, engine_folder, target, temporary,
          force_input_gate, force_slow_host, gate_override, verbose):
    """Prepare the temporary folder and run the engine in it. Returns its exit code and the names of the calculated tasks."""
    package, pack, work = temporary / "engine", temporary / "pack", temporary / "work"
    shutil.copytree(ENGINE, package, ignore=shutil.ignore_patterns("third_party", "__pycache__"))
    work.mkdir()
    (temporary / "scratch").mkdir()
    env = environment(temporary)
    write_pack([t for t in tasks if t in todo or t in ready], pack)
    check_env = {**env, "PYTHONPATH": f"{env['PYTHONPATH']}:{package / 'src' / 'harness'}"}
    answer = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--check_pack", str(pack)], env=check_env, capture_output=True, text=True)
    if answer.returncode:
        raise AdaQCError("The tasks could not be checked:\n" + (answer.stdout + answer.stderr).strip()[-2000:])
    checked = json.loads((pack / "check.json").read_text(encoding="utf-8"))
    (pack / "check.json").unlink()
    if checked["errors"]:
        raise InputError("\n".join(checked["errors"]))

    # Hand over the converged members of unfinished groups, and note what the results will belong to.
    gpu_id = identify(gpu)
    source = package / "results" / "my_tasks" / gpu_id["hw_id"] / mode
    source.mkdir(parents=True)
    (target / "logs").mkdir(parents=True, exist_ok=True)
    saved = load_saved(target)
    write_text(source / "results.jsonl", "".join(json.dumps(saved[t["task_id"]]["record"]) + "\n" for t in ready))
    plan = {
        "source": source, "target": target, "engine": engine, "done": set(),
        "tasks": {
            t["task_id"]: {
                "task": {k: t[k] for k in ("task_id", "xyz", *DEFAULTS)}, "key": t["key"], "with": t["with"],
                "hybrid": checked["hybrid"][t["task_id"]],
            } for t in todo + ready
        },
    }
    command = [
        sys.executable, "-u", str(package / "src" / "harness" / "task_pack_runner.py"), "--mode", mode,
        "--run_label", engine_folder, "--expected_slug", gpu_id["slug"], "--expected_hw_id", gpu_id["hw_id"],
        "--min_vram_gb", "12", "--allow_any_gpu", "--project_root", str(package), "--work_base", str(work), "--tasks", str(pack),
    ]
    if engine == "adaqc":
        kernels = cache_folder() / "kernels" / gpu["kernels"]
        kernels.mkdir(parents=True, exist_ok=True)
        command += ["--local_cache_root", str(kernels), "--targeted_warmup"]
    if force_input_gate:
        command.append("--force_input_gate")
    if force_slow_host:
        command.append("--force_slow_host")
    if gate_override:
        command += ["--gate_override", gate_override]
    code = calculate(command, env, work, target / "logs" / "run.log", plan, verbose)
    return code, plan["done"]


if __name__ == "__main__" and sys.argv[1:2] == ["--check_pack"]:
    check_pack(Path(sys.argv[2]))
