#!/usr/bin/env bash
# AdaQC: hardware-adaptive quantum chemistry on GPUs.
#
#   bash run.sh                   calculate the tasks switched on in tasks/task.json
#   bash run.sh --engine stock    the same tasks with unmodified GPU4PySCF
#   bash run.sh --help            all options
#
# The first run installs the software into the hidden folder .adaqc/ next to this file.
# Results are written to output/results/<GPU>/<engine>/.
set -eu
cd "$(dirname "$0")"

# Any Python from 3.10 to 3.14 will do. Set PYTHON=/path/to/python3 to choose one.
FOUND=""
for CANDIDATE in ${PYTHON:+"$PYTHON"} python3 python3.14 python3.13 python3.12 python3.11 python3.10; do
    if "$CANDIDATE" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))' 2>/dev/null; then
        FOUND="$CANDIDATE"
        break
    fi
done
if [ -z "$FOUND" ]; then
    echo "AdaQC needs Python 3.10 to 3.14. Install it, or run: PYTHON=/path/to/python3 bash run.sh" >&2
    exit 1
fi

mkdir -p .adaqc
cat > .adaqc/launcher.py <<'END_OF_LAUNCHER'
"""Reads tasks/task.json, runs the algorithm package and collects the results.

This file is written by run.sh at every start, so changes belong in run.sh.
"""
import argparse
import csv
import fcntl
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIDDEN = ROOT / ".adaqc"
TASKS = ROOT / "tasks"
VENV = HIDDEN / "venv"
PYTHON = VENV / "bin" / "python"
PACK = HIDDEN / "pack"
WORK = HIDDEN / "work"
PLAN = HIDDEN / "plan.json"

# engine: (mode of the algorithm package, name of the result folder)
ENGINES = {"adaqc": ("adaptive_accelerated", "this_work"), "stock": ("traditional_baseline", "gpu4pyscf")}

# CUDA libraries used for the benchmark. The rest is installed by the algorithm package.
CUDA_PARTS = "cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc"
CUDA_LIBRARIES = {13: f"cuda-toolkit[{CUDA_PARTS}]==13.4.1", 12: f"cuda-toolkit[{CUDA_PARTS}]==12.9.1"}

DEFAULTS = {
    "method": "df-dft", "xc": "b3lyp", "basis": "def2-tzvp", "charge": 0, "spin": 0, "solvent": "none",
    "grad": False, "hessian": False, "grids_level": 3, "conv_tol": 1e-9, "max_cycle": 100,
}
OTHER_SETTINGS = ("run", "xyz", "task_id", "group", "timeout_s")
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


def say(text=""):
    print(text, flush=True)


def stop(text):
    say(text)
    raise SystemExit(1)


def write_text(path, text):
    """Replace a file in one step, so that an interruption never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


# ---------------------------------------------------------------------------------------------
# Input: tasks/task.json and the structures
# ---------------------------------------------------------------------------------------------

def read_xyz(path):
    """Return the atoms of the first structure in the file as [symbol, x, y, z], all strings."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    try:
        count = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError("the first line must be the number of atoms")
    atoms = []
    for number, line in enumerate(lines[2:2 + count], 3):
        parts = line.split()
        try:
            [float(v) for v in parts[1:4]]
            assert len(parts) >= 4
        except (AssertionError, ValueError):
            raise ValueError(f"line {number} must be an element symbol and three coordinates")
        label = parts[0]
        if label.isdigit() and 1 <= int(label) <= len(ELEMENTS):
            symbol = ELEMENTS[int(label) - 1]
        else:
            symbol = re.sub(r"\d+$", "", label).capitalize()
        if symbol not in NUMBER:
            raise ValueError(f"line {number}: unknown element {label!r}")
        atoms.append([symbol] + parts[1:4])
    if count < 1 or len(atoms) != count:
        raise ValueError(f"the first line says {count} atoms, but {len(atoms)} were found")
    return atoms


def automatic_name(t):
    def word(s):
        return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

    name = "_".join([re.sub(r"[^A-Za-z0-9._+-]+", "_", Path(t["xyz"]).stem), word(t["method"]), word(t["xc"]), word(t["basis"])])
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
            raise ValueError(f"{key} must be true or false, without quotes")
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

    name = t.get("xyz")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("xyz is missing")
    if Path(name).name != name or not (TASKS / name).is_file():
        raise ValueError(f"the file tasks/{name} does not exist")
    try:
        atoms = read_xyz(TASKS / name)
    except ValueError as error:
        raise ValueError(f"tasks/{name}: {error}")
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


def load_tasks():
    path = TASKS / "task.json"
    if not path.is_file():
        stop("The file tasks/task.json does not exist.")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        stop(f"tasks/task.json cannot be read: {error}\nEvery line of the list except the last needs a comma at its end.")
    listed = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(listed, list):
        stop('tasks/task.json must contain a list named "tasks".')
    tasks, errors, used = [], [], {}
    for number, raw in enumerate(listed, 1):
        try:
            if not isinstance(raw, dict):
                raise ValueError("must be written in braces { }")
            if not isinstance(raw.get("run", True), bool):
                raise ValueError("run must be true or false, without quotes")
            if not raw.get("run", True):
                continue
            t = check_task(raw)
            if t["task_id"] in used:
                raise ValueError(f"has the same name as task {used[t['task_id']]} ({t['task_id']}); give one of them a task_id")
            used[t["task_id"]] = number
            tasks.append(t)
        except ValueError as error:
            where = f" ({raw['xyz']})" if isinstance(raw, dict) and raw.get("xyz") else ""
            errors.append(f"  task {number}{where}: {error}")
    if errors:
        stop("Please correct tasks/task.json:\n" + "\n".join(errors))
    if not tasks:
        stop('No task is switched on. Set "run": true for at least one task in tasks/task.json.')
    return tasks


# ---------------------------------------------------------------------------------------------
# Computer: GPU, algorithm package and Python environment
# ---------------------------------------------------------------------------------------------

def detect_gpu():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        stop("AdaQC runs on 64-bit Linux (x86-64) only.")
    if not shutil.which("nvidia-smi"):
        stop("nvidia-smi was not found. AdaQC needs an NVIDIA GPU with its driver installed.")
    query = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]
    answer = subprocess.run(query, capture_output=True, text=True)
    lines = answer.stdout.strip().splitlines()
    parts = [p.strip() for p in lines[0].split(",")] if lines else []
    if answer.returncode or len(parts) != 3 or not re.fullmatch(r"\d+\.\d", parts[2]):
        stop("nvidia-smi could not read the GPU:\n" + (answer.stdout + answer.stderr).strip())
    name, memory, capability = parts
    text = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    found = re.search(r"CUDA Version:\s*(\d+)", text)
    cuda = int(found.group(1)) if found else 13
    if cuda < 12:
        stop(f"The NVIDIA driver supports CUDA {cuda} only. Please install a driver with CUDA 12 or newer.")
    if float(capability) < 8.0:
        say(f"Note: {name} is older than the Ampere generation. AdaQC has not been tested on it.")
    chosen = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if len(lines) > 1 and chosen != "0":
        say("Note: AdaQC reads the GPU model and the power from the first GPU, but CUDA_VISIBLE_DEVICES selects another one.")
    folder = re.sub(r"\b(NVIDIA|GeForce|Tesla)\b", "", name).strip().replace("RTX ", "RTX")
    folder = re.sub(r"[^A-Za-z0-9]+", "-", folder).strip("-")
    return {
        "name": name, "memory_mib": float(memory), "cuda": min(cuda, 13),
        "kernels": "sm_" + capability.replace(".", ""),
        "folder": "A100" if folder == "A100-SXM4-80GB" else folder,
    }


def unpack_algorithm():
    """Unpack algorithm/adaqc-*.tar.gz into .adaqc/ when it is new. Returns the folder and the checksum."""
    archives = sorted((ROOT / "algorithm").glob("adaqc-*.tar.gz"))
    if len(archives) != 1:
        stop(f"The folder algorithm/ must contain exactly one adaqc-*.tar.gz file, but it contains {len(archives)}.")
    checksum = hashlib.sha256(archives[0].read_bytes()).hexdigest()
    package = HIDDEN / archives[0].name[: -len(".tar.gz")]
    mark = package / "archive.sha256"
    if not mark.is_file() or mark.read_text() != checksum:
        shutil.rmtree(package, ignore_errors=True)
        with tarfile.open(archives[0]) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(HIDDEN, filter="data")
            else:
                tar.extractall(HIDDEN)
        mark.write_text(checksum)
    return package, checksum


def environment(package):
    """Environment variables for every program started from here."""
    env = dict(os.environ)
    libraries = sorted(p for p in glob.glob(f"{glob.escape(str(VENV))}/lib/python*/site-packages/nvidia/**/lib", recursive=True))
    env["LD_LIBRARY_PATH"] = ":".join(libraries + [p for p in [env.get("LD_LIBRARY_PATH")] if p])
    env["PATH"] = f"{VENV / 'bin'}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(package / "src" / "harness" / "runtime_shims")
    env["PYTHONNOUSERSITE"] = "1"
    env["VIRTUAL_ENV"] = str(VENV)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.pop("PYTHONHOME", None)
    return env


def install(package, checksum, cuda):
    """Create .adaqc/venv and install the pinned software. Does nothing when it is already there."""
    mark = VENV / "installed.json"

    def version():
        try:
            answer = subprocess.run([str(PYTHON), "-c", "import sys; print(sys.version_info[:2])"], capture_output=True, text=True)
            return answer.stdout.strip()
        except OSError:
            return ""

    old = json.loads(mark.read_text()) if mark.is_file() else {}
    usable = bool(old) and old["cuda"] == CUDA_LIBRARIES[cuda] and old["python"] == version()
    if usable and old["algorithm"] == checksum:
        return
    if not usable:
        say("First run: installing PySCF, GPU4PySCF, CuPy and the CUDA libraries into .adaqc/ (about 2 GB, several minutes).")
        shutil.rmtree(VENV, ignore_errors=True)
        if subprocess.run([sys.executable, "-m", "venv", str(VENV)]).returncode:
            shutil.rmtree(VENV, ignore_errors=True)
            stop("Python could not create an environment. On Ubuntu or Debian, install it with: apt install python3-venv")
        pip = [str(PYTHON), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", CUDA_LIBRARIES[cuda]]
        if subprocess.run(pip, env=environment(package)).returncode:
            stop("The installation failed. Check the internet connection and the messages above, then run this script again.")
    code = "import sys, task_pack_runner as r; r.ensure_runtime_dependencies(sys.argv[1])"
    env = environment(package)
    env["PYTHONPATH"] += f":{package / 'src' / 'harness'}"
    if subprocess.run([str(PYTHON), "-c", code, f"{cuda}.0"], env=env).returncode:
        stop("The installation failed. Check the internet connection and the messages above, then run this script again.")
    mark.write_text(json.dumps({"cuda": CUDA_LIBRARIES[cuda], "python": version(), "algorithm": checksum}))


# ---------------------------------------------------------------------------------------------
# Results: output/results/<GPU>/<engine>/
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


def collect():
    """Copy every new result from the work folder into output/results/. Safe to call at any time."""
    if not PLAN.is_file():
        return
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    source, target = ROOT / plan["source"], ROOT / plan["target"]
    saved, changed = load_saved(target), False
    for r in read_lines(source / "results.jsonl"):
        name = r.get("task_id")
        if name not in plan["tasks"] or (name in saved and saved[name]["record"] == r):
            continue
        changed = True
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


def finish():
    """Collect the results of the last run and clear its temporary files."""
    collect()
    PLAN.unlink(missing_ok=True)
    shutil.rmtree(WORK, ignore_errors=True)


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


def write_pack(tasks):
    """Write the task folder that is read by the algorithm package."""
    shutil.rmtree(PACK, ignore_errors=True)
    PACK.mkdir()
    listed, groups = [], {}
    for t in tasks:
        lines = [str(len(t["atoms"])), Path(t["xyz"]).stem] + ["  ".join(a) for a in t["atoms"]]
        (PACK / t["xyz"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
        listed.append({k: t[k] for k in ("task_id", "xyz", *DEFAULTS, "timeout_s") if k in t})
        if t.get("group"):
            groups.setdefault(t["group"], []).append([t["task_id"], 1.0])
    reactions = [{"rxn_id": g, "category": "user", "stoichiometry": m} for g, m in groups.items() if len(m) > 1]
    (PACK / "tasks.json").write_text(json.dumps({"benchmark_name": "my_tasks", "tasks": listed}), encoding="utf-8")
    (PACK / "reactions.json").write_text(json.dumps({"reactions": reactions}), encoding="utf-8")


def check_pack():
    """Runs inside the new environment: look up basis sets and functionals before the calculation starts."""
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
            errors.append(f"  {t['task_id']}: {str(error).strip() or type(error).__name__}")
        hybrid[t["task_id"]] = True
        if t["method"] in ("df-dft", "direct-dft"):
            try:
                hybrid[t["task_id"]] = bool(libxc.is_hybrid_xc(t["xc"]))
            except Exception:
                pass  # an unknown functional is reported by the task itself
    (PACK / "tasks.json").write_text(json.dumps(data), encoding="utf-8")
    (HIDDEN / "check.json").write_text(json.dumps({"errors": errors, "hybrid": hybrid}), encoding="utf-8")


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


def calculate(command, env, log_path):
    """Run the algorithm package, show and record its output, and save every result as it appears."""
    results = ROOT / json.loads(PLAN.read_text(encoding="utf-8"))["source"] / "results.jsonl"
    seen, held, hidden = results.stat().st_mtime_ns, "", False
    process = subprocess.Popen(
        command, env=env, cwd=WORK, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    )
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                # The closing report of the package lists temporary files, so it is only kept in the log.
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
                    collect()
        print("" if hidden else held, end="", flush=True)
        return process.wait()
    except KeyboardInterrupt:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        say("\nStopping...")
        stop_program(process)
        finish()
        say("Stopped. The finished tasks are saved. Run the same command again to continue.")
        raise SystemExit(130)


def summary(tasks, target):
    """Print the outcome of all tasks that are switched on. Returns the exit code."""
    saved = load_saved(target)
    failed = []
    for t in tasks:
        s = saved.get(t["task_id"])
        if not s or s["key"] != t["key"]:
            failed.append((t["task_id"], "not calculated"))
        elif s["record"]["status"] != "CONVERGED":
            failed.append((t["task_id"], reason(s["record"])))
    say(f"\n{len(tasks) - len(failed)} of {len(tasks)} tasks converged.")
    for name, why in failed:
        say(f"  {name}: {why}")
    groups = {}
    for t in tasks:
        s = saved.get(t["task_id"])
        if t.get("group") and s and s["record"]["status"] == "CONVERGED":
            groups.setdefault(t["group"], set()).add(table_row(s)["exchange"])
    for name, kinds in groups.items():
        if len(kinds - {"none"}) > 1:
            say(f"Note: group {name} mixes exact and density-fitted exchange. Do not subtract these energies; repeat the group with --force_rerun.")
    if (target / "results.csv").is_file():
        say(f"Results: {target.relative_to(ROOT)}/results.csv")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(prog="bash run.sh", description="Calculate the tasks switched on in tasks/task.json.")
    parser.add_argument("--engine", choices=list(ENGINES), default="adaqc", help="adaqc (default), or stock for unmodified GPU4PySCF")
    parser.add_argument("--force_rerun", action="store_true", help="calculate converged tasks again")
    parser.add_argument("--force_input_gate", action="store_true", help="calculate structures that fail the input check")
    parser.add_argument("--force_slow_host", action="store_true", help="run on a computer below the minimum requirements")
    parser.add_argument("--gate_override", metavar="CHECK", default="", help="ignore one requirement: vram, ram, vcpu, disk, cpu or pcie")
    args = parser.parse_args()
    mode, engine_folder = ENGINES[args.engine]

    lock = open(HIDDEN / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stop("Another run is already using this folder. Wait until it has finished.")
    except OSError:
        pass  # some network file systems have no locks

    tasks = load_tasks()
    gpu = detect_gpu()
    finish()  # results left by a run that was cut off
    package, checksum = unpack_algorithm()
    sys.path.insert(0, str(package / "src" / "harness"))
    sys.dont_write_bytecode = True
    from capability_probe import identify_gpu

    gpu_id = identify_gpu(gpu["name"], gpu["memory_mib"])
    target = ROOT / "output" / "results" / gpu["folder"] / engine_folder
    todo, ready = select(tasks, load_saved(target), args.engine, args.force_rerun)
    say(f"{'AdaQC ' + package.name.split('-', 1)[1] if args.engine == 'adaqc' else 'GPU4PySCF'} on {gpu['name']}")
    say(f"{len(tasks)} tasks switched on, {len(tasks) - len(todo)} already converged, {len(todo)} to calculate.")
    if not todo:
        return summary(tasks, target)

    install(package, checksum, gpu["cuda"])
    env = environment(package)
    write_pack([t for t in tasks if t in todo or t in ready])
    check_env = {**env, "PYTHONPATH": f"{env['PYTHONPATH']}:{package / 'src' / 'harness'}"}
    if subprocess.run([str(PYTHON), str(Path(__file__).resolve()), "--check_pack"], env=check_env).returncode:
        stop("The tasks could not be checked. See the messages above.")
    checked = json.loads((HIDDEN / "check.json").read_text(encoding="utf-8"))
    if checked["errors"]:
        stop("Please correct these tasks in tasks/task.json:\n" + "\n".join(checked["errors"]))

    # Hand over the converged members of unfinished groups, and note what the results will belong to.
    source = package / "results" / "my_tasks" / gpu_id["hw_id"] / mode
    source.mkdir(parents=True, exist_ok=True)
    (target / "logs").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    saved = load_saved(target)
    write_text(source / "results.jsonl", "".join(json.dumps(saved[t["task_id"]]["record"]) + "\n" for t in ready))
    public = ("task_id", "xyz", *DEFAULTS)
    write_text(PLAN, json.dumps({
        "source": str(source.relative_to(ROOT)), "target": str(target.relative_to(ROOT)), "engine": args.engine,
        "tasks": {
            t["task_id"]: {
                "task": {k: t[k] for k in public}, "key": t["key"], "with": t["with"], "hybrid": checked["hybrid"][t["task_id"]],
            } for t in todo + ready
        },
    }))

    command = [
        str(PYTHON), "-u", str(package / "src" / "harness" / "task_pack_runner.py"), "--mode", mode,
        "--run_label", engine_folder, "--expected_slug", gpu_id["slug"], "--expected_hw_id", gpu_id["hw_id"],
        "--min_vram_gb", "12", "--allow_any_gpu", "--project_root", str(package), "--work_base", str(WORK), "--tasks", str(PACK),
    ]
    if args.engine == "adaqc":
        kernels = ROOT / "kernels" / gpu["kernels"]
        kernels.mkdir(parents=True, exist_ok=True)
        command += ["--local_cache_root", str(kernels), "--targeted_warmup"]
    if args.force_input_gate:
        command.append("--force_input_gate")
    if args.force_slow_host:
        command.append("--force_slow_host")
    if args.gate_override:
        command += ["--gate_override", args.gate_override]

    log_path = target / "logs" / "run.log"
    code = calculate(command, env, log_path)
    finish()
    if code:
        say(f"\nThe run ended early (code {code}). The full output is in {log_path.relative_to(ROOT)}.")
    return summary(tasks, target) or code


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    if sys.argv[1:] == ["--check_pack"]:
        check_pack()
        sys.exit()
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores SIGHUP, and that must stay so
            signal.signal(number, interrupt)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nStopped.")
        sys.exit(130)
END_OF_LAUNCHER

exec "$FOUND" .adaqc/launcher.py "$@"
