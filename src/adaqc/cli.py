"""The adaqc command."""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

from . import AdaQCError, InputError, __version__, _launcher, run_many


def load_tasks(path):
    """Read task.json. The structures are looked up in the folder of that file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError:
        raise InputError(f"the file {path} cannot be opened")
    except ValueError as error:
        raise InputError(f"{path} cannot be read: {error}\nEvery line of the list except the last needs a comma at its end.")
    listed = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(listed, list):
        raise InputError(f'{path} must contain a list named "tasks"')
    tasks = []
    for number, raw in enumerate(listed, 1):
        if not isinstance(raw, dict):
            raise InputError(f"task {number}: must be written in braces {{ }}")
        task = dict(raw)
        switched_on = task.pop("run", True)
        if not isinstance(switched_on, bool):
            raise InputError(f"task {number}: run must be true or false, without quotes")
        if switched_on:
            if isinstance(task.get("xyz"), str) and task["xyz"].strip():
                task["xyz"] = str(path.parent / task["xyz"])
            tasks.append(task)
    if not tasks:
        raise InputError(f'no task is switched on. Set "run": true for at least one task in {path}')
    return tasks


def choose_tasks(args):
    """One task for a structure file, all tasks that are switched on for a .json file."""
    names = [*_launcher.DEFAULTS, "task_id"]
    given = {k: getattr(args, k) for k in names if getattr(args, k) is not None}
    if not args.file.lower().endswith(".json"):
        return [{"xyz": args.file, **given}]
    if given:
        raise InputError(f"--{next(iter(given))} can only be used with a structure file; write the settings into {args.file}")
    return load_tasks(Path(args.file))


def check():
    gpu = _launcher.detect_gpu()
    print(f"GPU:       {gpu['name']}, {gpu['memory_mib'] / 1024:.0f} GB")
    print(f"Driver:    CUDA {gpu['cuda']}")
    for note in gpu["notes"]:
        print(note)
    for name, version in _launcher.check_software(gpu["cuda"]).items():
        print(f"Installed: {name} {version}")
    code = "import cupy, pyscf, gpu4pyscf; cupy.zeros(1).sum()"
    environment = _launcher.environment(Path("."))
    environment.pop("PYTHONPATH")
    answer = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True)
    if answer.returncode:
        raise AdaQCError("The GPU libraries cannot be used:\n" + answer.stderr.strip()[-1500:])
    print(f"Kernels:   {_launcher.cache_folder()}")
    print("AdaQC is ready.")
    return 0


def interrupt(*_):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(prog="adaqc", description="AdaQC: hardware-adaptive quantum chemistry on GPUs.")
    parser.add_argument("--version", action="version", version=f"AdaQC {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="test the GPU and the installed libraries")
    r = commands.add_parser("run", help="calculate one structure, or the tasks of a task.json file")
    r.add_argument("file", nargs="?", default="task.json", help="structure (.xyz) or list of tasks (.json, default: task.json)")
    s = r.add_argument_group("settings for a structure file")
    s.add_argument("--method", help="df-dft (default), direct-dft, df-mp2 or dh-dft")
    s.add_argument("--xc", help="functional (default: b3lyp)")
    s.add_argument("--basis", help="basis set (default: def2-tzvp)")
    s.add_argument("--charge", type=int, help="total charge (default: 0)")
    s.add_argument("--spin", type=int, help="number of unpaired electrons (default: 0)")
    s.add_argument("--solvent", help="none (default), smd or ief-pcm; the solvent is water")
    s.add_argument("--grad", action="store_const", const=True, help="also calculate the nuclear gradient")
    s.add_argument("--hessian", action="store_const", const=True, help="also calculate the frequencies")
    s.add_argument("--grids_level", type=int, help="integration grid, 0 to 9 (default: 3)")
    s.add_argument("--conv_tol", type=float, help="SCF convergence in hartree (default: 1e-9)")
    s.add_argument("--max_cycle", type=int, help="maximum number of SCF cycles (default: 100)")
    s.add_argument("--task_id", help="name of the result files")
    r.add_argument("--output", default="adaqc_results", help="folder of the results (default: adaqc_results)")
    r.add_argument("--engine", choices=list(_launcher.ENGINES), default="adaqc", help="adaqc (default), or stock for unmodified GPU4PySCF")
    r.add_argument("--force_rerun", action="store_true", help="calculate converged tasks again")
    r.add_argument("--force_input_gate", action="store_true", help="calculate structures that fail the input check")
    r.add_argument("--force_slow_host", action="store_true", help="run on a computer below the minimum requirements")
    r.add_argument("--gate_override", metavar="CHECK", default="", help="ignore one requirement: vram, ram, vcpu, disk, cpu or pcie")
    args = parser.parse_args(argv)
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_IGN:  # nohup ignores SIGHUP, and that must stay so
            signal.signal(number, interrupt)
    try:
        if args.command == "check":
            return check()
        results = run_many(
            choose_tasks(args), same_exchange=False, engine=args.engine, output=args.output, force=args.force_rerun,
            force_input_gate=args.force_input_gate, force_slow_host=args.force_slow_host, gate_override=args.gate_override,
        )
    except InputError as error:
        print(f"Please correct the input:\n{error}", file=sys.stderr)
        return 1
    except AdaQCError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. The finished tasks are saved. Run the same command again to continue.", file=sys.stderr)
        return 130
    failed = [x for x in results if not x.converged]
    print(f"\n{len(results) - len(failed)} of {len(results)} tasks converged.")
    for x in failed:
        print(f"  {x.task_id}: {x.failure}")
    if len(results) == 1 and not failed:
        print(f"Energy: {results[0].energy:.8f} hartree")
    print(f"Results: {results[0].log.parent.parent / 'results.csv'}")
    return 1 if failed else 0
