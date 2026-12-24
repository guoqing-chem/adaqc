"""AdaQC: hardware-adaptive quantum chemistry on GPUs.

    import adaqc

    result = adaqc.run("molecule.xyz", method="df-dft", xc="b3lyp", basis="def2-tzvp", grad=True)
    print(result.energy)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import _launcher
from ._launcher import AdaQCError, InputError

__version__ = "1.0"
__all__ = ["run", "run_many", "Result", "AdaQCError", "InputError"]


@dataclass
class Result:
    """The outcome of one calculation. Values that were not calculated are None."""

    task_id: str
    converged: bool
    failure: str                       # why the calculation failed, empty when it converged
    energy: Optional[float]            # total energy, hartree
    gradient: Any = field(repr=False)  # NumPy array (atoms, 3), hartree/bohr
    frequencies: Optional[List[float]] = field(repr=False)  # cm-1, imaginary ones are negative
    exchange: str                      # density-fitted, exact or none
    time: Optional[float]              # seconds, without the compilation of kernels
    log: Path                          # output of PySCF
    data: Dict[str, Any] = field(repr=False)  # all values of the row in results.csv


def _result(saved, target):
    row = _launcher.table_row(saved)
    name, converged = row["task_id"], row["status"] == "converged"
    data = {k: None if v == "" else v for k, v in row.items()}
    gradient, frequencies = None, None
    if converged and saved["task"]["grad"]:
        import numpy

        gradient = numpy.load(target / "gradients" / f"{name}.npy")
    if converged and saved["task"]["hessian"]:
        frequencies = json.loads((target / "hessians" / f"{name}.json").read_text(encoding="utf-8"))["frequencies_cm1"]
    return Result(
        task_id=name, converged=converged, failure=row["failure"], energy=data.get("energy_hartree"), gradient=gradient,
        frequencies=frequencies, exchange=row["exchange"], time=data["time_s"], log=target / "logs" / f"{name}.log", data=data,
    )


def run(xyz=None, *, atom=None, method="df-dft", xc=None, basis="def2-tzvp", charge=0, spin=0, solvent="none", grad=False, hessian=False,
        grids_level=3, conv_tol=1e-9, max_cycle=100, task_id=None, **options) -> Result:
    """Calculate one molecule and return its Result.

    xyz         structure file, coordinates in angstrom
    atom        coordinates in angstrom instead of a file: "O 0 0 0; H 0 0 0.96; H 0.93 0 -0.24"
                or [("O", (0, 0, 0)), ("H", (0, 0, 0.96)), ("H", (0.93, 0, -0.24))]
    method      df-dft (DFT with density fitting), direct-dft (DFT without it), df-mp2 or dh-dft (double hybrid)
    xc          functional, b3lyp by default; df-mp2 always uses hf, dh-dft needs a double hybrid
    basis       basis set; the def2 core potentials for heavy elements are added automatically
    charge      total charge
    spin        number of unpaired electrons
    solvent     none, smd or ief-pcm; the solvent is water
    grad        also calculate the nuclear gradient
    hessian     also calculate the frequencies, with df-dft only and not together with grad
    task_id     name of the result files; by default it is made from the settings
    options     the options of run_many, except same_exchange

    A calculation that fails, for example because the GPU memory is full, returns a Result with
    converged=False. Wrong input raises InputError, a problem with the computer raises AdaQCError.
    """
    task = dict(
        method=method, basis=basis, charge=charge, spin=spin, solvent=solvent, grad=grad, hessian=hessian,
        grids_level=grids_level, conv_tol=conv_tol, max_cycle=max_cycle,
    )
    for key, value in (("xyz", xyz), ("atom", atom), ("xc", xc), ("task_id", task_id)):
        if value is not None:
            task[key] = value
    return run_many([task], same_exchange=False, **options)[0]


def run_many(tasks, *, same_exchange=True, engine="adaqc", output="adaqc_results", force=False, force_input_gate=False,
             force_slow_host=False, gate_override="", verbose=True) -> List[Result]:
    """Calculate several molecules and return their Results in the same order.

    tasks             list of dictionaries with the settings of run, for example
                      [{"xyz": "a.xyz", "basis": "def2-svp"}, {"xyz": "b.xyz", "basis": "def2-svp"}]
    same_exchange     use one exchange algorithm for all tasks, so that their energies can be subtracted.
                      Tasks with a "group" of their own are only matched within that group.
                      Set it to False for molecules that are not compared with each other.
    engine            adaqc, or stock for unmodified GPU4PySCF
    output            folder of the results; converged results in it are used again
    force             calculate converged tasks again
    force_input_gate  calculate structures that fail the input check
    force_slow_host   run on a computer below the minimum requirements
    gate_override     ignore one requirement: vram, ram, vcpu, disk, cpu or pcie
    verbose           show the progress
    """
    listed = [dict(t) if isinstance(t, dict) else t for t in tasks]
    if same_exchange and len(listed) > 1:
        for t in listed:
            if isinstance(t, dict):
                t.setdefault("group", "run_many")
    checked, target, saved = _launcher.run_tasks(
        listed, engine=engine, output=output, force=force, force_input_gate=force_input_gate,
        force_slow_host=force_slow_host, gate_override=gate_override, verbose=verbose,
    )
    return [_result(saved[t["task_id"]], target) for t in checked]
