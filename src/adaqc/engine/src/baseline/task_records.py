"""Shared helpers for task records: log timings, saved-file checks and the summary table."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SUMMARY_COLUMNS = [
    "task_id",
    "mol_id",
    "domain",
    "op_class",
    "scale_tier",
    "hw_id",
    "gpu_name",
    "compute_cap",
    "solver_mode",
    "record_origin",
    "pyscf_version",
    "gpu4pyscf_version",
    "method",
    "xc",
    "basis",
    "solvent",
    "charge",
    "spin",
    "grad_requested",
    "hess_requested",
    "status",
    "natoms",
    "nao",
    "max_l",
    "cond_s",
    "scf_converged",
    "scf_cycles",
    "e_scf_eh",
    "e_corr_eh",
    "e_tot_eh",
    "t_total_s",
    "t_jit_compile_s",
    "t_steady_s",
    "t_scf_s",
    "t_mp2_s",
    "t_grad_s",
    "t_hess_s",
    "peak_mem_gb",
    "grad_file",
    "grad_rms_eh_bohr",
    "grad_max_eh_bohr",
    "hess_file",
    "n_imag",
    "lowest_freq_cm1",
    "zpe_eh",
    "avg_power_w",
    "peak_power_w",
    "energy_joules",
    "energy_kwh",
    "error_msg",
    "timestamp_utc",
]

_TIME_RE_PAIR = re.compile(
    r"CPU time for\s+(.+?)\s+([-+]?\d*\.?\d+)\s*sec,\s*wall time\s+([-+]?\d*\.?\d+)\s*sec",
    re.IGNORECASE,
)


def parse_pyscf_log_text(log_text: str) -> Dict[str, Any]:
    """Extract stage wall-clock breakdown timings from a PySCF/GPU4PySCF log."""
    t_init = 0.0
    t_jk = 0.0
    t_vxc = 0.0
    t_eigh = 0.0
    for match in _TIME_RE_PAIR.finditer(log_text):
        label = match.group(1).strip().lower()
        wall_s = float(match.group(3))
        if any(
            k in label
            for k in (
                "init guess",
                "initial guess",
                "int1e",
                "hcore",
                "initialize",
                "make_grids",
                "build grids",
                "build_cderi",
                "df.build",
                "cholesky",
                "3c2e",
            )
        ):
            t_init += wall_s
        elif any(k in label for k in ("vxc", "nr_rks", "nr_uks", "nr_nlc", "xc", "vv10", "eval_xc")):
            t_vxc += wall_s
        elif any(k in label for k in ("vj", "vk", "get_jk", "get_j", "get_k", "veff", "vhf", "j_engine", "k_engine")):
            t_jk += wall_s
        elif any(k in label for k in ("eigh", "eig", "diag", "scf_diag", "canonical")):
            t_eigh += wall_s
    return {
        "t_init_log_s": round(t_init, 6),
        "t_jk_log_s": round(t_jk, 6),
        "t_vxc_log_s": round(t_vxc, 6),
        "t_eigh_log_s": round(t_eigh, 6),
    }


def _major_minor(version_str: Optional[str]) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def is_record_artifacts_complete(rec: Dict[str, Any], task: Dict[str, Any], out_dir: Path) -> bool:
    """Return True if a recorded converged task also has its persisted derivative tensors on disk."""
    if rec.get("status") != "CONVERGED":
        return True
    tid = str(task["task_id"])
    if bool(task.get("grad", False)):
        grad_rel = rec.get("grad_file") or f"grads/{tid}.grad.npy"
        if not (out_dir / grad_rel).is_file():
            return False
    if bool(task.get("hessian", False)):
        hess_rel = rec.get("hess_file") or f"hessians/{tid}.hess.json"
        if not (out_dir / hess_rel).is_file():
            return False
    return True


def write_summary_csv(records_by_id: Dict[str, Dict[str, Any]], ordered_task_ids: List[str], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for tid in ordered_task_ids:
            if tid not in records_by_id:
                continue
            rec = records_by_id[tid]
            writer.writerow({col: rec.get(col) for col in SUMMARY_COLUMNS})
    tmp_csv.replace(csv_path)
