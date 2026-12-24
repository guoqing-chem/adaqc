"""Unified fixed-width single-line task progress and summary logger.

All batch runs use this module to print aligned, real-time single-line task
summaries with a fixed core schema plus optional trailing metric columns.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _fmt_float(val: Optional[float], width: int, prec: int, suffix: str = "", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return f"{'N/A':>{width}}{suffix}"
    sign_flag = "+" if signed else ""
    return f"{float(val):{sign_flag}{width}.{prec}f}{suffix}"


def format_task_summary_line(
    idx: int,
    total: int,
    task_id: str,
    nao: int,
    status: str,
    steady_s: Optional[float] = None,
    peak_mem_gb: Optional[float] = None,
    extras: Optional[Sequence[Tuple[str, str]]] = None,
    id_width: int = 52,
) -> str:
    """Format a standardized fixed-width single-line task execution summary.

    Example:
        [  1/  9] aspirin_df_dft_wb97m_v_aug_cc_pvtz                   | nao= 782 | status=CONVERGED        | steady=  18.421s | mem= 3.412G | tier=HOST_STREAMING
    """
    idx_w = max(3, len(str(max(int(total), 1))))
    tid_str = str(task_id)
    if len(tid_str) > id_width:
        tid_str = tid_str[: id_width - 3] + "..."

    steady_str = _fmt_float(steady_s, width=8, prec=3, suffix="s")
    mem_str = _fmt_float(peak_mem_gb, width=6, prec=3, suffix="G")

    parts = [
        f"[{int(idx):{idx_w}d}/{int(total):{idx_w}d}] {tid_str:<{id_width}s}",
        f"nao={int(nao):4d}",
        f"status={str(status):<16s}",
        f"steady={steady_str}",
        f"mem={mem_str}",
    ]
    if extras:
        for key, val in extras:
            parts.append(f"{key}={val}")
    return " | ".join(parts)


def format_reaction_summary_line(
    idx: int,
    total: int,
    rxn_id: str,
    de_test_kcal: float,
    de_ref_kcal: float,
    err_kcal: float,
    passed: bool,
    id_width: int = 38,
) -> str:
    """Format an aligned single-line stoichiometric reaction error audit row."""
    idx_w = max(2, len(str(max(int(total), 1))))
    rid_str = str(rxn_id)
    if len(rid_str) > id_width:
        rid_str = rid_str[: id_width - 3] + "..."
    verdict = "PASS" if passed else "FAIL"
    return (
        f"[RXN {int(idx):{idx_w}d}/{int(total):{idx_w}d}] {rid_str:<{id_width}s} | "
        f"dE_test={de_test_kcal:+9.4f}kcal | dE_ref={de_ref_kcal:+9.4f}kcal | "
        f"err={err_kcal:+8.4f}kcal | {verdict}"
    )


def geometric_mean(values: Iterable[float]) -> Optional[float]:
    """Compute geometric mean of strictly positive ratios."""
    pos = [float(v) for v in values if v is not None and float(v) > 0.0 and math.isfinite(float(v))]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


class TaskProgressLogger:
    """Stateful real-time single-line logger with end-of-batch summary banner."""

    def __init__(self, stage_label: str, total_tasks: int, id_width: int = 52) -> None:
        self.stage_label = str(stage_label)
        self.total_tasks = int(total_tasks)
        self.id_width = int(id_width)
        self.records: List[Dict[str, Any]] = []

    def log_task(
        self,
        idx: int,
        task_id: str,
        nao: int,
        status: str,
        steady_s: Optional[float] = None,
        peak_mem_gb: Optional[float] = None,
        extras: Optional[Sequence[Tuple[str, str]]] = None,
        baseline_status: Optional[str] = None,
        delta_e_kcal: Optional[float] = None,
        speedup: Optional[float] = None,
    ) -> str:
        line = format_task_summary_line(
            idx=idx,
            total=self.total_tasks,
            task_id=task_id,
            nao=nao,
            status=status,
            steady_s=steady_s,
            peak_mem_gb=peak_mem_gb,
            extras=extras,
            id_width=self.id_width,
        )
        print(line, flush=True)
        self.records.append(
            {
                "task_id": task_id,
                "status": status,
                "steady_s": steady_s,
                "peak_mem_gb": peak_mem_gb,
                "baseline_status": baseline_status,
                "delta_e_kcal": delta_e_kcal,
                "speedup": speedup,
            }
        )
        return line

    def print_summary_banner(self) -> Dict[str, Any]:
        """Print a compact end-of-batch summary banner and return aggregate stats."""
        total = len(self.records)
        converged = sum(1 for r in self.records if r["status"] == "CONVERGED")
        rescued = sum(
            1
            for r in self.records
            if r["status"] == "CONVERGED"
            and r.get("baseline_status") in ("OOM", "ERROR", "TIMEOUT", "SCF_NOT_CONVERGED")
        )
        abs_errs = [
            abs(float(r["delta_e_kcal"]))
            for r in self.records
            if r.get("delta_e_kcal") is not None and math.isfinite(float(r["delta_e_kcal"]))
        ]
        max_err = max(abs_errs) if abs_errs else None
        gmean_spd = geometric_mean(
            float(r["speedup"]) for r in self.records if r.get("speedup") is not None
        )
        total_steady = sum(
            float(r["steady_s"])
            for r in self.records
            if r.get("steady_s") is not None and math.isfinite(float(r["steady_s"]))
        )

        sep = "-" * 112
        print(sep, flush=True)
        err_txt = f"{max_err:.5f} kcal/mol" if max_err is not None else "N/A"
        spd_txt = f"{gmean_spd:.2f}x" if gmean_spd is not None else "N/A"
        print(
            f"[{self.stage_label} SUMMARY] CONVERGED={converged}/{total} | "
            f"RESCUED={rescued} | Max|dE|={err_txt} | GeoMeanSpeedup={spd_txt} | "
            f"TotalSteady={total_steady:.2f}s",
            flush=True,
        )
        print(sep, flush=True)
        return {
            "total": total,
            "converged": converged,
            "rescued": rescued,
            "max_abs_delta_e_kcal": round(max_err, 6) if max_err is not None else None,
            "geomean_speedup": round(gmean_spd, 4) if gmean_spd is not None else None,
            "total_steady_s": round(total_steady, 3),
        }
