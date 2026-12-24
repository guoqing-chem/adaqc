#!/usr/bin/env python3
"""AdaQC task runner (`src/harness/task_pack_runner.py`).

Checks the hardware, installs the pinned software stack, prepares the GPU kernels and runs
the tasks:

  1. The algorithm package (`adaqc-1.0.tar.gz`) holds the solver, stock-baseline and
     kernel-warmup modules listed in `checksums.json`, the JoltQC source tree, reference
     shell-cover metadata, and this runner.
  2. The task input is a folder, a `.json` file or a `task_pack_<name>.tar.gz` archive with
     `tasks.json`, `.xyz` structures and an optional `reactions.json`. Only `task_id` and
     `xyz` are required; basis-set and sparsity data are completed with PySCF.
  3. Phase 0 compiles the kernels of the GPU architecture (`sm_XX`) in a clean child process
     outside the task timing. Phase 1 runs the tasks with a checkpoint after each task.
     Phase 2 writes two archives into the working folder:
       (a) `adaptive_accelerated_<hw_id>.tar.gz` (or `traditional_baseline_<hw_id>.tar.gz`)
       (b) `<sm_XX>_full_cache_<hw_id>.tar.gz` (+ `.manifest.json` sidecar),
           only when ADAQC_KERNEL_ARCHIVE=1.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import site
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _THIS_DIR.parent
_REPO_DIR = _SRC_DIR.parent
for _p in (str(_REPO_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


ALGORITHM_ARCHIVE_DEFAULT_NAME = "adaqc-1.0.tar.gz"
INITIAL_TASK_PACK_DEFAULT_NAME = "task_pack_benchmark.tar.gz"

HEAVY_ELEMENTS_GT36 = {
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_host_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def _detect_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _detect_disk_free_gb(target_dir: Path) -> float:
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(str(target_dir))
        return round(usage.free / (1024.0 ** 3), 2)
    except OSError:
        return 0.0


def verify_module_checksums(project_root: Path, freeze_manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Verify every solver, baseline and warmup module against the SHA-256 list."""
    candidates = []
    if freeze_manifest_path is not None:
        candidates.append(freeze_manifest_path)
    candidates.append(project_root / "checksums.json")
    manifest_file = next((p for p in candidates if p.is_file()), None)
    if manifest_file is None:
        raise FileNotFoundError(
            f"Missing checksums.json under {project_root}. Cannot verify the AdaQC modules."
        )

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected_map: Dict[str, str] = dict(manifest.get("module_sha256", {}))
    if len(expected_map) != int(manifest.get("module_count", 0)):
        raise RuntimeError(f"Corrupted checksums.json: module_count mismatch ({len(expected_map)}).")

    mismatches: List[str] = []
    for rel_path, exp_sha in sorted(expected_map.items()):
        mod_path = project_root / rel_path
        if not mod_path.is_file():
            mismatches.append(f"{rel_path}: MISSING")
            continue
        got_sha = _sha256_file(mod_path)
        if got_sha != exp_sha:
            mismatches.append(f"{rel_path}: expected {exp_sha[:12]}..., got {got_sha[:12]}...")

    if mismatches:
        raise RuntimeError(
            "AdaQC module checksum verification FAILED:\n  - " + "\n  - ".join(mismatches)
        )

    return {
        "verified": True,
        "solver_version": str(manifest.get("solver_version", "")),
        "module_count": len(expected_map),
        "manifest_path": str(manifest_file),
    }


def build_universal_algorithm_package(repo_root: Path, out_archive_path: Path) -> Dict[str, Any]:
    """Package the modules listed in checksums.json, JoltQC and this runner into a .tar.gz."""
    freeze_check = verify_module_checksums(repo_root)
    freeze_manifest_src = Path(freeze_check["manifest_path"])
    freeze_data = json.loads(freeze_manifest_src.read_text(encoding="utf-8"))

    joltqc_root = repo_root / "third_party" / "JoltQC"
    if not (joltqc_root / "jqc" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Missing read-only JoltQC runtime tree at {joltqc_root}. Required for offline RIJ-MixedK deployment."
        )

    bench_src = repo_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json"
    if not bench_src.is_file():
        bench_src = repo_root / "src" / "harness" / "reference_set_cover" / "initial_benchmark.json"
    cat_src = repo_root / "benchmarks" / "molecule_catalog.json"
    if not cat_src.is_file():
        cat_src = repo_root / "src" / "harness" / "reference_set_cover" / "molecule_catalog.json"
    if not bench_src.is_file() or not cat_src.is_file():
        raise FileNotFoundError("Missing initial_benchmark.json or molecule_catalog.json for warmup set-cover metadata.")

    out_archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_archive_path.with_suffix(out_archive_path.suffix + ".tmp")

    packaged_files: List[str] = []
    with tarfile.open(tmp_tar, "w:gz", compresslevel=9) as tf:
        # 1. checksums.json at archive root
        tf.add(str(freeze_manifest_src), arcname="checksums.json")
        packaged_files.append("checksums.json")

        # 2. Every Python module listed in the manifest
        for rel_mod in sorted(freeze_data["module_sha256"].keys()):
            src_p = repo_root / rel_mod
            tf.add(str(src_p), arcname=rel_mod)
            packaged_files.append(rel_mod)

        # 3. Add outer task-pack orchestrator, parallel NVRTC precompiler, and cycle-safe runtime shim
        for helper_rel in (
            "src/harness/task_pack_runner.py",
            "src/harness/parallel_nvrtc_precompiler.py",
            "src/harness/runtime_shims/sitecustomize.py",
            "src/harness/capability_probe.py",
            "src/harness/capability_reference.json",
        ):
            helper_src = repo_root / helper_rel
            tf.add(str(helper_src), arcname=helper_rel)
            packaged_files.append(helper_rel)

        # 4. Add reference shell-tuple set-cover metadata (metadata only, zero workload .xyz coupling)
        tf.add(str(bench_src), arcname="src/harness/reference_set_cover/initial_benchmark.json")
        tf.add(str(cat_src), arcname="src/harness/reference_set_cover/molecule_catalog.json")
        packaged_files.extend(
            [
                "src/harness/reference_set_cover/initial_benchmark.json",
                "src/harness/reference_set_cover/molecule_catalog.json",
            ]
        )

        # 5. Add clean read-only JoltQC CUDA/Python source tree (excluding .git, benchmarks, examples, __pycache__)
        skip_parts = {".git", ".github", "benchmarks", "examples", "__pycache__", "joltqc.egg-info"}
        for p in sorted(joltqc_root.rglob("*")):
            if not p.is_file():
                continue
            rel_j = p.relative_to(joltqc_root)
            if any(part in skip_parts for part in rel_j.parts) or p.name.endswith((".pyc", ".pyo")):
                continue
            arc_j = f"third_party/JoltQC/{rel_j.as_posix()}"
            tf.add(str(p), arcname=arc_j)
            packaged_files.append(arc_j)

        # 6. Embed package manifest
        pkg_meta = {
            "package_type": "adaqc_algorithm_package",
            "solver_version": freeze_data["solver_version"],
            "module_count": len(freeze_data["module_sha256"]),
            "total_packaged_files": len(packaged_files) + 1,
            "joltqc_bundled": True,
            "parallel_nvrtc_precompiler": True,
            "created_utc": _utc_now(),
        }
        meta_bytes = (json.dumps(pkg_meta, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        ti = tarfile.TarInfo(name="package_info.json")
        ti.size = len(meta_bytes)
        ti.mtime = int(time.time())
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(meta_bytes))
        packaged_files.append("package_info.json")

    tmp_tar.replace(out_archive_path)
    size_kb = round(out_archive_path.stat().st_size / 1024.0, 2)
    return {
        "archive_path": str(out_archive_path),
        "size_kb": size_kb,
        "sha256": _sha256_file(out_archive_path),
        "total_files": len(packaged_files),
        "solver_version": freeze_data["solver_version"],
    }


def build_task_pack_archive(
    out_archive_path: Path,
    tasks_json_path: Path,
    molecules_root: Path,
    pack_name: str = "initial_benchmark",
    reactions_json_path: Optional[Path] = None,
    molecule_catalog_path: Optional[Path] = None,
    description: str = "",
) -> Dict[str, Any]:
    """Package a self-contained, pluggable workload task pack (`tasks.json` + `molecules/*.xyz` + optional reactions)."""
    raw_tasks_obj = json.loads(tasks_json_path.read_text(encoding="utf-8"))
    if isinstance(raw_tasks_obj, dict) and "tasks" in raw_tasks_obj:
        raw_tasks = list(raw_tasks_obj["tasks"])
        pack_desc = description or str(raw_tasks_obj.get("description", ""))
        pack_ver = str(raw_tasks_obj.get("version", "1.0"))
    elif isinstance(raw_tasks_obj, list):
        raw_tasks = list(raw_tasks_obj)
        pack_desc = description or f"Custom quantum chemistry task pack ({pack_name})."
        pack_ver = "1.0"
    else:
        raise ValueError(f"Unsupported tasks JSON structure in {tasks_json_path}")

    normalized_tasks: List[Dict[str, Any]] = []
    xyz_sources: Dict[str, Path] = {}

    for t in raw_tasks:
        t_copy = dict(t)
        raw_xyz = str(t_copy["xyz"]).strip()
        xyz_bname = Path(raw_xyz).name
        candidates = [
            molecules_root / raw_xyz,
            molecules_root / xyz_bname,
            tasks_json_path.parent / raw_xyz,
            tasks_json_path.parent / "molecules" / xyz_bname,
        ]
        src_xyz = next((p for p in candidates if p.is_file() and p.stat().st_size > 0), None)
        if src_xyz is None:
            raise FileNotFoundError(f"Task '{t_copy.get('task_id')}' references missing .xyz file '{raw_xyz}'.")
        xyz_sources[xyz_bname] = src_xyz
        t_copy["xyz"] = f"molecules/{xyz_bname}"
        normalized_tasks.append(t_copy)

    reactions_list: List[Dict[str, Any]] = []
    if reactions_json_path is not None and reactions_json_path.is_file():
        raw_rxn = json.loads(reactions_json_path.read_text(encoding="utf-8"))
        reactions_list = list(raw_rxn["reactions"]) if isinstance(raw_rxn, dict) and "reactions" in raw_rxn else list(raw_rxn)

    out_archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_archive_path.with_suffix(out_archive_path.suffix + ".tmp")

    with tarfile.open(tmp_tar, "w:gz", compresslevel=9) as tf:
        pack_manifest = {
            "package_type": "adaqc_task_pack",
            "pack_name": pack_name,
            "version": pack_ver,
            "description": pack_desc,
            "num_tasks": len(normalized_tasks),
            "num_unique_molecules": len(xyz_sources),
            "num_reactions": len(reactions_list),
            "created_utc": _utc_now(),
        }
        for arc_name, obj in (
            ("pack_manifest.json", pack_manifest),
            (
                "tasks.json",
                {
                    "benchmark_name": pack_name,
                    "version": pack_ver,
                    "description": pack_desc,
                    "num_tasks": len(normalized_tasks),
                    "num_reactions": len(reactions_list),
                    "tasks": normalized_tasks,
                },
            ),
            (
                "reactions.json",
                {
                    "num_reactions": len(reactions_list),
                    "reactions": reactions_list,
                },
            ),
        ):
            b = (json.dumps(obj, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(name=arc_name)
            ti.size = len(b)
            ti.mtime = int(time.time())
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(b))

        if molecule_catalog_path is not None and molecule_catalog_path.is_file():
            tf.add(str(molecule_catalog_path), arcname="molecule_catalog.json")

        for bname, src_p in sorted(xyz_sources.items()):
            tf.add(str(src_p), arcname=f"molecules/{bname}")

    tmp_tar.replace(out_archive_path)
    size_kb = round(out_archive_path.stat().st_size / 1024.0, 2)
    return {
        "archive_path": str(out_archive_path),
        "pack_name": pack_name,
        "size_kb": size_kb,
        "sha256": _sha256_file(out_archive_path),
        "num_tasks": len(normalized_tasks),
        "num_unique_molecules": len(xyz_sources),
        "num_reactions": len(reactions_list),
    }


def _parse_xyz_elements_and_coords(xyz_path: Path) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    # Header-aware: the comment line right after the atom-count line may be empty, so the
    # header is located on the raw lines before blank lines are dropped (an empty comment
    # line must never cause the first atom to be skipped).
    raw_lines = xyz_path.read_text(encoding="utf-8").splitlines()
    first = next((i for i, ln in enumerate(raw_lines) if ln.strip()), None)
    body_lines: List[str] = []
    if first is not None:
        try:
            int(raw_lines[first].split()[0])
            body_lines = raw_lines[first + 2 :]
        except ValueError:
            body_lines = raw_lines[first:]
    lines = [ln.strip() for ln in body_lines if ln.strip()]
    elems: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4:
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                elems.append(parts[0])
                coords.append((x, y, z))
            except ValueError:
                continue
    if not elems:
        raise ValueError(f"Could not parse atomic Cartesian coordinates from {xyz_path}")
    return elems, coords


def _fill_empty_xyz_comment(xyz_path: Path) -> bool:
    """Fill an empty XYZ comment line in a mounted copy so downstream readers that drop blank
    lines before skipping the two header lines (for example the shared ECP resolver) keep the
    first atom. Coordinates are left byte-identical; returns True when the file was changed."""
    raw = xyz_path.read_bytes()
    lines = raw.split(b"\n")
    if len(lines) < 3:
        return False
    try:
        int(lines[0].split()[0])
    except (ValueError, IndexError):
        return False
    if lines[1].strip():
        return False
    eol = b"\r" if lines[1].endswith(b"\r") else b""
    note = f"{xyz_path.stem} (empty XYZ comment line filled at task-pack mount)"
    lines[1] = note.encode("ascii", "replace") + eol
    xyz_path.write_bytes(b"\n".join(lines))
    return True


def _compute_pair_frac_lt6a(coords: Sequence[Tuple[float, float, float]]) -> float:
    n = len(coords)
    if n <= 1:
        return 1.0
    close_pairs = 0
    total_pairs = 0
    for i in range(n):
        xi, yi, zi = coords[i]
        for j in range(i + 1, n):
            dx = xi - coords[j][0]
            dy = yi - coords[j][1]
            dz = zi - coords[j][2]
            total_pairs += 1
            if (dx * dx + dy * dy + dz * dz) < 36.0:
                close_pairs += 1
    return round(float(close_pairs) / float(total_pairs), 4) if total_pairs > 0 else 1.0


def _infer_op_class(task: Dict[str, Any], max_l: int) -> str:
    method_l = str(task.get("method", "df-dft")).lower()
    basis_l = str(task.get("basis", "def2-tzvp")).lower()
    solv_l = str(task.get("solvent", "none") or "none").lower()
    if bool(task.get("hessian", False)):
        return "O4_analytic_hessian"
    if bool(task.get("grad", False)):
        return "O3_analytic_gradient"
    if method_l in ("df-mp2", "scs-df-mp2", "dh-dft"):
        return "O5_mp2_double_hybrid"
    if method_l == "direct-dft":
        return "O6_direct_dft"
    if solv_l not in ("", "none"):
        return "O7_implicit_solvent"
    if max_l >= 4 and ("qzvp" in basis_l or "aug-" in basis_l or "pcseg-2" in basis_l):
        return "O8_extreme_basis_qzvp_diffuse"
    if "aug-cc-" in basis_l or "pcseg-2" in basis_l:
        return "O8_extreme_basis_qzvp_diffuse"
    if int(task.get("spin", 0)) != 0:
        return "O2_open_shell_uks"
    return "O1_closed_shell_scf"


def _infer_scale_tier(nao: int) -> str:
    if nao < 150:
        return "T1_tiny_lt150"
    if nao < 500:
        return "T2_small_150_500"
    if nao < 1200:
        return "T3_medium_500_1200"
    if nao <= 2500:
        return "T4_large_1200_2500"
    return "T5_wall_gt2500"


def _autocomplete_task_metadata(task: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    """Populate missing derived geometric/basis fields for user-authored custom tasks via PySCF gto.Mole."""
    out = dict(task)
    tid = str(out["task_id"]).strip()
    xyz_rel = str(out["xyz"]).strip()
    xyz_abs = project_root / xyz_rel
    if not (xyz_abs.is_file() and xyz_abs.stat().st_size > 0):
        raise FileNotFoundError(f"Task '{tid}' missing .xyz file at {xyz_abs}")

    out.setdefault("mol_id", Path(xyz_rel).stem)
    out.setdefault("method", "df-dft")
    out.setdefault("xc", "b3lyp")
    out.setdefault("basis", "def2-tzvp")
    out.setdefault("solvent", "none")
    out["charge"] = int(out.get("charge", 0))
    out["spin"] = int(out.get("spin", 0))
    out["grad"] = bool(out.get("grad", False))
    out["hessian"] = bool(out.get("hessian", False))
    out.setdefault("grids_level", 3)
    out.setdefault("conv_tol", 1e-9)
    out.setdefault("max_cycle", 100)

    need_mol_parse = any(
        k not in out or out[k] is None
        for k in ("natoms", "nao", "max_l", "max_nprim", "pair_frac_lt6a", "ecp")
    )
    if need_mol_parse:
        from pyscf import gto

        elems, coords = _parse_xyz_elements_and_coords(xyz_abs)
        basis_str = str(out["basis"])
        ecp_val = str(out.get("ecp", "") or "").strip()
        if not ecp_val and basis_str.lower().startswith("def2-") and any(e in HEAVY_ELEMENTS_GT36 for e in elems):
            ecp_val = "def2-ecp"
        out["ecp"] = ecp_val

        mol = gto.M(
            atom=str(xyz_abs),
            basis=basis_str,
            ecp=ecp_val or {},
            charge=out["charge"],
            spin=out["spin"],
            verbose=0,
        )
        out["natoms"] = int(mol.natm)
        out["nao"] = int(mol.nao_nr())
        out["max_l"] = max((int(mol.bas_angular(i)) for i in range(mol.nbas)), default=0)
        out["max_nprim"] = max((int(mol.bas_nprim(i)) for i in range(mol.nbas)), default=1)
        out["pair_frac_lt6a"] = _compute_pair_frac_lt6a(coords)
        del mol

    out.setdefault("domain", "M_custom_user_workload")
    out.setdefault("op_class", _infer_op_class(out, int(out["max_l"])))
    out.setdefault("scale_tier", _infer_scale_tier(int(out["nao"])))
    return out


def mount_pluggable_task_pack(project_root: Path, task_pack_path: Path) -> Dict[str, Any]:
    """Extract or mount any pluggable task pack (.tar.gz, folder, or .json) into project_root cleanly."""
    if not task_pack_path.exists():
        raise FileNotFoundError(f"Task pack not found: {task_pack_path}")

    # Ensure reference set-cover metadata exists at canonical initial_benchmark path so
    # resolve_project_root() and warmup_jit_cache.verify_benchmark_shell_set_cover() always pass.
    ref_dir = project_root / "src" / "harness" / "reference_set_cover"
    canon_init_json = project_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json"
    canon_cat_json = project_root / "benchmarks" / "molecule_catalog.json"
    if not canon_init_json.is_file() and (ref_dir / "initial_benchmark.json").is_file():
        canon_init_json.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref_dir / "initial_benchmark.json", canon_init_json)
    if not canon_cat_json.is_file() and (ref_dir / "molecule_catalog.json").is_file():
        canon_cat_json.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref_dir / "molecule_catalog.json", canon_cat_json)

    stage_extract = Path(tempfile.mkdtemp(prefix="qc_task_pack_mount_"))
    try:
        if task_pack_path.is_file() and (
            task_pack_path.name.endswith(".tar.gz") or task_pack_path.name.endswith(".tgz")
        ):
            with tarfile.open(task_pack_path, "r:gz") as tf:
                tf.extractall(stage_extract)
            src_root = stage_extract
            entries = [p for p in stage_extract.iterdir() if not p.name.startswith(".")]
            if len(entries) == 1 and entries[0].is_dir() and not (stage_extract / "tasks.json").is_file():
                src_root = entries[0]
        elif task_pack_path.is_dir():
            src_root = task_pack_path
        elif task_pack_path.is_file() and task_pack_path.suffix == ".json":
            src_root = task_pack_path.parent
        else:
            raise ValueError(f"Unsupported task pack format: {task_pack_path}")

        pack_meta: Dict[str, Any] = {}
        if (src_root / "pack_manifest.json").is_file():
            pack_meta = json.loads((src_root / "pack_manifest.json").read_text(encoding="utf-8"))

        tasks_candidate = (
            task_pack_path
            if (task_pack_path.is_file() and task_pack_path.suffix == ".json")
            else next(
                (
                    p
                    for p in (
                        src_root / "tasks.json",
                        src_root / "initial_benchmark.json",
                        src_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json",
                    )
                    if p.is_file()
                ),
                None,
            )
        )
        if tasks_candidate is None:
            raise FileNotFoundError(
                f"Task pack '{task_pack_path}' does not contain tasks.json (or initial_benchmark.json)."
            )

        raw_tasks_payload = json.loads(tasks_candidate.read_text(encoding="utf-8"))
        if isinstance(raw_tasks_payload, dict) and "tasks" in raw_tasks_payload:
            raw_tasks = list(raw_tasks_payload["tasks"])
            inferred_name = str(
                pack_meta.get("pack_name")
                or raw_tasks_payload.get("benchmark_name")
                or re.sub(r"^task_pack_", "", task_pack_path.name.split(".")[0])
            )
        elif isinstance(raw_tasks_payload, list):
            raw_tasks = list(raw_tasks_payload)
            inferred_name = str(
                pack_meta.get("pack_name")
                or re.sub(r"^task_pack_", "", task_pack_path.name.split(".")[0])
            )
        else:
            raise ValueError(f"Invalid tasks.json format inside {task_pack_path}")

        pack_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", inferred_name).strip("_") or "custom_pack"
        is_initial = pack_name == "initial_benchmark"
        mount_dir = (
            project_root / "benchmarks" / "initial_benchmark"
            if is_initial
            else project_root / "benchmarks" / "task_packs" / pack_name
        )
        mol_dest_dir = (
            project_root / "benchmarks" / "molecules"
            if is_initial
            else mount_dir / "molecules"
        )
        mol_dest_dir.mkdir(parents=True, exist_ok=True)
        mount_dir.mkdir(parents=True, exist_ok=True)

        unique_xyz: set[str] = set()
        comment_filled: set[str] = set()
        rewritten_tasks: List[Dict[str, Any]] = []
        for idx, raw_t in enumerate(raw_tasks):
            if "task_id" not in raw_t or "xyz" not in raw_t:
                raise ValueError(f"Task entry #{idx} missing required 'task_id' or 'xyz' field: {raw_t}")
            raw_xyz = str(raw_t["xyz"]).strip()
            bname = Path(raw_xyz).name
            xyz_cands = [
                src_root / raw_xyz,
                src_root / "molecules" / bname,
                src_root / "benchmarks" / "molecules" / bname,
                project_root / raw_xyz,
                project_root / "benchmarks" / "molecules" / bname,
            ]
            found_xyz = next((p for p in xyz_cands if p.is_file() and p.stat().st_size > 0), None)
            if found_xyz is None:
                raise FileNotFoundError(
                    f"Incomplete task pack '{task_pack_path}': missing .xyz file '{raw_xyz}' for task '{raw_t['task_id']}'."
                )
            dst_xyz = mol_dest_dir / bname
            if found_xyz.resolve() != dst_xyz.resolve():
                shutil.copy2(found_xyz, dst_xyz)
                if _fill_empty_xyz_comment(dst_xyz):
                    comment_filled.add(bname)
                    print(f"[MOUNT] Filled empty XYZ comment line in mounted copy of {bname}")
            rel_xyz_mounted = dst_xyz.relative_to(project_root).as_posix()
            unique_xyz.add(rel_xyz_mounted)

            t_upd = dict(raw_t)
            t_upd["xyz"] = rel_xyz_mounted
            rewritten_tasks.append(t_upd)

        completed_tasks = [_autocomplete_task_metadata(t, project_root) for t in rewritten_tasks]

        rxn_cand = next(
            (
                p
                for p in (
                    src_root / "reactions.json",
                    src_root / "reaction_definitions.json",
                    src_root / "benchmarks" / "reactions" / "reaction_definitions.json",
                )
                if p.is_file()
            ),
            None,
        )
        if rxn_cand is not None:
            raw_rxn = json.loads(rxn_cand.read_text(encoding="utf-8"))
            rxn_list = list(raw_rxn["reactions"]) if isinstance(raw_rxn, dict) and "reactions" in raw_rxn else list(raw_rxn)
        else:
            rxn_list = []

        rxn_dest = (
            project_root / "benchmarks" / "reactions" / "reaction_definitions.json"
            if is_initial
            else mount_dir / "reactions.json"
        )
        rxn_dest.parent.mkdir(parents=True, exist_ok=True)
        rxn_dest.write_text(
            json.dumps({"num_reactions": len(rxn_list), "reactions": rxn_list}, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

        if is_initial and (src_root / "molecule_catalog.json").is_file():
            shutil.copy2(src_root / "molecule_catalog.json", project_root / "benchmarks" / "molecule_catalog.json")

        tasks_dest = (
            project_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json"
            if is_initial
            else mount_dir / "tasks.json"
        )
        tasks_dest.write_text(
            json.dumps(
                {
                    "benchmark_name": pack_name,
                    "version": str(pack_meta.get("version", "1.0")),
                    "num_tasks": len(completed_tasks),
                    "num_reactions": len(rxn_list),
                    "tasks": completed_tasks,
                },
                indent=2,
                ensure_ascii=True,
            )
            + "\n",
            encoding="utf-8",
        )

        return {
            "pack_name": pack_name,
            "is_initial_benchmark": is_initial,
            "source_archive": str(task_pack_path),
            "benchmark_rel": tasks_dest.relative_to(project_root).as_posix(),
            "reactions_rel": rxn_dest.relative_to(project_root).as_posix(),
            "num_tasks": len(completed_tasks),
            "num_unique_xyz": len(unique_xyz),
            "num_reactions": len(rxn_list),
            "xyz_comment_filled": sorted(comment_filled),
        }
    finally:
        shutil.rmtree(stage_extract, ignore_errors=True)


def run_input_physics_gate(
    project_root: Path,
    mounted_pack: Dict[str, Any],
    out_dir: Path,
    force_input_gate: bool = False,
    task_ids_csv: str = "",
) -> Dict[str, Any]:
    """Input check: millisecond plausibility audit of every selected task before kernel compilation.

    Blocking ERROR findings (unrelaxed hydrogen placement, steric clashes, spin parity, invalid
    broken-symmetry parameters) abort the run with exit code 3 unless --force_input_gate or
    QC_FORCE_INPUT_GATE=1 is given; the verdict is persisted to input_physics_gate.json.
    """
    from solver.input_physics_gate import GATE_VERSION, evaluate_geometry, format_gate_line, read_xyz

    if force_input_gate:
        os.environ["QC_FORCE_INPUT_GATE"] = "1"
    raw = json.loads((project_root / mounted_pack["benchmark_rel"]).read_text(encoding="utf-8"))
    tasks = list(raw["tasks"]) if isinstance(raw, dict) and "tasks" in raw else list(raw)
    wanted = {s.strip() for s in str(task_ids_csv or "").split(",") if s.strip()}
    if wanted:
        tasks = [t for t in tasks if str(t.get("task_id")) in wanted]
    per_task: List[Dict[str, Any]] = []
    blocking: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    for task in tasks:
        tid = str(task.get("task_id"))
        try:
            symbols, coords = read_xyz(str(project_root / task["xyz"]))
            rep = evaluate_geometry(symbols, coords, int(task.get("charge", 0)), int(task.get("spin", 0)), task)
        except Exception as exc:
            counts["UNEVALUATED"] += 1
            msg = f"{type(exc).__name__}: {str(exc)[:200]}"
            per_task.append({"task_id": tid, "status": "UNEVALUATED", "gate_exception": msg})
            print(f"[Input check] {tid:<60s} UNEVALUATED {msg}", flush=True)
            continue
        counts[rep.status] += 1
        print(format_gate_line(tid, rep), flush=True)
        entry = {"task_id": tid}
        entry.update(rep.to_record())
        per_task.append(entry)
        if rep.blocking:
            blocking.append(entry)
    if blocking:
        status = "ERROR"
    elif counts.get("OVERRIDDEN"):
        status = "OVERRIDDEN"
    elif counts.get("WARN") or counts.get("UNEVALUATED"):
        status = "WARN"
    else:
        status = "PASS"
    report = {
        "gate": "input",
        "gate_version": GATE_VERSION,
        "status": status,
        "num_tasks": len(tasks),
        "status_counts": dict(counts),
        "override_requested": os.environ.get("QC_FORCE_INPUT_GATE", "").strip().lower() in ("1", "true", "yes"),
        "timestamp_utc": _utc_now(),
        "tasks": per_task,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input_physics_gate.json").write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    if blocking:
        print(
            "\n\033[1;31m================================================================================\n"
            "[INPUT CHECK FAIL] Physically implausible input structure(s) detected!\n"
            "================================================================================\033[0m",
            flush=True,
        )
        for entry in blocking:
            for f in entry.get("findings", []):
                if f.get("level") == "ERROR":
                    print(f"\033[1;31m  [FAIL] {entry['task_id']}: {f.get('code')}: {f.get('message')}\033[0m", flush=True)
        print(
            "\033[1;31mAborting BEFORE Phase 0 NVRTC compilation and Phase 1 SCF to avoid a wasted run.\n"
            "Action: repair the structure (relax hydrogens, resolve clashes, fix spin or broken-symmetry fields),\n"
            "        or re-run with --force_input_gate (or QC_FORCE_INPUT_GATE=1) only if this override is intentional.\033[0m\n",
            flush=True,
        )
        raise SystemExit(3)
    print(
        f"[INPUT CHECK {status}] Input physics audit of {len(tasks)} task(s): "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        flush=True,
    )
    return report


PINNED_PYSCF_VER = "2.15.1"
PINNED_GPU4PYSCF_VER = "1.9.3"
PINNED_CUPY_VER = "14.0.1"


def _iter_cutensor_so_files_cycle_safe() -> List[Path]:
    """Locate libcutensor*.so* inside site-packages without traversing symlink loops."""
    found: List[Path] = []
    seen: set[str] = set()
    for sp in site.getsitepackages():
        if not os.path.isdir(sp):
            continue
        try:
            entries = os.listdir(sp)
        except OSError:
            continue
        for entry in entries:
            if not entry.lower().startswith(("cutensor", "nvidia", "cupy")):
                continue
            sub_root = os.path.join(sp, entry)
            if not os.path.isdir(sub_root) or os.path.islink(sub_root):
                continue
            for cur_dir, dirnames, filenames in os.walk(sub_root, followlinks=False):
                dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(cur_dir, d))]
                for fn in filenames:
                    if fn.startswith("libcutensor") and ".so" in fn:
                        full = os.path.join(cur_dir, fn)
                        if full not in seen:
                            seen.add(full)
                            found.append(Path(full))
    return sorted(found)


def ensure_runtime_dependencies(cuda_driver_ver: str, allow_cpu_fallback: bool = False) -> Dict[str, Any]:
    """Install or verify the pinned PySCF, GPU4PySCF, CuPy, cuTENSOR, and NVML stack."""
    if allow_cpu_fallback:
        return {"installed": False, "mode": "cpu_fallback"}

    major_cuda = 13
    try:
        if cuda_driver_ver and cuda_driver_ver != "unknown":
            major_cuda = int(str(cuda_driver_ver).split(".")[0])
    except ValueError:
        major_cuda = 13

    if major_cuda >= 13:
        g4p_pkg = "gpu4pyscf-cuda13x"
        cupy_pkg = "cupy-cuda13x"
        ct_pkg = "cutensor-cu13"
    else:
        print(
            f"[WARNING] Host NVIDIA driver reports max CUDA {cuda_driver_ver} (< 13.0). "
            "Falling back to gpu4pyscf-cuda12x + cupy-cuda12x + cutensor-cu12.",
            flush=True,
        )
        g4p_pkg = "gpu4pyscf-cuda12x"
        cupy_pkg = "cupy-cuda12x"
        ct_pkg = "cutensor-cu12"

    probe_code = (
        "import pyscf, cupy, gpu4pyscf, pynvml, pandas, pathlib; "
        f"ok = (pyscf.__version__ == '{PINNED_PYSCF_VER}' "
        f"and gpu4pyscf.__version__ == '{PINNED_GPU4PYSCF_VER}' "
        f"and cupy.__version__ == '{PINNED_CUPY_VER}'); "
        "raise SystemExit(0 if ok else 2)"
    )
    probe_rc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, check=False).returncode
    ct_files = _iter_cutensor_so_files_cycle_safe()
    ct_ready = bool(ct_files) or Path("/usr/lib/x86_64-linux-gnu/libcutensor.so.2").exists()
    need_install = (probe_rc != 0) or (not ct_ready)

    # The pip package never installs software and never changes system files.
    if os.environ.get("ADAQC_NO_INSTALL"):
        if need_install:
            raise RuntimeError("PySCF, GPU4PySCF, CuPy or cuTENSOR cannot be loaded. Run: adaqc check")
        return {
            "installed": False,
            "pinned_stack": True,
            "gpu4pyscf_wheel": g4p_pkg,
            "cupy_wheel": cupy_pkg,
            "cutensor_wheel": ct_pkg,
        }

    pinned_used = True
    if need_install:
        pip_cmd = [sys.executable, "-m", "pip", "install", "-q", "--root-user-action=ignore"]
        in_venv = (sys.prefix != getattr(sys, "base_prefix", sys.prefix)) or bool(os.environ.get("VIRTUAL_ENV"))
        if not in_venv:
            help_out = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--help"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            if "--break-system-packages" in help_out:
                pip_cmd.append("--break-system-packages")

        pinned_pkgs = [
            f"pyscf=={PINNED_PYSCF_VER}",
            f"{g4p_pkg}=={PINNED_GPU4PYSCF_VER}",
            f"{cupy_pkg}=={PINNED_CUPY_VER}",
            ct_pkg,
            "nvidia-ml-py",
            "pandas",
        ]
        print(f"[DEPS] Installing the pinned software stack: {' '.join(pinned_pkgs)}...", flush=True)
        rc = subprocess.run(pip_cmd + pinned_pkgs, check=False).returncode
        if rc != 0:
            pinned_used = False
            fallback_pkgs = ["pyscf", g4p_pkg, ct_pkg, "nvidia-ml-py", "pandas"]
            print(
                f"[WARNING] Exact pinned install exited with code {rc}; falling back to latest compatible wheels: "
                + " ".join(fallback_pkgs),
                flush=True,
            )
            subprocess.check_call(pip_cmd + ["--upgrade"] + fallback_pkgs)

    # Ensure system-level libcutensor.so.2 symlink + ldconfig when running as root
    for so_p in _iter_cutensor_so_files_cycle_safe():
        dst = Path("/usr/lib/x86_64-linux-gnu") / so_p.name
        if dst.parent.is_dir() and os.access(str(dst.parent), os.W_OK) and not dst.exists():
            try:
                os.symlink(str(so_p), str(dst))
            except OSError:
                pass
    if os.access("/etc", os.W_OK):
        subprocess.run(["ldconfig"], check=False)

    return {
        "installed": need_install,
        "pinned_stack": pinned_used,
        "gpu4pyscf_wheel": g4p_pkg,
        "cupy_wheel": cupy_pkg,
        "cutensor_wheel": ct_pkg,
    }


_CAPABILITY_MODULE: Optional[Any] = None


def _load_capability_probe() -> Any:
    """Load src/harness/capability_probe.py by file path (it must import before pip install)."""
    global _CAPABILITY_MODULE
    if _CAPABILITY_MODULE is None:
        import importlib.util

        mod_name = "adaqc_capability_probe"
        if mod_name in sys.modules:
            _CAPABILITY_MODULE = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, str(_THIS_DIR / "capability_probe.py"))
            if spec is None or spec.loader is None:
                raise ImportError("Cannot load src/harness/capability_probe.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            _CAPABILITY_MODULE = mod
    return _CAPABILITY_MODULE


def _gate_override_set(gate_override: str) -> Set[str]:
    cpm = _load_capability_probe()
    parts = [x for x in (gate_override or "", os.environ.get("QC_GATE_OVERRIDE", "")) if x.strip()]
    return set(cpm.parse_gate_overrides(",".join(parts)))


def _force_all_override(force_slow_host: bool) -> bool:
    env_override = os.environ.get("QC_FORCE_SLOW_HOST", "0").strip().lower() in ("1", "true", "yes", "on")
    return bool(force_slow_host or env_override)


def _write_host_hardware_info(hw_info: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "host_hardware_info.json").write_text(
        json.dumps(hw_info, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def _report_capability_gate(label: str, report: Dict[str, Any], summary: str) -> None:
    """Print a capability gate outcome; abort with exit code 2 on an un-overridden hard failure."""
    status = str(report.get("status"))
    if status in ("PASS", "WARN"):
        print(f"[{label} PASS] {summary}", flush=True)
        for w in report.get("warnings", []):
            print(f"[{label} WARN] {w}", flush=True)
        return
    if status == "OVERRIDDEN":
        print(
            f"\033[1;33m[{label} OVERRIDDEN]\033[0m Proceeding despite "
            f"{len(report.get('overridden_failures', []))} overridden hard failure(s) | {summary}",
            flush=True,
        )
        for msg in report.get("overridden_failures", []):
            print(f"  - {msg}", flush=True)
        for w in report.get("warnings", []):
            print(f"[{label} WARN] {w}", flush=True)
        return
    print(
        "\n\033[1;31m================================================================================\n"
        f"[{label} FAIL] The rented hardware cannot run this workload.\n"
        "================================================================================\033[0m",
        flush=True,
    )
    for msg in report.get("failures", []):
        print(f"\033[1;31m  [FAIL] {msg}\033[0m", flush=True)
    for w in report.get("warnings", []):
        print(f"  [WARN] {w}", flush=True)
    print(
        "\033[1;31mAborting before dependency installation or Phase 0 compilation to avoid a wasted run.\n"
        "Action: use a host that meets the minimum values, or re-run with\n"
        "        --gate_override <check>[,<check>] for one deliberate exception (checks: vram, ram, vcpu,\n"
        "        disk, cpu, pcie) or --force_slow_host / QC_FORCE_SLOW_HOST=1 to override every check.\033[0m\n",
        flush=True,
    )
    raise SystemExit(2)


def run_host_capability_gate(
    hw_info: Dict[str, Any],
    out_dir: Path,
    work_base: Optional[Path] = None,
    force_slow_host: bool = False,
    gate_override: str = "",
    allow_cpu_fallback: bool = False,
    mock_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Host check: measured host capability before pip install and Phase 0.

    Hard checks: VRAM capacity, effective container RAM, effective vCPU, free workspace disk and
    single-core responsiveness (thresholds in capability_probe.CHECK_SPECS). The GPU model, its
    power limit and the PCIe link width are recorded but never decide admission.
    """
    cpm = _load_capability_probe()
    overrides = _gate_override_set(gate_override)
    override_all = _force_all_override(force_slow_host)
    host = cpm.probe_host_capability(Path(work_base) if work_base is not None else out_dir, mock=mock_metrics)
    if mock_metrics is not None and mock_metrics.get("vram_gb") is not None:
        vram_gb = float(mock_metrics["vram_gb"])
    else:
        vram_gb = round(float(hw_info.get("vram_mb") or 0.0) / 1024.0, 2)
    measured = {
        "vram_gb": vram_gb,
        "effective_ram_gib": host["effective_ram_gib"],
        "effective_vcpu": host["effective_vcpu"],
        "disk_free_gb": host["disk_free_gb"],
        "single_core_loop_s": host["single_core_loop_s"],
    }
    report = cpm.evaluate_checks(measured, cpm.HOST_CHECKS, overrides, override_all)
    if allow_cpu_fallback and mock_metrics is None:
        report["status"] = "SKIPPED_CPU_FALLBACK"
    report.update(
        {
            "gate": "host",
            "host": host,
            "effective_vcpu": host["effective_vcpu"],
            "effective_ram_gib": host["effective_ram_gib"],
            "vram_scaled_ram_floor_gib": cpm.vram_scaled_ram_floor_gib(vram_gb),
            "recorded_utc": _utc_now(),
        }
    )
    admission = hw_info.setdefault("capability_admission", {})
    admission["gate_version"] = cpm.GATE_VERSION
    admission["host_check"] = report
    hw_info["host_qualification_gate"] = {"status": report["status"], "details": "capability_admission.host_check"}
    hw_info["container_vcpu_quota"] = host["cgroup_vcpu_quota"]
    hw_info["container_ram_limit_gib"] = host["cgroup_ram_limit_gib"]
    hw_info["effective_vcpu"] = host["effective_vcpu"]
    hw_info["effective_ram_gib"] = host["effective_ram_gib"]
    hw_info["py_loop_s"] = host["single_core_loop_s"]
    hw_info["python_version"] = host["python_version"]
    _write_host_hardware_info(hw_info, out_dir)

    summary = (
        f"vram={vram_gb:.1f} GB | eff_ram={host['effective_ram_gib']:.1f} GiB | eff_vcpu={host['effective_vcpu']:.1f} | "
        f"disk={host['disk_free_gb']:.1f} GB | py_loop={host['single_core_loop_s']:.3f} s (Python {host['python_version']})"
    )
    if report["status"] == "SKIPPED_CPU_FALLBACK":
        print(f"[HOST CHECK SKIPPED (cpu_fallback)] {summary}", flush=True)
        return report
    _report_capability_gate("HOST CHECK", report, summary)
    return report


def run_gpu_capability_gate(
    project_root: Path,
    hw_info: Dict[str, Any],
    out_dir: Path,
    force_slow_host: bool = False,
    gate_override: str = "",
    allow_cpu_fallback: bool = False,
    mock_gpu: Optional[Dict[str, Any]] = None,
    reference_path: Optional[Path] = None,
    timeout_s: int = 300,
) -> Dict[str, Any]:
    """GPU check: isolated GPU capability probe after dependency install, before Phase 0.

    The only hard check is pinned host-to-device bandwidth. GEMM throughput, device-memory and
    device-to-host bandwidth, power draw and clocks are recorded and compared with the per-hw_id
    reference (capability_reference.json): a value below 80% of the reference is a
    capability_anomaly warning, never an abort.
    """
    cpm = _load_capability_probe()
    overrides = _gate_override_set(gate_override)
    override_all = _force_all_override(force_slow_host)
    admission = hw_info.setdefault("capability_admission", {"gate_version": cpm.GATE_VERSION})
    if allow_cpu_fallback and mock_gpu is None:
        report: Dict[str, Any] = {"gate": "gpu", "status": "SKIPPED_CPU_FALLBACK", "recorded_utc": _utc_now()}
        admission["gpu_check"] = report
        _write_host_hardware_info(hw_info, out_dir)
        print("[GPU CHECK SKIPPED (cpu_fallback)]", flush=True)
        return report

    if mock_gpu is not None:
        gpu = cpm.probe_gpu_capability(project_root, mock=mock_gpu)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe_json = out_dir / "gpu_capability_probe.json"
        if probe_json.exists():
            probe_json.unlink()
        cmd = [
            sys.executable,
            "-u",
            str(_THIS_DIR / "capability_probe.py"),
            "--gpu_probe_out",
            str(probe_json),
            "--project_root",
            str(project_root),
        ]
        try:
            proc = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True)
            if probe_json.is_file():
                gpu = json.loads(probe_json.read_text(encoding="utf-8"))
            else:
                gpu = {"probe_error": f"exit {proc.returncode}: {(proc.stderr or '')[-400:]}"}
        except subprocess.TimeoutExpired:
            gpu = {"probe_error": f"GPU capability probe timed out after {timeout_s} s"}

    measured = {"h2d_pinned_gbps": gpu.get("h2d_pinned_gbps")}
    report = cpm.evaluate_checks(measured, cpm.GPU_CHECKS, overrides, override_all)
    identity = cpm.identify_gpu(str(hw_info.get("gpu_name") or gpu.get("gpu_name") or ""), float(hw_info.get("vram_mb") or 0.0))
    hw_id = str(hw_info.get("hw_id") or identity["hw_id"])
    health = cpm.compare_with_reference(hw_id, gpu, cpm.load_capability_reference(reference_path))
    if gpu.get("probe_error"):
        report["warnings"].append(f"gpu probe: {gpu['probe_error']}")
    if identity["hw_id"] != hw_id:
        report["warnings"].append(
            f"identity: launcher hw_id {hw_id} differs from capability identity {identity['hw_id']} "
            "(results stay under the launcher hw_id)"
        )
    for msg in health.get("anomalies", []):
        report["warnings"].append(f"capability_anomaly: {msg}")
    if report["status"] == "PASS" and report["warnings"]:
        report["status"] = "WARN"
    report.update({"gate": "gpu", "gpu": gpu, "identity": identity, "health": health, "recorded_utc": _utc_now()})
    admission["gpu_check"] = report
    hw_info["gpu_identity"] = identity
    _write_host_hardware_info(hw_info, out_dir)

    def _fmt(v: Any, nd: int = 2) -> str:
        return f"{float(v):.{nd}f}" if isinstance(v, (int, float)) else "n/a"

    pw = gpu.get("power") or {}
    summary = (
        f"h2d_pinned={_fmt(gpu.get('h2d_pinned_gbps'))} GB/s | d2h_pinned={_fmt(gpu.get('d2h_pinned_gbps'))} GB/s | "
        f"device_copy={_fmt(gpu.get('device_copy_gbps'), 0)} GB/s | fp64={_fmt(gpu.get('fp64_tflops'))} TFLOPS "
        f"(N=1024), {_fmt(gpu.get('fp64_tflops_large'))} (N=4096) | fp32={_fmt(gpu.get('fp32_tflops'))} | "
        f"power_max={_fmt(pw.get('power_draw_max'), 0)} W | health={health.get('status')} | id={identity['hw_id']}"
    )
    _report_capability_gate("GPU CHECK", report, summary)
    return report


def _run_phase1_with_host_ram_sampler(
    cmd: Sequence[str], out_dir: Path, hw_info: Dict[str, Any], run_label: str
) -> None:
    """Run the Phase 1 compute subprocess while sampling host RAM (recorded, never enforced)."""
    sampler = None
    try:
        sampler = _load_capability_probe().HostRamSampler(interval_s=2.0).start()
    except Exception as exc:
        print(f"[HOST RAM] sampler unavailable (non-fatal): {type(exc).__name__}: {exc}", flush=True)
    try:
        subprocess.check_call(list(cmd))
    finally:
        if sampler is not None:
            try:
                cpm = _load_capability_probe()
                res = sampler.stop()
                merged = cpm.merge_host_ram_usage(out_dir, res, run_label=run_label)
                n_rows = cpm.annotate_summary_csv(out_dir / "summary.csv", merged.get("per_task_peak_rss_gib") or {})
                hw_info["host_ram_usage"] = {k: v for k, v in res.items() if k != "per_task_peak_rss_gib"}
                hw_info["peak_host_ram_gib"] = res.get("peak_host_ram_gib")
                _write_host_hardware_info(hw_info, out_dir)
                print(
                    f"[HOST RAM] peak_host_ram_gib={res.get('peak_host_ram_gib')} | process_tree_rss_peak="
                    f"{res.get('process_tree_rss_peak_gib')} GiB | cgroup_peak={res.get('cgroup_memory_peak_gib')} GiB | "
                    f"summary.csv rows annotated: {n_rows}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[HOST RAM] recording failed (non-fatal): {type(exc).__name__}: {exc}", flush=True)


def verify_gpu_and_record_telemetry(
    run_label: str,
    expected_slug: str,
    expected_hw_id: str,
    min_vram_gb: int,
    nominal_tdp_w: int,
    out_dir: Path,
    work_base: Path,
    allow_any_gpu: bool = False,
    allow_cpu_fallback: bool = False,
) -> Dict[str, Any]:
    """Record the physical GPU (exact name, VRAM, power, PCIe) in host_hardware_info.json.

    nominal_tdp_w is accepted but ignored: power limits are recorded, never enforced.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if allow_cpu_fallback:
        hw_info = {
            "run_label": run_label,
            "hw_id": expected_hw_id,
            "gpu_name": "CPU-Fallback-Local-Harness",
            "gpu_slug": "cpufallback",
            "vram_gb": 24,
            "vram_mb": 24576.0,
            "power_limit_w": "N/A",
            "power_default_limit_w": "N/A",
            "nominal_tdp_w": None,
            "driver_version": "cpu_fallback",
            "cuda_driver_version": "13.0",
            "pcie_link_gen": "N/A",
            "pcie_link_width": "N/A",
            "pcie_link_gen_max": "N/A",
            "pcie_link_width_max": "N/A",
            "cpu_model": _detect_cpu_model(),
            "cpu_logical_cores": os.cpu_count() or 0,
            "host_ram_gb": _detect_host_ram_gb(),
            "disk_free_gb": _detect_disk_free_gb(work_base),
            "platform": platform.platform(),
            "recorded_utc": _utc_now(),
        }
        (out_dir / "host_hardware_info.json").write_text(
            json.dumps(hw_info, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        return hw_info

    query_fields = (
        "name,memory.total,power.limit,power.default_limit,"
        "driver_version,pcie.link.gen.current,pcie.link.width.current,"
        "pcie.link.gen.max,pcie.link.width.max"
    )
    smi = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    parts = [x.strip() for x in smi.split(",")]
    gpu_name = parts[0]
    mem_mb = float(parts[1])
    mem_gb = int(round(mem_mb / 1024.0))
    pwr_lim = parts[2] if len(parts) > 2 else "N/A"
    pwr_def = parts[3] if len(parts) > 3 else "N/A"
    drv_ver = parts[4] if len(parts) > 4 else "N/A"
    pcie_gen = parts[5] if len(parts) > 5 else "N/A"
    pcie_width = parts[6] if len(parts) > 6 else "N/A"
    pcie_gen_max = parts[7] if len(parts) > 7 else pcie_gen
    pcie_width_max = parts[8] if len(parts) > 8 else pcie_width

    slug = re.sub(r"[^a-z0-9]+", "", gpu_name.lower().replace("nvidia", "").replace("geforce", ""))
    if not allow_any_gpu and expected_slug:
        if expected_slug.lower() not in slug:
            raise RuntimeError(
                f"GPU SKU mismatch! {run_label} targets {expected_hw_id} (slug '{expected_slug}'), "
                f"but detected '{gpu_name}' (slug='{slug}', {mem_gb} GB). "
                "Pass --allow_any_gpu to override."
            )
        if mem_gb < min_vram_gb:
            raise RuntimeError(
                f"VRAM capacity mismatch! {run_label} requires >= {min_vram_gb} GB VRAM, "
                f"but detected {mem_gb} GB ({gpu_name})."
            )

    cuda_ver = "unknown"
    try:
        smi_full = subprocess.check_output(["nvidia-smi"], text=True)
        m = re.search(r"CUDA Version:\s*([0-9.]+)", smi_full)
        if m:
            cuda_ver = m.group(1)
    except Exception:
        pass

    hw_info = {
        "run_label": run_label,
        "hw_id": expected_hw_id,
        "gpu_name": gpu_name,
        "gpu_slug": slug,
        "vram_gb": mem_gb,
        "vram_mb": mem_mb,
        "power_limit_w": pwr_lim,
        "power_default_limit_w": pwr_def,
        "nominal_tdp_w": None,
        "power_policy": "record_only",
        "driver_version": drv_ver,
        "cuda_driver_version": cuda_ver,
        "pcie_link_gen": pcie_gen,
        "pcie_link_width": pcie_width,
        "pcie_link_gen_max": pcie_gen_max,
        "pcie_link_width_max": pcie_width_max,
        "cpu_model": _detect_cpu_model(),
        "cpu_logical_cores": os.cpu_count() or 0,
        "host_ram_gb": _detect_host_ram_gb(),
        "disk_free_gb": _detect_disk_free_gb(work_base),
        "platform": platform.platform(),
        "recorded_utc": _utc_now(),
    }
    (out_dir / "host_hardware_info.json").write_text(
        json.dumps(hw_info, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        f"[GPU VERIFIED] {gpu_name} ({mem_gb} GB) | Driver {drv_ver} | CUDA {cuda_ver} | "
        f"PCIe Gen{pcie_gen_max} x{pcie_width_max} (idle Gen{pcie_gen} x{pcie_width}) | "
        f"Power Limit: {pwr_lim} W (Default: {pwr_def} W; recorded only)",
        flush=True,
    )
    print(
        f"[HOST SPECS] CPU: {hw_info['cpu_model']} ({hw_info['cpu_logical_cores']} threads) | "
        f"RAM: {hw_info['host_ram_gb']} GB | Free Disk: {hw_info['disk_free_gb']} GB",
        flush=True,
    )
    return hw_info


def _execute_preflight_worker(project_root: Path, mode: str, allow_cpu_fallback: bool) -> Dict[str, Any]:
    """Run inside an isolated short-lived subprocess so the parent process holds 0 MB GPU VRAM."""
    from solver.unified_runner import _detect_runtime_capabilities, ensure_cutensor_and_joltqc_env

    tmp_cupy_dir = Path(tempfile.mkdtemp(prefix="qc_preflight_cupy_"))
    os.environ["CUPY_CACHE_DIR"] = str(tmp_cupy_dir)
    try:
        env_boot = ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=True)
        rt = _detect_runtime_capabilities(allow_cpu_fallback=allow_cpu_fallback)

        if allow_cpu_fallback or not rt["has_gpu"]:
            return {
                "cc_tag": "sm_89",
                "nvrtc_version": "cpu_fallback",
                "rawkernel_ok": True,
                "runtime": rt,
                "env_boot": env_boot,
            }

        import cupy as cp
        import cupy.cuda.compiler as c_comp

        cc_val = float(rt["compute_cap"])
        cc_tag = f"sm_{f'{cc_val:.1f}'.replace('.', '')}"
        nvrtc_ver = (
            ".".join(str(x) for x in c_comp._get_nvrtc_version())
            if hasattr(c_comp, "_get_nvrtc_version")
            else "unknown"
        )

        kern = cp.RawKernel(
            r"""
            extern "C" __global__ void _qc_preflight_vecadd(const double* a, const double* b, double* c) {
                int i = threadIdx.x;
                c[i] = a[i] + b[i];
            }
            """,
            "_qc_preflight_vecadd",
        )
        a = cp.ones(4, dtype=cp.float64)
        b = cp.full(4, 2.0, dtype=cp.float64)
        c = cp.zeros(4, dtype=cp.float64)
        kern((1,), (4,), (a, b, c))
        cp.cuda.Stream.null.synchronize()
        if not bool(cp.allclose(c, 3.0)):
            raise RuntimeError(f"Preflight CUDA RawKernel sanity check failed on {rt['gpu_name']} ({cc_tag}).")

        if mode == "adaptive_accelerated":
            if not rt["cutensor_active"]:
                raise RuntimeError(
                    "Preflight Gate FAILED: cuTENSOR is NOT active in GPU4PySCF (cutensor_active == False)."
                )
            if not env_boot["joltqc_staged"]:
                raise RuntimeError(
                    "Preflight Gate FAILED: JoltQC could not be staged from third_party/JoltQC."
                )
            import jqc  # noqa: F401

        return {
            "cc_tag": cc_tag,
            "nvrtc_version": nvrtc_ver,
            "rawkernel_ok": True,
            "runtime": rt,
            "env_boot": env_boot,
        }
    finally:
        shutil.rmtree(tmp_cupy_dir, ignore_errors=True)


def run_preflight_compiler_and_backend_gate(
    project_root: Path,
    mode: str,
    allow_cpu_fallback: bool = False,
) -> Dict[str, Any]:
    """Spawn a clean short-lived subprocess for NVRTC/cuTENSOR/JoltQC preflight checks (0 MB parent GPU context)."""
    tmp_out = Path(tempfile.mktemp(prefix="qc_preflight_out_", suffix=".json"))
    try:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--internal_preflight_out",
            str(tmp_out),
            "--project_root",
            str(project_root),
            "--mode",
            mode,
        ]
        if allow_cpu_fallback:
            cmd.append("--allow_cpu_fallback")
        subprocess.check_call(cmd)
        rep = json.loads(tmp_out.read_text(encoding="utf-8"))
        rt = rep["runtime"]
        env_boot = rep["env_boot"]
        print(
            f"[GATE 3/4 PREFLIGHT PASS] arch={rep['cc_tag']} | nvrtc={rep['nvrtc_version']} | "
            f"pyscf={rt['pyscf_version']} | gpu4pyscf={rt['gpu4pyscf_version']} | "
            f"cupy={rt['cupy_version']} | cutensor={rt['cutensor_active']} | joltqc={env_boot['joltqc_staged']}",
            flush=True,
        )
        return rep
    finally:
        tmp_out.unlink(missing_ok=True)


_TARGETED_CAGE_COORDS_3D: Tuple[Tuple[float, float, float], ...] = (
    (0.00, 0.00, 0.00),
    (1.35, 0.00, 0.00),
    (-0.85, 1.42, 0.00),
    (-0.85, -1.42, 0.00),
    (0.55, 0.00, 1.55),
    (0.55, 0.00, -1.55),
    (1.58, 1.32, 0.55),
    (-0.65, 0.75, 1.48),
)
_TARGETED_PARITY_H_COORD: Tuple[float, float, float] = (-0.65, -0.75, -1.48)


def _build_even_electron_micro_cluster_specs(elements: Sequence[str]) -> List[str]:
    """Partition unique elements into <=8-atom compact 3D even-electron micro-clusters."""
    from pyscf.data.elements import charge as _elem_charge

    uniq = sorted({str(el).strip() for el in elements if str(el).strip()})
    if not uniq:
        return ["O 0.00 0.00 0.00; H 0.96 0.00 0.00; H -0.24 0.93 0.00"]

    clusters: List[str] = []
    for start in range(0, len(uniq), len(_TARGETED_CAGE_COORDS_3D)):
        chunk = list(uniq[start : start + len(_TARGETED_CAGE_COORDS_3D)])
        placed: List[Tuple[str, Tuple[float, float, float]]] = [
            (el, _TARGETED_CAGE_COORDS_3D[idx]) for idx, el in enumerate(chunk)
        ]
        if len(placed) == 1:
            # Ensure >=2 centers so off-diagonal 2c/3c/4c shell pairs exceed Schwarz cutoffs.
            placed.append((chunk[0], _TARGETED_CAGE_COORDS_3D[1]))
        sum_z = sum(int(_elem_charge(el)) for el, _ in placed)
        if sum_z % 2 == 1:
            placed.append(("H", _TARGETED_PARITY_H_COORD))
        clusters.append("; ".join(f"{el} {xyz[0]:.2f} {xyz[1]:.2f} {xyz[2]:.2f}" for el, xyz in placed))
    return clusters


def build_targeted_warmup_plan(
    project_root: Path,
    mounted_pack: Dict[str, Any],
    hw_profile: Any,
    fast_local_test: bool = False,
    include_phase0b_specs: bool = True,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Build deduplicated Phase 0b micro-cluster probes and full-element JoltQC harvest targets.

    Shares one routing/O5-reference-SCF decision path between the pure-CPU parallel NVRTC
    precompiler and the live-GPU Phase 0b worker, aligning the O5 reference-SCF gate with
    ``solver.unified_runner`` and preserving every task's complete unique-element set
    (without 8-atom chunking or 6-element truncation) for JoltQC quartet harvesting.
    """
    if mounted_pack.get("is_initial_benchmark", False):
        return ([], [])

    from solver.mp2_qzvp_accel import DOUBLE_HYBRID_SPECS
    from solver.router import estimate_peak_vram_gb, route_task

    warmup_spec_cls: Any = None
    if include_phase0b_specs:
        from harness.warmup_jit_cache import WarmupProbeSpec as warmup_spec_cls

    tasks_data = json.loads((project_root / mounted_pack["benchmark_rel"]).read_text(encoding="utf-8")).get("tasks", [])
    phase0b_specs: List[Any] = []
    harvest_targets: List[Dict[str, Any]] = []
    seen_targeted_keys: set[Tuple[Any, ...]] = set()
    seen_harvest_keys: set[Tuple[Any, ...]] = set()
    probe_counter = 0

    prefers_fp32 = bool(
        getattr(
            hw_profile,
            "prefers_fp32_mixed_kernels",
            float(getattr(hw_profile, "fp64_to_fp32_ratio", 1.0)) < 0.15,
        )
    )
    eff_sparse_nao = 1500 if prefers_fp32 else 2200

    def _record_harvest_target(
        *,
        probe_id: str,
        route_mode: str,
        basis: str,
        ecp: str,
        method: str,
        xc: str,
        solvent: str,
        spin: int,
        max_l: int,
        uniq_elems: Sequence[str],
    ) -> None:
        h_key = (
            route_mode,
            basis.lower(),
            ecp.lower(),
            method.lower(),
            xc.lower(),
            int(spin != 0),
            solvent.lower(),
            int(max_l),
            tuple(uniq_elems),
        )
        if h_key in seen_harvest_keys:
            return
        seen_harvest_keys.add(h_key)
        harvest_targets.append(
            {
                "probe_id": probe_id,
                "route_mode": route_mode,
                "basis": basis,
                "ecp": ecp,
                "method": method,
                "xc": xc,
                "solvent": solvent,
                "spin": int(spin),
                "is_open": bool(spin != 0),
                "max_l": int(max_l),
                "elements": list(uniq_elems),
            }
        )

    for t_idx, t in enumerate(tasks_data, start=1):
        elems, coords = _parse_xyz_elements_and_coords(project_root / t["xyz"])
        uniq_elems = sorted({str(el).strip() for el in elems if str(el).strip()})
        real_dec = route_task(t, hw_profile, coords_angstrom=coords)
        r_mode = str(real_dec.route_mode)
        b_str = str(t.get("basis", "def2-tzvp"))
        ecp_str = str(t.get("ecp", "") or "")
        m_str = str(t.get("method", "df-dft")).lower()
        xc_str = str(t.get("xc", "b3lyp")).lower().replace("_", "-")
        solv_str = str(t.get("solvent", "none") or "none").lower()
        is_open = int(t.get("spin", 0) or 0) != 0
        probe_spin = 2 if is_open else 0
        grad_req = bool(t.get("grad", False))
        hess_req = bool(t.get("hessian", False))
        nao_val = int(t.get("nao", 0) or 0)
        natoms_val = int(t.get("natoms") or len(coords))
        max_l_val = int(t.get("max_l", 0) or 0)
        basis_slug = re.sub(r"[^a-z0-9]+", "_", b_str.lower())

        # Match solver.unified_runner O5 reference-SCF RIJ-MixedK gate verbatim
        needs_o5_rij_ref = False
        ref_xc = ""
        if r_mode == "ACCELERATED_DFMP2" and (not is_open) and max_l_val <= 3:
            pair_frac = (
                float(t["pair_frac_lt6a"])
                if t.get("pair_frac_lt6a") is not None
                else float(real_dec.active_pair_fraction)
            )
            scf_pred_gb = estimate_peak_vram_gb(
                nao=nao_val,
                method="df-dft",
                spin=int(t.get("spin", 0) or 0),
                xc=xc_str,
                solvent=t.get("solvent"),
                active_pair_fraction=pair_frac,
                natoms=natoms_val,
            )
            is_large_sparse_scf = (nao_val >= eff_sparse_nao) and (pair_frac < 0.35)
            needs_o5_rij_ref = bool((scf_pred_gb > float(real_dec.vram_budget_gb)) or is_large_sparse_scf)
            if needs_o5_rij_ref:
                ref_xc = (
                    DOUBLE_HYBRID_SPECS.get(xc_str, {}).get("scf_xc", "b3lyp")
                    if m_str == "dh-dft"
                    else "hf"
                )
                _record_harvest_target(
                    probe_id=f"ht{t_idx:02d}_ref_rij_{basis_slug}",
                    route_mode="RIJ_MIXEDK",
                    basis=b_str,
                    ecp=ecp_str,
                    method="df-dft",
                    xc=ref_xc,
                    solvent=solv_str,
                    spin=0,
                    max_l=max_l_val,
                    uniq_elems=uniq_elems,
                )

        _record_harvest_target(
            probe_id=f"ht{t_idx:02d}_{re.sub(r'[^a-z0-9]+', '_', r_mode.lower())}_{basis_slug}",
            route_mode=r_mode,
            basis=b_str,
            ecp=ecp_str,
            method=m_str,
            xc=xc_str,
            solvent=solv_str,
            spin=probe_spin,
            max_l=max_l_val,
            uniq_elems=uniq_elems,
        )

        if not include_phase0b_specs:
            continue

        cluster_strs = _build_even_electron_micro_cluster_specs(elems)
        for c_idx, atom_str in enumerate(cluster_strs):
            if needs_o5_rij_ref:
                ref_key = (atom_str, b_str.lower(), ecp_str.lower(), "df-dft", ref_xc, 0, False, False, solv_str, "RIJ_MIXEDK")
                if ref_key not in seen_targeted_keys:
                    seen_targeted_keys.add(ref_key)
                    probe_counter += 1
                    phase0b_specs.append(
                        warmup_spec_cls(
                            probe_id=f"wt{probe_counter:02d}_ref_rij_{basis_slug}_c{c_idx}",
                            op_class="O1_closed_shell_scf",
                            route_mode="RIJ_MIXEDK",
                            atom_spec=atom_str,
                            basis=b_str,
                            method="df-dft",
                            xc=ref_xc,
                            solvent=solv_str,
                            spin=0,
                            ecp=ecp_str,
                            max_cycle=2 if fast_local_test else 3,
                            conv_tol=1e-5,
                            grids_level=1,
                            enable_ozaki_ii=bool(real_dec.enable_ozaki_ii),
                        )
                    )

            t_key = (
                atom_str,
                b_str.lower(),
                ecp_str.lower(),
                m_str,
                xc_str,
                probe_spin,
                grad_req,
                hess_req,
                solv_str,
                r_mode,
            )
            if t_key in seen_targeted_keys:
                continue
            seen_targeted_keys.add(t_key)
            probe_counter += 1
            needs_post_scf = bool(grad_req or hess_req or r_mode == "ACCELERATED_DFMP2")
            phase0b_specs.append(
                warmup_spec_cls(
                    probe_id=f"wt{probe_counter:02d}_{re.sub(r'[^a-z0-9]+', '_', r_mode.lower())}_{basis_slug}_c{c_idx}",
                    op_class=str(t.get("op_class", "O1_closed_shell_scf")),
                    route_mode=r_mode,
                    atom_spec=atom_str,
                    basis=b_str,
                    method=m_str,
                    xc=xc_str,
                    solvent=solv_str,
                    spin=probe_spin,
                    ecp=ecp_str,
                    grad=grad_req,
                    hessian=hess_req,
                    max_cycle=(8 if fast_local_test else 30) if needs_post_scf else (2 if fast_local_test else 3),
                    conv_tol=1e-4 if needs_post_scf else 1e-5,
                    grids_level=1,
                    enable_ozaki_ii=bool(real_dec.enable_ozaki_ii),
                )
            )

    return (phase0b_specs, harvest_targets)


def _archive_richness_key(archive_path: Path, peek_manifest_fn: Any) -> Tuple[int, int, int]:
    """Rank candidate cache archives by (is_sealed_full, total_cubins, file_size_bytes)."""
    if not archive_path.is_file():
        return (0, 0, 0)
    manifest = peek_manifest_fn(archive_path) or {}
    total_cubins = int(manifest.get("total_cubins") or manifest.get("cubin_count") or 0)
    is_sealed_full = 1 if (total_cubins >= 15000 and bool(manifest.get("preprocess_and_mapping_sealed"))) else 0
    return (is_sealed_full, total_cubins, int(archive_path.stat().st_size))


def _kernel_folder_is_complete(local_cache_root: Path, cubin_count: int, nvrtc_version: str) -> bool:
    """Whether the kernel folder holds a complete precompiled set for the installed NVRTC version."""
    if cubin_count < 15000 or not (local_cache_root / "cupy" / "_cupy_preprocess_banner.json").is_file():
        return False
    try:
        manifest = json.loads((local_cache_root / "cache_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    built_with = str(manifest.get("nvrtc_version") or "")
    return bool(manifest.get("preprocess_and_mapping_sealed")) and built_with in ("", str(nvrtc_version))


def _select_best_cache_archive(
    search_archives: Sequence[Path],
    explicit_provided: bool,
    peek_manifest_fn: Any,
) -> Optional[Path]:
    """Select an explicit --cache_archive if valid, else the most complete local cache archive."""
    if explicit_provided and search_archives:
        first = search_archives[0]
        if first.is_file() and first.stat().st_size > 1024:
            return first
    candidates: List[Path] = []
    seen_real: set[Path] = set()
    for p in search_archives:
        if not (p.is_file() and p.stat().st_size > 1024):
            continue
        rp = p.resolve()
        if rp in seen_real:
            continue
        seen_real.add(rp)
        candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: _archive_richness_key(p, peek_manifest_fn))


def _execute_phase0b_worker(payload_path: Path, out_json_path: Path) -> None:
    """Isolated child worker compiling custom task-pack tuples (or targeted task-pack warmup probes)."""
    from baseline.run_traditional_task import _count_cubin_files
    from harness.warmup_jit_cache import (
        WarmupProbeSpec,
        _materialize_probe_task,
        _prepopulate_cupy_preprocess_banners,
    )
    from solver.hardware_probe import HardwareProfile
    from solver.unified_runner import (
        configure_local_jit_cache,
        execute_single_unified_task,
        persist_incremental_cubins_to_archive,
    )

    cfg = json.loads(payload_path.read_text(encoding="utf-8"))
    project_root = Path(cfg["project_root"])
    local_cache_root = Path(cfg["local_cache_root"])
    cache_archive = Path(cfg["cache_archive"])
    hw_profile = HardwareProfile(**cfg["hw_profile"])
    mounted_pack = cfg["mounted_pack"]
    allow_cpu_fallback = bool(cfg["allow_cpu_fallback"])
    fast_local_test = bool(cfg["fast_local_test"])
    targeted_warmup = bool(cfg.get("targeted_warmup", False))

    configure_local_jit_cache(local_cache_root=local_cache_root, cache_archive=cache_archive)
    if targeted_warmup:
        _prepopulate_cupy_preprocess_banners(has_gpu=not allow_cpu_fallback)
    cupy_dir = local_cache_root / "cupy"
    cubins_before = _count_cubin_files(cupy_dir)

    extra_specs: List[WarmupProbeSpec] = []
    standard_bases = {
        "def2-svp",
        "def2-tzvp",
        "def2-tzvpp",
        "def2-tzvpd",
        "def2-qzvp",
        "aug-cc-pvtz",
        "pcseg-2",
    }
    if not mounted_pack["is_initial_benchmark"]:
        if targeted_warmup:
            extra_specs, _ = build_targeted_warmup_plan(
                project_root=project_root,
                mounted_pack=mounted_pack,
                hw_profile=hw_profile,
                fast_local_test=fast_local_test,
                include_phase0b_specs=True,
            )
        else:
            tasks_data = json.loads((project_root / mounted_pack["benchmark_rel"]).read_text(encoding="utf-8"))["tasks"]
            # Standard 4d-TM g-shell RIJ-MixedK probes are compiled natively in Phase 0a;
            # Phase 0b handles custom non-standard basis sets from user-supplied task packs.
            seen_custom_bases: set[str] = set()
            for t in tasks_data:
                b_low = str(t["basis"]).lower()
                if b_low not in standard_bases and b_low not in seen_custom_bases:
                    seen_custom_bases.add(b_low)
                    elems, _ = _parse_xyz_elements_and_coords(project_root / t["xyz"])
                    atom_str = _build_even_electron_micro_cluster_specs(elems)[0]
                    extra_specs.append(
                        WarmupProbeSpec(
                            probe_id=f"w_custom_{re.sub(r'[^a-z0-9]+', '_', b_low)}",
                            op_class="O1_closed_shell_scf",
                            route_mode="IN_MEMORY_DF",
                            atom_spec=atom_str,
                            basis=str(t["basis"]),
                            ecp=str(t.get("ecp", "")),
                            xc="b3lyp",
                            spin=0,
                            max_cycle=2,
                        )
                    )

    executed: List[Dict[str, Any]] = []
    work_tmp = Path(tempfile.mkdtemp(prefix="jit_phase0b_"))
    total_probes = len(extra_specs)
    try:
        for p_idx, spec in enumerate(extra_specs, start=1):
            t_dict, dec = _materialize_probe_task(spec, xyz_dir=work_tmp / "xyz")
            try:
                rec = execute_single_unified_task(
                    project_root=project_root,
                    task=t_dict,
                    decision=dec,
                    hw_id="phase0b_delta_warmup",
                    hw_profile=hw_profile,
                    out_dir=work_tmp / "out",
                    artifacts_dir=work_tmp / "art",
                    allow_cpu_fallback=allow_cpu_fallback,
                )
            except Exception as exc:
                if spec.probe_id.startswith("w_custom_"):
                    t_dict["spin"] = 1
                    rec = execute_single_unified_task(
                        project_root=project_root,
                        task=t_dict,
                        decision=dec,
                        hw_id="phase0b_delta_warmup",
                        hw_profile=hw_profile,
                        out_dir=work_tmp / "out",
                        artifacts_dir=work_tmp / "art",
                        allow_cpu_fallback=allow_cpu_fallback,
                    )
                elif targeted_warmup:
                    print(
                        f"[Phase 0B Probe WARN] [{p_idx:2d}/{total_probes:2d}] {spec.probe_id} skipped ({type(exc).__name__}: {exc})",
                        flush=True,
                    )
                    executed.append(
                        {
                            "probe_id": spec.probe_id,
                            "status": "WARMUP_PROBE_SKIPPED",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                else:
                    raise exc
            executed.append(
                {
                    "probe_id": spec.probe_id,
                    "status": rec.get("status"),
                    "k_backend": rec.get("k_backend"),
                    "t_jit_compile_s": rec.get("t_jit_compile_s"),
                    "new_cubins_compiled": rec.get("new_cubins_compiled"),
                }
            )
            print(
                f"[Phase 0B Probe] [{p_idx:2d}/{total_probes:2d}] {spec.probe_id:38s} | "
                f"backend={str(rec.get('k_backend')):26s} | "
                f"jit={float(rec.get('t_jit_compile_s') or 0.0):6.2f}s | +cubin={int(rec.get('new_cubins_compiled') or 0)}",
                flush=True,
            )
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    sync_res = persist_incremental_cubins_to_archive(
        local_cache_root=local_cache_root,
        cache_archive=cache_archive,
    )
    cubins_after = _count_cubin_files(cupy_dir)
    out_json_path.write_text(
        json.dumps(
            {
                "targeted_warmup": targeted_warmup,
                "probes": executed,
                "cubins_before_phase0b": cubins_before,
                "cubins_after_phase0b": cubins_after,
                "phase0b_added_cubins": max(0, cubins_after - cubins_before),
                "incremental_seal": sync_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def run_phase0_kernel_cache_preparation(
    project_root: Path,
    work_base: Path,
    cc_tag: str,
    preflight_info: Dict[str, Any],
    mounted_pack: Dict[str, Any],
    out_dir: Path,
    explicit_cache_archive: str = "",
    local_cache_root_arg: str = "",
    skip_warmup: bool = False,
    allow_cpu_fallback: bool = False,
    fast_local_test: bool = False,
    no_parallel_precompile: bool = False,
    targeted_warmup: bool = False,
) -> Dict[str, Any]:
    """Prepare/precompile sm_XX .cubin cache in isolated child processes (0 MB parent GPU VRAM retention)."""
    from baseline.run_traditional_task import _count_cubin_files
    from solver.hardware_probe import probe_gpu_hardware, probe_gpu_hardware_with_ozaki_gate
    from solver.unified_runner import _peek_archive_manifest, configure_local_jit_cache

    t_p0 = time.perf_counter()
    local_cache_root = (
        Path(local_cache_root_arg).resolve()
        if local_cache_root_arg
        else (work_base / f".qc_jit_cache_{cc_tag}")
    )
    canonical_archive = project_root / "cache" / f"{cc_tag}_full_cache.tar.gz"
    canonical_archive.parent.mkdir(parents=True, exist_ok=True)

    search_archives: List[Path] = []
    if explicit_cache_archive:
        search_archives.append(Path(explicit_cache_archive).resolve())
    search_archives.append(canonical_archive)
    search_archives.extend(sorted(work_base.glob(f"{cc_tag}*cache*.tar.gz")))

    external_found = _select_best_cache_archive(
        search_archives=search_archives,
        explicit_provided=bool(explicit_cache_archive),
        peek_manifest_fn=_peek_archive_manifest,
    )
    if external_found is not None:
        is_same_target = False
        if canonical_archive.exists():
            try:
                is_same_target = (external_found.resolve() == canonical_archive.resolve()) or os.path.samefile(
                    external_found, canonical_archive
                )
            except OSError:
                is_same_target = False
        if not is_same_target:
            _, _, prev_size = _archive_richness_key(canonical_archive, _peek_archive_manifest)
            _, ext_cubins, ext_size = _archive_richness_key(external_found, _peek_archive_manifest)
            print(
                f"[Phase 0] Found existing precompiled {cc_tag} archive: {external_found} "
                f"(cubins={ext_cubins}, size_mb={ext_size / (1024.0 * 1024.0):.1f})",
                flush=True,
            )
            try:
                if canonical_archive.exists():
                    canonical_archive.unlink()
                os.link(external_found, canonical_archive)
            except OSError:
                shutil.copy2(external_found, canonical_archive)
            local_cupy_existing = _count_cubin_files(local_cache_root / "cupy")
            if (ext_cubins > local_cupy_existing) or (ext_cubins == 0 and ext_size > prev_size):
                # Force non-destructive extraction of the newly selected richer archive
                # without removing extra cubins already compiled in local_cache_root/cupy.
                (local_cache_root / ".archive_extracted").unlink(missing_ok=True)
                (local_cache_root / ".archive_baseline_files.json").unlink(missing_ok=True)

    configure_local_jit_cache(
        local_cache_root=local_cache_root,
        cache_archive=canonical_archive if canonical_archive.is_file() else None,
    )
    cupy_dir = local_cache_root / "cupy"
    cubins_initial = _count_cubin_files(cupy_dir)

    if allow_cpu_fallback:
        hw_profile = probe_gpu_hardware(
            mock_spec={"gpu_name": "CPU-Fallback-Local-Harness", "compute_cap": 8.9, "enable_ozaki_ii": False}
        )
    else:
        hw_profile = probe_gpu_hardware_with_ozaki_gate(
            project_root=str(project_root),
            matrix_dim=1536,
            min_gain_ratio=1.15,
        )

    already_warm = _kernel_folder_is_complete(local_cache_root, cubins_initial, preflight_info["nvrtc_version"])
    use_targeted_only = bool(targeted_warmup) and (not mounted_pack["is_initial_benchmark"]) and (not already_warm)

    hw_prof_tmp = Path(tempfile.mktemp(prefix="qc_hw_prof_", suffix=".json"))
    hw_prof_tmp.write_text(json.dumps(hw_profile.to_dict()), encoding="utf-8")
    phase0b_report: Optional[Dict[str, Any]] = None
    parallel_precompile_report: Optional[Dict[str, Any]] = None

    env_parallel_on = os.environ.get("QC_PARALLEL_NVRTC", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    enable_parallel_prefill = (
        (not skip_warmup)
        and (not already_warm)
        and (not allow_cpu_fallback)
        and (not no_parallel_precompile)
        and env_parallel_on
    )

    try:
        if skip_warmup:
            warmup_action = "skipped_by_flag"
        elif already_warm:
            warmup_action = "reused_existing_warm_cache"
            print(
                f"[GATE 4/4 PHASE 0] Reusing warm {cc_tag} kernel cache ({cubins_initial} cubins in {cupy_dir}).",
                flush=True,
            )
        elif use_targeted_only:
            warmup_action = "targeted_task_pack_phase0b_only"
            print(
                f"[GATE 4/4 PHASE 0] Targeted task-pack {cc_tag} kernel pre-warmup in isolated subprocess "
                f"({local_cache_root}) for '{mounted_pack['pack_name']}' (skipping 22k full-suite cubins)...",
                flush=True,
            )
            if enable_parallel_prefill:
                try:
                    from harness.parallel_nvrtc_precompiler import run_parallel_nvrtc_precompile

                    _, harvest_targets = build_targeted_warmup_plan(
                        project_root=project_root,
                        mounted_pack=mounted_pack,
                        hw_profile=hw_profile,
                        fast_local_test=fast_local_test,
                        include_phase0b_specs=False,
                    )
                    parallel_precompile_report = run_parallel_nvrtc_precompile(
                        project_root=project_root,
                        work_base=work_base,
                        local_cache_root=local_cache_root,
                        mounted_pack=mounted_pack,
                        out_dir=out_dir,
                        fast_local_test=fast_local_test,
                        targeted_only=True,
                        targeted_probes=harvest_targets,
                        prefers_fp32_mixed=bool(hw_profile.prefers_fp32_mixed_kernels),
                    )
                    if str(parallel_precompile_report.get("status", "")) == "COMPLETED":
                        warmup_action = "targeted_parallel_cpu_aot_plus_phase0b"
                except Exception as p_exc:
                    parallel_precompile_report = {
                        "status": "FALLBACK_TO_SERIAL",
                        "targeted_only": True,
                        "reason": f"{type(p_exc).__name__}: {p_exc}",
                    }
                    print(
                        f"[WARNING] Targeted parallel NVRTC pre-fill skipped ({type(p_exc).__name__}: {p_exc}); "
                        "falling back cleanly to serial Phase 0b micro-cluster warmup.",
                        flush=True,
                    )
        else:
            warmup_action = "fresh_phase0_precompile"
            print(
                f"[GATE 4/4 PHASE 0] Precompiling {cc_tag} .cubin operator library in isolated subprocess "
                f"({local_cache_root}) BEFORE starting DFT benchmark timing...",
                flush=True,
            )
            if enable_parallel_prefill:
                try:
                    from harness.parallel_nvrtc_precompiler import run_parallel_nvrtc_precompile

                    parallel_precompile_report = run_parallel_nvrtc_precompile(
                        project_root=project_root,
                        work_base=work_base,
                        local_cache_root=local_cache_root,
                        mounted_pack=mounted_pack,
                        out_dir=out_dir,
                        fast_local_test=fast_local_test,
                    )
                    warmup_action = "parallel_cpu_aot_plus_warmup_seal"
                except Exception as p_exc:
                    parallel_precompile_report = {
                        "status": "FALLBACK_TO_SERIAL",
                        "reason": f"{type(p_exc).__name__}: {p_exc}",
                    }
                    print(
                        f"[WARNING] Parallel NVRTC pre-fill skipped ({type(p_exc).__name__}: {p_exc}); "
                        "falling back cleanly to mature serial Phase 0 warmup_jit_cache.py.",
                        flush=True,
                    )

            p0a_cmd = [
                sys.executable,
                "-u",
                str(project_root / "src" / "harness" / "warmup_jit_cache.py"),
                "--project_root",
                str(project_root),
                "--local_cache_root",
                str(local_cache_root),
                "--archive_out",
                str(canonical_archive),
                "--report_out",
                str(out_dir / f"phase0a_{cc_tag}_build_detail.json"),
                "--hw_profile_json",
                str(hw_prof_tmp),
                "--skip_verify_zero_jit",
            ]
            if allow_cpu_fallback:
                p0a_cmd.append("--allow_cpu_fallback")
            if fast_local_test:
                p0a_cmd.append("--fast_local_test")
            subprocess.check_call(p0a_cmd)

        if (not skip_warmup) and (not mounted_pack["is_initial_benchmark"]):
            p0b_in = Path(tempfile.mktemp(prefix="qc_p0b_in_", suffix=".json"))
            p0b_out = Path(tempfile.mktemp(prefix="qc_p0b_out_", suffix=".json"))
            try:
                p0b_in.write_text(
                    json.dumps(
                        {
                            "project_root": str(project_root),
                            "local_cache_root": str(local_cache_root),
                            "cache_archive": str(canonical_archive),
                            "hw_profile": hw_profile.to_dict(),
                            "mounted_pack": mounted_pack,
                            "allow_cpu_fallback": allow_cpu_fallback,
                            "fast_local_test": fast_local_test,
                            "targeted_warmup": bool(use_targeted_only),
                        }
                    ),
                    encoding="utf-8",
                )
                subprocess.check_call(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--internal_phase0b_in",
                        str(p0b_in),
                        "--internal_phase0b_out",
                        str(p0b_out),
                    ]
                )
                phase0b_report = json.loads(p0b_out.read_text(encoding="utf-8"))
            finally:
                p0b_in.unlink(missing_ok=True)
                p0b_out.unlink(missing_ok=True)
    finally:
        hw_prof_tmp.unlink(missing_ok=True)

    cubins_after_p0 = _count_cubin_files(cupy_dir)
    nebins_after_p0 = sum(1 for _ in cupy_dir.glob("*.nebin"))
    mappings_after_p0 = sum(1 for _ in cupy_dir.glob("*.mapping.json"))
    phase0_wall_s = round(time.perf_counter() - t_p0, 3)

    summary = {
        "cc_tag": cc_tag,
        "warmup_action": warmup_action,
        "isolated_outside_dft_timing": True,
        "phase0_wall_s": phase0_wall_s,
        "local_cache_root": str(local_cache_root),
        "cache_archive": str(canonical_archive),
        "cache_archive_size_mb": round(canonical_archive.stat().st_size / (1024.0 * 1024.0), 3)
        if canonical_archive.is_file()
        else 0.0,
        "cubins_before_phase0": cubins_initial,
        "cubins_after_phase0": cubins_after_p0,
        "nebins_after_phase0": nebins_after_p0,
        "mappings_after_phase0": mappings_after_p0,
        "nvrtc_version": preflight_info["nvrtc_version"],
        "runtime": preflight_info["runtime"],
        "hardware_profile": hw_profile.to_dict(),
        "parallel_precompile": parallel_precompile_report,
        "phase0b_delta": phase0b_report,
        "recorded_utc": _utc_now(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase0_warmup_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        f"[Phase 0 COMPLETE] action={warmup_action} | wall={phase0_wall_s:.2f}s (excluded from DFT timers) | "
        f"cubins={cubins_after_p0} | nebins={nebins_after_p0} | folder={local_cache_root}",
        flush=True,
    )
    return {
        "summary": summary,
        "hw_profile": hw_profile,
        "local_cache_root": local_cache_root,
        "cache_archive": canonical_archive,
    }


def _export_downloadable_cache_archive(
    cache_archive: Path,
    local_cache_root: Path,
    work_base: Path,
    cc_tag: str,
    hw_id: str,
    hw_info: Dict[str, Any],
    preflight_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Ensure all newly compiled cubins are sealed and expose zero-copy downloadable archive + .manifest.json sidecar."""
    from solver.unified_runner import _peek_archive_manifest, persist_incremental_cubins_to_archive

    persist_incremental_cubins_to_archive(local_cache_root=local_cache_root, cache_archive=cache_archive)
    cupy_dir = local_cache_root / "cupy"
    cubin_files = sorted(p.name for p in cupy_dir.glob("*.cubin") if p.is_file())
    nebin_files = sorted(p.name for p in cupy_dir.glob("*.nebin") if p.is_file())

    cur_manifest = _peek_archive_manifest(cache_archive)
    rt = preflight_info["runtime"]
    desired_meta = {
        "solver_version": cur_manifest.get("solver_version", "1.0"),
        "cc_tag": cc_tag,
        "gpu_name": hw_info.get("gpu_name", rt.get("gpu_name", "")),
        "hw_id": hw_id,
        "cuda_driver_version": hw_info.get("cuda_driver_version", ""),
        "nvrtc_version": preflight_info.get("nvrtc_version", ""),
        "driver_version": hw_info.get("driver_version", ""),
        "pyscf_version": rt.get("pyscf_version", ""),
        "gpu4pyscf_version": rt.get("gpu4pyscf_version", ""),
        "cupy_version": rt.get("cupy_version", ""),
        "cutensor_active": bool(rt.get("cutensor_active", False)),
        "total_cubins": len(cubin_files),
        "total_nebins": len(nebin_files),
    }
    if not cache_archive.is_file():
        from harness.warmup_jit_cache import package_jit_cache_archive

        package_jit_cache_archive(
            local_cache_root=local_cache_root,
            archive_out_path=cache_archive,
            metadata={**cur_manifest, **desired_meta},
        )

    export_cache_path = work_base / f"{cc_tag}_full_cache_{hw_id}.tar.gz"
    sidecar_manifest_path = work_base / f"{cc_tag}_full_cache_{hw_id}.manifest.json"
    preserved_existing = False
    preserved_existing_cubins = 0
    is_same_export = False
    if cache_archive.is_file() and export_cache_path.is_file():
        try:
            is_same_export = (cache_archive.resolve() == export_cache_path.resolve()) or os.path.samefile(
                cache_archive, export_cache_path
            )
        except OSError:
            is_same_export = False

    if cache_archive.is_file() and (not is_same_export):
        existing_is_larger = False
        existing_cubins = 0
        existing_size = 0
        if export_cache_path.is_file():
            existing_manifest = _peek_archive_manifest(export_cache_path) or {}
            existing_cubins = int(existing_manifest.get("total_cubins") or existing_manifest.get("cubin_count") or 0)
            existing_size = int(export_cache_path.stat().st_size)
            new_size = int(cache_archive.stat().st_size)
            existing_is_larger = (existing_cubins > len(cubin_files)) or (
                existing_cubins == 0 and len(cubin_files) < 15000 and existing_size > new_size
            )
        if existing_is_larger:
            preserved_existing = True
            preserved_existing_cubins = existing_cubins
            link_mode = "preserved_existing_larger_archive"
            print(
                f"[WARNING] Preserving existing larger cache archive {export_cache_path} "
                f"(existing_cubins={existing_cubins}, size_mb={existing_size / (1024.0 * 1024.0):.1f}) "
                f"instead of overwriting with partial local archive ({len(cubin_files)} cubins).",
                flush=True,
            )
        else:
            try:
                if export_cache_path.exists():
                    export_cache_path.unlink()
                os.link(cache_archive, export_cache_path)
                link_mode = "hardlink_zero_copy"
            except OSError:
                shutil.copy2(cache_archive, export_cache_path)
                link_mode = "copied"
    else:
        link_mode = "in_place"

    size_mb = round(export_cache_path.stat().st_size / (1024.0 * 1024.0), 3) if export_cache_path.is_file() else 0.0
    sha256_val = _sha256_file(export_cache_path) if export_cache_path.is_file() else ""

    if not preserved_existing:
        sidecar_payload = {
            **cur_manifest,
            **desired_meta,
            "archive_filename": export_cache_path.name,
            "archive_size_mb": size_mb,
            "archive_sha256": sha256_val,
            "exported_utc": _utc_now(),
        }
        sidecar_manifest_path.write_text(
            json.dumps(sidecar_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    export_total_cubins = preserved_existing_cubins if (preserved_existing and preserved_existing_cubins > 0) else len(cubin_files)
    return {
        "export_cache_archive": str(export_cache_path),
        "sidecar_manifest": str(sidecar_manifest_path),
        "size_mb": size_mb,
        "sha256": sha256_val,
        "link_mode": link_mode,
        "total_cubins": export_total_cubins,
        "local_total_cubins": len(cubin_files),
        "preserved_existing_larger_archive": preserved_existing,
        "total_nebins": len(nebin_files),
        "environment_provenance": desired_meta,
    }


def audit_and_package_deliverables(
    run_label: str,
    mode: str,
    hw_id: str,
    cc_tag: str,
    mounted_pack: Dict[str, Any],
    out_dir: Path,
    work_base: Path,
    local_cache_root: Optional[Path],
    cache_archive: Optional[Path],
    phase0_cubins: int,
    hw_info: Dict[str, Any],
    preflight_info: Dict[str, Any],
    log_file: str = "",
    is_partial_run: bool = False,
    partial_tag: str = "",
) -> Dict[str, Any]:
    """Verify completed benchmark records, audit .cubin generation, and package downloadable archives."""
    jsonl_path = out_dir / "results.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing output results.jsonl at {jsonl_path}")

    recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {str(r["task_id"]): r for r in recs}
    status_counts = Counter(str(r.get("status", "UNKNOWN")) for r in by_id.values())
    total_steady_s = sum(float(r.get("t_steady_s") or 0.0) for r in by_id.values())
    total_jit_s = sum(float(r.get("t_jit_compile_s") or 0.0) for r in by_id.values())
    total_kj = sum(float(r.get("energy_joules") or 0.0) for r in by_id.values()) / 1000.0

    missing_file_crashes = [
        tid
        for tid, r in by_id.items()
        if "Unsupported atom symbol" in str(r.get("error_msg") or "")
        or "FileNotFoundError" in str(r.get("error_msg") or "")
    ]
    if missing_file_crashes:
        raise RuntimeError(
            f"CRITICAL: Missing-file crashes detected in {len(missing_file_crashes)} tasks: {missing_file_crashes[:5]}"
        )

    expected_total = int(mounted_pack["num_tasks"])
    if not is_partial_run and len(by_id) < expected_total:
        raise RuntimeError(
            f"Incomplete benchmark run: recorded {len(by_id)}/{expected_total} unique tasks. "
            "Re-run the launcher script to resume automatically."
        )

    silent_joltqc_fallbacks = [
        tid
        for tid, r in by_id.items()
        if str(r.get("route_mode", "")) in ("RIJ_MIXEDK", "RIJ_MIXEDK_GRAD", "ANNEALED_DIRECT_SCF")
        and "native_gpu4pyscf_rys" in str(r.get("k_backend", ""))
    ]

    cache_export_info: Optional[Dict[str, Any]] = None
    if mode == "adaptive_accelerated" and local_cache_root is not None and cache_archive is not None:
        from solver.unified_runner import kernel_archive_enabled

        if kernel_archive_enabled():
            cache_export_info = _export_downloadable_cache_archive(
                cache_archive=cache_archive,
                local_cache_root=local_cache_root,
                work_base=work_base,
                cc_tag=cc_tag,
                hw_id=hw_id,
                hw_info=hw_info,
                preflight_info=preflight_info,
            )
        cupy_dir = local_cache_root / "cupy"
        cubin_inventory = sorted(p.name for p in cupy_dir.glob("*.cubin") if p.is_file())
        tasks_with_runtime_compile = [
            {
                "task_id": tid,
                "route_mode": r.get("route_mode"),
                "k_backend": r.get("k_backend"),
                "new_cubins_compiled": int(r.get("new_cubins_compiled") or 0),
                "nvrtc_compile_calls": int(r.get("nvrtc_compile_calls") or 0),
                "t_jit_compile_s": float(r.get("t_jit_compile_s") or 0.0),
            }
            for tid, r in by_id.items()
            if int(r.get("new_cubins_compiled") or 0) > 0 or int(r.get("nvrtc_compile_calls") or 0) > 0
        ]
        cubin_audit = {
            "run_label": run_label,
            "hw_id": hw_id,
            "cc_tag": cc_tag,
            "pack_name": mounted_pack["pack_name"],
            "phase0_precompiled_cubins": phase0_cubins,
            "final_total_cubins": len(cubin_inventory),
            "phase1_net_new_cubins": max(0, len(cubin_inventory) - phase0_cubins),
            "phase1_total_t_jit_compile_s": round(total_jit_s, 6),
            "tasks_triggering_runtime_compile_count": len(tasks_with_runtime_compile),
            "tasks_triggering_runtime_compile": tasks_with_runtime_compile,
            "silent_joltqc_fallbacks": silent_joltqc_fallbacks,
            "cache_export": cache_export_info,
            "cubin_sha1_filenames": cubin_inventory,
            "recorded_utc": _utc_now(),
        }
        (out_dir / "cubin_generation_audit.json").write_text(
            json.dumps(cubin_audit, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )

    if log_file and Path(log_file).is_file():
        shutil.copy2(log_file, out_dir / f"{run_label}_pipeline.log")

    suffix = f"_{partial_tag}" if partial_tag else ""
    if mounted_pack["is_initial_benchmark"]:
        results_tar_name = f"{mode}_{hw_id}{suffix}.tar.gz"
        arc_prefix = f"{hw_id}/{mode}"
    else:
        results_tar_name = f"{mode}_{mounted_pack['pack_name']}__{hw_id}{suffix}.tar.gz"
        arc_prefix = f"{mounted_pack['pack_name']}/{hw_id}/{mode}"

    results_archive_path = work_base / results_tar_name
    tmp_res_tar = results_archive_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_res_tar, "w:gz", compresslevel=6) as tf:
        tf.add(str(out_dir), arcname=arc_prefix)
    tmp_res_tar.replace(results_archive_path)
    res_size_mb = round(results_archive_path.stat().st_size / (1024.0 * 1024.0), 3)

    print("\n" + "=" * 100, flush=True)
    print(f"=== {hw_id} ({run_label} | {mode} | pack={mounted_pack['pack_name']}) AUDIT COMPLETE ===", flush=True)
    print(f"  1. Unique Tasks Recorded     : {len(by_id)} / {expected_total}", flush=True)
    print(f"  2. Status Breakdown          : {dict(status_counts)}", flush=True)
    print(f"  3. Total Steady Compute Time : {total_steady_s:.2f} s ({total_steady_s / 3600.0:.2f} h)", flush=True)
    print(f"  4. Phase 1 Residual JIT Time : {total_jit_s:.4f} s (excluded from steady time)", flush=True)
    print(f"  5. Total GPU Energy (NVML)   : {total_kj:.2f} kJ ({total_kj / 3600.0:.4f} kWh)", flush=True)
    if mode == "adaptive_accelerated":
        print(f"  6. Silent JoltQC Fallbacks   : {len(silent_joltqc_fallbacks)}", flush=True)
    print(f"  7. Deliverable A (Results)   : {results_archive_path} ({res_size_mb} MB)", flush=True)
    if cache_export_info is not None:
        print(
            f"  8. Deliverable B (.cubin)    : {cache_export_info['export_cache_archive']} "
            f"({cache_export_info['size_mb']} MB, {cache_export_info['total_cubins']} cubins)",
            flush=True,
        )
        print(f"  9. Cache Provenance Sidecar  : {cache_export_info['sidecar_manifest']}", flush=True)
    print("=" * 100, flush=True)
    print("[DOWNLOAD INSTRUCTIONS]", flush=True)
    print(f"  1. Download Results Archive : {results_archive_path}", flush=True)
    if cache_export_info is not None:
        print(f"  2. Download Operator Cache  : {cache_export_info['export_cache_archive']}", flush=True)
        print(f"     (+ optional ID manifest) : {cache_export_info['sidecar_manifest']}", flush=True)

    return {
        "recorded_tasks": len(by_id),
        "expected_tasks": expected_total,
        "status_counts": dict(status_counts),
        "total_steady_s": round(total_steady_s, 3),
        "total_energy_kj": round(total_kj, 3),
        "silent_joltqc_fallbacks": len(silent_joltqc_fallbacks),
        "results_archive": str(results_archive_path),
        "results_archive_size_mb": res_size_mb,
        "cache_export": cache_export_info,
    }


def _discover_task_pack(explicit_arg: str, search_dirs: Sequence[Path]) -> Path:
    if explicit_arg:
        p = Path(explicit_arg)
        if p.exists():
            return p.resolve()
        for d in search_dirs:
            cand = d / explicit_arg
            if cand.exists():
                return cand.resolve()
        raise FileNotFoundError(f"Explicitly requested --task_pack '{explicit_arg}' was not found.")

    found: List[Path] = []
    seen_real: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pat in ("task_pack_*.tar.gz", "task_pack_*.tgz"):
            for p in sorted(d.glob(pat)):
                rp = p.resolve()
                if rp not in seen_real:
                    seen_real.add(rp)
                    found.append(rp)

    if not found:
        raise FileNotFoundError(
            "No task_pack_*.tar.gz found in workspace! Pass --tasks <folder or file>, or place "
            "a task_pack_<name>.tar.gz alongside the launcher script."
        )
    if len(found) == 1:
        return found[0]
    preferred = next((p for p in found if p.name == INITIAL_TASK_PACK_DEFAULT_NAME), None)
    if preferred is not None:
        print(
            f"[TaskPack] Multiple task packs detected ({[p.name for p in found]}); "
            f"defaulting to {preferred.name} (pass --tasks <file> to select another).",
            flush=True,
        )
        return preferred
    raise RuntimeError(
        f"Multiple custom task packs detected ({[p.name for p in found]}). "
        "Please disambiguate with: --tasks <pack_filename.tar.gz>"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AdaQC task runner and package builder."
    )
    # Internal subprocess worker flags
    parser.add_argument("--internal_preflight_out", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_phase0b_in", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal_phase0b_out", type=str, default="", help=argparse.SUPPRESS)

    # Package build flags
    parser.add_argument(
        "--build_default_bundles",
        action="store_true",
        help="Build adaqc-1.0.tar.gz and task_pack_benchmark.tar.gz into --bundle_out_dir.",
    )
    parser.add_argument("--bundle_out_dir", type=str, default="", help="Output directory for --build_default_bundles.")
    parser.add_argument("--create_task_pack_tasks", type=str, default="", help="Build a custom task_pack.tar.gz from tasks.json.")
    parser.add_argument("--create_task_pack_molecules", type=str, default="", help="Molecules directory for --create_task_pack_tasks.")
    parser.add_argument("--create_task_pack_reactions", type=str, default="", help="Optional reactions.json for custom pack.")
    parser.add_argument("--create_task_pack_name", type=str, default="custom_pack", help="Logical name for custom task pack.")
    parser.add_argument("--create_task_pack_out", type=str, default="", help="Output .tar.gz path for custom task pack.")

    # Runtime execution flags
    parser.add_argument("--run_label", type=str, default="adaqc", help="Label of this run in logs and records.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("adaptive_accelerated", "traditional_baseline"),
        default="adaptive_accelerated",
        help="Execution engine mode.",
    )
    parser.add_argument("--expected_slug", type=str, default="rtx4090", help="Expected GPU slug, e.g. rtx4090.")
    parser.add_argument("--expected_hw_id", type=str, default="rtx4090_24gb", help="Canonical hardware ID.")
    parser.add_argument("--min_vram_gb", type=int, default=20, help="Minimum physical VRAM capacity in GB.")
    parser.add_argument(
        "--nominal_tdp_w",
        type=int,
        default=0,
        help="Accepted and ignored (power is recorded, never enforced).",
    )
    parser.add_argument("--project_root", type=str, default="/workspace/adaqc", help="Folder with the unpacked package.")
    parser.add_argument("--work_base", type=str, default="/workspace", help="Top-level working directory.")
    parser.add_argument("--task_pack", "--tasks", dest="task_pack", type=str, default="", help="Path to task_pack_*.tar.gz.")
    parser.add_argument("--cache_archive", type=str, default="", help="Optional precompiled sm_XX_full_cache.tar.gz.")
    parser.add_argument("--local_cache_root", type=str, default="", help="Optional local NVMe cache directory.")
    parser.add_argument("--log_file", type=str, default="", help="Active pipeline log file path.")
    parser.add_argument("--smoke", action="store_true", help="Run fast O1-O8 8-task smoke verification after Phase 0 warmup.")
    parser.add_argument("--skip_warmup", action="store_true", help="Skip Phase 0 synthetic kernel cache build.")
    parser.add_argument(
        "--targeted_warmup",
        action="store_true",
        help="For custom tasks without a warm full cache, compile only the kernels these tasks need instead of the full set.",
    )
    parser.add_argument("--force_rerun", action="store_true", help="Force re-execution of already converged tasks.")
    parser.add_argument("--max_tasks", type=int, default=0, help="Cap on pending tasks to execute.")
    parser.add_argument("--shard_idx", type=int, default=0, help="Zero-based shard index.")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of shards.")
    parser.add_argument("--task_ids", type=str, default="", help="Comma-separated subset of task_ids to execute.")
    parser.add_argument("--min_nao", type=int, default=0, help="Minimum N_AO filter.")
    parser.add_argument("--max_nao", type=int, default=0, help="Maximum N_AO filter.")
    parser.add_argument("--allow_any_gpu", action="store_true", help="Bypass strict GPU SKU slug check for ad-hoc runs.")
    parser.add_argument("--allow_cpu_fallback", action="store_true", help="Local CPU fallback for testing without a GPU.")
    parser.add_argument("--fast_local_test", action="store_true", help="Compact Phase 0 warmup for local testing.")
    parser.add_argument(
        "--no_parallel_precompile",
        action="store_true",
        help="Disable multi-core pure-CPU NVRTC pre-fill and run the serial Phase 0 warmup_jit_cache.py only.",
    )
    parser.add_argument(
        "--force_slow_host",
        action="store_true",
        help="Override every host and GPU hard check at once (also via QC_FORCE_SLOW_HOST=1); recorded.",
    )
    parser.add_argument(
        "--gate_override",
        type=str,
        default="",
        help="Comma-separated capability checks to override individually (vram,ram,vcpu,disk,cpu,pcie; also via QC_GATE_OVERRIDE); recorded per check.",
    )
    parser.add_argument(
        "--force_input_gate",
        action="store_true",
        help="Override blocking input-check findings (also via QC_FORCE_INPUT_GATE=1); recorded as overridden.",
    )
    return parser.parse_args(argv)


def _activate_runtime_shims(project_root: Path) -> None:
    shim_dir = project_root / "src" / "harness" / "runtime_shims"
    if not shim_dir.is_dir():
        shim_dir = _THIS_DIR / "runtime_shims"
    if shim_dir.is_dir():
        shim_str = str(shim_dir.resolve())
        cur_pp = os.environ.get("PYTHONPATH", "")
        parts = [p for p in cur_pp.split(":") if p]
        if shim_str not in parts:
            os.environ["PYTHONPATH"] = ":".join([shim_str] + parts)
        if shim_str not in sys.path:
            sys.path.insert(0, shim_str)
        try:
            import sitecustomize  # noqa: F401
        except Exception:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if getattr(args, "project_root", ""):
        _activate_runtime_shims(Path(args.project_root).resolve())

    # Internal isolated worker branches (exit immediately to release 100% of GPU context VRAM)
    if args.internal_preflight_out:
        res = _execute_preflight_worker(
            project_root=Path(args.project_root).resolve(),
            mode=args.mode,
            allow_cpu_fallback=bool(args.allow_cpu_fallback),
        )
        Path(args.internal_preflight_out).write_text(json.dumps(res), encoding="utf-8")
        return 0

    if args.internal_phase0b_in and args.internal_phase0b_out:
        _execute_phase0b_worker(
            payload_path=Path(args.internal_phase0b_in).resolve(),
            out_json_path=Path(args.internal_phase0b_out).resolve(),
        )
        return 0

    if args.build_default_bundles:
        repo_root = _REPO_DIR.resolve()
        out_dir = Path(args.bundle_out_dir).resolve() if args.bundle_out_dir else (repo_root / "dist")
        alg_info = build_universal_algorithm_package(
            repo_root=repo_root,
            out_archive_path=out_dir / ALGORITHM_ARCHIVE_DEFAULT_NAME,
        )
        pack_info = build_task_pack_archive(
            out_archive_path=out_dir / INITIAL_TASK_PACK_DEFAULT_NAME,
            tasks_json_path=repo_root / "benchmarks" / "initial_benchmark" / "initial_benchmark.json",
            molecules_root=repo_root,
            pack_name="initial_benchmark",
            reactions_json_path=repo_root / "benchmarks" / "reactions" / "reaction_definitions.json",
            molecule_catalog_path=repo_root / "benchmarks" / "molecule_catalog.json",
        )
        print(json.dumps({"algorithm_package": alg_info, "initial_task_pack": pack_info}, indent=2), flush=True)
        return 0

    if args.create_task_pack_tasks:
        t_path = Path(args.create_task_pack_tasks).resolve()
        m_root = Path(args.create_task_pack_molecules).resolve() if args.create_task_pack_molecules else t_path.parent
        r_path = Path(args.create_task_pack_reactions).resolve() if args.create_task_pack_reactions else None
        out_p = (
            Path(args.create_task_pack_out).resolve()
            if args.create_task_pack_out
            else (Path.cwd() / f"task_pack_{args.create_task_pack_name}.tar.gz")
        )
        info = build_task_pack_archive(
            out_archive_path=out_p,
            tasks_json_path=t_path,
            molecules_root=m_root,
            pack_name=args.create_task_pack_name,
            reactions_json_path=r_path,
        )
        print(json.dumps(info, indent=2), flush=True)
        return 0

    project_root = Path(args.project_root).resolve()
    work_base = Path(args.work_base).resolve()
    work_base.mkdir(parents=True, exist_ok=True)
    os.environ["QC_PROJECT_ROOT"] = str(project_root)

    # Gate 1: SHA-256 verification of every module in checksums.json
    freeze_info = verify_module_checksums(project_root)
    print(
        f"[GATE 1/4 PASS] Verified {freeze_info['module_count']}/{freeze_info['module_count']} modules "
        f"(AdaQC {freeze_info['solver_version']}).",
        flush=True,
    )

    # Gate 2: GPU identification, host check and dependency installation
    prelim_out_dir = project_root / "results" / "initial_benchmark" / args.expected_hw_id / args.mode
    hw_info = verify_gpu_and_record_telemetry(
        run_label=args.run_label,
        expected_slug=args.expected_slug,
        expected_hw_id=args.expected_hw_id,
        min_vram_gb=args.min_vram_gb,
        nominal_tdp_w=args.nominal_tdp_w,
        out_dir=prelim_out_dir,
        work_base=work_base,
        allow_any_gpu=bool(args.allow_any_gpu),
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )
    gate_rep = run_host_capability_gate(
        hw_info=hw_info,
        out_dir=prelim_out_dir,
        work_base=work_base,
        force_slow_host=bool(args.force_slow_host),
        gate_override=args.gate_override,
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )
    if not os.environ.get("OMP_NUM_THREADS", "").strip():
        eff_omp = max(1, min(32, int(float(gate_rep.get("effective_vcpu") or 8))))
        os.environ["OMP_NUM_THREADS"] = str(eff_omp)
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(eff_omp))
    ensure_runtime_dependencies(
        cuda_driver_ver=str(hw_info.get("cuda_driver_version", "13.0")),
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )

    # Normalize LD_LIBRARY_PATH (pip wheel nvidia/*/lib ahead of /usr/local/cuda/lib64)
    # BEFORE spawning Gate 4 Preflight, Phase 0a/0b, and Phase 1 so every subprocess
    # binds the exact same libnvrtc.so version and achieves 100% Phase 0 -> Phase 1 cache hit.
    from solver.unified_runner import ensure_cutensor_and_joltqc_env

    ensure_cutensor_and_joltqc_env(project_root=project_root, install_joltqc_if_missing=True)

    # GPU check: isolated capability probe (pinned H2D floor; throughput and power recorded)
    run_gpu_capability_gate(
        project_root=project_root,
        hw_info=hw_info,
        out_dir=prelim_out_dir,
        force_slow_host=bool(args.force_slow_host),
        gate_override=args.gate_override,
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )

    # Gate 3: Mount & auto-complete pluggable task pack
    pack_path = _discover_task_pack(args.task_pack, search_dirs=[work_base, Path.cwd().resolve(), project_root])
    mounted_pack = mount_pluggable_task_pack(project_root=project_root, task_pack_path=pack_path)
    print(
        f"[GATE 2/4 PASS] Mounted task pack '{mounted_pack['pack_name']}' from {pack_path.name}: "
        f"{mounted_pack['num_tasks']} tasks, {mounted_pack['num_unique_xyz']} unique .xyz files, "
        f"{mounted_pack['num_reactions']} reactions.",
        flush=True,
    )

    out_dir = (
        project_root / "results" / "initial_benchmark" / args.expected_hw_id / args.mode
        if mounted_pack["is_initial_benchmark"]
        else project_root / "results" / mounted_pack["pack_name"] / args.expected_hw_id / args.mode
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() != prelim_out_dir.resolve() and (prelim_out_dir / "host_hardware_info.json").is_file():
        shutil.copy2(prelim_out_dir / "host_hardware_info.json", out_dir / "host_hardware_info.json")

    # Input check: plausibility audit (milliseconds, before any kernel compilation)
    run_input_physics_gate(
        project_root=project_root,
        mounted_pack=mounted_pack,
        out_dir=out_dir,
        force_input_gate=bool(args.force_input_gate),
        task_ids_csv=args.task_ids,
    )

    # Gate 4: Subprocess-isolated Preflight NVRTC sm_XX RawKernel + cuTENSOR + JoltQC verification
    preflight_info = run_preflight_compiler_and_backend_gate(
        project_root=project_root,
        mode=args.mode,
        allow_cpu_fallback=bool(args.allow_cpu_fallback),
    )
    cc_tag = str(preflight_info["cc_tag"])

    local_cache_root: Optional[Path] = None
    cache_archive: Optional[Path] = None
    phase0_cubins = 0

    is_partial = bool(
        args.smoke
        or args.max_tasks > 0
        or args.num_shards > 1
        or bool(args.task_ids.strip())
        or args.min_nao > 0
        or args.max_nao > 0
    )
    partial_tag = (
        "smoke"
        if args.smoke
        else (f"shard{args.shard_idx}of{args.num_shards}" if args.num_shards > 1 else ("subset" if is_partial else ""))
    )

    if args.mode == "adaptive_accelerated":
        p0 = run_phase0_kernel_cache_preparation(
            project_root=project_root,
            work_base=work_base,
            cc_tag=cc_tag,
            preflight_info=preflight_info,
            mounted_pack=mounted_pack,
            out_dir=out_dir,
            explicit_cache_archive=args.cache_archive,
            local_cache_root_arg=args.local_cache_root,
            skip_warmup=bool(args.skip_warmup),
            allow_cpu_fallback=bool(args.allow_cpu_fallback),
            fast_local_test=bool(args.fast_local_test),
            no_parallel_precompile=bool(args.no_parallel_precompile),
            targeted_warmup=bool(args.targeted_warmup),
        )
        local_cache_root = p0["local_cache_root"]
        cache_archive = p0["cache_archive"]
        phase0_cubins = int(p0["summary"]["cubins_after_phase0"])

        preset_val = ""
        eff_max_tasks = int(args.max_tasks)
        if args.smoke:
            if mounted_pack["is_initial_benchmark"]:
                preset_val = "smoke_8"
            elif eff_max_tasks == 0:
                eff_max_tasks = 3

        print(
            f"\n[Phase 1] Starting Warm-Cache Steady-State Adaptive Solver ({args.expected_hw_id}, "
            f"pack={mounted_pack['pack_name']}, cubins_ready={phase0_cubins})...",
            flush=True,
        )
        p1_cmd = [
            sys.executable,
            "-u",
            str(project_root / "src" / "solver" / "unified_runner.py"),
            "--project_root",
            str(project_root),
            "--benchmark",
            mounted_pack["benchmark_rel"],
            "--reactions",
            mounted_pack["reactions_rel"],
            "--hw_id",
            args.expected_hw_id,
            "--out_dir",
            str(out_dir),
            "--cache_archive",
            str(cache_archive),
            "--local_cache_root",
            str(local_cache_root),
            "--shard_idx",
            str(args.shard_idx),
            "--num_shards",
            str(args.num_shards),
        ]
        if args.force_rerun:
            p1_cmd.append("--force_rerun")
        else:
            p1_cmd.append("--resume")
        if eff_max_tasks > 0:
            p1_cmd.extend(["--max_tasks", str(eff_max_tasks)])
        if preset_val:
            p1_cmd.extend(["--preset", preset_val])
        if args.task_ids.strip():
            p1_cmd.extend(["--task_ids", args.task_ids.strip()])
        if args.min_nao > 0:
            p1_cmd.extend(["--min_nao", str(args.min_nao)])
        if args.max_nao > 0:
            p1_cmd.extend(["--max_nao", str(args.max_nao)])
        if args.allow_cpu_fallback:
            p1_cmd.append("--allow_cpu_fallback")

        _run_phase1_with_host_ram_sampler(p1_cmd, out_dir, hw_info, args.run_label)
    else:
        eff_max_tasks = 3 if (args.smoke and args.max_tasks == 0) else int(args.max_tasks)
        print(
            f"\n[Phase 1] Starting Stock FP64 Traditional Baseline ({args.expected_hw_id}, "
            f"pack={mounted_pack['pack_name']})...",
            flush=True,
        )
        p1_cmd = [
            sys.executable,
            "-u",
            str(project_root / "src" / "baseline" / "run_traditional_task.py"),
            "--project_root",
            str(project_root),
            "--benchmark",
            mounted_pack["benchmark_rel"],
            "--hw_id",
            args.expected_hw_id,
            "--out_dir",
            str(out_dir),
            "--shard_idx",
            str(args.shard_idx),
            "--num_shards",
            str(args.num_shards),
        ]
        if not args.force_rerun:
            p1_cmd.append("--resume")
        if eff_max_tasks > 0:
            p1_cmd.extend(["--max_tasks", str(eff_max_tasks)])
        _run_phase1_with_host_ram_sampler(p1_cmd, out_dir, hw_info, args.run_label)

    # Phase 2: Audit & package result archives into work_base
    audit_and_package_deliverables(
        run_label=args.run_label,
        mode=args.mode,
        hw_id=args.expected_hw_id,
        cc_tag=cc_tag,
        mounted_pack=mounted_pack,
        out_dir=out_dir,
        work_base=work_base,
        local_cache_root=local_cache_root,
        cache_archive=cache_archive,
        phase0_cubins=phase0_cubins,
        hw_info=hw_info,
        preflight_info=preflight_info,
        log_file=args.log_file,
        is_partial_run=is_partial,
        partial_tag=partial_tag,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
