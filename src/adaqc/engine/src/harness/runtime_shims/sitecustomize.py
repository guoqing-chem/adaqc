"""Non-intrusive runtime compatibility shims (`src/harness/runtime_shims/sitecustomize.py`).

Activated automatically via ``PYTHONPATH=<project_root>/src/harness/runtime_shims`` so
all parent and child subprocesses stay compatible across diverse GPU container
environments:

  1. Cycle-safe ``glob.glob`` guard for NVIDIA HPC-X containers whose
     ``/usr/lib`` contains circular directory symlinks (preventing infinite CPU spin
     in ``_find_cutensor_so_files()`` and ``_find_nvidia_cuda_lib_dirs()``).
  2. CuPy 14.2+ graceful signature guard on ``unified_runner.install_cupy_persistent_cache_hooks``:
     on the pinned software stack (``cupy==14.0.1``), ``_compile_with_cache_cuda`` accepts
     all 12 parameters and runs 100% natively; if a future GPU container forces ``cupy>=14.2``
     where upstream removed positional parameters before ``backend``, this guard preserves
     ``_preprocess`` and ``cuTENSOR`` acceleration while restoring CuPy's native
     ``_compile_with_cache_cuda`` so positional shifts never trigger ``Invalid backend``.
"""

from __future__ import annotations

import fnmatch
import functools
import glob as _glob
import importlib.machinery as _machinery
import inspect
import os
import site
import sys
from typing import Any, List


_ORIG_GLOB = _glob.glob


def _fast_cycle_safe_cutensor_glob(pattern: str) -> List[str]:
    """Locate libcutensor.so* files without following circular directory symlinks."""
    results: List[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        if p not in seen and os.path.exists(p):
            seen.add(p)
            results.append(p)

    if pattern.startswith("/usr/lib/"):
        for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"):
            if not os.path.isdir(d):
                continue
            try:
                for name in os.listdir(d):
                    if fnmatch.fnmatch(name, "libcutensor.so*"):
                        _add(os.path.join(d, name))
            except OSError:
                continue
        return sorted(results)

    roots: List[str] = []
    for cand in list(site.getsitepackages()) + _ORIG_GLOB("/usr/local/lib/python*/dist-packages"):
        if os.path.isdir(cand) and cand not in roots:
            roots.append(cand)

    for root_dir in roots:
        try:
            top_entries = os.listdir(root_dir)
        except OSError:
            continue
        for entry in top_entries:
            low = entry.lower()
            if not (low.startswith("cutensor") or low.startswith("nvidia") or low.startswith("cupy")):
                continue
            sub_root = os.path.join(root_dir, entry)
            if not os.path.isdir(sub_root) or os.path.islink(sub_root):
                continue
            for cur_dir, dirnames, filenames in os.walk(sub_root, followlinks=False):
                dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(cur_dir, d))]
                for fn in filenames:
                    if fnmatch.fnmatch(fn, "libcutensor.so*"):
                        _add(os.path.join(cur_dir, fn))
    return sorted(results)


def _fast_cycle_safe_nvidia_lib_glob(pattern: str) -> List[str]:
    """Locate nvidia/*/lib directories without following circular directory symlinks."""
    results: List[str] = []
    seen: set[str] = set()
    base_roots: List[str] = []
    for cand in list(site.getsitepackages()) + _ORIG_GLOB("/usr/local/lib/python*/dist-packages"):
        nv_root = os.path.join(cand, "nvidia")
        if os.path.isdir(nv_root) and nv_root not in base_roots:
            base_roots.append(nv_root)

    for nv_root in base_roots:
        for cur_dir, dirnames, _ in os.walk(nv_root, followlinks=False):
            dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(cur_dir, d))]
            if os.path.basename(cur_dir) == "lib" and cur_dir not in seen:
                seen.add(cur_dir)
                results.append(cur_dir)
    return sorted(results)


def _cycle_safe_glob(pathname: Any, *args: Any, **kwargs: Any) -> List[str]:
    recursive = bool(kwargs.get("recursive", False))
    if not recursive and len(args) >= 2:
        recursive = bool(args[1])
    if recursive and isinstance(pathname, (str, os.PathLike)):
        pat = os.fspath(pathname)
        if "**" in pat:
            if "libcutensor.so" in pat:
                return _fast_cycle_safe_cutensor_glob(pat)
            if pat.endswith("/nvidia/**/lib"):
                return _fast_cycle_safe_nvidia_lib_glob(pat)
    return _ORIG_GLOB(pathname, *args, **kwargs)


if not getattr(_glob, "_qc_cycle_safe_patched", False):
    _glob.glob = _cycle_safe_glob  # type: ignore[assignment]
    setattr(_glob, "_qc_cycle_safe_patched", True)


def _wrap_unified_runner_hooks(mod: Any) -> None:
    """Guard install_cupy_persistent_cache_hooks when upstream CuPy >= 14.2 alters _compile_with_cache_cuda."""
    orig_install = getattr(mod, "install_cupy_persistent_cache_hooks", None)
    if not callable(orig_install) or getattr(orig_install, "_qc_cupy142_guarded", False):
        return

    @functools.wraps(orig_install)
    def _safe_install_cupy_hooks(*args: Any, **kwargs: Any) -> Any:
        c_comp = None
        orig_compile_fn = None
        needs_restore = False
        try:
            import cupy.cuda.compiler as _cc  # type: ignore

            c_comp = _cc
            if not getattr(c_comp, "_adaqc_persistent_hooks", False):
                cand = getattr(c_comp, "_compile_with_cache_cuda", None)
                if callable(cand):
                    try:
                        pnames = list(inspect.signature(cand).parameters.keys())
                        if len(pnames) != 12 or pnames[:6] != [
                            "source",
                            "options",
                            "arch",
                            "cache_dir",
                            "extra_source",
                            "backend",
                        ]:
                            orig_compile_fn = cand
                            needs_restore = True
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass

        res = orig_install(*args, **kwargs)
        if needs_restore and c_comp is not None and orig_compile_fn is not None:
            setattr(c_comp, "_compile_with_cache_cuda", orig_compile_fn)
        return res

    setattr(_safe_install_cupy_hooks, "_qc_cupy142_guarded", True)
    setattr(mod, "install_cupy_persistent_cache_hooks", _safe_install_cupy_hooks)


class _UnifiedRunnerGuardLoader:
    def __init__(self, orig_loader: Any) -> None:
        self._orig = orig_loader

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._orig, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        _wrap_unified_runner_hooks(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class _UnifiedRunnerGuardFinder:
    _in_find = False
    _targets = {"solver.unified_runner", "src.solver.unified_runner"}

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._targets or self._in_find:
            return None
        self._in_find = True
        try:
            spec = _machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None and not isinstance(spec.loader, _UnifiedRunnerGuardLoader):
                spec.loader = _UnifiedRunnerGuardLoader(spec.loader)
            return spec
        finally:
            self._in_find = False


for _tname in ("solver.unified_runner", "src.solver.unified_runner"):
    if _tname in sys.modules:
        _wrap_unified_runner_hooks(sys.modules[_tname])
if not any(isinstance(f, _UnifiedRunnerGuardFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _UnifiedRunnerGuardFinder())
