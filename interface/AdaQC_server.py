#!/usr/bin/env python3
"""Local AdaQC service for Gaussian External and ORCA ExtOpt."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
import dispersion
from engine import AdaEngine, Settings
from wavefunction import FORMATS, output_paths


# Keep these shortcuts stable for interactive input and recorded job configurations.
METHODS = (
    "wB97X-D4", "wB97M-V", "B3LYP", "PBE0", "PBE", "BLYP", "BP86", "TPSS",
    "M06-2X", "CAM-B3LYP", "wB97X", "wB97X-V", "wB97M-D4", "B97M-V", "B97M-D4",
    "wB97X-D4-rev", "B3PW91", "BHandHLYP", "revPBE", "revTPSS", "TPSSh", "SCAN",
    "r2SCAN", "M06-L", "M06", "M06-HF", "MN15", "HSE06", "B97-1", "M05-2X", "PBEsol", "HF",
)
OPTIONS = {
    "xc": ("Functional or method", tuple(x.lower() for x in METHODS)),
    "basis": ("Basis set", (
        "def2-svp", "def2-tzvp", "def2-tzvpp", "def2-qzvp", "6-31g", "6-31g(d)",
        "6-31+g(d,p)", "cc-pvdz", "cc-pvtz", "aug-cc-pvdz", "def2-svpd", "def2-tzvpd",
        "def2-tzvppd", "def2-qzvpp", "def2-qzvpd", "def2-qzvppd", "6-31g(d,p)", "6-31+g(d)",
        "6-31++g(d,p)", "6-311g(d,p)", "6-311+g(d,p)", "6-311++g(d,p)", "6-311++g(2d,2p)",
        "6-311++g(3df,3pd)", "aug-cc-pvtz", "cc-pvqz", "aug-cc-pvqz", "6-311g", "sto-3g",
        "3-21g", "ma-def2-svp", "ma-def2-tzvp", "pcseg-1", "pcseg-2", "aug-pcseg-1", "aug-pcseg-2",
    )),
    "disp": ("Dispersion", ("none", "d3bj", "d3zero", "d4")),
    "grid": ("Integration grid", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
    "tol": ("SCF tolerance (Eh)", (1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)),
    "cycles": ("SCF iteration limit", (50, 100, 200, 300, 500)),
    "solvent": ("Solvent model", ("none", "ief-pcm", "c-pcm")),
    "eps": ("Solvent and dielectric constant", (78.3553, 46.826, 35.688, 32.613, 24.852, 8.93, 7.4257, 4.7113, 2.3741)),
    "reuse": ("Reuse previous density", (True, False)),
    "routing": ("Solver route", ("auto", "df")),
    "warmup": ("Warm-up", ("hess", "both", "grad")),
    "wavefunction": ("Wavefunction output", FORMATS),
}
# Menu indices and PySCF levels are distinct. Keep --grid 0..9 for existing jobs.
GRID_PRESETS = {
    3: ("Standard", "Routine calculations"),
    4: ("Fine", "Gradients and vibrational frequencies"),
    5: ("Very fine", "Check convergence with a denser grid"),
}
LABELS = {
    "xc": METHODS,
    "disp": ("None", "D3(BJ)", "D3(0)", "D4"),
    "routing": ("Adaptive", "In-memory DF"),
    "solvent": ("Gas phase", "IEF-PCM", "C-PCM"),
    "eps": ("Water", "DMSO", "Acetonitrile", "Methanol", "Ethanol", "Dichloromethane",
            "THF", "Chloroform", "Toluene"),
    "reuse": ("On", "Off"),
    "wavefunction": ("Multiwfn text (.mwfn)", "Multiwfn binary (.bmwfn)",
                     "PySCF checkpoint (.pyscf.chk)", "All three formats", "Off"),
    "warmup": ("Water, gradient and Hessian", "Water and OH radical, gradients and Hessians",
               "Water, gradient only"),
}
REQUEST = struct.Struct("<4sIIiI")
REPLY = struct.Struct("<4sII")
MAX_ATOMS = 4096


def label(key, value):
    if key == "grid":
        name = GRID_PRESETS[value][0] if value in GRID_PRESETS else "Custom"
        return f"{name} (PySCF level {value})"
    if key not in LABELS or value not in OPTIONS[key][1]:
        return str(value)
    name = LABELS[key][OPTIONS[key][1].index(value)]
    return f"{name} ({value})" if key == "eps" else name


def read_choice(prompt, default, valid):
    while True:
        s = input(f"  {prompt} [{default}] > ").strip() or str(default)
        if s == "-1":
            raise SystemExit(0)
        if s in map(str, valid):
            return int(s)
        print("  Enter one of the listed numbers.")


def model_name(key, name):
    name = name.strip().lower().replace("ω", "w")
    if not name or name == "-1":
        raise ValueError("Enter a nonempty name.")
    if name in OPTIONS[key][1]:
        return name
    if key == "basis":
        from pyscf import gto
        for atom in ("O", "H"):
            if not gto.basis.load(name, atom):
                raise ValueError(f"The warm-up molecule needs basis functions for {atom}.")
    else:
        from pyscf.dft import libxc
        from pyscf.scf.dispersion import parse_dft
        if parse_dft(name)[2]:
            raise ValueError("Enter the electronic functional alone. Choose dispersion separately.")
        if not libxc.parse_xc(name)[1] or not libxc.test_deriv_order(name, 2):
            raise ValueError("Second derivatives are unavailable for this functional.")
    return name


def ask(cfg, key, values=None):
    title, options = OPTIONS[key]
    if key == "grid":
        values = tuple(GRID_PRESETS)
    elif values is None:
        values = options
    current = getattr(cfg, key)
    custom = key in ("xc", "basis")
    default = values.index(current) + 1 if current in values else (0 if custom else 1)
    print(f"\n  {title}")
    cols = 3 if key == "basis" else 4 if key in ("xc", "tol", "cycles") else 1
    items = [f"{i:2}  {label(key, v)}" for i, v in enumerate(values, 1)]
    if key == "grid":
        items = [f"{item:<33} {GRID_PRESETS[v][1]}" for item, v in zip(items, values)]
    elif key == "routing":
        items[0] += "       Choose a route for each system"
        items[1] += "   Keep DF throughout optimization and frequencies"
    for i in range(0, len(items), cols):
        width = 26 if key == "basis" else 19
        print("  " + "".join(f"{s:<{width}}" for s in items[i:i+cols]).rstrip())
    if custom:
        print("   0  Custom PySCF name")
    while True:
        number = read_choice(f"Select {title.lower()}", default, range(0 if custom else 1, len(values) + 1))
        if number:
            return replace(cfg, **{key: values[number-1]})
        example = "X3LYP or B88,LYP" if key == "xc" else "pc-1"
        value = input(f"  Enter a name such as {example} [{current}] > ").strip()
        if value == "-1":
            raise SystemExit(0)
        try:
            return replace(cfg, **{key: model_name(key, value or current)})
        except (ValueError, RuntimeError, LookupError, TypeError) as exc:
            print(f"  {title} unavailable. Try another choice. {exc}")


def advanced(cfg):
    """Edit just the requested setting, keeping the other defaults intact."""
    keys = ["grid", "routing", "warmup", "tol", "cycles", "reuse", "wavefunction"]
    if cfg.xc == "hf":
        keys.remove("grid")
    while True:
        print("\n  Advanced settings")
        for i, key in enumerate(keys, 1):
            print(f"  {i:2}  {OPTIONS[key][0]:<24} {label(key, getattr(cfg, key))}")
        print("   0  Back to summary")
        number = read_choice("Change a setting", 0, range(len(keys)+1))
        if not number:
            return cfg
        cfg = ask(cfg, keys[number-1])


def menu(cfg):
    print("\n  AdaQC  |  Press Enter to accept the value in brackets. Enter -1 to quit.")
    while True:
        cfg = ask(cfg, "xc")
        cfg = ask(cfg, "basis")
        allowed = dispersion.choices(cfg.xc)
        if len(allowed) > 1:
            cfg = ask(cfg, "disp", allowed)
        else:
            cfg = replace(cfg, disp="none")
        cfg = ask(cfg, "solvent")
        if cfg.solvent != "none":
            cfg = ask(cfg, "eps")
        while True:
            summary(cfg)
            print("   0  Start warm-up    1  Advanced settings    2  Change method or basis")
            choice = read_choice("Select an action", 0, range(3))
            if choice == 0:
                return cfg
            if choice == 2:
                break
            cfg = advanced(cfg)


def summary(cfg):
    method = label("xc", cfg.xc)
    if cfg.disp != "none":
        method += "-" + label("disp", cfg.disp)
    solvent = label("solvent", cfg.solvent)
    if cfg.solvent != "none":
        solvent += " / " + label("eps", cfg.eps)
    print(f"\n  {method} / {cfg.basis}  |  {solvent}")
    route = label("routing", cfg.routing)
    grid = "" if cfg.xc == "hf" else f"  |  Grid {label('grid', cfg.grid)}"
    print(f"  {route}{grid}")
    print(f"  SCF {cfg.tol:g} Eh, up to {cfg.cycles} cycles  |  Density reuse {label('reuse', cfg.reuse)}")
    print(f"  Warm-up  {label('warmup', cfg.warmup)}")
    print(f"  Wavefunction  {label('wavefunction', cfg.wavefunction)}", flush=True)


def read_exact(conn, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError("Incomplete request")
        view = view[count:]
    return data


def receive(conn):
    magic, n, order, charge, mult = REQUEST.unpack(read_exact(conn, REQUEST.size))
    if magic not in (b"AQB1", b"AQA1") or not 1 <= n <= MAX_ATOMS or order > 2:
        raise ValueError("Invalid AdaQC request header")
    numbers = tuple(read_exact(conn, n))
    xyz = np.frombuffer(read_exact(conn, n*24), dtype="<f8").reshape(n, 3)
    if magic == b"AQA1":
        from pyscf.lib import param
        xyz /= param.BOHR
    return numbers, charge, mult, xyz, order


def respond(conn, result):
    energy, grad, hess = result
    arrays = [np.asarray(a, dtype="<f8", order="C") for a in (grad, hess) if a is not None]
    conn.sendall(REPLY.pack(b"AQR1", 0, 1 + sum(a.size for a in arrays)) + struct.pack("<d", energy))
    for arr in arrays:
        conn.sendall(memoryview(arr).cast("B"))


def wavefunction_paths(pid, name, fmt):
    if fmt == "off":
        return []
    # Resolve the wrapper's working directory while the verified peer is alive.
    # Gaussian input filenames may point into ephemeral scratch storage.
    folder = Path(f"/proc/{pid}/cwd").resolve(strict=True)
    stem = "adaqc" if name == "default" else f"adaqc-{name}"
    return output_paths(folder / stem, fmt)


def serve(listener, engine, debug=False, name="default"):
    while True:
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(30)
            pid, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                continue
            try:
                request = receive(conn)
                targets = wavefunction_paths(pid, name, engine.cfg.wavefunction)
                with engine.routing.gradients._NvrtcCompileTimer() as jit:
                    result = engine.evaluate(*request)
                if jit.compile_calls:
                    print(f"Compiled {jit.compile_calls} kernels in {jit.total_compile_s:.3f} s "
                          "(included in the request time).", flush=True)
                if targets:
                    started = perf_counter()
                    engine.point.export(targets)
                    files = ", ".join(map(str, targets))
                    print(f"Wavefunction saved  |  {files}  |  {perf_counter()-started:.4f} s", flush=True)
            except Exception as exc:
                if debug:
                    traceback.print_exc()
                msg = f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")[:4096]
                print("Request failed", msg.decode(errors="replace"), file=sys.stderr, flush=True)
                try:
                    conn.sendall(REPLY.pack(b"AQR1", 1, len(msg)) + msg)
                except OSError:
                    pass
            else:
                try:
                    respond(conn, result)
                except OSError as exc:
                    print("Client disconnected", exc, file=sys.stderr)
                del result
                continue
            # Release objects only after the exception traceback is out of scope.
            engine.clear()


def ensure_clients(folder):
    """Build only missing or outdated native clients, even when launched from another cwd."""
    clients = [folder / name for name in ("gau_adaqc_wrapper", "orca_adaqc_wrapper")]
    source = folder / "client.c"
    if any(not os.access(path, os.X_OK) or path.stat().st_mtime < source.stat().st_mtime
           for path in clients):
        subprocess.run(["make", "-s", "all"], cwd=folder, check=True)
    if not all(os.access(path, os.X_OK) for path in clients):
        raise SystemExit("Check execute permissions on both client wrappers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defaults", action="store_true", help="use specified settings without the menu")
    parser.add_argument("--name", default=os.getenv("ADAQC_INSTANCE", "default"))
    parser.add_argument("--threads", type=int, default=8, help="Number of PySCF CPU threads (default 8)")
    parser.add_argument("--debug", action="store_true")
    for key, (title, values) in OPTIONS.items():
        if key == "reuse":
            parser.add_argument("--no-reuse", dest="reuse", action="store_false",
                                help="Start each new geometry without the previous SCF density")
        elif key == "grid":
            parser.add_argument("--grid", type=int, choices=values, default=Settings().grid,
                                metavar="LEVEL", help="PySCF grid level 0 to 9 (default 3, standard)")
        elif key in ("xc", "basis"):
            parser.add_argument("--"+key, default=getattr(Settings(), key), help=title+" (accepts PySCF names)")
        else:
            parser.add_argument("--"+key, choices=values, type=type(values[0]),
                                default=getattr(Settings(), key), help=title)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be a positive integer")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.name):
        parser.error("Use 1 to 40 letters, digits, underscores or hyphens for --name.")
    try:
        args.xc = model_name("xc", args.xc)
        args.basis = model_name("basis", args.basis)
    except (ValueError, RuntimeError, LookupError, TypeError) as exc:
        parser.error(str(exc))
    cfg = Settings(threads=args.threads, **{k: getattr(args, k) for k in OPTIONS})
    if not args.defaults:
        cfg = menu(cfg)
    elif cfg.disp != "none" and cfg.disp not in dispersion.choices(cfg.xc):
        parser.error(f"{cfg.xc} cannot use {cfg.disp}. Valid choices are {', '.join(dispersion.choices(cfg.xc))}")
    started = perf_counter()
    folder = Path(__file__).resolve().parent
    ensure_clients(folder)
    address = f"\0adaqc-{os.getuid()}-{args.name}"
    with socket.socket(socket.AF_UNIX) as listener:
        try:
            listener.bind(address)
        except OSError as exc:
            raise SystemExit(f"Cannot bind instance {args.name}. Is it already running? {exc}") from exc
        print("Active settings")
        summary(cfg)
        engine = AdaEngine(cfg)
        try:
            engine.warmup()
            listener.listen(64)
            print(f"Server ready  |  {args.name}  |  {perf_counter()-started:.2f} s after confirmation  |  Ctrl+C to stop")
            if args.name != "default":
                print(f"In the client terminal run  export ADAQC_INSTANCE={args.name}")
            print(f"Gaussian   External='{folder}/gau_adaqc_wrapper'")
            print(f'ORCA       ProgExt "{folder}/orca_adaqc_wrapper"', flush=True)
            serve(listener, engine, args.debug, args.name)
        finally:
            engine.correction.close()


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nServer stopped.")
