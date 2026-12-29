"""Compare launch-per-point, persistent, and persistent + DM on the same geometries."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from pyscf.lib import param

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
IFACE = ROOT / "interface"
MODES = ("fresh", "resident", "reuse")
# The launch-per-point control never performs a dummy Hessian. All three modes
# use the same server, Gaussian client and prepared on-disk kernel cache.
ONE_SHOT = """from AdaQC_server import AdaEngine, main
AdaEngine.warmup = lambda self: None
try:
    main()
except KeyboardInterrupt:
    pass
"""


def geometries(system):
    if system == "water":
        atoms = [[8, 0., 0., 0.], [1, 0., 1.42, 1.11], [1, 0., -1.43, 1.11]]
        count = 9
    else:
        atoms = []
        for line in (ROOT / "tasks/aspirin.xyz").read_text().splitlines()[2:]:
            if line.strip():
                elem, *xyz = line.split()
                atoms.append([{"H": 1, "C": 6, "O": 8}[elem], *(float(x)/param.BOHR for x in xyz)])
        assert len(atoms) == 21
        count = 4
    h = next(a for a in atoms if a[0] == 1)
    y = h[2]
    for step in range(count):
        h[2] = y + step * 0.0005
        yield f"{len(atoms)} 1 0 1\n" + "".join(
            f"{z} {x:.14f} {y:.14f} {zcoord:.14f} 0\n" for z, x, y, zcoord in atoms)


def process(mode, inputs, start, work, fmt):
    env = dict(os.environ, ADAQC_INSTANCE=f"timing-{os.getpid()}")
    cmd = [sys.executable, "-Bu"]
    cmd += ["-c", ONE_SHOT] if mode == "fresh" else ["AdaQC_server.py"]
    cmd += ["--defaults", "--wavefunction", fmt] + ([] if mode == "reuse" else ["--no-reuse"])
    rows = []
    log = []
    t = perf_counter()
    p = sp.Popen(cmd, cwd=IFACE, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    try:
        for line in p.stdout:
            log.append(line)
            if "ProgExt " in line:
                break
        else:
            raise RuntimeError("".join(log))
        startup = perf_counter()-t
        for i, data in enumerate(inputs):
            with NamedTemporaryFile("w") as job, NamedTemporaryFile() as out:
                job.write(data)
                job.flush()
                t = perf_counter()
                client = sp.run([IFACE/"gau_adaqc_wrapper", "R", job.name, out.name],
                                cwd=work, env=env, capture_output=True, text=True, timeout=90)
                wall = perf_counter()-t
                if client.returncode:
                    raise RuntimeError(client.stderr)
                values = list(map(float, out.read().split()))
            assert len(values) == 4 + 3*int(data.split()[0]) and all(map(math.isfinite, values))
            files = list(Path(work).glob("adaqc-*"))
            assert len(files) == int(fmt != "off")
            if files:
                assert files[0].suffix == "."+fmt and files[0].stat().st_size > 0
                if fmt == "mwfn":
                    with files[0].open() as f:
                        assert next(s for s in f if s.startswith("Index=")) == "Index=         1\n"
            for line in p.stdout:
                log.append(line)
                if line.startswith("G N="):
                    break
            m = re.search(r"AO=(\d+) (\S+) .*?(new SCF|warm DM) cycles=(\d+)", line)
            assert m and m[3] == ("warm DM" if i and mode == "reuse" else "new SCF"), line
            rows.append([start+i, m[1], m[2], m[3], int(m[4]), startup if i == 0 else 0.,
                         wall, 0., values[0], " ".join(map(str, values[4:]))])
    finally:
        t = perf_counter()
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
        try:
            tail = p.communicate(timeout=20)[0]
        except sp.TimeoutExpired:
            p.kill()
            p.communicate()
            raise
    rows[-1][7] = perf_counter()-t
    transcript = "".join(log) + tail
    assert not p.returncode and not re.search(r"Compiled \d+ kernels|Warm-up \| [1-9]", transcript), transcript
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wavefunction", choices=["mwfn", "bmwfn", "chk", "off"], default="mwfn")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fmt = args.wavefunction
    path = args.output or REPORT / ("service.csv" if fmt == "off" else f"service-{fmt}.csv")
    with path.open("x", newline="") as out, TemporaryDirectory() as work:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("system round mode step nao route guess cycles startup_s client_s shutdown_s energy_Eh gradient_Eh_per_bohr".split())
        for system in ("water", "aspirin"):
            inputs = list(geometries(system))
            for r in range(3):
                for mode in MODES[r:] + MODES[:r]:
                    if mode == "fresh":
                        rows = [process(mode, [data], i, work, fmt)[0] for i, data in enumerate(inputs)]
                    else:
                        rows = process(mode, inputs, 0, work, fmt)
                    for row in rows:
                        writer.writerow([system, r+1, mode, *row])
                    out.flush()
                    print(system, r+1, mode, round(sum(x[5]+x[6] for x in rows), 4),
                          "s", [x[4] for x in rows], flush=True)


if __name__ == "__main__":
    main()
