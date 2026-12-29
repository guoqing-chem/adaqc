"""Isolated CPU autodiff for D4(BJ)-EEQ-ATM. Invoked with Python -I -S."""
import json
import signal
import sys

sys.path.insert(0, sys.argv[1])
import torch
import tad_dftd4

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def derivatives(numbers, xyz, charge, parameters):
    z = torch.tensor(numbers, dtype=torch.long)
    x = torch.tensor(xyz, requires_grad=True)
    param = {k: torch.tensor(float(v)) for k, v in parameters.items()}
    energy = tad_dftd4.dftd4(z, x, charge, param).sum()
    g, = torch.autograd.grad(energy, x, create_graph=True)
    rows = [torch.autograd.grad(a, x, retain_graph=True)[0].flatten() for a in g.flatten()]
    return [energy.item(), g.detach().tolist(), torch.stack(rows).tolist()]


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for line in sys.stdin:
        try:
            result = json.dumps(derivatives(*json.loads(line)), allow_nan=False)
        except Exception as exc:
            result = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        print(result, flush=True)
