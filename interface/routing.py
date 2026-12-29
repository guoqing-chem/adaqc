"""Use AdaQC's native planner and GPU kernels without losing the converged MF object."""
from dataclasses import dataclass
import atexit

from solver import mixed_grad_engine as gradients
from solver import router
from solver import unified_runner as runner
from solver.rks_rij_mixedk import apply_rks_rij_mixedk
from solver.uks_rij_mixedk import apply_uks_rij_mixedk
from solver.scf_convergence_controller import config_from_uks


@dataclass
class Plan:
    mode: str
    family: str = "RI_K"
    tier: str = ""
    aux: object = None
    reserve: float = 0.
    sparse: bool = False
    backend: str = ""
    fp32_calls: int = 0

    @property
    def streaming(self):
        return self.mode.startswith("CHUNKED_STREAMING_DF")


def choose(mol, task, hw, bound, *, streaming=False):
    """Keep a consistent J approximation and exchange family across optimization steps."""
    order = 2 if task["hessian"] else int(task["grad"])
    decision = router.route_task(task, hw, coords_angstrom=mol.atom_coords(unit="Angstrom").tolist())
    task["pair_frac_lt6a"] = decision.active_pair_fraction
    mode = decision.route_mode
    family = decision.exchange_family
    suffix = "_GRAD" if order == 1 else ""
    if bound:
        old, old_tier = bound
        if old != "RI_K" and order == 2:
            raise ValueError("AdaQC 1.0 cannot compute an analytic Hessian for a prior "
                             f"{old} step. Use --routing df for the entire optimization and Hessian.")
        if old == "RI_K" and family != old:
            streaming = True
        elif old == "RIJ_DIRECT_K":
            mode, family = "RIJ_MIXEDK" + suffix, old
        elif old == "DIRECT_4C_K":
            mode, family = "DIRECT_SCF" + suffix, old
    if streaming:
        if order == 2 or (bound and bound[0] != "RI_K"):
            raise ValueError("Streaming DF cannot be used with this request")
        mode, family = "CHUNKED_STREAMING_DF"+suffix, "RI_K"
    plan = Plan(mode, family)
    if family == "RIJ_DIRECT_K":
        tier, aux, reserve, _ = router.select_j_backend(
            mol=mol, free_vram_gb=hw.free_vram_gb, prefers_fp32_mixed=hw.prefers_fp32_mixed_kernels,
            is_open=bool(mol.spin), max_l=task["max_l"], has_solvent=task["solvent"] != "none",
            grad_requested=bool(order), override=old_tier if bound else None)
        if aux is None:
            if bound:
                raise MemoryError("Cannot preserve the previous RI-J auxiliary basis")
            plan = Plan("DIRECT_SCF"+suffix, "DIRECT_4C_K")
        else:
            if bound and tier != old_tier:
                raise MemoryError("RI-J auxiliary basis changed within a trajectory")
            plan.tier, plan.aux, plan.reserve = tier, aux, reserve
    if order == 1:
        plan.sparse = gradients.select_grad_route(task, hw, force_route=plan.mode).enable_sparse_mixed_xc
    route = plan.mode if decision.route_mode == plan.mode else f"{decision.route_mode} -> {plan.mode}"
    print(f"Route {route}  "
          f"Estimated {decision.predicted_vram_gb:.2f} / budget {decision.vram_budget_gb:.2f} GiB  "
          f"Nearby pair fraction {decision.active_pair_fraction:.3f}", flush=True)
    return plan


def solve(mf, task, hw, plan, dm0):
    """Use native low-level adapters so every SCF path accepts a warm density."""
    annealer = config = stream = None
    if plan.mode.startswith("DIRECT_PASSTHROUGH"):
        energy = mf.kernel(dm0=dm0)
        return float(energy), int(mf.cycles), mf.converged
    if plan.family == "RIJ_DIRECT_K":
        if mf.mol.spin:
            opts = runner.UKSRIJMixedKConfig(route_mode="uks_rij_mixedk",
                                             include_grad_vram_in_scf_route=task["grad"])
            state = apply_uks_rij_mixedk(mf, config=opts, free_vram_gb=hw.free_vram_gb)
            config = config_from_uks(opts)
        else:
            opts = runner.RKSRIJMixedKConfig(free_vram_gb_hint=hw.free_vram_gb)
            state = apply_rks_rij_mixedk(mf, config=opts)
        plan.backend, annealer = state["k_backend"], state["annealer"]
        if state.get("joltqc_error"):
            print("JoltQC fallback:", state["joltqc_error"], flush=True)
    elif plan.streaming:
        stream = runner.attach_chunked_streaming_df(mf, hw_profile=hw, use_gpu=True)
        plan.backend = stream.storage_plan.storage_tier
    try:
        ctl = runner.run_controlled_scf(mf, task_spec=task, route_tag=plan.mode, config=config,
                                         annealer=annealer, dm0=dm0, enable_rescue=True)
        return float(ctl.e_tot_ha), ctl.n_cycles, ctl.converged
    finally:
        if stream is not None:
            stream.close()
            atexit.unregister(stream.close)


def gradient(mf, plan):
    if plan.family == "RIJ_DIRECT_K":
        g, timing = gradients.compute_synthesized_rij_mixedk_grad(
            mf, k_grad_tol=1e-10, enable_sparse_mixed_xc=plan.sparse)
    else:
        g, timing = gradients._run_native_or_df_grad_with_timing(mf, enable_sparse_mixed_xc=plan.sparse)
    plan.fp32_calls = timing["d1_dot_fp32_calls"]
    return g
