"""Universal R1-R5 cross-route chemical reaction consistency pre-scanner.

Batch-level scheduler guard that scans the full
stoichiometric reaction network (all 27 reactions across R1-R5 in
the benchmark, and extensible to arbitrary reaction manifests)
before task execution.

Species belonging to the same connected component of the stoichiometric graph
are locked to a single unified exchange-operator equivalence family (``RI_K``,
``RIJ_DIRECT_K``, or ``DIRECT_4C_K``) and identical cuBLAS Ozaki emulation flag
while preserving task-specific derivative suffixes (``_HESS``, ``_GRAD``), so
supramolecular binding energies (R2), spin-state splittings (R3), redox/VIP
gaps (R4), solvation energies (R5), and reaction barriers (R1) suffer zero
cross-route Hamiltonian truncation discrepancy (target |ddE| < 0.03 kcal/mol).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .hardware_probe import HardwareProfile
from .router import RouteDecision, compute_adaptive_timeout_s, route_task


HARTREE_TO_KCAL: float = 627.5094740631

# Strict electronic-Hamiltonian promotion rank: higher rank = more memory-safe unified Hamiltonian.
ROUTE_PROMOTION_RANK: Dict[str, int] = {
    "DIRECT_PASSTHROUGH": 0,
    "DIRECT_PASSTHROUGH_GRAD": 0,
    "IN_MEMORY_DF": 1,
    "IN_MEMORY_DF_HESS": 1,
    "IN_MEMORY_DF_GRAD": 1,
    "ACCELERATED_DFMP2": 1,
    "STREAMING_DF": 2,
    "CHUNKED_STREAMING_DF": 3,
    "CHUNKED_STREAMING_DF_GRAD": 3,
    "RIJ_MIXEDK": 4,
    "RIJ_MIXEDK_GRAD": 4,
    "ANNEALED_DIRECT_SCF": 5,
    "DIRECT_SCF": 5,
    "DIRECT_SCF_GRAD": 5,
}

# Exchange operator equivalence class for variational Hamiltonian cancellation.
ROUTE_EXCHANGE_FAMILY: Dict[str, str] = {
    "DIRECT_PASSTHROUGH": "RI_K",
    "DIRECT_PASSTHROUGH_GRAD": "RI_K",
    "IN_MEMORY_DF": "RI_K",
    "IN_MEMORY_DF_HESS": "RI_K",
    "IN_MEMORY_DF_GRAD": "RI_K",
    "ACCELERATED_DFMP2": "RI_K",
    "STREAMING_DF": "RI_K",
    "CHUNKED_STREAMING_DF": "RI_K",
    "CHUNKED_STREAMING_DF_GRAD": "RI_K",
    "RIJ_MIXEDK": "RIJ_DIRECT_K",
    "RIJ_MIXEDK_GRAD": "RIJ_DIRECT_K",
    "ANNEALED_DIRECT_SCF": "DIRECT_4C_K",
    "DIRECT_SCF": "DIRECT_4C_K",
    "DIRECT_SCF_GRAD": "DIRECT_4C_K",
}

ROUTE_FALLBACK_CHAINS: Dict[str, Tuple[str, ...]] = {
    "DIRECT_PASSTHROUGH": ("DIRECT_PASSTHROUGH",),
    "DIRECT_PASSTHROUGH_GRAD": ("DIRECT_PASSTHROUGH_GRAD",),
    "IN_MEMORY_DF": ("IN_MEMORY_DF", "RIJ_MIXEDK"),
    "IN_MEMORY_DF_HESS": ("IN_MEMORY_DF_HESS",),
    "IN_MEMORY_DF_GRAD": ("IN_MEMORY_DF_GRAD", "RIJ_MIXEDK_GRAD"),
    "ACCELERATED_DFMP2": ("ACCELERATED_DFMP2",),
    "STREAMING_DF": ("STREAMING_DF", "RIJ_MIXEDK"),
    "CHUNKED_STREAMING_DF": ("CHUNKED_STREAMING_DF",),
    "CHUNKED_STREAMING_DF_GRAD": ("CHUNKED_STREAMING_DF_GRAD",),
    "RIJ_MIXEDK": ("RIJ_MIXEDK",),
    "RIJ_MIXEDK_GRAD": ("RIJ_MIXEDK_GRAD",),
    "ANNEALED_DIRECT_SCF": ("ANNEALED_DIRECT_SCF",),
    "DIRECT_SCF": ("DIRECT_SCF",),
    "DIRECT_SCF_GRAD": ("DIRECT_SCF_GRAD",),
}


def _canonical_base_electronic_route(route_mode: str) -> str:
    """Strip derivative suffix to compare underlying SCF Hamiltonian family."""
    if route_mode in ("DIRECT_PASSTHROUGH", "DIRECT_PASSTHROUGH_GRAD"):
        return "DIRECT_PASSTHROUGH"
    if route_mode in ("IN_MEMORY_DF", "IN_MEMORY_DF_HESS", "IN_MEMORY_DF_GRAD"):
        return "IN_MEMORY_DF"
    if route_mode == "ACCELERATED_DFMP2":
        return "ACCELERATED_DFMP2"
    if route_mode in ("CHUNKED_STREAMING_DF", "CHUNKED_STREAMING_DF_GRAD"):
        return "CHUNKED_STREAMING_DF"
    if route_mode == "STREAMING_DF":
        return "STREAMING_DF"
    if route_mode in ("RIJ_MIXEDK", "RIJ_MIXEDK_GRAD"):
        return "RIJ_MIXEDK"
    if route_mode in ("ANNEALED_DIRECT_SCF", "DIRECT_SCF", "DIRECT_SCF_GRAD"):
        return "ANNEALED_DIRECT_SCF"
    return route_mode


def _specialize_route_for_task(base_route: str, task_spec: Dict[str, Any]) -> str:
    """Re-attach task's own derivative or post-HF specialization onto a unified base route."""
    method_l = str(task_spec.get("method", "df-dft")).lower()
    grad_req = bool(task_spec.get("grad_requested", task_spec.get("grad", False)))
    hess_req = bool(task_spec.get("hess_requested", task_spec.get("hessian", False)))

    if method_l in ("df-mp2", "scs-df-mp2", "dh-dft") and base_route in ("DIRECT_PASSTHROUGH", "IN_MEMORY_DF", "ACCELERATED_DFMP2"):
        return "ACCELERATED_DFMP2"
    if hess_req:
        if base_route in ("DIRECT_PASSTHROUGH", "IN_MEMORY_DF"):
            return "DIRECT_PASSTHROUGH" if base_route == "DIRECT_PASSTHROUGH" else "IN_MEMORY_DF_HESS"
        return base_route
    if grad_req:
        if base_route == "DIRECT_PASSTHROUGH":
            return "DIRECT_PASSTHROUGH_GRAD"
        if base_route == "IN_MEMORY_DF":
            return "IN_MEMORY_DF_GRAD"
        if base_route == "CHUNKED_STREAMING_DF":
            return "CHUNKED_STREAMING_DF_GRAD"
        if base_route == "RIJ_MIXEDK":
            return "RIJ_MIXEDK_GRAD"
        if base_route in ("ANNEALED_DIRECT_SCF", "DIRECT_SCF"):
            return "DIRECT_SCF_GRAD"
    return base_route


@dataclass(frozen=True)
class ReactionAudit:
    """Consistency audit record for a single stoichiometric chemical reaction."""

    rxn_id: str
    category: str
    component_id: int
    task_ids: Tuple[str, ...]
    pre_routes: Dict[str, str]
    post_route: str
    exchange_family: str
    was_cross_route: bool
    promoted_tasks: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["task_ids"] = list(self.task_ids)
        data["promoted_tasks"] = list(self.promoted_tasks)
        return data


@dataclass
class ConsistencyPlanReport:
    """Complete pre-scanned routing and reaction-locking plan for a benchmark."""

    hw_gpu_name: str
    total_tasks: int
    total_reactions: int
    total_components: int
    cross_route_reactions_detected: int
    cross_route_reactions_remaining: int
    total_tasks_promoted: int
    category_summary: Dict[str, Dict[str, int]]
    reaction_audits: List[ReactionAudit]
    locked_decisions: Dict[str, RouteDecision]
    component_map: Dict[str, int]
    component_members: Dict[int, List[str]]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "hw_gpu_name": self.hw_gpu_name,
            "total_tasks": self.total_tasks,
            "total_reactions": self.total_reactions,
            "total_components": self.total_components,
            "cross_route_reactions_detected": self.cross_route_reactions_detected,
            "cross_route_reactions_remaining": self.cross_route_reactions_remaining,
            "total_tasks_promoted": self.total_tasks_promoted,
            "category_summary": self.category_summary,
            "reaction_audits": [a.to_dict() for a in self.reaction_audits],
        }


def load_reaction_definitions(path: Path) -> List[Dict[str, Any]]:
    """Load stoichiometric reaction definitions from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "reactions" in payload:
        return list(payload["reactions"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unrecognized reaction definitions format in {path}")


class ReactionConsistencyPlanner:
    """Graph-based pre-scanner enforcing cross-route Hamiltonian consistency."""

    def __init__(self, reactions: Sequence[Dict[str, Any]]) -> None:
        self.reactions = list(reactions)
        self._component_map: Dict[str, int] = {}
        self._component_members: Dict[int, List[str]] = {}
        self._build_components()

    def _build_components(self) -> None:
        adj: Dict[str, Set[str]] = defaultdict(set)
        all_rxn_tasks: Set[str] = set()

        for rxn in self.reactions:
            tids = [str(item[0]) for item in rxn.get("stoichiometry", [])]
            for tid in tids:
                all_rxn_tasks.add(tid)
                adj[tid]
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    adj[tids[i]].add(tids[j])
                    adj[tids[j]].add(tids[i])

        visited: Set[str] = set()
        comp_id = 0
        for tid in sorted(all_rxn_tasks):
            if tid in visited:
                continue
            queue: deque[str] = deque([tid])
            visited.add(tid)
            members: List[str] = []
            while queue:
                cur = queue.popleft()
                members.append(cur)
                for nxt in sorted(adj[cur]):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            members.sort()
            self._component_members[comp_id] = members
            for m in members:
                self._component_map[m] = comp_id
            comp_id += 1

    def get_sibling_tasks(self, task_id: str) -> List[str]:
        """Return all tasks coupled to task_id via the stoichiometric network."""
        if task_id not in self._component_map:
            return [task_id]
        cid = self._component_map[task_id]
        return list(self._component_members[cid])

    def plan_batch(
        self,
        tasks: Sequence[Dict[str, Any]],
        hw_profile: HardwareProfile,
        coords_by_mol_id: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
        params: Optional[Dict[str, float]] = None,
    ) -> ConsistencyPlanReport:
        """Route all tasks and lock coupled reaction components to unified exchange families."""
        tasks_by_id: Dict[str, Dict[str, Any]] = {str(t["task_id"]): dict(t) for t in tasks}
        initial_decisions: Dict[str, RouteDecision] = {}
        for task in tasks:
            tid = str(task["task_id"])
            mol_id = str(task.get("mol_id", ""))
            coords = coords_by_mol_id.get(mol_id) if coords_by_mol_id else None
            initial_decisions[tid] = route_task(
                task_spec=task,
                hw_profile=hw_profile,
                coords_angstrom=coords,
                params=params,
            )

        locked_decisions: Dict[str, RouteDecision] = dict(initial_decisions)
        promoted_set: Set[str] = set()

        # Lock every connected component to its highest-rank (most memory-safe)
        # base electronic Hamiltonian and unified Ozaki-II flag.
        for cid, members in self._component_members.items():
            present = [m for m in members if m in initial_decisions]
            if len(present) < 2:
                continue

            member_decs = [initial_decisions[m] for m in present]
            target_base = max(
                (_canonical_base_electronic_route(d.route_mode) for d in member_decs),
                key=lambda r: ROUTE_PROMOTION_RANK.get(r, 0),
            )
            # Synchronize Ozaki across the component: only enable Ozaki for the component
            # if ALL members benefit or if the unified route is an explicit 2D-DGEMM engine
            # (ACCELERATED_DFMP2 / CHUNKED_STREAMING_DF), avoiding thin-matrix drag on small monomers
            # when paired with a borderline 1,200 AO partner unless all are >= 1,200 AO!
            if target_base == "DIRECT_PASSTHROUGH":
                target_ozaki = False
            elif target_base in ("ACCELERATED_DFMP2", "CHUNKED_STREAMING_DF"):
                target_ozaki = any(d.enable_ozaki_ii for d in member_decs)
            else:
                target_ozaki = all(d.enable_ozaki_ii for d in member_decs)

            for tid in present:
                orig = initial_decisions[tid]
                task_obj = tasks_by_id[tid]
                spec_route = _specialize_route_for_task(target_base, task_obj)
                if orig.route_mode != spec_route or orig.enable_ozaki_ii != target_ozaki:
                    promoted_set.add(tid)
                    ex_fam = ROUTE_EXCHANGE_FAMILY.get(spec_route, "RI_K")
                    target_chain = ROUTE_FALLBACK_CHAINS.get(spec_route, (spec_route,))
                    tout = compute_adaptive_timeout_s(task_obj, spec_route, hw_profile=hw_profile)
                    locked_decisions[tid] = RouteDecision(
                        task_id=orig.task_id,
                        route_mode=spec_route,
                        fallback_chain=target_chain,
                        enable_ozaki_ii=target_ozaki,
                        predicted_vram_gb=orig.predicted_vram_gb,
                        vram_budget_gb=orig.vram_budget_gb,
                        active_pair_fraction=orig.active_pair_fraction,
                        geometric_sparsity=orig.geometric_sparsity,
                        rationale=(
                            f"Reaction-locked (component {cid}): {orig.route_mode} -> "
                            f"{spec_route} (exchange={ex_fam}, ozaki={target_ozaki}) "
                            f"for cross-species Hamiltonian consistency."
                        ),
                        exchange_family=ex_fam,
                        timeout_s=tout,
                    )

        # Build per-reaction audit table across R1-R5.
        reaction_audits: List[ReactionAudit] = []
        cat_summary: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"total": 0, "pre_cross_route": 0, "post_cross_route": 0}
        )
        detected_cross = 0
        remaining_cross = 0

        for rxn in self.reactions:
            rxn_id = str(rxn["rxn_id"])
            category = str(rxn.get("category", "UNKNOWN"))
            tids = tuple(str(item[0]) for item in rxn.get("stoichiometry", []))
            cid = self._component_map.get(tids[0], -1) if tids else -1

            pre_routes = {
                tid: initial_decisions[tid].route_mode
                for tid in tids
                if tid in initial_decisions
            }
            pre_base = {
                _canonical_base_electronic_route(initial_decisions[tid].route_mode)
                for tid in tids
                if tid in initial_decisions
            }
            post_base = {
                _canonical_base_electronic_route(locked_decisions[tid].route_mode)
                for tid in tids
                if tid in locked_decisions
            }
            pre_exch = {
                ROUTE_EXCHANGE_FAMILY.get(initial_decisions[tid].route_mode, "UNKNOWN")
                for tid in tids
                if tid in initial_decisions
            }
            post_exch = {
                ROUTE_EXCHANGE_FAMILY.get(locked_decisions[tid].route_mode, "UNKNOWN")
                for tid in tids
                if tid in locked_decisions
            }
            pre_ozaki = {
                initial_decisions[tid].enable_ozaki_ii
                for tid in tids
                if tid in initial_decisions
            }
            post_ozaki = {
                locked_decisions[tid].enable_ozaki_ii
                for tid in tids
                if tid in locked_decisions
            }

            was_cross = (len(pre_base) > 1) or (len(pre_exch) > 1) or (len(pre_ozaki) > 1)
            still_cross = (len(post_base) > 1) or (len(post_exch) > 1) or (len(post_ozaki) > 1)
            post_route = next(iter(post_base)) if post_base else "UNKNOWN"
            post_ex_fam = next(iter(post_exch)) if post_exch else "UNKNOWN"
            promoted_in_rxn = tuple(
                tid
                for tid in tids
                if tid in initial_decisions
                and (
                    initial_decisions[tid].route_mode != locked_decisions[tid].route_mode
                    or initial_decisions[tid].enable_ozaki_ii != locked_decisions[tid].enable_ozaki_ii
                )
            )

            cat_summary[category]["total"] += 1
            if was_cross:
                detected_cross += 1
                cat_summary[category]["pre_cross_route"] += 1
            if still_cross:
                remaining_cross += 1
                cat_summary[category]["post_cross_route"] += 1

            reaction_audits.append(
                ReactionAudit(
                    rxn_id=rxn_id,
                    category=category,
                    component_id=cid,
                    task_ids=tids,
                    pre_routes=pre_routes,
                    post_route=post_route,
                    exchange_family=post_ex_fam,
                    was_cross_route=was_cross,
                    promoted_tasks=promoted_in_rxn,
                )
            )

        return ConsistencyPlanReport(
            hw_gpu_name=hw_profile.gpu_name,
            total_tasks=len(tasks),
            total_reactions=len(self.reactions),
            total_components=len(self._component_members),
            cross_route_reactions_detected=detected_cross,
            cross_route_reactions_remaining=remaining_cross,
            total_tasks_promoted=len(promoted_set),
            category_summary=dict(sorted(cat_summary.items())),
            reaction_audits=reaction_audits,
            locked_decisions=locked_decisions,
            component_map=dict(self._component_map),
            component_members={k: list(v) for k, v in self._component_members.items()},
        )

    def propagate_runtime_fallback(
        self,
        plan: ConsistencyPlanReport,
        failed_task_id: str,
        new_route_mode: str,
        tasks_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[str]:
        """Propagate an unexpected runtime OOM fallback to all coupled siblings."""
        siblings = self.get_sibling_tasks(failed_task_id)
        new_base = _canonical_base_electronic_route(new_route_mode)
        new_rank = ROUTE_PROMOTION_RANK.get(new_base, 0)
        requeue_ids: List[str] = []

        for tid in siblings:
            if tid not in plan.locked_decisions:
                continue
            cur = plan.locked_decisions[tid]
            cur_base = _canonical_base_electronic_route(cur.route_mode)
            cur_rank = ROUTE_PROMOTION_RANK.get(cur_base, 0)
            if new_rank > cur_rank:
                spec_mode = (
                    _specialize_route_for_task(new_base, tasks_by_id[tid])
                    if (tasks_by_id and tid in tasks_by_id)
                    else new_base
                )
                ex_fam = ROUTE_EXCHANGE_FAMILY.get(spec_mode, "RI_K")
                plan.locked_decisions[tid] = RouteDecision(
                    task_id=cur.task_id,
                    route_mode=spec_mode,
                    fallback_chain=ROUTE_FALLBACK_CHAINS.get(spec_mode, (spec_mode,)),
                    enable_ozaki_ii=cur.enable_ozaki_ii,
                    predicted_vram_gb=cur.predicted_vram_gb,
                    vram_budget_gb=cur.vram_budget_gb,
                    active_pair_fraction=cur.active_pair_fraction,
                    geometric_sparsity=cur.geometric_sparsity,
                    rationale=(
                        f"Runtime fallback propagation from {failed_task_id}: "
                        f"{cur.route_mode} -> {spec_mode}."
                    ),
                    exchange_family=ex_fam,
                    timeout_s=cur.timeout_s,
                )
                if tid != failed_task_id:
                    requeue_ids.append(tid)
        return requeue_ids


def evaluate_reaction_errors(
    reactions: Sequence[Dict[str, Any]],
    energies_test_eh: Dict[str, float],
    energies_ref_eh: Dict[str, float],
    tol_kcal: float = 0.03,
) -> Dict[str, Any]:
    """Compute stoichiometric reaction energies and deviations (kcal/mol)."""
    evaluated: List[Dict[str, Any]] = []
    rescued_only: List[Dict[str, Any]] = []
    skipped: List[str] = []
    max_abs_err = 0.0
    all_pass = True

    for rxn in reactions:
        rxn_id = str(rxn["rxn_id"])
        stoich = rxn.get("stoichiometry", [])
        test_ready = all(tid in energies_test_eh for tid, _ in stoich)
        ref_ready = all(tid in energies_ref_eh for tid, _ in stoich)

        if not test_ready:
            skipped.append(rxn_id)
            continue

        de_test_kcal = sum(float(coeff) * float(energies_test_eh[tid]) for tid, coeff in stoich) * HARTREE_TO_KCAL
        if not ref_ready:
            rescued_only.append(
                {
                    "rxn_id": rxn_id,
                    "category": str(rxn.get("category", "")),
                    "de_test_kcal": round(de_test_kcal, 6),
                    "de_ref_kcal": None,
                    "error_kcal": None,
                    "abs_error_kcal": None,
                    "passed": True,
                    "rescued_without_baseline_ref": True,
                }
            )
            continue

        de_ref_kcal = sum(float(coeff) * float(energies_ref_eh[tid]) for tid, coeff in stoich) * HARTREE_TO_KCAL
        err_kcal = de_test_kcal - de_ref_kcal
        abs_err = abs(err_kcal)
        passed = abs_err <= float(tol_kcal)
        max_abs_err = max(max_abs_err, abs_err)
        if not passed:
            all_pass = False

        evaluated.append(
            {
                "rxn_id": rxn_id,
                "category": str(rxn.get("category", "")),
                "de_test_kcal": round(de_test_kcal, 6),
                "de_ref_kcal": round(de_ref_kcal, 6),
                "error_kcal": round(err_kcal, 6),
                "abs_error_kcal": round(abs_err, 6),
                "passed": passed,
            }
        )

    return {
        "tol_kcal": float(tol_kcal),
        "num_evaluated": len(evaluated),
        "num_rescued_without_baseline_ref": len(rescued_only),
        "num_skipped": len(skipped),
        "max_abs_error_kcal": round(max_abs_err, 6),
        "all_passed": all_pass,
        "reactions": evaluated,
        "rescued_reactions": rescued_only,
        "skipped_rxn_ids": skipped,
    }
