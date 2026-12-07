"""Dual-temperature co-loading recommendation engine.

Builds feasible vehicle plans for one order carrying both frozen (FREEZER_M18)
and chilled (CHILLER_P2) cargo. Both compartments are recalled through the same
immutable generation's inverted postings (same epoch_id / config_hash); lanes
absent from the corridor postings are treated as unknown and produce no
recommendation. A plan is eliminated as a whole when any compartment lacks
capacity or its half-open window fails to cover the dispatch instant.
"""

from __future__ import annotations

from dataclasses import dataclass

from cold_truck_index.reefer_delta_ingest.contracts import ThermalZoneSpec
from cold_truck_index.thermal_zone_indexer.contracts import ZoneInvertedSnapshot

from .capacity_matcher import (
    parse_dispatch_epoch,
    score_compartment_pool,
    stable_softmax,
)
from .contracts import (
    CHILLER_ZONE,
    DEGRADE_EMPTY_ZONE_RECALL,
    DEGRADE_NO_VIABLE_PLAN,
    DEGRADE_UNKNOWN_CORRIDOR,
    DUAL_TEMP_ZONES,
    FREEZER_ZONE,
    PLAN_CO_LOADED,
    PLAN_SPLIT_TRUCK,
    CompartmentScore,
    DualTempPlan,
    DualTempPlanQuery,
    DualTempPlanResponse,
)


@dataclass(frozen=True)
class _PlanDraft:
    """Pre-softmax plan assembly with unnormalized scoring components."""

    plan_id: str
    plan_type: str
    freezer: CompartmentScore
    chiller: CompartmentScore
    base_score: float
    handoff_bonus: float
    split_preference_bonus: float
    thermal_margin: float
    thermal_advantage: float
    final_score: float
    same_truck: bool
    preferred_split: bool
    reject_reason: str | None


def _degraded(
    query: DualTempPlanQuery,
    snapshot: ZoneInvertedSnapshot,
    reason: str,
    total_candidates: int = 0,
    co_loaded: int = 0,
    split: int = 0,
) -> DualTempPlanResponse:
    return DualTempPlanResponse(
        query_id=query.query_id,
        epoch_id=snapshot.epoch_id,
        config_hash=snapshot.config_hash,
        corridor=query.corridor.upper(),
        total_candidates=total_candidates,
        co_loaded_candidates=co_loaded,
        split_candidates=split,
        plans=(),
        degraded=True,
        degrade_reason=reason,
        softmax_sum=0.0,
    )


def _plan_identifier(plan_type: str, freezer: CompartmentScore, chiller: CompartmentScore) -> str:
    """Deterministic, unique plan key independent of ranking order."""
    if plan_type == PLAN_CO_LOADED:
        return f"CO::{freezer.truck_id}"
    return f"SP::{freezer.truck_id}::{chiller.truck_id}"


def _thermal_margin(freezer: CompartmentScore, chiller: CompartmentScore) -> float:
    """Combined raw thermal margin (temperature error + compressor headroom)."""
    return freezer.thermal_raw + chiller.thermal_raw


def recommend_dual_temp_plans(
    query: DualTempPlanQuery,
    snapshot: ZoneInvertedSnapshot,
    zone_specs: dict[str, ThermalZoneSpec],
    lane_weights: dict[str, float],
    rrf_k: int = 60,
    temperature: float = 1.0,
    handoff_bonus: float = 0.35,
    split_thermal_threshold: float = 8.0,
    split_preference_bonus: float = 0.45,
) -> DualTempPlanResponse:
    """Recall, combine, and rank shared-truck vs split-truck dual-temperature plans."""
    corridor = query.corridor.upper()
    dispatch_ts = parse_dispatch_epoch(query.dispatch_at)

    # Unknown lane: the generation's inverted index has never seen this corridor.
    if corridor not in snapshot.corridor_postings:
        return _degraded(query, snapshot, DEGRADE_UNKNOWN_CORRIDOR)

    # Same-generation inverted recall, executed independently for each compartment.
    pools: dict[str, list[CompartmentScore]] = {}
    for zone in DUAL_TEMP_ZONES:
        pools[zone] = score_compartment_pool(
            snapshot=snapshot,
            corridor=corridor,
            cargo=query.cargo_for(zone),
            dispatch_ts=dispatch_ts,
            zone_specs=zone_specs,
            lane_weights=lane_weights,
            rrf_k=rrf_k,
        )

    freezer_pool = pools[FREEZER_ZONE]
    chiller_pool = pools[CHILLER_ZONE]
    if not freezer_pool or not chiller_pool:
        return _degraded(
            query,
            snapshot,
            DEGRADE_EMPTY_ZONE_RECALL,
            total_candidates=len(freezer_pool) + len(chiller_pool),
        )

    chiller_by_truck = {item.truck_id: item for item in chiller_pool}

    co_drafts: list[_PlanDraft] = []
    # Co-loaded groups: one truck must hold BOTH compartments. A group whose
    # chilled (or frozen) compartment fails capacity / window checks is absent
    # from its pool, so the whole group is eliminated here.
    for freezer in freezer_pool:
        chiller = chiller_by_truck.get(freezer.truck_id)
        if chiller is None:
            continue
        co_drafts.append(
            _assemble_draft(
                plan_type=PLAN_CO_LOADED,
                freezer=freezer,
                chiller=chiller,
                handoff_bonus=handoff_bonus,
                coload_thermal_baseline=None,
                split_thermal_threshold=split_thermal_threshold,
                split_preference_bonus=split_preference_bonus,
            )
        )

    # Best co-loaded thermal margin is the reference for the split decision.
    coload_thermal_baseline = (
        max((draft.thermal_margin for draft in co_drafts), default=None)
    )

    split_drafts: list[_PlanDraft] = []
    # Split groups: every cross-truck pairing. Any pair referencing an
    # ineligible compartment cannot be formed because both pools are pre-filtered.
    for freezer in freezer_pool:
        for chiller in chiller_pool:
            if freezer.truck_id == chiller.truck_id:
                continue
            split_drafts.append(
                _assemble_draft(
                    plan_type=PLAN_SPLIT_TRUCK,
                    freezer=freezer,
                    chiller=chiller,
                    handoff_bonus=handoff_bonus,
                    coload_thermal_baseline=coload_thermal_baseline,
                    split_thermal_threshold=split_thermal_threshold,
                    split_preference_bonus=split_preference_bonus,
                )
            )

    all_drafts = co_drafts + split_drafts
    if not all_drafts:
        return _degraded(
            query,
            snapshot,
            DEGRADE_NO_VIABLE_PLAN,
            total_candidates=len(freezer_pool) + len(chiller_pool),
        )

    # Softmax over the FULL feasible set BEFORE truncation: changing top_k only
    # changes how many plans are returned, never the probabilities of leading plans.
    logits = [draft.final_score for draft in all_drafts]
    probs = stable_softmax(logits, temperature=temperature)
    ranked = sorted(
        zip(all_drafts, probs),
        key=lambda pair: (-pair[1], pair[0].plan_id),
    )

    top_k = max(query.top_k, 1)
    plans: list[DualTempPlan] = []
    for rank, (draft, prob) in enumerate(ranked[:top_k], start=1):
        plans.append(
            DualTempPlan(
                plan_id=draft.plan_id,
                plan_type=draft.plan_type,
                rank=rank,
                freezer=draft.freezer,
                chiller=draft.chiller,
                base_score=draft.base_score,
                handoff_bonus=draft.handoff_bonus,
                split_preference_bonus=draft.split_preference_bonus,
                thermal_advantage=draft.thermal_advantage,
                final_score=draft.final_score,
                softmax_prob=prob,
                same_truck=draft.same_truck,
                preferred_split=draft.preferred_split,
                reject_reason=draft.reject_reason,
            )
        )

    return DualTempPlanResponse(
        query_id=query.query_id,
        epoch_id=snapshot.epoch_id,
        config_hash=snapshot.config_hash,
        corridor=corridor,
        total_candidates=len(freezer_pool) + len(chiller_pool),
        co_loaded_candidates=len(co_drafts),
        split_candidates=len(split_drafts),
        plans=tuple(plans),
        degraded=False,
        degrade_reason=None,
        softmax_sum=round(sum(prob for _, prob in ranked), 6),
    )


def _assemble_draft(
    plan_type: str,
    freezer: CompartmentScore,
    chiller: CompartmentScore,
    handoff_bonus: float,
    coload_thermal_baseline: float | None,
    split_thermal_threshold: float,
    split_preference_bonus: float,
) -> _PlanDraft:
    """Assemble one plan and decide whether split transport deserves preference."""
    base_score = freezer.final_score + chiller.final_score
    same_truck = plan_type == PLAN_CO_LOADED
    thermal_margin = _thermal_margin(freezer, chiller)

    applied_handoff = float(handoff_bonus) if same_truck else 0.0
    preferred_split = False
    applied_split_bonus = 0.0
    thermal_advantage = 0.0
    reject_reason: str | None = None

    if not same_truck and coload_thermal_baseline is not None:
        # Split is preferred only when its extra thermal margin over the best
        # co-loaded option exceeds the configured threshold: that is the point at
        # which the larger temperature-control headroom outweighs the handoff
        # saving of sharing one truck.
        thermal_advantage = thermal_margin - coload_thermal_baseline
        if thermal_advantage >= split_thermal_threshold:
            preferred_split = True
            applied_split_bonus = float(split_preference_bonus)
        else:
            reject_reason = "THERMAL_MARGIN_BELOW_SPLIT_THRESHOLD"

    final_score = base_score + applied_handoff + applied_split_bonus
    return _PlanDraft(
        plan_id=_plan_identifier(plan_type, freezer, chiller),
        plan_type=plan_type,
        freezer=freezer,
        chiller=chiller,
        base_score=base_score,
        handoff_bonus=applied_handoff,
        split_preference_bonus=applied_split_bonus,
        thermal_margin=thermal_margin,
        thermal_advantage=thermal_advantage,
        final_score=final_score,
        same_truck=same_truck,
        preferred_split=preferred_split,
        reject_reason=reject_reason,
    )
