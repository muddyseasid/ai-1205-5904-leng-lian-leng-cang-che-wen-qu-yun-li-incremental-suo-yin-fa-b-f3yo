"""Public contracts for multi-lane cold-chain capacity search and ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# --- Dual-temperature co-loading recommendation constants -------------------

FREEZER_ZONE = "FREEZER_M18"
CHILLER_ZONE = "CHILLER_P2"
DUAL_TEMP_ZONES = (FREEZER_ZONE, CHILLER_ZONE)

PLAN_CO_LOADED = "CO_LOADED"
PLAN_SPLIT_TRUCK = "SPLIT_TRUCK"

DEGRADE_UNKNOWN_CORRIDOR = "UNKNOWN_CORRIDOR_NO_RECALL"
DEGRADE_EMPTY_ZONE_RECALL = "EMPTY_RECALL_CANDIDATES"
DEGRADE_NO_VIABLE_PLAN = "NO_VIABLE_DUAL_TEMP_PLAN"


@dataclass(frozen=True)
class LaneSearchQuery:
    """Query parameters for matching available intercity dual-zone reefer capacity."""

    query_id: str
    corridor: str | None = None
    zone_type: str | None = None
    min_capacity_kg: float = 0.0
    dispatch_at: str | None = None
    keywords: tuple[str, ...] = ()
    top_k: int = 10


@dataclass(frozen=True)
class LaneCandidateHit:
    """Ranked reefer capacity candidate with decomposed lane scores and probability."""

    rank: int
    truck_id: str
    plate_no: str
    corridor: str
    zone_type: str
    available_kg: float
    temp_c: float
    compressor_bar: float
    bm25_raw: float
    thermal_raw: float
    proximity_raw: float
    zscore_fusion: float
    rrf_fusion: float
    final_score: float
    softmax_prob: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked hit into JSON-safe dictionary."""
        return {
            "rank": self.rank,
            "truck_id": self.truck_id,
            "plate_no": self.plate_no,
            "corridor": self.corridor,
            "zone_type": self.zone_type,
            "available_kg": round(self.available_kg, 3),
            "temp_c": round(self.temp_c, 2),
            "compressor_bar": round(self.compressor_bar, 2),
            "bm25_raw": round(self.bm25_raw, 6),
            "thermal_raw": round(self.thermal_raw, 6),
            "proximity_raw": round(self.proximity_raw, 6),
            "zscore_fusion": round(self.zscore_fusion, 6),
            "rrf_fusion": round(self.rrf_fusion, 6),
            "final_score": round(self.final_score, 6),
            "softmax_prob": round(self.softmax_prob, 6),
        }


@dataclass(frozen=True)
class LaneSearchResponse:
    """Search response pinned to active epoch_id and synchronized config_hash."""

    query_id: str
    epoch_id: int
    config_hash: str
    total_candidates: int
    hits: tuple[LaneCandidateHit, ...] = field(default_factory=tuple)
    degraded: bool = False
    degrade_reason: str | None = None
    softmax_sum: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize response for CLI and HTTP API."""
        return {
            "query_id": self.query_id,
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "total_candidates": self.total_candidates,
            "hit_count": len(self.hits),
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "softmax_sum": round(self.softmax_sum, 6),
            "hits": [hit.to_dict() for hit in self.hits],
        }


# ---------------------------------------------------------------------------
# Dual-temperature co-loading recommendation contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualTempCargo:
    """One thermal compartment's cargo requirement inside a dual-temperature order."""

    zone_type: str
    min_capacity_kg: float = 0.0
    keywords: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize cargo leg for JSON output."""
        return {
            "zone_type": self.zone_type,
            "min_capacity_kg": round(self.min_capacity_kg, 3),
            "keywords": list(self.keywords),
        }


@dataclass(frozen=True)
class DualTempPlanQuery:
    """Dual-temperature order query covering one frozen and one chilled cargo leg."""

    query_id: str
    corridor: str
    freezer_min_capacity_kg: float = 0.0
    chiller_min_capacity_kg: float = 0.0
    dispatch_at: str | None = None
    freezer_keywords: tuple[str, ...] = ()
    chiller_keywords: tuple[str, ...] = ()
    top_k: int = 10

    def cargo_for(self, zone_type: str) -> DualTempCargo:
        """Return the cargo leg bound to a given thermal zone."""
        zone = zone_type.upper()
        if zone == FREEZER_ZONE:
            return DualTempCargo(
                zone_type=zone,
                min_capacity_kg=self.freezer_min_capacity_kg,
                keywords=self.freezer_keywords,
            )
        if zone == CHILLER_ZONE:
            return DualTempCargo(
                zone_type=zone,
                min_capacity_kg=self.chiller_min_capacity_kg,
                keywords=self.chiller_keywords,
            )
        raise ValueError(f"Unsupported dual-temperature zone_type: {zone_type}")


@dataclass(frozen=True)
class CompartmentScore:
    """Full decomposed ranking score for one compartment assignment."""

    zone_type: str
    truck_id: str
    plate_no: str
    doc_key: str
    available_kg: float
    temp_c: float
    compressor_bar: float
    bm25_raw: float
    thermal_raw: float
    proximity_raw: float
    zscore_fusion: float
    rrf_fusion: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize compartment-level scoring detail."""
        return {
            "zone_type": self.zone_type,
            "truck_id": self.truck_id,
            "plate_no": self.plate_no,
            "doc_key": self.doc_key,
            "available_kg": round(self.available_kg, 3),
            "temp_c": round(self.temp_c, 2),
            "compressor_bar": round(self.compressor_bar, 2),
            "bm25_raw": round(self.bm25_raw, 6),
            "thermal_raw": round(self.thermal_raw, 6),
            "proximity_raw": round(self.proximity_raw, 6),
            "zscore_fusion": round(self.zscore_fusion, 6),
            "rrf_fusion": round(self.rrf_fusion, 6),
            "final_score": round(self.final_score, 6),
        }


@dataclass(frozen=True)
class DualTempPlan:
    """One feasible vehicle plan (shared truck or split trucks) for a dual-temperature order."""

    plan_id: str
    plan_type: str
    rank: int
    freezer: CompartmentScore
    chiller: CompartmentScore
    base_score: float
    handoff_bonus: float
    split_preference_bonus: float
    thermal_advantage: float
    final_score: float
    softmax_prob: float
    same_truck: bool
    preferred_split: bool
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked plan, including both compartment assignments and rationale."""
        return {
            "rank": self.rank,
            "plan_id": self.plan_id,
            "plan_type": self.plan_type,
            "same_truck": self.same_truck,
            "preferred_split": self.preferred_split,
            "truck_ids": [self.freezer.truck_id, self.chiller.truck_id],
            "base_score": round(self.base_score, 6),
            "handoff_bonus": round(self.handoff_bonus, 6),
            "split_preference_bonus": round(self.split_preference_bonus, 6),
            "thermal_advantage": round(self.thermal_advantage, 6),
            "final_score": round(self.final_score, 6),
            "softmax_prob": round(self.softmax_prob, 6),
            "reject_reason": self.reject_reason,
            "freezer": self.freezer.to_dict(),
            "chiller": self.chiller.to_dict(),
        }


@dataclass(frozen=True)
class DualTempPlanResponse:
    """Ranked dual-temperature plans pinned to one generation snapshot."""

    query_id: str
    epoch_id: int
    config_hash: str
    corridor: str
    total_candidates: int
    co_loaded_candidates: int
    split_candidates: int
    plans: tuple[DualTempPlan, ...] = field(default_factory=tuple)
    degraded: bool = False
    degrade_reason: str | None = None
    softmax_sum: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize dual-temperature recommendation response."""
        return {
            "query_id": self.query_id,
            "mode": "DUAL_TEMP_CO_LOAD",
            "epoch_id": self.epoch_id,
            "config_hash": self.config_hash,
            "corridor": self.corridor,
            "total_candidates": self.total_candidates,
            "co_loaded_candidates": self.co_loaded_candidates,
            "split_candidates": self.split_candidates,
            "plan_count": len(self.plans),
            "degraded": self.degraded,
            "degrade_reason": self.degrade_reason,
            "softmax_sum": round(self.softmax_sum, 6),
            "plans": [plan.to_dict() for plan in self.plans],
        }
