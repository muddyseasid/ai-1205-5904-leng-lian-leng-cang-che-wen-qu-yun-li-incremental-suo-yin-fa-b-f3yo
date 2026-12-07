"""Unit tests for dual-temperature co-loading recommendation in lane_capacity_search."""

from __future__ import annotations

import unittest

from cold_truck_index.lane_capacity_search import (
    DualTempPlanQuery,
    LaneCapacitySearchService,
)
from cold_truck_index.lane_capacity_search.dual_temp_matcher import (
    recommend_dual_temp_plans,
)
from cold_truck_index.reefer_delta_ingest import ReeferDeltaIngestService
from cold_truck_index.thermal_zone_indexer import (
    StaleGenerationSyncError,
    ThermalZoneIndexService,
)


def _record(
    seq_no: int,
    truck_id: str,
    corridor: str,
    zone_type: str,
    available_kg: float,
    temp_c: float,
    compressor_bar: float,
    window_start: str = "2026-12-05T06:00:00+00:00",
    window_end: str = "2026-12-05T18:00:00+00:00",
    capacity_kg: float = 16000.0,
    tags: tuple[str, ...] = (),
) -> dict:
    return {
        "event_id": f"evt-{seq_no}",
        "seq_no": seq_no,
        "op": "UPSERT",
        "truck_id": truck_id,
        "plate_no": f"{truck_id}-冷",
        "corridor": corridor,
        "origin_hub": "深圳平湖冷库",
        "dest_hub": "上海嘉定冷链港",
        "zone_type": zone_type,
        "temp_c": temp_c,
        "compressor_bar": compressor_bar,
        "capacity_kg": capacity_kg,
        "available_kg": available_kg,
        "distance_km": 1460.0,
        "window_start": window_start,
        "window_end": window_end,
        "unit_model": "ThermoKing-SLXi-300",
        "tags": list(tags),
    }


def _build_service(records: list[dict], epoch_id: int = 1, config_hash: str = "dt-hash-1"):
    ingest = ReeferDeltaIngestService()
    batch = ingest.ingest_batch(records)
    assert not batch.rejected, [r.to_dict() for r in batch.rejected]
    idx = ThermalZoneIndexService()
    idx.stage_snapshot(batch.accepted, epoch_id=epoch_id, config_hash=config_hash)
    idx.apply_generation_config(epoch_id, config_hash)
    search = LaneCapacitySearchService(index_service=idx)
    search.apply_generation_config(epoch_id, config_hash)
    return idx, search


def _dual_query(top_k: int = 10, dispatch_at: str = "2026-12-05T10:00:00+00:00") -> DualTempPlanQuery:
    return DualTempPlanQuery(
        query_id="dt-q",
        corridor="SZ-SH",
        freezer_min_capacity_kg=4000.0,
        chiller_min_capacity_kg=2000.0,
        dispatch_at=dispatch_at,
        freezer_keywords=("冻品干线",),
        chiller_keywords=("生鲜干线",),
        top_k=top_k,
    )


class TestDualTempRecommendation(unittest.TestCase):
    """Co-loaded vs split-truck planning, same-generation recall, and guards."""

    def _fleet(self) -> list[dict]:
        # TRK-DUAL: one truck holding both compartments (co-load candidate)
        # TRK-F: freezer-only; TRK-C: chiller-only (split pairing material)
        return [
            _record(1, "TRK-DUAL", "SZ-SH", "FREEZER_M18", 9000.0, -18.0, 14.0, tags=("冻品干线", "双温隔板")),
            _record(2, "TRK-DUAL", "SZ-SH", "CHILLER_P2", 5000.0, 2.0, 13.0, tags=("生鲜干线", "双温隔板")),
            _record(3, "TRK-F", "SZ-SH", "FREEZER_M18", 12000.0, -19.0, 14.5, tags=("冻品干线",)),
            _record(4, "TRK-C", "SZ-SH", "CHILLER_P2", 7000.0, 2.2, 12.5, tags=("生鲜干线",)),
        ]

    def test_unknown_corridor_recommends_nothing(self) -> None:
        """Lanes absent from the generation's postings are rejected outright."""
        _, search = _build_service(self._fleet())
        resp = search.recommend_dual_temp(
            DualTempPlanQuery(
                query_id="dt-unknown",
                corridor="ZZ-XX",
                freezer_min_capacity_kg=1.0,
                chiller_min_capacity_kg=1.0,
            )
        )
        self.assertTrue(resp.degraded)
        self.assertEqual(resp.degrade_reason, "UNKNOWN_CORRIDOR_NO_RECALL")
        self.assertEqual(resp.plans, ())
        self.assertEqual(resp.softmax_sum, 0.0)

    def test_same_generation_inverted_recall_pins_epoch_and_hash(self) -> None:
        """Both compartments recall from the same snapshot generation only."""
        idx, search = _build_service(self._fleet(), epoch_id=7, config_hash="gen-7-hash")
        resp = search.recommend_dual_temp(_dual_query())
        self.assertFalse(resp.degraded)
        self.assertEqual(resp.epoch_id, 7)
        self.assertEqual(resp.config_hash, "gen-7-hash")
        for plan in resp.plans:
            self.assertEqual(plan.freezer.zone_type, "FREEZER_M18")
            self.assertEqual(plan.chiller.zone_type, "CHILLER_P2")

    def test_stale_generation_hash_raises(self) -> None:
        """Out-of-sync config_hash blocks dual-temp recommendation like single search."""
        _, search = _build_service(self._fleet())
        search.apply_generation_config(99, "stale-hash")
        with self.assertRaises(StaleGenerationSyncError):
            search.recommend_dual_temp(_dual_query())

    def test_co_loaded_and_split_plans_both_built(self) -> None:
        _, search = _build_service(self._fleet())
        resp = search.recommend_dual_temp(_dual_query())
        self.assertEqual(resp.co_loaded_candidates, 1)
        # 2 freezer x 2 chiller pairings minus the same-truck overlap = 3 split plans
        self.assertEqual(resp.split_candidates, 3)
        plan_ids = {p.plan_id for p in resp.plans}
        self.assertIn("CO::TRK-DUAL", plan_ids)
        self.assertIn("SP::TRK-F::TRK-DUAL", plan_ids)
        self.assertIn("SP::TRK-F::TRK-C", plan_ids)
        self.assertIn("SP::TRK-DUAL::TRK-C", plan_ids)
        co = next(p for p in resp.plans if p.plan_type == "CO_LOADED")
        self.assertTrue(co.same_truck)
        self.assertEqual(co.freezer.truck_id, co.chiller.truck_id)
        self.assertGreater(co.handoff_bonus, 0.0)
        for sp in resp.plans:
            if sp.plan_type == "SPLIT_TRUCK":
                self.assertFalse(sp.same_truck)
                self.assertEqual(sp.handoff_bonus, 0.0)

    def test_group_eliminated_when_one_compartment_lacks_capacity(self) -> None:
        """A co-load group whose freezer compartment is too small disappears as a whole."""
        records = self._fleet()
        # Shrink TRK-DUAL freezer below required 4000kg: whole co-load group eliminated.
        records[0] = _record(1, "TRK-DUAL", "SZ-SH", "FREEZER_M18", 3000.0, -18.0, 14.0)
        _, search = _build_service(records)
        resp = search.recommend_dual_temp(_dual_query())
        self.assertFalse(resp.degraded)
        self.assertEqual(resp.co_loaded_candidates, 0)
        self.assertTrue(all(p.plan_type == "SPLIT_TRUCK" for p in resp.plans))
        # TRK-DUAL freezer must not appear in any surviving plan.
        for plan in resp.plans:
            self.assertNotEqual(plan.freezer.truck_id, "TRK-DUAL")

    def test_group_eliminated_when_window_does_not_cover_dispatch(self) -> None:
        """Half-open window miss on either compartment removes the whole group."""
        records = self._fleet()
        # TRK-DUAL chiller window ends before dispatch -> co-load group eliminated.
        records[1] = _record(
            2, "TRK-DUAL", "SZ-SH", "CHILLER_P2", 5000.0, 2.0, 13.0,
            window_start="2026-12-05T00:00:00+00:00",
            window_end="2026-12-05T09:00:00+00:00",
        )
        _, search = _build_service(records)
        resp = search.recommend_dual_temp(_dual_query(dispatch_at="2026-12-05T10:00:00+00:00"))
        self.assertEqual(resp.co_loaded_candidates, 0)
        # The chiller-only truck still allows split plans.
        self.assertGreater(resp.split_candidates, 0)

    def test_window_end_boundary_is_half_open(self) -> None:
        """dispatch_at == window_end excludes the compartment (half-open interval)."""
        records = [
            _record(1, "TRK-DUAL", "SZ-SH", "FREEZER_M18", 9000.0, -18.0, 14.0),
            _record(2, "TRK-DUAL", "SZ-SH", "CHILLER_P2", 5000.0, 2.0, 13.0,
                    window_end="2026-12-05T10:00:00+00:00"),
        ]
        _, search = _build_service(records)
        resp = search.recommend_dual_temp(_dual_query(dispatch_at="2026-12-05T10:00:00+00:00"))
        self.assertTrue(resp.degraded)
        self.assertEqual(resp.degrade_reason, "EMPTY_RECALL_CANDIDATES")

    def test_split_preferred_when_thermal_margin_dominates(self) -> None:
        """Strong thermal advantage over best co-load flips recommendation to split."""
        records = [
            # Mediocre co-load truck: weak freezer thermal margin (warm temp, low pressure).
            _record(1, "TRK-DUAL", "SZ-SH", "FREEZER_M18", 9000.0, -15.2, 10.8),
            _record(2, "TRK-DUAL", "SZ-SH", "CHILLER_P2", 5000.0, 3.8, 8.8),
            # Strong dedicated trucks with large thermal headroom.
            _record(3, "TRK-F", "SZ-SH", "FREEZER_M18", 12000.0, -24.0, 18.0),
            _record(4, "TRK-C", "SZ-SH", "CHILLER_P2", 7000.0, 0.2, 17.0),
        ]
        _, search = _build_service(records)
        resp = search.recommend_dual_temp(_dual_query())
        top = resp.plans[0]
        self.assertEqual(top.plan_type, "SPLIT_TRUCK")
        self.assertTrue(top.preferred_split)
        self.assertGreater(top.split_preference_bonus, 0.0)
        self.assertGreaterEqual(top.thermal_advantage, search.split_thermal_threshold)

    def test_co_load_preferred_when_thermal_advantage_below_threshold(self) -> None:
        """When split margin gain is small, handoff saving keeps co-loaded on top."""
        _, search = _build_service(self._fleet())
        resp = search.recommend_dual_temp(_dual_query())
        top = resp.plans[0]
        self.assertEqual(top.plan_type, "CO_LOADED")
        for plan in resp.plans:
            if plan.plan_type == "SPLIT_TRUCK":
                self.assertFalse(plan.preferred_split)
                self.assertEqual(plan.reject_reason, "THERMAL_MARGIN_BELOW_SPLIT_THRESHOLD")

    def test_truncation_keeps_leading_probabilities_identical(self) -> None:
        """Changing only top_k must not change probabilities of the leading plans."""
        _, search = _build_service(self._fleet())
        full = search.recommend_dual_temp(_dual_query(top_k=10))
        small = search.recommend_dual_temp(_dual_query(top_k=2))
        self.assertEqual(len(small.plans), 2)
        for full_plan, small_plan in zip(full.plans[:2], small.plans):
            self.assertEqual(full_plan.plan_id, small_plan.plan_id)
            self.assertEqual(full_plan.softmax_prob, small_plan.softmax_prob)
            self.assertEqual(full_plan.final_score, small_plan.final_score)
        # Softmax normalization is always over the full feasible set.
        self.assertAlmostEqual(full.softmax_sum, 1.0, places=6)

    def test_batch_matches_sequential_single_calls(self) -> None:
        """Batch dual-temp scoring is exactly parity with sequential calls."""
        _, search = _build_service(self._fleet())
        q1 = _dual_query(top_k=2)
        q2 = DualTempPlanQuery(
            query_id="dt-q-2", corridor="SZ-SH",
            freezer_min_capacity_kg=8000.0, chiller_min_capacity_kg=1000.0,
            top_k=5,
        )
        singles = [search.recommend_dual_temp(q).to_dict() for q in (q1, q2)]
        batch = [r.to_dict() for r in search.recommend_dual_temp_batch([q1, q2])]
        self.assertEqual(batch, singles)

    def test_empty_compartment_pool_degrades_structurally(self) -> None:
        """Missing chiller capacity on the lane yields structured degradation."""
        records = [
            _record(1, "TRK-F", "SZ-SH", "FREEZER_M18", 12000.0, -19.0, 14.5),
            _record(2, "TRK-OTHER", "BJ-TJ", "CHILLER_P2", 7000.0, 2.0, 12.0),
        ]
        _, search = _build_service(records)
        resp = search.recommend_dual_temp(_dual_query())
        self.assertTrue(resp.degraded)
        self.assertEqual(resp.degrade_reason, "EMPTY_RECALL_CANDIDATES")
        self.assertEqual(resp.plans, ())

    def test_stateless_matcher_directly_reuses_snapshot(self) -> None:
        """The stateless entry point works against an explicit snapshot."""
        idx, search = _build_service(self._fleet())
        snap = idx.active_snapshot
        resp = recommend_dual_temp_plans(
            query=_dual_query(),
            snapshot=snap,
            zone_specs=search.zone_specs,
            lane_weights=search.lane_weights,
            rrf_k=search.rrf_k,
            temperature=search.temperature,
            handoff_bonus=search.handoff_bonus,
            split_thermal_threshold=search.split_thermal_threshold,
            split_preference_bonus=search.split_preference_bonus,
        )
        self.assertEqual(resp.config_hash, snap.config_hash)
        self.assertGreater(len(resp.plans), 0)
        self.assertAlmostEqual(resp.softmax_sum, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
