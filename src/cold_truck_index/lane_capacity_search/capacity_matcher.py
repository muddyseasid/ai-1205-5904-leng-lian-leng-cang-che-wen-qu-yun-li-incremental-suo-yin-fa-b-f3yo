"""Multi-lane Z-Score/RRF fusion, stable Softmax, empty-recall guard, and batch parity."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import mean
from typing import Sequence

from cold_truck_index.reefer_delta_ingest.contracts import ThermalZoneSpec
from cold_truck_index.thermal_zone_indexer.contracts import (
    IndexedReeferDoc,
    ZoneInvertedSnapshot,
)
from cold_truck_index.thermal_zone_indexer.zone_inverted import intersect_postings

from .contracts import (
    CompartmentScore,
    DualTempCargo,
    LaneCandidateHit,
    LaneSearchQuery,
    LaneSearchResponse,
)


ASCII_Q_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)
CJK_Q_RE = re.compile(r"[一-鿿]+")


@dataclass(frozen=True)
class _ScoredCandidate:
    """Internal container pairing an indexed doc with its fully decomposed scores."""

    doc: IndexedReeferDoc
    bm25_raw: float
    thermal_raw: float
    proximity_raw: float
    zscore_fusion: float
    rrf_fusion: float
    final_score: float


def tokenize_query_terms(keywords: Sequence[str], corridor: str | None) -> tuple[str, ...]:
    """Tokenize query keywords and corridor into matching index terms."""
    parts = list(keywords)
    if corridor:
        parts.append(corridor)
    raw = " ".join(parts).lower()
    tokens: list[str] = []
    for m in ASCII_Q_RE.findall(raw):
        tokens.append(m)
        if "-" in m:
            tokens.extend(seg for seg in m.split("-") if seg)
    for span in CJK_Q_RE.findall(raw):
        for ch in span:
            tokens.append(ch)
        for idx in range(len(span) - 1):
            tokens.append(span[idx : idx + 2])
    return tuple(dict.fromkeys(tokens))


def parse_dispatch_epoch(dispatch_at: str | None) -> float | None:
    """Parse optional ISO-8601 dispatch timestamp into UTC epoch seconds."""
    if not dispatch_at:
        return None
    text = dispatch_at.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable Softmax probabilities with max-shift."""
    if not logits:
        return []
    temp = max(float(temperature), 1e-6)
    finite_vals = [float(x) if math.isfinite(float(x)) else -1e9 for x in logits]
    scaled = [x / temp for x in finite_vals]
    max_val = max(scaled)
    exps = [math.exp(max(x - max_val, -700.0)) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [val / denom for val in exps]


def zscore_normalize(values: Sequence[float]) -> list[float]:
    """Standardize a vector via Z-Score; returns 0.0 when variance is zero."""
    if not values:
        return []
    if len(values) == 1:
        return [0.0]
    mu = mean(values)
    var = sum((v - mu) ** 2 for v in values) / len(values)
    std = math.sqrt(var)
    if std <= 1e-12:
        return [0.0 for _ in values]
    return [(v - mu) / std for v in values]


def rrf_scores(values: Sequence[float], doc_keys: Sequence[str], rrf_k: int = 60) -> list[float]:
    """Compute Reciprocal Rank Fusion 1/(k + rank) with deterministic tie-breaking."""
    if not values:
        return []
    indexed = sorted(
        enumerate(zip(values, doc_keys)),
        key=lambda item: (-item[1][0], item[1][1]),
    )
    scores = [0.0] * len(values)
    for rank_1, (orig_idx, _) in enumerate(indexed, start=1):
        scores[orig_idx] = 1.0 / (rrf_k + rank_1)
    return scores


def _bm25_score(
    doc: IndexedReeferDoc,
    query_terms: tuple[str, ...],
    snapshot: ZoneInvertedSnapshot,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    if not query_terms or not snapshot.docs:
        return 0.0
    total_docs = len(snapshot.docs)
    avg_len = max(snapshot.avg_doc_len, 1.0)
    doc_len = max(len(doc.tokens), 1)
    score = 0.0
    for term in query_terms:
        tf = doc.term_freqs.get(term, 0)
        if tf <= 0:
            continue
        df = snapshot.doc_freq.get(term, 0)
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
        score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
    return score


def _thermal_margin_score(doc: IndexedReeferDoc, zone_specs: dict[str, ThermalZoneSpec]) -> float:
    spec = zone_specs.get(doc.record.zone_type)
    if spec is None:
        return 0.0
    temp_err = abs(doc.record.temp_c - spec.target_temp_c)
    pressure_margin = max(0.0, doc.record.compressor_bar - spec.min_compressor_bar)
    # Deliberately on [0, 100] scale to test heterogeneous Z-Score/RRF fusion
    return max(0.0, 80.0 - temp_err * 8.0) + min(20.0, pressure_margin * 4.0)


def _capacity_proximity_score(doc: IndexedReeferDoc, min_capacity_kg: float) -> float:
    excess_ratio = max(0.0, (doc.record.available_kg - min_capacity_kg) / max(doc.record.capacity_kg, 1.0))
    fit = 1.0 / (1.0 + excess_ratio)
    dist_score = 100.0 / (100.0 + doc.record.distance_km)
    return 0.6 * fit + 0.4 * dist_score


def _score_filtered_candidates(
    filtered: Sequence[IndexedReeferDoc],
    query_terms: tuple[str, ...],
    min_capacity_kg: float,
    snapshot: ZoneInvertedSnapshot,
    zone_specs: dict[str, ThermalZoneSpec],
    lane_weights: dict[str, float],
    rrf_k: int = 60,
) -> list[_ScoredCandidate]:
    """Run the full multi-lane fusion pipeline over an already-filtered candidate set."""
    doc_keys = [d.doc_key for d in filtered]
    bm25_raws = [_bm25_score(d, query_terms, snapshot) for d in filtered]
    thermal_raws = [_thermal_margin_score(d, zone_specs) for d in filtered]
    prox_raws = [_capacity_proximity_score(d, min_capacity_kg) for d in filtered]

    z_bm25 = zscore_normalize(bm25_raws)
    z_thermal = zscore_normalize(thermal_raws)
    z_prox = zscore_normalize(prox_raws)

    r_bm25 = rrf_scores(bm25_raws, doc_keys, rrf_k=rrf_k)
    r_thermal = rrf_scores(thermal_raws, doc_keys, rrf_k=rrf_k)
    r_prox = rrf_scores(prox_raws, doc_keys, rrf_k=rrf_k)

    w_bm25 = float(lane_weights.get("bm25_corridor", 0.42))
    w_thermal = float(lane_weights.get("thermal_margin", 0.33))
    w_prox = float(lane_weights.get("capacity_proximity", 0.25))

    scored: list[_ScoredCandidate] = []
    for idx, doc in enumerate(filtered):
        z_fusion = w_bm25 * z_bm25[idx] + w_thermal * z_thermal[idx] + w_prox * z_prox[idx]
        r_fusion = w_bm25 * r_bm25[idx] + w_thermal * r_thermal[idx] + w_prox * r_prox[idx]
        # Scale RRF into comparable range with Z-Score fusion
        final_score = 0.65 * z_fusion + 0.35 * (r_fusion * rrf_k)
        scored.append(
            _ScoredCandidate(
                doc=doc,
                bm25_raw=bm25_raws[idx],
                thermal_raw=thermal_raws[idx],
                proximity_raw=prox_raws[idx],
                zscore_fusion=z_fusion,
                rrf_fusion=r_fusion,
                final_score=final_score,
            )
        )
    return scored


def recall_compartment_candidates(
    snapshot: ZoneInvertedSnapshot,
    corridor: str,
    zone_type: str,
    min_capacity_kg: float,
    dispatch_ts: float | None,
) -> list[IndexedReeferDoc]:
    """Recall one compartment's candidates via same-generation inverted postings.

    Zone and corridor postings are intersected inside the immutable snapshot, so
    every hit is guaranteed to belong to the caller's generation. A corridor that
    has no posting at all returns an empty list (caller treats it as an unknown
    lane and must not recommend any capacity). The half-open dispatch window is
    applied afterwards: a compartment whose window does not cover the full
    dispatch instant is excluded from its compartment pool.
    """
    corridor_norm = corridor.upper()
    zone_norm = zone_type.upper()
    # Unknown-lane guard: corridor absent from the generation's corridor postings.
    if corridor_norm not in snapshot.corridor_postings:
        return []
    recalled = intersect_postings(
        snapshot,
        zone_type=zone_norm,
        corridor=corridor_norm,
        min_capacity_kg=min_capacity_kg,
    )
    if dispatch_ts is None:
        return recalled
    return [doc for doc in recalled if doc.record.window.contains_ts(dispatch_ts)]


def score_compartment_pool(
    snapshot: ZoneInvertedSnapshot,
    corridor: str,
    cargo: DualTempCargo,
    dispatch_ts: float | None,
    zone_specs: dict[str, ThermalZoneSpec],
    lane_weights: dict[str, float],
    rrf_k: int = 60,
) -> list[CompartmentScore]:
    """Recall via inverted postings and score one thermal compartment's pool."""
    filtered = recall_compartment_candidates(
        snapshot=snapshot,
        corridor=corridor,
        zone_type=cargo.zone_type,
        min_capacity_kg=cargo.min_capacity_kg,
        dispatch_ts=dispatch_ts,
    )
    if not filtered:
        return []
    query_terms = tokenize_query_terms(cargo.keywords, corridor)
    scored = _score_filtered_candidates(
        filtered=filtered,
        query_terms=query_terms,
        min_capacity_kg=cargo.min_capacity_kg,
        snapshot=snapshot,
        zone_specs=zone_specs,
        lane_weights=lane_weights,
        rrf_k=rrf_k,
    )
    scored.sort(key=lambda item: (-item.final_score, item.doc.doc_key))
    return [
        CompartmentScore(
            zone_type=item.doc.record.zone_type,
            truck_id=item.doc.record.truck_id,
            plate_no=item.doc.record.plate_no,
            doc_key=item.doc.doc_key,
            available_kg=item.doc.record.available_kg,
            temp_c=item.doc.record.temp_c,
            compressor_bar=item.doc.record.compressor_bar,
            bm25_raw=item.bm25_raw,
            thermal_raw=item.thermal_raw,
            proximity_raw=item.proximity_raw,
            zscore_fusion=item.zscore_fusion,
            rrf_fusion=item.rrf_fusion,
            final_score=item.final_score,
        )
        for item in scored
    ]


def rank_candidates_stateless(
    query: LaneSearchQuery,
    snapshot: ZoneInvertedSnapshot,
    zone_specs: dict[str, ThermalZoneSpec],
    lane_weights: dict[str, float],
    rrf_k: int = 60,
    temperature: float = 1.0,
) -> LaneSearchResponse:
    """Statelessly recall, fuse, and rank candidates for one query."""
    dispatch_ts = parse_dispatch_epoch(query.dispatch_at)

    filtered: list[IndexedReeferDoc] = []
    for key in sorted(snapshot.docs):
        doc = snapshot.docs[key]
        rec = doc.record
        if query.zone_type and rec.zone_type != query.zone_type.upper():
            continue
        if query.corridor and rec.corridor != query.corridor.upper():
            continue
        if rec.available_kg < query.min_capacity_kg:
            continue
        if dispatch_ts is not None and not rec.window.contains_ts(dispatch_ts):
            continue
        filtered.append(doc)

    # Empty recall set / all-filtered-out graceful degradation
    if not filtered:
        return LaneSearchResponse(
            query_id=query.query_id,
            epoch_id=snapshot.epoch_id,
            config_hash=snapshot.config_hash,
            total_candidates=0,
            hits=(),
            degraded=True,
            degrade_reason="EMPTY_RECALL_CANDIDATES",
            softmax_sum=0.0,
        )

    query_terms = tokenize_query_terms(query.keywords, query.corridor)
    scored = _score_filtered_candidates(
        filtered=filtered,
        query_terms=query_terms,
        min_capacity_kg=query.min_capacity_kg,
        snapshot=snapshot,
        zone_specs=zone_specs,
        lane_weights=lane_weights,
        rrf_k=rrf_k,
    )
    scored_by_doc = {item.doc.doc_key: item for item in scored}
    final_scores = [item.final_score for item in scored]

    order = sorted(
        range(len(filtered)),
        key=lambda idx: (-final_scores[idx], filtered[idx].doc_key),
    )[: max(query.top_k, 1)]

    top_logits = [final_scores[idx] for idx in order]
    probs = stable_softmax(top_logits, temperature=temperature)

    hits: list[LaneCandidateHit] = []
    for rank_idx, (cand_idx, prob) in enumerate(zip(order, probs), start=1):
        doc = filtered[cand_idx]
        rec = doc.record
        item = scored_by_doc[doc.doc_key]
        hits.append(
            LaneCandidateHit(
                rank=rank_idx,
                truck_id=rec.truck_id,
                plate_no=rec.plate_no,
                corridor=rec.corridor,
                zone_type=rec.zone_type,
                available_kg=rec.available_kg,
                temp_c=rec.temp_c,
                compressor_bar=rec.compressor_bar,
                bm25_raw=item.bm25_raw,
                thermal_raw=item.thermal_raw,
                proximity_raw=item.proximity_raw,
                zscore_fusion=item.zscore_fusion,
                rrf_fusion=item.rrf_fusion,
                final_score=item.final_score,
                softmax_prob=prob,
            )
        )

    return LaneSearchResponse(
        query_id=query.query_id,
        epoch_id=snapshot.epoch_id,
        config_hash=snapshot.config_hash,
        total_candidates=len(filtered),
        hits=tuple(hits),
        degraded=False,
        degrade_reason=None,
        softmax_sum=round(sum(probs), 6),
    )
