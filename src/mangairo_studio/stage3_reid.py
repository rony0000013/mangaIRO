"""Stage 3: Cross-Page Character Clustering, Chibi Fallback & Qdrant Reference Palette Lookup."""

from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from mangairo_studio.model_registry import resolve_model_paths


class CharacterPaletteSchema(BaseModel):
    """Qdrant payload schema for `manga_volume_characters` collection."""

    character_id: str
    canonical_ref_image_path: str
    ip_adapter_embedding_path: str
    point_guidance_keypoints: List[Tuple[int, int, str]] = Field(default_factory=list)
    hsv_palette: Dict[str, List[int]] = Field(
        default_factory=lambda: {
            "hair": [215, 68, 28],
            "skin": [24, 22, 96],
            "eyes": [190, 75, 80],
            "primary_outfit": [355, 82, 70],
        }
    )
    first_seen_page: int = 1
    appearance_count: int = 1
    initialized: bool = True


class CharacterClusterRecord(BaseModel):
    """In-memory / Qdrant synchronized cluster centroid record."""

    payload: CharacterPaletteSchema
    magi_centroid: List[float]
    dino_centroid: List[float]
    face_centroid: List[float]
    has_face_anchor: bool = True


def _unit_norm(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a_u = _unit_norm(np.asarray(a, dtype=np.float32))
    b_u = _unit_norm(np.asarray(b, dtype=np.float32))
    if np.all(a_u == 0) or np.all(b_u == 0):
        return 0.0
    return float(np.dot(a_u, b_u))


def compute_reid_fusion_score(
    v_magi: np.ndarray,
    v_dino: np.ndarray,
    v_face: Optional[np.ndarray],
    mu_magi: np.ndarray,
    mu_dino: np.ndarray,
    mu_face: Optional[np.ndarray],
    has_face: bool = True,
    is_chibi_or_speaker_linked: bool = False,
) -> Tuple[float, float]:
    """Compute weighted multi-vector Re-ID similarity score and active decision threshold.

    Formula:
        $$S(c_k, \\text{Cluster}_j) = 0.55 \\cdot \\cos(v_{\\text{magi}}, \\mu_{\\text{magi}}^{(j)})
        + 0.30 \\cdot \\cos(v_{\\text{dino}}, \\mu_{\\text{dino}}^{(j)})
        + 0.15 \\cdot \\mathbb{I}_{\\text{face}} \\cos(v_{\\text{face}}, \\mu_{\\text{face}}^{(j)})$$

    Chibi / Super-Deformed Fallback:
        When `is_chibi_or_speaker_linked=True` (speaker-to-text graph continues dialogue or outfit
        matches active `SceneGroup`), bypass face-ID weighting ($\\mathbb{I}_{\\text{face}} = 0$)
        and lower the Qdrant visual similarity threshold from `0.78` to `0.52`.
    """
    sim_magi = cosine_similarity(v_magi, mu_magi)
    sim_dino = cosine_similarity(v_dino, mu_dino)

    use_face = bool(
        has_face
        and not is_chibi_or_speaker_linked
        and v_face is not None
        and mu_face is not None
    )
    sim_face = cosine_similarity(v_face, mu_face) if use_face else 0.0  # type: ignore[arg-type]

    if use_face:
        score = 0.55 * sim_magi + 0.30 * sim_dino + 0.15 * sim_face
    else:
        # Renormalize active visual weights to [0, 1] when no frontal biometric face is active
        score = (0.55 / 0.85) * sim_magi + (0.30 / 0.85) * sim_dino
    threshold = 0.52 if is_chibi_or_speaker_linked else 0.78
    return float(score), float(threshold)


def update_ema_centroid(
    centroid: np.ndarray, new_vec: np.ndarray, alpha: float = 0.10
) -> np.ndarray:
    """Exponential moving average update ($\\alpha = 0.10$) for high-confidence Re-ID hits ($S \\ge 0.85$)."""
    c_u = _unit_norm(np.asarray(centroid, dtype=np.float32))
    v_u = _unit_norm(np.asarray(new_vec, dtype=np.float32))
    blended = (1.0 - alpha) * c_u + alpha * v_u
    return _unit_norm(blended)


def compute_crop_quality_heuristic(
    crop_gray: np.ndarray,
    char_mask: np.ndarray,
    has_frontal_face: bool = False,
) -> float:
    """Compute character crop quality heuristic for zero-shot canonical reference synthesis:

    $$Q(c_k) = \\text{Area}(M_{\\text{char}}^{(k)}) \\cdot \\text{Sharpness}_{\\text{Laplacian}}(c_k) \\cdot (1 + 0.5 \\cdot \\mathbb{I}_{\\text{frontal\\_face}})$$
    """
    gray = crop_gray.mean(axis=-1).astype(np.float32) if crop_gray.ndim == 3 else crop_gray.astype(np.float32)
    area = float(np.sum(char_mask > 0))
    if area <= 0.0 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0

    # 3x3 discrete Laplacian operator
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap))
    frontal_boost = 1.5 if has_frontal_face else 1.0
    return area * sharpness * frontal_boost


@dataclass
class CharacterObservation:
    """Single detected character appearance collected across a manga volume for global clustering."""

    obs_id: int
    page_idx: int
    panel_idx: int
    magi_local_label: int
    v_magi: np.ndarray
    v_dino_body: np.ndarray
    v_dino_head: np.ndarray
    v_face: Optional[np.ndarray] = None
    has_face: bool = False
    quality_score: float = 0.0
    speaker_linked_prev_panel: bool = False
    default_hsv_palette: Optional[Dict[str, List[int]]] = None
    garment_desc: str = ""
    is_official_color: bool = False
    observed_color_desc: str = ""
    observed_swatches: Dict[str, List[int]] = field(default_factory=dict)
    ref_crop_rgb: Optional[np.ndarray] = None


def mean_center_normalize(vectors: np.ndarray) -> np.ndarray:
    """ABTT anisotropy removal: subtract volume-wide mean vector and L2-renormalize each row."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    # Only average non-zero rows so missing embeddings don't skew the mean
    row_norms = np.linalg.norm(arr, axis=1)
    valid = row_norms > 1e-8
    if int(np.count_nonzero(valid)) < 2:
        out = arr.copy()
        out[valid] /= row_norms[valid, None]
        return out
    mu = arr[valid].mean(axis=0, keepdims=True)
    centered = arr.copy()
    centered[valid] = arr[valid] - mu
    c_norms = np.linalg.norm(centered[valid], axis=1, keepdims=True)
    centered[valid] = np.where(c_norms > 1e-8, centered[valid] / np.maximum(c_norms, 1e-8), 0.0)
    return centered


def compute_anchor_quality_score(
    crop_gray: np.ndarray,
    char_mask: np.ndarray,
    has_frontal_face: bool = False,
    is_solo: bool = False,
) -> float:
    """Balanced anchor-selection score preventing noisy screentones from outranking clean solo portraits."""
    gray = crop_gray.mean(axis=-1).astype(np.float32) if crop_gray.ndim == 3 else crop_gray.astype(np.float32)
    area = float(np.sum(char_mask > 0))
    if area <= 0.0 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = max(0.0, float(np.var(lap)))
    sharp_term = min(math.sqrt(sharpness), 80.0)
    frontal_boost = 1.5 if has_frontal_face else 1.0
    solo_boost = 1.35 if is_solo else 1.0
    return float(math.sqrt(area) * max(sharp_term, 1.0) * frontal_boost * solo_boost)


def is_official_color_page(rgb_page: np.ndarray, min_mean_saturation: float = 0.18) -> bool:
    """Detect official color pages (*kantō-karā*) in the first 5 pages via mean HSV saturation ($\\bar{S} > 0.18$)."""
    if rgb_page.ndim != 3 or rgb_page.shape[2] < 3:
        return False
    rgb = rgb_page[..., :3].astype(np.float32) / 255.0
    c_max = np.max(rgb, axis=-1)
    c_min = np.min(rgb, axis=-1)
    delta = c_max - c_min
    sat = np.where(c_max > 1e-5, delta / np.maximum(c_max, 1e-5), 0.0)
    return float(np.mean(sat)) > min_mean_saturation


class CharacterMemoryBank:
    """Volume-wide character Re-ID registry compatible with Qdrant (`manga_volume_characters`).

    TODO(agent): Connect `qdrant_client.QdrantClient(path=...)` HNSW collection (`m=16, ef_construct=200`)
    for persistent multi-volume retrieval; `DINOv3Extractor` and `InsightFaceExtractor` are wired below.
    """

    def __init__(
        self,
        ema_alpha: float = 0.10,
        ema_min_score: float = 0.85,
        face_threshold: float = 0.74,
        no_face_threshold: float = 0.68,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.ema_min_score = ema_min_score
        self.face_threshold = face_threshold
        self.no_face_threshold = no_face_threshold
        self.clusters: Dict[str, CharacterClusterRecord] = {}

    def match_or_register(
        self,
        v_magi: np.ndarray,
        v_dino: np.ndarray,
        v_face: Optional[np.ndarray],
        has_face: bool = True,
        is_chibi_or_speaker_linked: bool = False,
        page_number: int = 1,
        default_hsv_palette: Optional[Dict[str, List[int]]] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> Tuple[CharacterPaletteSchema, bool, float]:
        """Query existing character clusters; update via EMA on high-confidence hit or spawn a new cluster.

        Returns:
            `(palette_schema, is_hit, best_score)`
        """
        best_id: Optional[str] = None
        best_score: float = -1.0
        best_thresh: float = self.no_face_threshold

        for cid, rec in self.clusters.items():
            if exclude_ids and cid in exclude_ids:
                continue
            use_face = bool(has_face and rec.has_face_anchor and not is_chibi_or_speaker_linked)
            score, _ = compute_reid_fusion_score(
                v_magi=v_magi,
                v_dino=v_dino,
                v_face=v_face,
                mu_magi=np.asarray(rec.magi_centroid, dtype=np.float32),
                mu_dino=np.asarray(rec.dino_centroid, dtype=np.float32),
                mu_face=np.asarray(rec.face_centroid, dtype=np.float32) if rec.has_face_anchor else None,
                has_face=has_face and rec.has_face_anchor,
                is_chibi_or_speaker_linked=is_chibi_or_speaker_linked,
            )
            cur_thresh = (
                0.52
                if is_chibi_or_speaker_linked
                else (self.face_threshold if use_face else self.no_face_threshold)
            )
            if score > best_score:
                best_score = score
                best_id = cid
                best_thresh = cur_thresh

        if best_id is not None and best_score >= best_thresh:
            rec = self.clusters[best_id]
            rec.payload.appearance_count += 1
            if not rec.has_face_anchor and has_face and v_face is not None:
                rec.face_centroid = _unit_norm(v_face).tolist()
                rec.has_face_anchor = True
            if best_score >= self.ema_min_score:
                rec.magi_centroid = update_ema_centroid(
                    np.asarray(rec.magi_centroid), v_magi, self.ema_alpha
                ).tolist()
                rec.dino_centroid = update_ema_centroid(
                    np.asarray(rec.dino_centroid), v_dino, self.ema_alpha
                ).tolist()
                if has_face and v_face is not None and not is_chibi_or_speaker_linked:
                    rec.face_centroid = update_ema_centroid(
                        np.asarray(rec.face_centroid), v_face, self.ema_alpha
                    ).tolist()
            return rec.payload, True, best_score

        # Miss: create new canonical character entry
        new_idx = len(self.clusters) + 1
        cid = f"char_{new_idx:03d}"
        schema = CharacterPaletteSchema(
            character_id=cid,
            canonical_ref_image_path=f"/cache/volume_01/refs/{cid}_sheet.png",
            ip_adapter_embedding_path=f"/cache/volume_01/embeds/{cid}_ip.pt",
            point_guidance_keypoints=[(128, 64, "#1B263B"), (128, 220, "#E63946")],
            hsv_palette=default_hsv_palette
            or {
                "hair": [215, 68, 28],
                "skin": [24, 22, 96],
                "eyes": [190, 75, 80],
                "primary_outfit": [355, 82, 70],
            },
            first_seen_page=page_number,
            appearance_count=1,
            initialized=True,
        )
        face_vec = (
            _unit_norm(v_face).tolist()
            if (has_face and v_face is not None)
            else np.zeros(512, dtype=np.float32).tolist()
        )
        self.clusters[cid] = CharacterClusterRecord(
            payload=schema,
            magi_centroid=_unit_norm(v_magi).tolist(),
            dino_centroid=_unit_norm(v_dino).tolist(),
            face_centroid=face_vec,
            has_face_anchor=bool(has_face and v_face is not None),
        )
        return schema, False, max(0.0, best_score)

    def consolidate_minor_clusters(
        self,
        min_major_appearances: int = 3,
        merge_threshold: float = 0.74,
    ) -> Dict[str, str]:
        """Merge low-count profile/action fragments into major recurring character clusters."""
        majors = [
            cid for cid, rec in self.clusters.items() if rec.payload.appearance_count >= min_major_appearances
        ]
        if not majors:
            return {}
        minors = [
            cid for cid, rec in self.clusters.items() if rec.payload.appearance_count < min_major_appearances
        ]
        merge_map: Dict[str, str] = {}
        for m_cid in minors:
            m_rec = self.clusters[m_cid]
            best_target: Optional[str] = None
            best_sim = -1.0
            m_magi = np.asarray(m_rec.magi_centroid, dtype=np.float32)
            m_dino = np.asarray(m_rec.dino_centroid, dtype=np.float32)
            for maj_cid in majors:
                maj_rec = self.clusters[maj_cid]
                s, _ = compute_reid_fusion_score(
                    v_magi=m_magi,
                    v_dino=m_dino,
                    v_face=np.asarray(m_rec.face_centroid, dtype=np.float32) if m_rec.has_face_anchor else None,
                    mu_magi=np.asarray(maj_rec.magi_centroid, dtype=np.float32),
                    mu_dino=np.asarray(maj_rec.dino_centroid, dtype=np.float32),
                    mu_face=np.asarray(maj_rec.face_centroid, dtype=np.float32) if maj_rec.has_face_anchor else None,
                    has_face=bool(m_rec.has_face_anchor and maj_rec.has_face_anchor),
                )
                if s > best_sim:
                    best_sim = s
                    best_target = maj_cid
            if best_target is not None and best_sim >= merge_threshold:
                merge_map[m_cid] = best_target
                self.clusters[best_target].payload.appearance_count += m_rec.payload.appearance_count
                self.clusters[best_target].payload.first_seen_page = min(
                    self.clusters[best_target].payload.first_seen_page, m_rec.payload.first_seen_page
                )
                del self.clusters[m_cid]
        return merge_map

    def cluster_volume_observations(
        self,
        observations: List[CharacterObservation],
        merge_threshold: float = 0.46,
        min_pair_floor: float = 0.22,
    ) -> Dict[int, str]:
        """Global volume-wide ABTT mean-centered constrained agglomerative clustering.

        Solves the B&W-manga anisotropy collapse (2-3 mega-clusters instead of 20-30 characters) by:
        1. Subtracting volume-wide mean vectors from Magi, DINOv3 body, and DINOv3 head descriptors.
        2. Enforcing hard cannot-link constraints for co-occurring characters in the same panel or with
           distinct Magi local labels on the same page.
        3. Using average-linkage merging with a complete-linkage floor (`min_pair_floor`) to prevent chaining.
        """
        n = len(observations)
        if n == 0:
            return {}

        magi_raw = np.stack([np.asarray(o.v_magi, dtype=np.float32).reshape(-1) for o in observations], axis=0)
        body_raw = np.stack([np.asarray(o.v_dino_body, dtype=np.float32).reshape(-1) for o in observations], axis=0)
        head_raw = np.stack([np.asarray(o.v_dino_head, dtype=np.float32).reshape(-1) for o in observations], axis=0)

        if n >= 6:
            magi_c = mean_center_normalize(magi_raw)
            body_c = mean_center_normalize(body_raw)
            head_c = mean_center_normalize(head_raw)
        else:
            magi_c = np.stack([_unit_norm(v) for v in magi_raw], axis=0)
            body_c = np.stack([_unit_norm(v) for v in body_raw], axis=0)
            head_c = np.stack([_unit_norm(v) for v in head_raw], axis=0)

        face_dim = 512
        face_c = np.zeros((n, face_dim), dtype=np.float32)
        has_face_arr = np.zeros(n, dtype=bool)
        for i, obs in enumerate(observations):
            if obs.has_face and obs.v_face is not None:
                fv = _unit_norm(np.asarray(obs.v_face, dtype=np.float32).reshape(-1))
                if fv.size == face_dim and float(np.linalg.norm(fv)) > 1e-6:
                    face_c[i] = fv
                    has_face_arr[i] = True

        sim_magi = np.clip(magi_c @ magi_c.T, -1.0, 1.0)
        sim_body = np.clip(body_c @ body_c.T, -1.0, 1.0)
        sim_head = np.clip(head_c @ head_c.T, -1.0, 1.0)
        sim_face = np.clip(face_c @ face_c.T, -1.0, 1.0)

        both_face = has_face_arr[:, None] & has_face_arr[None, :]
        sim_no_face = 0.48 * sim_head + 0.30 * sim_body + 0.22 * sim_magi
        sim_with_face = 0.40 * sim_head + 0.25 * sim_body + 0.20 * sim_magi + 0.15 * sim_face
        sim_mat = np.where(both_face, sim_with_face, sim_no_face).astype(np.float32)

        cannot_link = np.zeros((n, n), dtype=bool)
        for i in range(n):
            oi = observations[i]
            for j in range(i + 1, n):
                oj = observations[j]
                if oi.page_idx == oj.page_idx and oi.panel_idx == oj.panel_idx:
                    cannot_link[i, j] = True
                    cannot_link[j, i] = True
                    continue
                if (
                    oi.page_idx == oj.page_idx
                    and oi.magi_local_label >= 0
                    and oj.magi_local_label >= 0
                ):
                    if oi.magi_local_label != oj.magi_local_label:
                        cannot_link[i, j] = True
                        cannot_link[j, i] = True
                    else:
                        boosted = min(1.0, float(sim_mat[i, j]) + 0.18)
                        sim_mat[i, j] = boosted
                        sim_mat[j, i] = boosted
                elif (
                    oi.page_idx == oj.page_idx
                    and abs(oi.panel_idx - oj.panel_idx) <= 1
                    and (oi.speaker_linked_prev_panel or oj.speaker_linked_prev_panel)
                ):
                    boosted = min(1.0, float(sim_mat[i, j]) + 0.08)
                    sim_mat[i, j] = boosted
                    sim_mat[j, i] = boosted

        # Constrained average-linkage clustering with complete-linkage floor (vectorized)
        clusters: List[List[int]] = [[i] for i in range(n)]
        cl_sum = sim_mat.astype(np.float64, copy=True)
        cl_min = sim_mat.astype(np.float64, copy=True)
        cl_can = cannot_link.copy()
        sizes = np.ones(n, dtype=np.int64)
        active_arr = np.ones(n, dtype=bool)
        triu_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        floor_val = float(min_pair_floor)
        thresh_val = float(merge_threshold) - 1e-9

        while True:
            avg_mat = cl_sum / np.outer(sizes, sizes)
            valid = (
                triu_mask
                & active_arr[:, None]
                & active_arr[None, :]
                & (~cl_can)
                & (cl_min >= floor_val)
                & (avg_mat >= thresh_val)
            )
            if not np.any(valid):
                break
            flat_idx = int(np.argmax(np.where(valid, avg_mat, -np.inf)))
            a, b = divmod(flat_idx, n)
            cl_sum[a, :] += cl_sum[b, :]
            cl_sum[:, a] = cl_sum[a, :]
            cl_min[a, :] = np.minimum(cl_min[a, :], cl_min[b, :])
            cl_min[:, a] = cl_min[a, :]
            cl_can[a, :] |= cl_can[b, :]
            cl_can[:, a] = cl_can[a, :]
            sizes[a] += sizes[b]
            active_arr[b] = False
            clusters[a].extend(clusters[b])

        active = active_arr.tolist()

        final_groups = [clusters[i] for i in range(len(clusters)) if active[i]]
        final_groups.sort(
            key=lambda members: (
                -len(members),
                min(observations[idx].page_idx for idx in members),
                min(observations[idx].obs_id for idx in members),
            )
        )

        self.clusters.clear()
        obs_to_cid: Dict[int, str] = {}
        for rank, members in enumerate(final_groups, start=1):
            cid = f"char_{rank:03d}"
            magi_cent = _unit_norm(magi_raw[members].mean(axis=0))
            dino_cent = _unit_norm(body_raw[members].mean(axis=0))
            face_members = [idx for idx in members if has_face_arr[idx]]
            if face_members:
                face_cent = _unit_norm(face_c[face_members].mean(axis=0))
                has_face_anchor = True
            else:
                face_cent = np.zeros(face_dim, dtype=np.float32)
                has_face_anchor = False

            best_obs = max(members, key=lambda idx: (observations[idx].is_official_color, observations[idx].quality_score))
            rep = observations[best_obs]
            first_page = min(observations[idx].page_idx for idx in members) + 1
            default_pal = rep.default_hsv_palette or {
                "hair": [215, 68, 28],
                "skin": [24, 22, 96],
                "eyes": [190, 75, 80],
                "primary_outfit": [208, 48, 46],
            }
            if rep.observed_swatches:
                default_pal = dict(default_pal)
                default_pal.update(rep.observed_swatches)

            schema = CharacterPaletteSchema(
                character_id=cid,
                canonical_ref_image_path=f"/cache/volume_01/refs/{cid}_sheet.png",
                ip_adapter_embedding_path=f"/cache/volume_01/embeds/{cid}_ip.pt",
                point_guidance_keypoints=[(128, 64, "#1B263B"), (128, 220, "#3A506B")],
                hsv_palette=default_pal,
                first_seen_page=first_page,
                appearance_count=len(members),
                initialized=True,
            )
            self.clusters[cid] = CharacterClusterRecord(
                payload=schema,
                magi_centroid=magi_cent.tolist(),
                dino_centroid=dino_cent.tolist(),
                face_centroid=face_cent.tolist(),
                has_face_anchor=has_face_anchor,
            )
            for idx in members:
                obs_to_cid[observations[idx].obs_id] = cid
        return obs_to_cid

    def save_to_qdrant(self, qdrant_dir: Path, collection_name: str = "manga_volume_characters") -> bool:
        """Persist character vectors into local disk Qdrant HNSW (`m=16, ef_construct=200`) when installed."""
        try:
            from qdrant_client import QdrantClient, models  # type: ignore
        except ImportError:
            return False

        if not self.clusters:
            return False
        q_path = Path(qdrant_dir)
        q_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(q_path))
        try:
            client.recreate_collection(
                collection_name=collection_name,
                vectors_config={
                    "magi_reid": models.VectorParams(
                        size=256,
                        distance=models.Distance.COSINE,
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                    ),
                    "dinov3_body": models.VectorParams(
                        size=768,
                        distance=models.Distance.COSINE,
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                    ),
                    "face_id": models.VectorParams(
                        size=512,
                        distance=models.Distance.COSINE,
                        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
                    ),
                },
            )
            points = []
            for idx, (cid, rec) in enumerate(sorted(self.clusters.items()), start=1):
                points.append(
                    models.PointStruct(
                        id=idx,
                        vector={
                            "magi_reid": list(rec.magi_centroid[:256]),
                            "dinov3_body": list(rec.dino_centroid[:768]),
                            "face_id": list(rec.face_centroid[:512]),
                        },
                        payload={**rec.payload.model_dump(), "has_face_anchor": rec.has_face_anchor},
                    )
                )
            client.upsert(collection_name=collection_name, points=points)
            return True
        finally:
            client.close()

    @classmethod
    def load_from_qdrant(
        cls, qdrant_dir: Path, collection_name: str = "manga_volume_characters"
    ) -> Optional["CharacterMemoryBank"]:
        """Load `CharacterMemoryBank` from a local disk Qdrant HNSW store when installed."""
        try:
            from qdrant_client import QdrantClient  # type: ignore
        except ImportError:
            return None

        q_path = Path(qdrant_dir)
        if not q_path.exists():
            return None
        client = QdrantClient(path=str(q_path))
        try:
            if not client.collection_exists(collection_name):
                return None
            pts, _ = client.scroll(collection_name=collection_name, limit=10000, with_payload=True, with_vectors=True)
            bank = cls()
            for pt in pts:
                payload = dict(pt.payload or {})
                has_face_anchor = bool(payload.pop("has_face_anchor", False))
                schema = CharacterPaletteSchema.model_validate(payload)
                vecs = pt.vector if isinstance(pt.vector, dict) else {}
                bank.clusters[schema.character_id] = CharacterClusterRecord(
                    payload=schema,
                    magi_centroid=list(vecs.get("magi_reid", [0.0] * 256)),
                    dino_centroid=list(vecs.get("dinov3_body", [0.0] * 768)),
                    face_centroid=list(vecs.get("face_id", [0.0] * 512)),
                    has_face_anchor=has_face_anchor,
                )
            return bank
        finally:
            client.close()

    def save_to_disk(self, store_path: Path) -> Path:
        """Persist cluster centroids and Pydantic character palette schemas to JSON."""
        store_path = Path(store_path)
        store_path.parent.mkdir(parents=True, exist_ok=True)
        serial = {
            "ema_alpha": self.ema_alpha,
            "ema_min_score": self.ema_min_score,
            "clusters": {cid: rec.model_dump() for cid, rec in self.clusters.items()},
        }
        store_path.write_text(json.dumps(serial, indent=2), encoding="utf-8")
        return store_path

    @classmethod
    def load_from_disk(cls, store_path: Path) -> "CharacterMemoryBank":
        """Restore `CharacterMemoryBank` state from disk JSON."""
        data = json.loads(Path(store_path).read_text(encoding="utf-8"))
        bank = cls(
            ema_alpha=float(data.get("ema_alpha", 0.10)),
            ema_min_score=float(data.get("ema_min_score", 0.85)),
        )
        for cid, rec_dict in data.get("clusters", {}).items():
            bank.clusters[cid] = CharacterClusterRecord.model_validate(rec_dict)
        return bank


class DINOv3Extractor:
    """768-d appearance & background descriptor using `D:\\models\\mangairo\\dinov3-vits16-onnx\\onnx\\model.onnx`."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(self, model_dir: Path | str | None = None, use_cuda: bool = False) -> None:
        paths = resolve_model_paths(model_dir)
        self.onnx_path = Path(paths.dinov3_onnx_path)
        self.use_cuda = use_cuda
        self._session: Any = None

    def _get_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(8, max(4, os.cpu_count() or 4))
            avail = ort.get_available_providers()
            if self.use_cuda and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        return self._session

    def unload(self) -> None:
        """Release ONNX session."""
        self._session = None
        gc.collect()

    def _preprocess_one(self, image_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        arr = np.asarray(image_rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = arr[..., :3].copy()

        if mask is not None and mask.shape[:2] == arr.shape[:2]:
            bg = mask <= 0
            if np.any(~bg):
                arr[bg] = 128

        pil_img = Image.fromarray(arr).resize((224, 224), resample=Image.Resampling.BICUBIC)
        x = np.asarray(pil_img, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]  # [1, 3, 224, 224]
        return ((x - self.IMAGENET_MEAN) / self.IMAGENET_STD).astype(np.float32)

    def extract_batch(
        self,
        images_rgb: List[np.ndarray],
        masks: Optional[List[Optional[np.ndarray]]] = None,
        batch_size: int = 8,
    ) -> List[np.ndarray]:
        """Extract batched $L_2$-normalized 768-d embeddings with safe single-item fallback."""
        if not images_rgb:
            return []
        sess = self._get_session()
        eff_bs = max(1, int(batch_size))
        results: List[np.ndarray] = []

        for start in range(0, len(images_rgb), eff_bs):
            end = min(len(images_rgb), start + eff_bs)
            sub_imgs = images_rgb[start:end]
            sub_masks = masks[start:end] if masks is not None else [None] * len(sub_imgs)
            batch_x = np.concatenate(
                [self._preprocess_one(im, mk) for im, mk in zip(sub_imgs, sub_masks)], axis=0
            )
            try:
                last_hidden, pooler = sess.run(None, {"pixel_values": batch_x})
                patch_mean = last_hidden[:, 5:, :].mean(axis=1)
                for i in range(batch_x.shape[0]):
                    vec = np.concatenate([pooler[i], patch_mean[i]], axis=0).astype(np.float32)
                    results.append(_unit_norm(vec))
            except Exception:
                # Fallback if ONNX export enforces static batch_size=1
                for i in range(batch_x.shape[0]):
                    last_hidden, pooler = sess.run(None, {"pixel_values": batch_x[i : i + 1]})
                    patch_mean = last_hidden[:, 5:, :].mean(axis=1)
                    vec = np.concatenate([pooler[0], patch_mean[0]], axis=0).astype(np.float32)
                    results.append(_unit_norm(vec))
        return results

    def extract(
        self, image_rgb: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Extract $L_2$-normalized 768-d embedding (`[pooler_384 || patch_mean_384]`)."""
        return self.extract_batch([image_rgb], [mask], batch_size=1)[0]

    def extract_head_and_body(
        self, char_crop_rgb: np.ndarray, char_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract dual `(v_dino_body, v_dino_head)` focusing upper 45% for hair/face Re-ID."""
        arr = np.asarray(char_crop_rgb, dtype=np.uint8)
        h = arr.shape[0]
        head_h = max(12, int(round(h * 0.45)))
        head_crop = arr[:head_h]
        head_mask = char_mask[:head_h] if (char_mask is not None and char_mask.shape[0] >= head_h) else None
        vecs = self.extract_batch([arr, head_crop], [char_mask, head_mask], batch_size=2)
        return vecs[0], vecs[1]


# Standard 5-point ArcFace 112x112 destination alignment template
_ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.40) -> List[int]:
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class InsightFaceExtractor:
    """512-d face biometric descriptor via `buffalo_s` SCRFD + 5-point aligned MobileFaceNet ONNX."""

    def __init__(self, model_dir: Path | str | None = None, use_cuda: bool = False) -> None:
        paths = resolve_model_paths(model_dir)
        self.buffalo_dir = Path(paths.insightface_buffalo_s_dir)
        self.det_path = self.buffalo_dir / "det_500m.onnx"
        self.rec_path = self.buffalo_dir / "w600k_mbf.onnx"
        self.use_cuda = use_cuda
        self._det_session: Any = None
        self._rec_session: Any = None

    def _providers(self) -> List[str]:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        if self.use_cuda and "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _get_rec_session(self) -> Any:
        if self._rec_session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(8, max(4, os.cpu_count() or 4))
            self._rec_session = ort.InferenceSession(
                str(self.rec_path), sess_options=opts, providers=self._providers()
            )
        return self._rec_session

    def _get_det_session(self) -> Any:
        if self._det_session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(8, max(4, os.cpu_count() or 4))
            self._det_session = ort.InferenceSession(
                str(self.det_path), sess_options=opts, providers=self._providers()
            )
        return self._det_session

    def unload(self) -> None:
        """Release SCRFD & MobileFaceNet ONNX sessions."""
        self._det_session = None
        self._rec_session = None
        gc.collect()

    def detect_faces_on_page(
        self,
        page_rgb: np.ndarray,
        score_thresh: float = 0.40,
        nms_thresh: float = 0.40,
    ) -> List[Tuple[Tuple[int, int, int, int], float, np.ndarray]]:
        """Run SCRFD `det_500m.onnx` once per page, returning `(bbox, score, 5x2_landmarks)`."""
        arr = np.asarray(page_rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = arr[..., :3]
        orig_h, orig_w = arr.shape[:2]
        input_size = 640
        scale = min(input_size / float(max(orig_w, 1)), input_size / float(max(orig_h, 1)))
        nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
        resized = np.asarray(
            Image.fromarray(arr).resize((nw, nh), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        canvas = np.zeros((input_size, input_size, 3), dtype=np.float32)
        canvas[:nh, :nw] = resized
        x = (canvas - 127.5) / 128.0
        x = x[..., ::-1]  # RGB -> BGR
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)

        sess = self._get_det_session()
        in_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {in_name: x})
        if len(outputs) < 6:
            return []

        fmc = 3
        strides = [8, 16, 32]
        num_anchors = 2
        has_kps = len(outputs) >= 9

        scores_all: List[np.ndarray] = []
        boxes_all: List[np.ndarray] = []
        kps_all: List[np.ndarray] = []

        for idx, stride in enumerate(strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * float(stride)
            kps_preds = outputs[idx + 2 * fmc].reshape(-1, 10) * float(stride) if has_kps else None

            feat_h = input_size // stride
            feat_w = input_size // stride
            if scores.size != feat_h * feat_w * num_anchors:
                continue

            yy, xx = np.mgrid[:feat_h, :feat_w]
            centers = np.stack([xx, yy], axis=-1).reshape(-1, 2).astype(np.float32) * float(stride)
            centers = np.repeat(centers, num_anchors, axis=0)

            keep_idx = np.where(scores >= score_thresh)[0]
            if keep_idx.size == 0:
                continue

            c_sel = centers[keep_idx]
            b_sel = bbox_preds[keep_idx]
            x1 = (c_sel[:, 0] - b_sel[:, 0]) / scale
            y1 = (c_sel[:, 1] - b_sel[:, 1]) / scale
            x2 = (c_sel[:, 0] + b_sel[:, 2]) / scale
            y2 = (c_sel[:, 1] + b_sel[:, 3]) / scale
            boxes_all.append(np.stack([x1, y1, x2, y2], axis=-1))
            scores_all.append(scores[keep_idx])

            if kps_preds is not None:
                kp_sel = kps_preds[keep_idx].reshape(-1, 5, 2)
                kp_abs = (c_sel[:, None, :] + kp_sel) / scale
                kps_all.append(kp_abs)
            else:
                cx_box = 0.5 * (x1 + x2)
                cy_box = 0.5 * (y1 + y2)
                bw_box = x2 - x1
                bh_box = y2 - y1
                synth_kp = np.stack(
                    [
                        np.stack([cx_box - 0.18 * bw_box, cy_box - 0.12 * bh_box], axis=-1),
                        np.stack([cx_box + 0.18 * bw_box, cy_box - 0.12 * bh_box], axis=-1),
                        np.stack([cx_box, cy_box + 0.05 * bh_box], axis=-1),
                        np.stack([cx_box - 0.15 * bw_box, cy_box + 0.22 * bh_box], axis=-1),
                        np.stack([cx_box + 0.15 * bw_box, cy_box + 0.22 * bh_box], axis=-1),
                    ],
                    axis=1,
                )
                kps_all.append(synth_kp)

        if not boxes_all:
            return []
        boxes_cat = np.concatenate(boxes_all, axis=0)
        scores_cat = np.concatenate(scores_all, axis=0)
        kps_cat = np.concatenate(kps_all, axis=0)
        keep = _nms_boxes(boxes_cat, scores_cat, iou_thresh=nms_thresh)

        results: List[Tuple[Tuple[int, int, int, int], float, np.ndarray]] = []
        for k_i in keep:
            bx1 = max(0, min(orig_w - 1, int(round(boxes_cat[k_i, 0]))))
            by1 = max(0, min(orig_h - 1, int(round(boxes_cat[k_i, 1]))))
            bx2 = max(bx1 + 1, min(orig_w, int(round(boxes_cat[k_i, 2]))))
            by2 = max(by1 + 1, min(orig_h, int(round(boxes_cat[k_i, 3]))))
            results.append(((bx1, by1, bx2, by2), float(scores_cat[k_i]), kps_cat[k_i].astype(np.float32)))
        return results

    @staticmethod
    def _align_face_112(page_rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Align a detected face crop onto the canonical 112x112 ArcFace similarity template."""
        import cv2  # type: ignore

        src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
        m, _ = cv2.estimateAffinePartial2D(src, _ARCFACE_DST_112, method=cv2.LMEDS)
        if m is None:
            return cv2.resize(page_rgb, (112, 112), interpolation=cv2.INTER_CUBIC)
        return cv2.warpAffine(page_rgb, m, (112, 112), borderValue=(128, 128, 128))

    def _embed_aligned_112(self, face_112_rgb: np.ndarray) -> np.ndarray:
        x = (face_112_rgb.astype(np.float32) - 127.5) / 127.5
        x = x[..., ::-1]  # BGR
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
        sess = self._get_rec_session()
        in_name = sess.get_inputs()[0].name
        emb = sess.run(None, {in_name: x})[0][0]
        return _unit_norm(emb)

    def extract_for_character_box(
        self,
        page_rgb: np.ndarray,
        char_box: Any,
        page_faces: List[Tuple[Tuple[int, int, int, int], float, np.ndarray]],
        min_score: float = 0.40,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Match the best SCRFD face inside `char_box`, 5-point align it, and extract MobileFaceNet."""
        cx1 = int(char_box.x1 if hasattr(char_box, "x1") else char_box[0])
        cy1 = int(char_box.y1 if hasattr(char_box, "y1") else char_box[1])
        cx2 = int(char_box.x2 if hasattr(char_box, "x2") else char_box[2])
        cy2 = int(char_box.y2 if hasattr(char_box, "y2") else char_box[3])

        best_face: Optional[Tuple[Tuple[int, int, int, int], float, np.ndarray]] = None
        best_rank = -1.0
        for f_box, f_score, f_kps in page_faces:
            if f_score < min_score:
                continue
            fx1, fy1, fx2, fy2 = f_box
            f_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            ix1, iy1 = max(cx1, fx1), max(cy1, fy1)
            ix2, iy2 = min(cx2, fx2), min(cy2, fy2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            overlap_frac = float((ix2 - ix1) * (iy2 - iy1)) / float(f_area)
            if overlap_frac < 0.45:
                continue
            rank = overlap_frac * f_score
            if rank > best_rank:
                best_rank = rank
                best_face = (f_box, f_score, f_kps)

        if best_face is None:
            return None, False

        aligned = self._align_face_112(page_rgb[..., :3], best_face[2])
        return self._embed_aligned_112(aligned), True

    def page_has_face_candidates(self, page_rgb: np.ndarray, score_thresh: float = 0.25) -> bool:
        """Fast page-level SCRFD precheck so pages without faces skip per-box 640x640 runs."""
        return len(self.detect_faces_on_page(page_rgb, score_thresh=score_thresh)) > 0

    def _has_scrf_response(self, crop_rgb: np.ndarray, score_thresh: float = 0.25) -> bool:
        """Check SCRFD `det_500m.onnx` confidence on resized 640x640 crop."""
        return len(self.detect_faces_on_page(crop_rgb, score_thresh=score_thresh)) > 0

    def extract(
        self,
        char_crop_rgb: np.ndarray,
        allow_upper_head_fallback: bool = True,
        precomputed_page_has_faces: Optional[bool] = None,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Legacy per-crop extractor kept for backward compatibility with unit tests."""
        arr = np.asarray(char_crop_rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = arr[..., :3]

        if arr.shape[0] < 16 or arr.shape[1] < 16:
            return None, False

        detected = (
            []
            if precomputed_page_has_faces is False
            else self.detect_faces_on_page(arr, score_thresh=0.25)
        )
        if detected:
            best = max(detected, key=lambda d: d[1])
            aligned = self._align_face_112(arr, best[2])
            return self._embed_aligned_112(aligned), True

        if not allow_upper_head_fallback:
            return None, False

        h, w = arr.shape[:2]
        head_crop = arr[: max(16, int(h * 0.55)), max(0, int(w * 0.15)) : min(w, int(w * 0.85))]
        if head_crop.shape[0] < 12 or head_crop.shape[1] < 12:
            head_crop = arr
        pil_face = Image.fromarray(head_crop).resize((112, 112), resample=Image.Resampling.BICUBIC)
        return self._embed_aligned_112(np.asarray(pil_face, dtype=np.uint8)), False


class AnimeFaceDetectorONNX:
    """Optional DeepGHS YOLOv8 anime-face detector (`face_detect_v1.4_s.onnx`) for manga heads."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.onnx_path = Path(paths.anime_face_onnx_path) if paths.anime_face_onnx_path is not None else None
        self.available = bool(self.onnx_path is not None and self.onnx_path.exists())
        self._session: Any = None

    def load(self) -> bool:
        if not self.available or self.onnx_path is None:
            return False
        if self._session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(8, max(4, os.cpu_count() or 4))
            self._session = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return True

    def unload(self) -> None:
        self._session = None
        gc.collect()

    def detect_faces(
        self, page_rgb: np.ndarray, conf_thresh: float = 0.35, iou_thresh: float = 0.45
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Detect anime/manga faces returning `((x1, y1, x2, y2), score)` in page coords."""
        if not self.load() or self._session is None:
            return []
        arr = page_rgb[..., :3] if page_rgb.ndim == 3 else np.stack([page_rgb] * 3, axis=-1)
        orig_h, orig_w = arr.shape[:2]
        in_size = 640
        scale = min(in_size / float(max(orig_w, 1)), in_size / float(max(orig_h, 1)))
        nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
        resized = np.asarray(Image.fromarray(arr.astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
        canvas = np.full((in_size, in_size, 3), 114.0, dtype=np.float32)
        canvas[:nh, :nw] = resized
        x = np.transpose(canvas / 255.0, (2, 0, 1))[None, ...].astype(np.float32)

        in_name = self._session.get_inputs()[0].name
        out = self._session.run(None, {in_name: x})[0]
        preds = np.squeeze(out)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [N, 5+]
        if preds.ndim != 2 or preds.shape[1] < 5:
            return []
        scores = preds[:, 4]
        keep_idx = np.where(scores >= conf_thresh)[0]
        if keep_idx.size == 0:
            return []
        sel = preds[keep_idx]
        cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
        boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1) / scale
        sel_scores = scores[keep_idx]
        nms_keep = _nms_boxes(boxes, sel_scores, iou_thresh=iou_thresh)
        results: List[Tuple[Tuple[int, int, int, int], float]] = []
        for idx in nms_keep:
            bx1 = max(0, min(orig_w - 1, int(round(boxes[idx, 0]))))
            by1 = max(0, min(orig_h - 1, int(round(boxes[idx, 1]))))
            bx2 = max(bx1 + 1, min(orig_w, int(round(boxes[idx, 2]))))
            by2 = max(by1 + 1, min(orig_h, int(round(boxes[idx, 3]))))
            results.append(((bx1, by1, bx2, by2), float(sel_scores[idx])))
        return results
