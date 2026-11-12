"""Stage 3: Cross-Page Character Clustering, Chibi Fallback & Qdrant Reference Palette Lookup."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field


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

    score = 0.55 * sim_magi + 0.30 * sim_dino + (0.15 * sim_face if use_face else 0.0)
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
    and `DINOv2` + `InsightFace` extractors when running with `--extra gpu`.
    """

    def __init__(self, ema_alpha: float = 0.10, ema_min_score: float = 0.85) -> None:
        self.ema_alpha = ema_alpha
        self.ema_min_score = ema_min_score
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
    ) -> Tuple[CharacterPaletteSchema, bool, float]:
        """Query existing character clusters; update via EMA on high-confidence hit or spawn a new cluster.

        Returns:
            `(palette_schema, is_hit, best_score)`
        """
        best_id: Optional[str] = None
        best_score: float = -1.0
        active_threshold: float = 0.52 if is_chibi_or_speaker_linked else 0.78

        for cid, rec in self.clusters.items():
            score, thresh = compute_reid_fusion_score(
                v_magi=v_magi,
                v_dino=v_dino,
                v_face=v_face,
                mu_magi=np.asarray(rec.magi_centroid, dtype=np.float32),
                mu_dino=np.asarray(rec.dino_centroid, dtype=np.float32),
                mu_face=np.asarray(rec.face_centroid, dtype=np.float32) if rec.has_face_anchor else None,
                has_face=has_face and rec.has_face_anchor,
                is_chibi_or_speaker_linked=is_chibi_or_speaker_linked,
            )
            active_threshold = thresh
            if score > best_score:
                best_score = score
                best_id = cid

        if best_id is not None and best_score >= active_threshold:
            rec = self.clusters[best_id]
            rec.payload.appearance_count += 1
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
