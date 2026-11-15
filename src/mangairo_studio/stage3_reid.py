"""Stage 3: Cross-Page Character Clustering, Chibi Fallback & Qdrant Reference Palette Lookup."""

from __future__ import annotations

import json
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

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.onnx_path = Path(paths.dinov3_onnx_path)
        self._session: Any = None

    def _get_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        return self._session

    def extract(
        self, image_rgb: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Extract $L_2$-normalized 768-d embedding (`[pooler_384 || patch_mean_384]`)."""
        arr = np.asarray(image_rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = arr[..., :3].copy()

        if mask is not None:
            bg = mask <= 0
            if np.any(~bg):
                arr[bg] = 128

        pil_img = Image.fromarray(arr).resize((224, 224), resample=Image.Resampling.BICUBIC)
        x = np.asarray(pil_img, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]  # [1, 3, 224, 224]
        x = (x - self.IMAGENET_MEAN) / self.IMAGENET_STD

        sess = self._get_session()
        last_hidden, pooler = sess.run(None, {"pixel_values": x.astype(np.float32)})
        # last_hidden: [1, 1 + 4 + 196, 384] -> 196 patch tokens start at index 5
        patch_mean = last_hidden[:, 5:, :].mean(axis=1)  # [1, 384]
        vec = np.concatenate([pooler[0], patch_mean[0]], axis=0).astype(np.float32)
        return _unit_norm(vec)


class InsightFaceExtractor:
    """512-d face biometric descriptor via `D:\\models\\mangairo\\insightface\\buffalo_s` ONNX models."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.buffalo_dir = Path(paths.insightface_buffalo_s_dir)
        self.det_path = self.buffalo_dir / "det_500m.onnx"
        self.rec_path = self.buffalo_dir / "w600k_mbf.onnx"
        self._det_session: Any = None
        self._rec_session: Any = None

    def _get_rec_session(self) -> Any:
        if self._rec_session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self._rec_session = ort.InferenceSession(
                str(self.rec_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return self._rec_session

    def _get_det_session(self) -> Any:
        if self._det_session is None:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self._det_session = ort.InferenceSession(
                str(self.det_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return self._det_session

    def page_has_face_candidates(self, page_rgb: np.ndarray, score_thresh: float = 0.25) -> bool:
        """Fast page-level SCRFD precheck so pages without faces skip per-box 640x640 runs."""
        return self._has_scrf_response(page_rgb, score_thresh=score_thresh)

    def _has_scrf_response(self, crop_rgb: np.ndarray, score_thresh: float = 0.25) -> bool:
        """Check SCRFD `det_500m.onnx` confidence on resized 640x640 crop."""
        sess = self._get_det_session()
        in_name = sess.get_inputs()[0].name
        pil_img = Image.fromarray(crop_rgb).resize((640, 640), resample=Image.Resampling.BILINEAR)
        x = (np.asarray(pil_img, dtype=np.float32) - 127.5) / 128.0
        # Convert RGB -> BGR order expected by InsightFace ONNX models
        x = x[..., ::-1]
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
        outputs = sess.run(None, {in_name: x})
        # First 3 tensors are classification scores at strides 8, 16, 32
        max_score = max(float(np.max(out)) for out in outputs[:3] if out.size > 0)
        return max_score >= score_thresh

    def extract(
        self,
        char_crop_rgb: np.ndarray,
        allow_upper_head_fallback: bool = True,
        precomputed_page_has_faces: Optional[bool] = None,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Extract 512-d normalized MobileFaceNet embedding from character/head crop.

        Returns `(embedding, has_detected_face)` where `has_detected_face` strictly reflects
        whether SCRFD detected a real face (never masked by `allow_upper_head_fallback`).
        """
        arr = np.asarray(char_crop_rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = arr[..., :3]

        if arr.shape[0] < 16 or arr.shape[1] < 16:
            return None, False

        if precomputed_page_has_faces is False:
            has_face = False
        else:
            has_face = self._has_scrf_response(arr)
        if not has_face and not allow_upper_head_fallback:
            return None, False

        # Focus upper-half head region when full body crop is supplied
        h, w = arr.shape[:2]
        head_crop = arr[: max(16, int(h * 0.55)), max(0, int(w * 0.15)) : min(w, int(w * 0.85))]
        if head_crop.shape[0] < 12 or head_crop.shape[1] < 12:
            head_crop = arr

        pil_face = Image.fromarray(head_crop).resize((112, 112), resample=Image.Resampling.BICUBIC)
        x = (np.asarray(pil_face, dtype=np.float32) - 127.5) / 127.5
        x = x[..., ::-1]  # BGR
        x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)

        sess = self._get_rec_session()
        in_name = sess.get_inputs()[0].name
        emb = sess.run(None, {in_name: x})[0][0]
        return _unit_norm(emb), bool(has_face)
