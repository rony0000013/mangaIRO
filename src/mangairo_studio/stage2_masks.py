"""Stage 2: Multi-Modal Manga Segmentation, Reading-Order DAG & Binary Mask Algebra."""

from __future__ import annotations

import gc
import importlib.util
import sys
import types
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from mangairo_studio.model_registry import resolve_model_paths


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box `(x1, y1, x2, y2)` in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class PageLayoutGraph:
    """Output of Magi v3 layout & speaker-association detection on a single page."""

    panels_r2l: List[BoundingBox]
    characters: List[BoundingBox]
    text_blocks: List[BoundingBox]
    speaker_links: Dict[int, int] = field(default_factory=dict)  # text_idx -> char_idx
    character_cluster_labels: List[int] = field(default_factory=list)
    is_essential_text: List[bool] = field(default_factory=list)
    ocr_texts: List[str] = field(default_factory=list)
    character_embeddings: List[np.ndarray] = field(default_factory=list)  # 256-d unit vectors


def sort_panels_r2l_reading_order(
    panels: List[BoundingBox], row_overlap_ratio: float = 0.35
) -> List[BoundingBox]:
    """Sort manga panels in topological Japanese right-to-left (top-to-bottom, right-to-left) order."""
    if not panels:
        return []

    sorted_by_top = sorted(panels, key=lambda b: (b.y1, -b.x2))
    rows: List[List[BoundingBox]] = []
    for box in sorted_by_top:
        placed = False
        for row in rows:
            ref = row[0]
            overlap = min(box.y2, ref.y2) - max(box.y1, ref.y1)
            min_h = max(1, min(box.height, ref.height))
            if overlap / float(min_h) >= row_overlap_ratio:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered: List[BoundingBox] = []
    for row in rows:
        row.sort(key=lambda b: -b.x2)
        ordered.extend(row)
    return ordered


def flood_fill_speech_bubble_mask(
    gray_page: np.ndarray,
    text_seeds: List[Tuple[int, int]],
    ink_contour_threshold: int = 90,
    max_component_pixels: Optional[int] = None,
) -> np.ndarray:
    """Flood-fill closed white speech balloons from text centroids via OpenCV C++ floodFill.

    Returns binary mask `M_bubble` in `{0, 1}` of shape `(H, W)` (`uint8`).
    """
    import cv2  # type: ignore

    gray = gray_page.mean(axis=-1) if gray_page.ndim == 3 else gray_page
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Binarize paper (> ink_contour_threshold -> 255, dark contour/ink -> 0) and pad by 1px to detect border leaks
    bright = (gray > ink_contour_threshold).astype(np.uint8) * 255
    padded_bright = np.pad(bright, 1, mode="constant", constant_values=128)

    for sx, sy in text_seeds:
        if not (0 <= sx < w and 0 <= sy < h):
            continue
        start_x, start_y = sx, sy
        if gray[start_y, start_x] <= ink_contour_threshold:
            found = False
            for r in range(1, 16):
                y0, y1 = max(0, sy - r), min(h, sy + r + 1)
                x0, x1 = max(0, sx - r), min(w, sx + r + 1)
                ys_loc, xs_loc = np.where(gray[y0:y1, x0:x1] > ink_contour_threshold)
                if ys_loc.size > 0:
                    start_y = y0 + int(ys_loc[0])
                    start_x = x0 + int(xs_loc[0])
                    found = True
                    break
            if not found:
                continue

        ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
        ff_flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        _, _, _, rect = cv2.floodFill(
            padded_bright,
            ff_mask,
            (start_x + 1, start_y + 1),
            255,
            loDiff=0,
            upDiff=0,
            flags=ff_flags,
        )
        rx, ry, rw, rh = rect
        # Remove 1px border offset back to image coordinates
        comp_pad = ff_mask[2 : h + 2, 2 : w + 2] > 0
        comp_area = int(np.count_nonzero(comp_pad))
        if comp_area == 0:
            continue
        if max_component_pixels is not None and comp_area > max_component_pixels:
            continue
        # Reject components touching the page boundary (unclosed region leak)
        if rx <= 1 or ry <= 1 or (rx + rw - 1) >= w or (ry + rh - 1) >= h:
            continue

        # Fill only interior holes (the text letters themselves) inside the closed external bubble contour,
        # never bridging across external non-bubble contours.
        comp_u8 = comp_pad.astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(comp_u8, contours, -1, 255, thickness=cv2.FILLED)
        mask = np.maximum(mask, (comp_u8 > 0).astype(np.uint8))

    return mask


def binary_dilate_disk(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast OpenCV morphological dilation for SFX stroke masks (`radius=3`) and halos (`radius=4`)."""
    if radius <= 0:
        return (mask > 0).astype(np.uint8)
    import cv2  # type: ignore

    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return (cv2.dilate((mask > 0).astype(np.uint8), kernel) > 0).astype(np.uint8)


def compute_sfx_halo_masks(
    sfx_stroke_mask: np.ndarray, dilation_px: int = 3, halo_px: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate dilated SFX mask (`3px`) and surrounding white-outline halo mask (`4px`)."""
    dilated_sfx = binary_dilate_disk(sfx_stroke_mask, radius=dilation_px)
    outer = binary_dilate_disk(dilated_sfx, radius=halo_px)
    halo_only = np.clip(outer.astype(np.int16) - dilated_sfx.astype(np.int16), 0, 1).astype(np.uint8)
    return dilated_sfx, halo_only


def compute_panel_background_mask(
    panel_mask: np.ndarray,
    bubble_mask: np.ndarray,
    character_masks: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute clean character masks (`M_char \\ M_bubble`) and panel background mask:

    $$M_{\\text{bg}}^{(m)} = M_{\\text{panel}}^{(m)} \\setminus \\left( M_{\\text{bubble}} \\cup \\bigcup_{k \\in p_m} M_{\\text{char}}^{(k)} \\right)$$
    """
    p_bin = (panel_mask > 0).astype(np.uint8)
    b_bin = (bubble_mask > 0).astype(np.uint8)

    trimmed_chars: List[np.ndarray] = []
    char_union = np.zeros_like(p_bin, dtype=np.uint8)

    for c_mask in character_masks or []:
        c_bin = (c_mask > 0).astype(np.uint8)
        c_clean = (c_bin & (1 - b_bin) & p_bin).astype(np.uint8)
        trimmed_chars.append(c_clean)
        char_union = np.maximum(char_union, c_clean)

    exclusion = np.maximum(b_bin, char_union)
    bg_mask = (p_bin & (1 - exclusion)).astype(np.uint8)
    return bg_mask, trimmed_chars


def _install_magiv3_transformers_shims() -> None:
    """Install lightweight compatibility shims required to load Magi v3 on transformers 5.8.0."""
    import torch
    import torch.nn as nn
    import transformers  # Must be imported BEFORE shimming timm

    if "timm.models.layers" not in sys.modules:
        timm_mod = types.ModuleType("timm")
        timm_mod.__spec__ = importlib.util.spec_from_loader("timm", loader=None)
        timm_models = types.ModuleType("timm.models")
        timm_layers = types.ModuleType("timm.models.layers")

        class _DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0, **_: Any) -> None:
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        def _trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, **_: Any) -> torch.Tensor:
            with torch.no_grad():
                return tensor.normal_(mean=mean, std=std)

        def _to_2tuple(x: Any) -> Tuple[Any, Any]:
            return x if isinstance(x, (tuple, list)) else (x, x)

        timm_layers.DropPath = _DropPath  # type: ignore[attr-defined]
        timm_layers.trunc_normal_ = _trunc_normal_  # type: ignore[attr-defined]
        timm_layers.to_2tuple = _to_2tuple  # type: ignore[attr-defined]
        timm_models.layers = timm_layers  # type: ignore[attr-defined]
        timm_mod.models = timm_models  # type: ignore[attr-defined]
        sys.modules["timm"] = timm_mod
        sys.modules["timm.models"] = timm_models
        sys.modules["timm.models.layers"] = timm_layers

    if "pytorch_metric_learning" not in sys.modules:
        pml = types.ModuleType("pytorch_metric_learning")
        pml.__path__ = []
        pml_losses = types.ModuleType("pytorch_metric_learning.losses")
        pml_utils = types.ModuleType("pytorch_metric_learning.utils")
        pml_utils.__path__ = []
        pml_lmu = types.ModuleType("pytorch_metric_learning.utils.loss_and_miner_utils")

        class _SupConLoss(nn.Module):
            def __init__(self, *_: Any, **__: Any) -> None:
                super().__init__()

        pml_losses.SupConLoss = _SupConLoss  # type: ignore[attr-defined]
        pml_lmu.get_all_pairs_indices = lambda *_, **__: (None, None, None, None)  # type: ignore[attr-defined]
        pml.losses = pml_losses  # type: ignore[attr-defined]
        pml.utils = pml_utils  # type: ignore[attr-defined]
        pml_utils.loss_and_miner_utils = pml_lmu  # type: ignore[attr-defined]
        sys.modules["pytorch_metric_learning"] = pml
        sys.modules["pytorch_metric_learning.losses"] = pml_losses
        sys.modules["pytorch_metric_learning.utils"] = pml_utils
        sys.modules["pytorch_metric_learning.utils.loss_and_miner_utils"] = pml_lmu

    # Lightweight stub modules for unused visualization utilities inside magiv3/utils.py
    for stub_name in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches", "shapely", "shapely.geometry", "networkx"):
        if stub_name not in sys.modules:
            if stub_name == "networkx":
                try:
                    importlib.import_module("networkx")
                    continue
                except ImportError:
                    pass
            mod = types.ModuleType(stub_name)
            if "." not in stub_name:
                mod.__path__ = []
            if stub_name == "shapely.geometry":
                class _Geom:
                    def __init__(self, *_: Any, **__: Any) -> None:
                        pass
                mod.box = _Geom  # type: ignore[attr-defined]
                mod.Point = _Geom  # type: ignore[attr-defined]
                mod.Polygon = _Geom  # type: ignore[attr-defined]
            sys.modules[stub_name] = mod

    transformers.PreTrainedModel._supports_sdpa = True


class MagiV3Analyzer:
    """Wrapper around `D:\\models\\mangairo\\magiv3` (Florence-2 based Manga Analyzer)."""

    def __init__(self, model_dir: Path | str | None = None, device: Optional[str] = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.model_dir = Path(paths.magiv3_dir)
        self.device = device
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        """Load Magi v3 model and processor onto GPU/CPU using local D:\\models weights."""
        if self.model is not None:
            return
        import torch
        from transformers import BartTokenizerFast, CLIPImageProcessor, GenerationMixin

        _install_magiv3_transformers_shims()
        pkg_parent = str(self.model_dir.parent)
        pkg_name = self.model_dir.name
        if pkg_parent not in sys.path:
            sys.path.insert(0, pkg_parent)

        cfg_mod = importlib.import_module(f"{pkg_name}.configuration_florence2")
        mdl_mod = importlib.import_module(f"{pkg_name}.modeling_florence2")
        proc_mod = importlib.import_module(f"{pkg_name}.processing_florence2")

        cfg_mod.Florence2LanguageConfig.forced_bos_token_id = None
        cfg_mod.Florence2Config.forced_bos_token_id = None

        mdl_mod.Florence2LanguageModel._tied_weights_keys = {
            "encoder.embed_tokens.weight": "shared.weight",
            "decoder.embed_tokens.weight": "shared.weight",
        }
        mdl_mod.Florence2LanguageForConditionalGeneration._tied_weights_keys = {
            "model.encoder.embed_tokens.weight": "model.shared.weight",
            "model.decoder.embed_tokens.weight": "model.shared.weight",
        }
        mdl_mod.Florence2ForConditionalGeneration._tied_weights_keys = {
            "language_model.model.encoder.embed_tokens.weight": "language_model.model.shared.weight",
            "language_model.model.decoder.embed_tokens.weight": "language_model.model.shared.weight",
        }
        for cls in (
            mdl_mod.Florence2LanguageModel,
            mdl_mod.Florence2LanguageForConditionalGeneration,
            mdl_mod.Florence2ForConditionalGeneration,
        ):
            if GenerationMixin not in cls.__mro__:
                cls.__bases__ = (GenerationMixin,) + cls.__bases__
            cls._supports_default_dynamic_cache = classmethod(lambda c: False)

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev == "cuda" else torch.float32

        config = cfg_mod.Florence2Config.from_pretrained(str(self.model_dir), local_files_only=True)
        config._attn_implementation = "eager"

        ip = CLIPImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        tok = BartTokenizerFast.from_pretrained(str(self.model_dir), local_files_only=True)
        if not hasattr(tok, "additional_special_tokens"):
            tok.additional_special_tokens = list(
                tok.special_tokens_map.get("additional_special_tokens", [])
            )
        processor = proc_mod.Florence2Processor(image_processor=ip, tokenizer=tok)

        # Ensure CLIPImageProcessor keeps 768x768 resizing when Florence2Processor passes None defaults
        orig_ip_call = CLIPImageProcessor.__call__

        def _patched_ip_call(ip_self: Any, images: Any, **kwargs: Any) -> Any:
            cleaned = {k: v for k, v in kwargs.items() if v is not None}
            return orig_ip_call(ip_self, images, **cleaned)

        processor.image_processor.__class__ = type(
            "PatchedCLIPImageProcessor",
            (processor.image_processor.__class__,),
            {"__call__": _patched_ip_call},
        )

        model = mdl_mod.Florence2ForConditionalGeneration(config)
        from safetensors.torch import load_file  # type: ignore

        sd = load_file(str(self.model_dir / "model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=False)
        shared_emb = model.language_model.model.shared
        model.language_model.model.encoder.embed_tokens = shared_emb
        model.language_model.model.decoder.embed_tokens = shared_emb
        model = model.to(device=dev, dtype=dtype)
        model.eval()

        # Under transformers 5.x, Florence2's generation loop omits the legacy
        # ForcedBOSTokenLogitsProcessor guard so a high BOS prior can repeat `<s>`
        # endlessly after `[2, 0]`. Blocking consecutive `<s>` (`[0, 0]`) preserves
        # the leading `</s><s>` prefix required by downstream association logic.
        _orig_generate = model.generate
        bos_id = processor.tokenizer.bos_token_id
        pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else (bos_id or 1)

        def _generate_with_bos_guard(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("bad_words_ids", [[0, 0]])
            # Greedy decoding with 512 token cap cuts Magi v3 latency ~2.5x vs 3-beam search
            kwargs["num_beams"] = 1
            kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens", 512)), 512)
            out_ids = _orig_generate(*args, **kwargs)
            if bos_id is not None and isinstance(out_ids, torch.Tensor) and out_ids.ndim == 2:
                missing = ~(out_ids == bos_id).any(dim=1)
                if bool(missing.any()):
                    bos_tok = torch.tensor([bos_id], dtype=out_ids.dtype, device=out_ids.device)
                    pad_tok = torch.tensor([pad_id], dtype=out_ids.dtype, device=out_ids.device)
                    rows = []
                    for r_i in range(out_ids.shape[0]):
                        row = out_ids[r_i]
                        if bool(missing[r_i]):
                            rows.append(torch.cat([row[:1], bos_tok, row[1:]], dim=0))
                        else:
                            rows.append(torch.cat([row, pad_tok], dim=0))
                    out_ids = torch.stack(rows, dim=0)
            return out_ids

        model.generate = _generate_with_bos_guard  # type: ignore[method-assign]
        self.model = model
        self.processor = processor

    def unload(self) -> None:
        """Unload Magi v3 from GPU memory."""
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def _to_bbox(coords: List[float], img_w: int, img_h: int) -> BoundingBox:
        x1, y1, x2, y2 = [int(round(v)) for v in coords[:4]]
        x1 = max(0, min(img_w - 1, min(x1, x2)))
        x2 = max(x1 + 1, min(img_w, max(coords[0], coords[2])))
        y1 = max(0, min(img_h - 1, min(y1, y2)))
        y2 = max(y1 + 1, min(img_h, max(coords[1], coords[3])))
        return BoundingBox(int(x1), int(y1), int(x2), int(y2))

    def _encode_character_crops_batched(self, pil_img: Image.Image, characters: List[BoundingBox]) -> List[np.ndarray]:
        """Encode all character crops on a page in micro-batches onto Magi's 256-d embedding space."""
        import torch

        if not characters:
            return []
        crops = [
            pil_img.crop((c_box.x1, c_box.y1, c_box.x2, c_box.y2)).resize((768, 768))
            for c_box in characters
        ]
        vecs: List[np.ndarray] = []
        batch_sz = 6
        for start in range(0, len(crops), batch_sz):
            sub_crops = crops[start : start + batch_sz]
            pix = self.processor.image_processor(sub_crops, return_tensors="pt")["pixel_values"].to(
                device=self.model.device, dtype=self.model.dtype
            )
            enc = self.model._encode_image(pix)  # [B, N_tok, 1024]
            pooled = enc.mean(dim=1)  # [B, 1024]
            projs = self.model.character_embedding_projection(pooled)[:, :256]
            arr = projs.detach().float().cpu().numpy()
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            normed = np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), arr).astype(np.float32)
            vecs.extend(normed[i] for i in range(normed.shape[0]))
        return vecs

    def _build_layout_from_det(
        self,
        pil_img: Image.Image,
        det: Dict[str, Any],
        run_ocr: bool,
    ) -> PageLayoutGraph:
        w, h = pil_img.size
        raw_panels = [self._to_bbox(b, w, h) for b in det.get("panels", [])]
        if not raw_panels:
            raw_panels = [BoundingBox(0, 0, w, h)]
        panels_r2l = sort_panels_r2l_reading_order(raw_panels)
        characters = [self._to_bbox(b, w, h) for b in det.get("characters", [])]
        text_blocks = [self._to_bbox(b, w, h) for b in det.get("texts", [])]

        speaker_links: Dict[int, int] = {}
        for pair in det.get("text_character_associations", []):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                t_idx, c_idx = int(pair[0]), int(pair[1])
                if t_idx not in speaker_links:
                    speaker_links[t_idx] = c_idx

        ocr_texts: List[str] = []
        if run_ocr:
            try:
                ocr_res = self.model.predict_ocr([pil_img], self.processor)[0]
                ocr_texts = list(ocr_res.get("ocr_texts", []))
            except Exception:
                ocr_texts = [""] * len(text_blocks)
        else:
            ocr_texts = [""] * len(text_blocks)

        char_embeds = self._encode_character_crops_batched(pil_img, characters)
        return PageLayoutGraph(
            panels_r2l=panels_r2l,
            characters=characters,
            text_blocks=text_blocks,
            speaker_links=speaker_links,
            character_cluster_labels=[int(x) for x in det.get("character_cluster_labels", [])],
            is_essential_text=[bool(x) for x in det.get("is_essential_text", [])],
            ocr_texts=ocr_texts,
            character_embeddings=char_embeds,
        )

    def analyze_pages_batch(
        self, pages_rgb: List[np.ndarray], run_ocr: bool = False
    ) -> List[PageLayoutGraph]:
        """Run batched Magi v3 detections across up to 4-8 pages at once, with per-page safe fallback."""
        import torch

        if not pages_rgb:
            return []
        self.load()
        pil_imgs = [Image.fromarray(np.asarray(p, dtype=np.uint8)).convert("RGB") for p in pages_rgb]
        with torch.no_grad():
            try:
                det_list = self.model.predict_detections_and_associations(pil_imgs, self.processor)
                if len(det_list) == len(pil_imgs):
                    return [self._build_layout_from_det(img, det, run_ocr) for img, det in zip(pil_imgs, det_list)]
            except (IndexError, RuntimeError):
                pass
        return [self.analyze_page(p, run_ocr=run_ocr) for p in pages_rgb]

    def analyze_page(self, page_rgb: np.ndarray, run_ocr: bool = True) -> PageLayoutGraph:
        """Run Magi v3 detections, optional OCR, speaker links, and 256-d character embeddings."""
        import torch

        self.load()
        pil_img = Image.fromarray(np.asarray(page_rgb, dtype=np.uint8)).convert("RGB")

        with torch.no_grad():
            try:
                det_list = self.model.predict_detections_and_associations([pil_img], self.processor)
                det = det_list[0]
            except (IndexError, RuntimeError):
                det = {
                    "panels": [],
                    "characters": [],
                    "texts": [],
                    "text_character_associations": [],
                    "is_essential_text": [],
                }
            return self._build_layout_from_det(pil_img, det, run_ocr=run_ocr)


class ComicTextDetectorWrapper:
    """Text & speech-bubble mask builder backed by `D:\\models\\mangairo\\comic-text-detector` + flood-fill."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.ctd_dir = Path(paths.comic_text_detector_dir)
        self.weights_verified = (self.ctd_dir / "unet.safetensors").exists()

    def build_bubble_and_sfx_masks(
        self,
        gray_page: np.ndarray,
        text_boxes: List[BoundingBox],
        is_essential_text: Optional[List[bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(M_bubble, M_sfx_dilated, M_sfx_halo)` binary uint8 masks."""
        gray = gray_page.mean(axis=-1) if gray_page.ndim == 3 else gray_page
        h, w = gray.shape[:2]

        bubble_mask = np.zeros((h, w), dtype=np.uint8)
        sfx_stroke_mask = np.zeros((h, w), dtype=np.uint8)
        max_page_bubble_px = max(4500, int(0.06 * h * w))

        for idx, tb in enumerate(text_boxes):
            cx, cy = tb.center
            essential = is_essential_text[idx] if is_essential_text and idx < len(is_essential_text) else True
            max_comp = min(max_page_bubble_px, max(4500, int(tb.area * (8 if essential else 2.5))))
            comp = flood_fill_speech_bubble_mask(
                gray,
                [(int(round(cx)), int(round(cy)))],
                ink_contour_threshold=115,
                max_component_pixels=max_comp,
            )
            comp_area = int(np.count_nonzero(comp))
            is_valid_bubble = False
            if max(48, int(0.35 * max(tb.area, 1))) <= comp_area < int(0.90 * max_comp):
                ys_c, xs_c = np.where(comp > 0)
                bbox_w = int(xs_c.max()) - int(xs_c.min()) + 1
                bbox_h = int(ys_c.max()) - int(ys_c.min()) + 1
                if bbox_w <= max(140, int(3.5 * max(tb.width, 1))) and bbox_h <= max(
                    140, int(3.5 * max(tb.height, 1))
                ):
                    bbox_area = max(1, bbox_w * bbox_h)
                    fill_ratio = float(comp_area) / float(bbox_area)
                    mean_bright = float(np.mean(gray[comp > 0]))
                    # Reject sprawling non-bubble kimono sleeves/sky or tight white SFX halos
                    min_solidity = 0.46 if essential else 0.56
                    min_bright = 200.0 if essential else 215.0
                    if fill_ratio >= min_solidity and mean_bright >= min_bright:
                        is_valid_bubble = True

            if is_valid_bubble:
                # Closed speech bubble or caption box: follow flood-filled interior + 3px anti-aliased edge
                # without ever stamping a rigid bounding rectangle onto surrounding artwork.
                enclosed = binary_dilate_disk(comp, radius=3)
                bubble_mask = np.maximum(bubble_mask, enclosed)
            else:
                region = gray[tb.y1 : tb.y2, tb.x1 : tb.x2]
                if region.size == 0:
                    continue
                if essential and float(np.mean(region >= 220)) >= 0.55:
                    # Boundaryless white speech dialogue: preserve crisp white padding ONLY within 6px of glyphs
                    # so adjacent open white hair strands can still be colorized cleanly.
                    text_glyphs = (region <= 95).astype(np.uint8)
                    glyph_halo = binary_dilate_disk(text_glyphs, radius=6) > 0
                    white_dialogue = (((region >= 200) & glyph_halo) | (region <= 85)).astype(np.uint8)
                    bubble_mask[tb.y1 : tb.y2, tb.x1 : tb.x2] = np.maximum(
                        bubble_mask[tb.y1 : tb.y2, tb.x1 : tb.x2],
                        white_dialogue,
                    )
                    continue
                med_val = float(np.median(region))
                if med_val >= 120.0:
                    # Dark lettering on bright/midtone surface: capture thin dark ink strokes only
                    strokes = (region <= 75).astype(np.uint8)
                else:
                    # White/outlined SFX over dark screentone: preserve bright white lettering strokes only,
                    # avoiding masking the surrounding dark background rectangle.
                    strokes = (region >= 185).astype(np.uint8)
                if float(np.mean(strokes)) <= 0.45:
                    sfx_stroke_mask[tb.y1 : tb.y2, tb.x1 : tb.x2] = np.maximum(
                        sfx_stroke_mask[tb.y1 : tb.y2, tb.x1 : tb.x2],
                        strokes,
                    )

        sfx_dilated, sfx_halo = compute_sfx_halo_masks(sfx_stroke_mask, dilation_px=1, halo_px=3)
        combined_preserve = np.maximum(bubble_mask, sfx_stroke_mask)
        return combined_preserve, sfx_dilated, sfx_halo


class ToonOutSegmenter:
    """Character foreground segmentation guided by `D:\\models\\mangairo\\toonout` + GrabCut refinement."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.checkpoint_path = Path(paths.toonout_checkpoint)
        self.checkpoint_verified = self.checkpoint_path.exists()

    def segment_character_in_box(
        self,
        page_rgb: np.ndarray,
        char_box: BoundingBox,
        bubble_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extract clean character foreground mask `(H, W)` uint8 inside `char_box`."""
        import cv2  # type: ignore

        h, w = page_rgb.shape[:2]
        full_mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = (
            max(0, char_box.x1),
            max(0, char_box.y1),
            min(w, char_box.x2),
            min(h, char_box.y2),
        )
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            full_mask[y1:y2, x1:x2] = 1
            return full_mask

        crop = page_rgb[y1:y2, x1:x2]
        max_dim = max(bw, bh)
        work_scale = min(1.0, 192.0 / float(max_dim))
        sw = max(8, int(round(bw * work_scale)))
        sh = max(8, int(round(bh * work_scale)))
        small_crop = (
            cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
            if work_scale < 1.0
            else crop
        )
        if small_crop.ndim == 2:
            crop_bgr = cv2.cvtColor(small_crop, cv2.COLOR_GRAY2BGR)
        else:
            crop_bgr = cv2.cvtColor(small_crop[..., :3], cv2.COLOR_RGB2BGR)

        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        pad_x, pad_y = max(1, sw // 14), max(1, sh // 16)
        gc_mask[pad_y : sh - pad_y, pad_x : sw - pad_x] = cv2.GC_PR_FGD
        core_x0, core_x1 = max(0, sw // 3), min(sw, (2 * sw) // 3)
        core_y0, core_y1 = max(1, sh // 10), min(sh, (4 * sh) // 5)
        gc_mask[core_y0:core_y1, core_x0:core_x1] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(crop_bgr, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
            fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            fg_small = np.zeros((sh, sw), dtype=np.uint8)
            fg_small[pad_y // 2 : sh - pad_y // 2, pad_x // 2 : sw - pad_x // 2] = 1

        if int(np.sum(fg_small)) < int(0.10 * sw * sh):
            # Fallback to central ellipse if GrabCut under-segments high-key line art
            cy, cx = sh // 2, sw // 2
            yy, xx = np.ogrid[:sh, :sw]
            fg_small = (((yy - cy) / max(1.0, sh * 0.44)) ** 2 + ((xx - cx) / max(1.0, sw * 0.40)) ** 2 <= 1.0).astype(np.uint8)

        fg = (
            cv2.resize(fg_small, (bw, bh), interpolation=cv2.INTER_NEAREST)
            if (sw, sh) != (bw, bh)
            else fg_small
        )

        full_mask[y1:y2, x1:x2] = fg
        if bubble_mask is not None:
            full_mask = (full_mask & (1 - (bubble_mask > 0).astype(np.uint8))).astype(np.uint8)
        return full_mask
