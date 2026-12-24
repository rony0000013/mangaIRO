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
            # Greedy decoding with 1024 token cap avoids truncation on dense multi-character manga pages
            kwargs["num_beams"] = 1
            kwargs["max_new_tokens"] = min(int(kwargs.get("max_new_tokens", 1024)), 1024)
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

    @staticmethod
    def _letterbox_square(img: Image.Image, size: int = 768, fill: Tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
        """Pad crop to square preserving aspect ratio before resizing onto Magi's encoder input."""
        w, h = img.size
        if w <= 0 or h <= 0:
            return Image.new("RGB", (size, size), fill)
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((size, size), Image.Resampling.BICUBIC)

    def _encode_character_crops_batched(self, pil_img: Image.Image, characters: List[BoundingBox]) -> List[np.ndarray]:
        """Encode all character crops on a page in micro-batches onto Magi's 256-d embedding space."""
        import torch

        if not characters:
            return []
        crops = [
            self._letterbox_square(pil_img.crop((c_box.x1, c_box.y1, c_box.x2, c_box.y2)), size=768)
            for c_box in characters
        ]
        vecs: List[np.ndarray] = []
        batch_sz = 2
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

    def detect_panel_fallback(
        self, pil_img: Image.Image, panel_box: BoundingBox
    ) -> Tuple[List[BoundingBox], List[np.ndarray]]:
        """Re-run Magi v3 on a single panel crop to recover characters missed at full-page scale."""
        import torch

        if self.model is None or self.processor is None:
            return [], []
        pw, ph = panel_box.width, panel_box.height
        if pw < 32 or ph < 32:
            return [], []
        crop_pil = pil_img.crop((panel_box.x1, panel_box.y1, panel_box.x2, panel_box.y2))
        with torch.no_grad():
            try:
                det = self.model.predict_detections_and_associations([crop_pil], self.processor)[0]
            except (IndexError, RuntimeError, Exception):
                return [], []
        raw_chars = det.get("characters", [])
        if not raw_chars:
            return [], []
        boxes: List[BoundingBox] = []
        for coords in raw_chars:
            local_b = self._to_bbox(coords, pw, ph)
            boxes.append(
                BoundingBox(
                    panel_box.x1 + local_b.x1,
                    panel_box.y1 + local_b.y1,
                    panel_box.x1 + local_b.x2,
                    panel_box.y1 + local_b.y2,
                )
            )
        embeds = self._encode_character_crops_batched(pil_img, boxes)
        return boxes, embeds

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

        det_embeds = det.get("character_embeddings")
        char_embeds: List[np.ndarray] = []
        if (
            isinstance(det_embeds, (list, tuple, np.ndarray))
            and len(det_embeds) == len(characters)
            and len(characters) > 0
        ):
            parsed: List[np.ndarray] = []
            valid_native = True
            for emb in det_embeds:
                arr = np.asarray(emb, dtype=np.float32).reshape(-1)
                if arr.size < 256:
                    valid_native = False
                    break
                arr = arr[:256]
                norm = float(np.linalg.norm(arr))
                parsed.append((arr / norm) if norm > 1e-8 else arr)
            if valid_native:
                char_embeds = parsed

        if not char_embeds and characters:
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
    """Text & speech-bubble mask builder backed by `comic-text-detector` (ONNX / PyTorch) + ROI flood-fill."""

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.ctd_dir = Path(paths.comic_text_detector_dir)
        self.onnx_path = Path(paths.ctd_onnx_path) if paths.ctd_onnx_path is not None else (self.ctd_dir / "comictextdetector.onnx")
        self.weights_verified = (self.ctd_dir / "unet.safetensors").exists() or self.onnx_path.exists()
        self.backend_name: str = "contour_floodfill"
        self._ort_session: Any = None
        self._pt_model: Any = None
        self._loaded = False

    def load(self) -> str:
        """Attempt to load CTD ONNX or local PyTorch TextDetBase wrapper; fall back to ROI flood-fill."""
        if self._loaded:
            return self.backend_name
        self._loaded = True

        # Backend 1: ONNX comictextdetector.onnx (preferred fast CPU/CUDA path)
        if self.onnx_path.exists():
            try:
                import onnxruntime as ort  # type: ignore

                avail = ort.get_available_providers()
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in avail
                    else ["CPUExecutionProvider"]
                )
                self._ort_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
                self.backend_name = "ctd_onnx"
                return self.backend_name
            except Exception as exc:
                print(f"[Stage 2 CTD] ONNX load failed ({exc}); falling back to contour flood-fill.", flush=True)

        # Backend 2: Installed comic_text_detector / local basemodel.py + split safetensors
        unet_p = self.ctd_dir / "unet.safetensors"
        yolo_p = self.ctd_dir / "yolo-v5.safetensors"
        dbnet_p = self.ctd_dir / "dbnet.safetensors"
        if unet_p.exists() and yolo_p.exists() and dbnet_p.exists():
            try:
                import torch  # type: ignore
                from safetensors.torch import load_file  # type: ignore

                basemodel_mod = None
                for mod_name in ("comic_text_detector.basemodel", "basemodel"):
                    try:
                        basemodel_mod = importlib.import_module(mod_name)
                        break
                    except ImportError:
                        continue
                if basemodel_mod is None and (self.ctd_dir / "basemodel.py").exists():
                    if str(self.ctd_dir) not in sys.path:
                        sys.path.insert(0, str(self.ctd_dir))
                    basemodel_mod = importlib.import_module("basemodel")

                if basemodel_mod is not None and hasattr(basemodel_mod, "TextDetBase"):
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    model = basemodel_mod.TextDetBase()
                    state_dict: Dict[str, Any] = {}
                    for prefix, sf_path in (("blk_det.", yolo_p), ("text_seg.", unet_p), ("text_det.", dbnet_p)):
                        sub_sd = load_file(str(sf_path), device="cpu")
                        for k, v in sub_sd.items():
                            state_dict[k if k.startswith(prefix) else f"{prefix}{k}"] = v
                    model.load_state_dict(state_dict, strict=False)
                    model = model.to(dev).eval()
                    self._pt_model = model
                    self.backend_name = "ctd_pytorch"
                    return self.backend_name
            except Exception as exc:
                print(f"[Stage 2 CTD] PyTorch load unavailable ({exc}); using ROI flood-fill.", flush=True)

        self.backend_name = "contour_floodfill"
        return self.backend_name

    def unload(self) -> None:
        """Release CTD ONNX/PyTorch sessions."""
        self._ort_session = None
        self._pt_model = None
        self._loaded = False
        self.backend_name = "contour_floodfill"
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _predict_text_mask(self, page_gray_or_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Run CTD neural text segmentation returning binary `(H, W)` uint8 mask, or `None`."""
        import cv2  # type: ignore

        if not self._loaded:
            self.load()
        if self._ort_session is None and self._pt_model is None:
            return None

        h, w = page_gray_or_rgb.shape[:2]
        rgb = (
            np.stack([page_gray_or_rgb] * 3, axis=-1)
            if page_gray_or_rgb.ndim == 2
            else page_gray_or_rgb[..., :3]
        )
        in_size = 1024
        scale = min(in_size / float(max(w, 1)), in_size / float(max(h, 1)))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        canvas = np.zeros((in_size, in_size, 3), dtype=np.float32)
        canvas[:nh, :nw] = resized.astype(np.float32) / 255.0
        inp = np.transpose(canvas, (2, 0, 1))[None, ...]  # [1, 3, 1024, 1024]

        try:
            if self._ort_session is not None:
                in_name = self._ort_session.get_inputs()[0].name
                outs = self._ort_session.run(None, {in_name: inp})
                # CTD ONNX outputs (blks, mask, lines_map); pick 4D single-channel mask tensor
                mask_pred = next((o for o in outs if o.ndim == 4 and o.shape[1] == 1), outs[-1])
                mask_2d = np.squeeze(mask_pred)
            else:
                import torch  # type: ignore

                dev = next(self._pt_model.parameters()).device
                with torch.no_grad():
                    _, mask_pred, _ = self._pt_model(torch.from_numpy(inp).to(dev))
                    mask_2d = np.squeeze(mask_pred.detach().float().cpu().numpy())
            if mask_2d.ndim != 2:
                return None
            if float(np.max(mask_2d)) > 1.0 or float(np.min(mask_2d)) < 0.0:
                mask_2d = 1.0 / (1.0 + np.exp(-np.clip(mask_2d, -20.0, 20.0)))
            mh, mw = mask_2d.shape[:2]
            crop_h = max(1, int(round(nh * (mh / float(in_size)))))
            crop_w = max(1, int(round(nw * (mw / float(in_size)))))
            cropped = mask_2d[:crop_h, :crop_w]
            prob_full = cv2.resize(cropped.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            return (prob_full >= 0.35).astype(np.uint8)
        except Exception:
            return None

    def _roi_closed_bubble_fill(
        self,
        gray: np.ndarray,
        tb: BoundingBox,
        ink_contour_threshold: int = 125,
        max_comp_px: int = 12000,
    ) -> np.ndarray:
        """Flood-fill closed white balloon strictly within a local ROI with 1-2px ink gap bridging."""
        import cv2  # type: ignore

        h, w = gray.shape[:2]
        pad_x = max(48, int(tb.width * 1.1))
        pad_y = max(48, int(tb.height * 1.1))
        rx0, ry0 = max(0, tb.x1 - pad_x), max(0, tb.y1 - pad_y)
        rx1, ry1 = min(w, tb.x2 + pad_x), min(h, tb.y2 + pad_y)
        roi = gray[ry0:ry1, rx0:rx1]
        rh, rw = roi.shape[:2]
        if rh < 4 or rw < 4:
            return np.zeros((h, w), dtype=np.uint8)

        # Bridge 1-2px breaks in ink borders BEFORE flood-fill so open hair/tail seams cannot leak
        ink_barrier = (roi <= ink_contour_threshold).astype(np.uint8)
        gap_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bridged_barrier = cv2.dilate(ink_barrier, gap_kernel, iterations=1)
        bright_roi = ((1 - bridged_barrier) * 255).astype(np.uint8)
        # Re-open seed search on raw bright pixels if barrier closed thin spaces between glyphs
        raw_bright = roi > ink_contour_threshold

        # Candidate interior seeds near tb center and offsets
        cx_loc = int(round(tb.center[0])) - rx0
        cy_loc = int(round(tb.center[1])) - ry0
        dx = max(4, tb.width // 6)
        dy = max(4, tb.height // 6)
        cand_offsets = [(0, 0), (-dx, 0), (dx, 0), (0, -dy), (0, dy)]
        seeds: List[Tuple[int, int]] = []
        for ox, oy in cand_offsets:
            sx = max(0, min(rw - 1, cx_loc + ox))
            sy = max(0, min(rh - 1, cy_loc + oy))
            if bright_roi[sy, sx] > 0:
                seeds.append((sx, sy))
            else:
                y0_s, y1_s = max(0, sy - 10), min(rh, sy + 11)
                x0_s, x1_s = max(0, sx - 10), min(rw, sx + 11)
                ys_l, xs_l = np.where((bright_roi[y0_s:y1_s, x0_s:x1_s] > 0) & raw_bright[y0_s:y1_s, x0_s:x1_s])
                if ys_l.size > 0:
                    seeds.append((x0_s + int(xs_l[0]), y0_s + int(ys_l[0])))

        best_comp = np.zeros((rh, rw), dtype=np.uint8)
        best_area = 0
        padded = np.pad(bright_roi, 1, mode="constant", constant_values=128)
        seen_mask = np.zeros((rh, rw), dtype=bool)
        for sx, sy in seeds:
            if seen_mask[sy, sx]:
                continue
            ff_mask = np.zeros((rh + 4, rw + 4), dtype=np.uint8)
            flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
            _, _, _, rect = cv2.floodFill(
                padded, ff_mask, (sx + 1, sy + 1), 255, loDiff=0, upDiff=0, flags=flags
            )
            bx, by, bw_r, bh_r = rect
            comp_pad = ff_mask[2 : rh + 2, 2 : rw + 2] > 0
            seen_mask |= comp_pad
            area = int(np.count_nonzero(comp_pad))
            if area == 0 or area > max_comp_px:
                continue
            # Reject any component touching the ROI boundary (open/broken contour leak guard)
            if bx <= 1 or by <= 1 or (bx + bw_r - 1) >= rw or (by + bh_r - 1) >= rh:
                continue
            if area > best_area:
                best_area = area
                best_comp = comp_pad.astype(np.uint8)

        if best_area == 0:
            return np.zeros((h, w), dtype=np.uint8)

        comp_u8 = best_comp * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(comp_u8, contours, -1, 255, thickness=cv2.FILLED)
        full = np.zeros((h, w), dtype=np.uint8)
        # Re-expand 1px to recover pixels eaten by the 3x3 contour-bridging barrier
        full[ry0:ry1, rx0:rx1] = binary_dilate_disk((comp_u8 > 0).astype(np.uint8), radius=1)
        return full

    def build_bubble_and_sfx_masks(
        self,
        gray_page: np.ndarray,
        text_boxes: List[BoundingBox],
        is_essential_text: Optional[List[bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(M_bubble, M_sfx_dilated, M_sfx_halo)` binary uint8 masks."""
        import cv2  # type: ignore

        gray = gray_page.mean(axis=-1) if gray_page.ndim == 3 else gray_page
        h, w = gray.shape[:2]

        ctd_text_mask = self._predict_text_mask(gray_page)
        bubble_mask = np.zeros((h, w), dtype=np.uint8)
        sfx_stroke_mask = np.zeros((h, w), dtype=np.uint8)
        max_page_bubble_px = max(4500, int(0.045 * h * w))

        for idx, tb in enumerate(text_boxes):
            essential = is_essential_text[idx] if is_essential_text and idx < len(is_essential_text) else True
            max_comp = min(max_page_bubble_px, max(4500, int(tb.area * (5.0 if essential else 2.2))))
            comp = self._roi_closed_bubble_fill(
                gray, tb, ink_contour_threshold=125, max_comp_px=max_comp
            )
            comp_area = int(np.count_nonzero(comp))
            is_valid_bubble = False
            if max(48, int(0.35 * max(tb.area, 1))) <= comp_area < int(0.95 * max_comp):
                ys_c, xs_c = np.where(comp > 0)
                bbox_w = int(xs_c.max()) - int(xs_c.min()) + 1
                bbox_h = int(ys_c.max()) - int(ys_c.min()) + 1
                if bbox_w <= max(140, int(3.2 * max(tb.width, 1))) and bbox_h <= max(
                    140, int(3.2 * max(tb.height, 1))
                ):
                    bbox_area = max(1, bbox_w * bbox_h)
                    fill_ratio = float(comp_area) / float(bbox_area)
                    mean_bright = float(np.mean(gray[comp > 0]))
                    min_solidity = 0.50 if essential else 0.58
                    min_bright = 210.0 if essential else 220.0
                    if fill_ratio >= min_solidity and mean_bright >= min_bright:
                        is_valid_bubble = True

            if is_valid_bubble:
                # Tight 1px edge dilation preserves crisp borders without whitening adjacent artwork
                enclosed = binary_dilate_disk(comp, radius=1)
                bubble_mask = np.maximum(bubble_mask, enclosed)
            else:
                region = gray[tb.y1 : tb.y2, tb.x1 : tb.x2]
                if region.size == 0:
                    continue
                ctd_roi = (
                    ctd_text_mask[tb.y1 : tb.y2, tb.x1 : tb.x2]
                    if ctd_text_mask is not None
                    else None
                )
                if essential and float(np.mean(region >= 220)) >= 0.55:
                    # Boundaryless white dialogue: tight 2px halo around glyphs only so hair/faces stay colored
                    text_glyphs = (region <= 95).astype(np.uint8)
                    if ctd_roi is not None and int(np.count_nonzero(ctd_roi)) > 0:
                        text_glyphs = np.maximum(text_glyphs, ctd_roi)
                    glyph_halo = binary_dilate_disk(text_glyphs, radius=2) > 0
                    white_dialogue = (((region >= 205) & glyph_halo) | (region <= 85)).astype(np.uint8)
                    bubble_mask[tb.y1 : tb.y2, tb.x1 : tb.x2] = np.maximum(
                        bubble_mask[tb.y1 : tb.y2, tb.x1 : tb.x2],
                        white_dialogue,
                    )
                    continue
                med_val = float(np.median(region))
                if med_val >= 120.0:
                    strokes = (region <= 75).astype(np.uint8)
                else:
                    # White/outlined SFX over dark screentone: require bright stroke components adjacent to dark bg
                    bright_raw = (region >= 205).astype(np.uint8)
                    dark_bg = (region <= 90).astype(np.uint8)
                    dark_near = binary_dilate_disk(dark_bg, radius=2) > 0
                    num_lbl, lbl_map = cv2.connectedComponents(bright_raw)
                    filtered = np.zeros_like(bright_raw)
                    for lbl_id in range(1, num_lbl):
                        c_mask = lbl_map == lbl_id
                        if bool(np.any(c_mask & dark_near)):
                            filtered[c_mask] = 1
                    strokes = filtered
                if ctd_roi is not None and int(np.count_nonzero(ctd_roi)) > 0:
                    ctd_dil = binary_dilate_disk(ctd_roi, radius=2)
                    strokes = (strokes & ctd_dil).astype(np.uint8)
                if float(np.mean(strokes)) <= 0.45:
                    sfx_stroke_mask[tb.y1 : tb.y2, tb.x1 : tb.x2] = np.maximum(
                        sfx_stroke_mask[tb.y1 : tb.y2, tb.x1 : tb.x2],
                        strokes,
                    )

        sfx_dilated, sfx_halo = compute_sfx_halo_masks(sfx_stroke_mask, dilation_px=1, halo_px=3)
        combined_preserve = np.maximum(bubble_mask, sfx_stroke_mask)
        return combined_preserve, sfx_dilated, sfx_halo


class ToonOutSegmenter:
    """Character foreground segmentation via BiRefNet+ToonOut (ONNX / PyTorch) with GrabCut fallback."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(self, model_dir: Path | str | None = None) -> None:
        paths = resolve_model_paths(model_dir)
        self.checkpoint_path = Path(paths.toonout_checkpoint)
        self.onnx_candidates = [
            p
            for p in (
                paths.toonout_onnx_path,
                self.checkpoint_path.parent / "birefnet-toonout-fp16.onnx",
                self.checkpoint_path.parent / "birefnet-toonout.onnx",
            )
            if p is not None
        ]
        self.checkpoint_verified = self.checkpoint_path.exists() or any(p.exists() for p in self.onnx_candidates)
        self.backend_name: str = "grabcut_fallback"
        self._ort_session: Any = None
        self._pt_model: Any = None
        self._pt_device: str = "cpu"
        self._loaded = False

    def load(self) -> str:
        """Load ToonOut ONNX (preferred) or BiRefNet PyTorch `.pth`; fall back to GrabCut safely."""
        if self._loaded:
            return self.backend_name
        self._loaded = True

        # Backend 1: ONNX FP16/FP32 (`sprited/birefnet-toonout-onnx`)
        for onnx_path in self.onnx_candidates:
            if onnx_path.exists():
                try:
                    import onnxruntime as ort  # type: ignore

                    avail = ort.get_available_providers()
                    providers = (
                        ["CUDAExecutionProvider", "CPUExecutionProvider"]
                        if "CUDAExecutionProvider" in avail
                        else ["CPUExecutionProvider"]
                    )
                    self._ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
                    self.backend_name = "toonout_onnx"
                    return self.backend_name
                except Exception as exc:
                    print(f"[Stage 2 ToonOut] ONNX load failed ({exc}); trying PyTorch.", flush=True)

        # Backend 2: PyTorch BiRefNet + birefnet_finetuned_toonout.pth
        if self.checkpoint_path.exists():
            try:
                import torch  # type: ignore
                from transformers import AutoModelForImageSegmentation  # type: ignore

                local_repo_dir = self.checkpoint_path.parent / "BiRefNet"
                src = str(local_repo_dir) if local_repo_dir.exists() else "ZhengPeng7/BiRefNet"
                model = AutoModelForImageSegmentation.from_pretrained(
                    src, trust_remote_code=True, local_files_only=local_repo_dir.exists()
                )
                raw_sd = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=True)
                if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
                    raw_sd = raw_sd["state_dict"]
                cleaned_sd = {
                    (k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()
                }
                model.load_state_dict(cleaned_sd, strict=False)
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if dev == "cuda" else torch.float32
                model = model.to(device=dev, dtype=dtype).eval()
                self._pt_model = model
                self._pt_device = dev
                self.backend_name = "toonout_birefnet_pth"
                return self.backend_name
            except Exception as exc:
                print(
                    f"[Stage 2 ToonOut] BiRefNet .pth unavailable ({exc}); falling back to GrabCut.",
                    flush=True,
                )

        print(
            "[Stage 2 ToonOut] Running GrabCut fallback (place birefnet-toonout-fp16.onnx in toonout/ for 99.5% anime matting).",
            flush=True,
        )
        self.backend_name = "grabcut_fallback"
        return self.backend_name

    def unload(self) -> None:
        """Unload ToonOut ONNX/PyTorch model from GPU/RAM."""
        self._ort_session = None
        self._pt_model = None
        self._loaded = False
        self.backend_name = "grabcut_fallback"
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _preprocess_1024(self, crop_rgb: np.ndarray) -> np.ndarray:
        arr = crop_rgb[..., :3] if crop_rgb.ndim == 3 else np.stack([crop_rgb] * 3, axis=-1)
        pil_img = Image.fromarray(arr.astype(np.uint8)).resize((1024, 1024), Image.Resampling.BILINEAR)
        x = np.asarray(pil_img, dtype=np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        return ((x - self.IMAGENET_MEAN) / self.IMAGENET_STD).astype(np.float32)

    def _run_neural_crops(self, padded_crops: List[np.ndarray]) -> Optional[List[np.ndarray]]:
        """Run ToonOut ONNX or PyTorch on a list of RGB crops, returning float32 `[0, 1]` alpha masks."""
        if not padded_crops:
            return []
        if not self._loaded:
            self.load()
        if self._ort_session is None and self._pt_model is None:
            return None

        batch_x = np.concatenate([self._preprocess_1024(c) for c in padded_crops], axis=0)
        try:
            if self._ort_session is not None:
                in_name = self._ort_session.get_inputs()[0].name
                # ONNX export typically expects batch=1; iterate safely if dynamic batch unsupported
                if len(padded_crops) == 1:
                    raw_masks = self._ort_session.run(None, {in_name: batch_x})[0]
                else:
                    outs = [
                        self._ort_session.run(None, {in_name: batch_x[i : i + 1]})[0]
                        for i in range(len(padded_crops))
                    ]
                    raw_masks = np.concatenate(outs, axis=0)
                return [
                    np.clip(np.squeeze(raw_masks[i]).astype(np.float32), 0.0, 1.0)
                    for i in range(len(padded_crops))
                ]

            import torch  # type: ignore

            dtype = torch.float16 if self._pt_device == "cuda" else torch.float32
            t_in = torch.from_numpy(batch_x).to(device=self._pt_device, dtype=dtype)
            with torch.no_grad():
                out = self._pt_model(t_in)
                preds = out[-1] if isinstance(out, (list, tuple)) else out
                probs = preds.sigmoid().float().cpu().numpy()
            return [
                np.clip(np.squeeze(probs[i]).astype(np.float32), 0.0, 1.0)
                for i in range(len(padded_crops))
            ]
        except Exception:
            return None

    def _grabcut_crop(self, crop: np.ndarray) -> np.ndarray:
        """Fallback B&W-aware GrabCut + central ellipse safety mask for a character crop."""
        import cv2  # type: ignore

        bh, bw = crop.shape[:2]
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
            cy, cx = sh // 2, sw // 2
            yy, xx = np.ogrid[:sh, :sw]
            fg_small = (((yy - cy) / max(1.0, sh * 0.44)) ** 2 + ((xx - cx) / max(1.0, sw * 0.40)) ** 2 <= 1.0).astype(np.uint8)

        return (
            cv2.resize(fg_small, (bw, bh), interpolation=cv2.INTER_NEAREST)
            if (sw, sh) != (bw, bh)
            else fg_small
        )

    def segment_characters_batch(
        self,
        page_rgb: np.ndarray,
        char_boxes: List[BoundingBox],
        bubble_mask: Optional[np.ndarray] = None,
        context_pad_ratio: float = 0.10,
    ) -> List[np.ndarray]:
        """Batch-segment all character boxes on a page with +10% context padding."""
        import cv2  # type: ignore

        if not char_boxes:
            return []
        h, w = page_rgb.shape[:2]
        b_bin = (bubble_mask > 0).astype(np.uint8) if bubble_mask is not None else None
        results: List[np.ndarray] = [np.zeros((h, w), dtype=np.uint8) for _ in char_boxes]

        valid_entries: List[Tuple[int, int, int, int, int, int, int, int, int]] = []
        padded_crops: List[np.ndarray] = []
        for idx, cb in enumerate(char_boxes):
            x1, y1, x2, y2 = max(0, cb.x1), max(0, cb.y1), min(w, cb.x2), min(h, cb.y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                results[idx][y1:y2, x1:x2] = 1
                if b_bin is not None:
                    results[idx] = (results[idx] & (1 - b_bin)).astype(np.uint8)
                continue
            px = max(2, int(round(bw * context_pad_ratio)))
            py = max(2, int(round(bh * context_pad_ratio)))
            cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
            valid_entries.append((idx, x1, y1, x2, y2, cx1, cy1, cx2, cy2))
            padded_crops.append(page_rgb[cy1:cy2, cx1:cx2])

        neural_alphas = self._run_neural_crops(padded_crops)
        for pos, (idx, x1, y1, x2, y2, cx1, cy1, cx2, cy2) in enumerate(valid_entries):
            if neural_alphas is not None:
                alpha_pad = cv2.resize(
                    neural_alphas[pos], (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_LINEAR
                )
                alpha_box = alpha_pad[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1]
                fg = (alpha_box >= 0.45).astype(np.uint8)
                if int(np.sum(fg)) < int(0.05 * max(1, (x2 - x1) * (y2 - y1))):
                    fg = self._grabcut_crop(page_rgb[y1:y2, x1:x2])
            else:
                fg = self._grabcut_crop(page_rgb[y1:y2, x1:x2])
            results[idx][y1:y2, x1:x2] = fg
            if b_bin is not None:
                results[idx] = (results[idx] & (1 - b_bin)).astype(np.uint8)
        return results

    def segment_character_in_box(
        self,
        page_rgb: np.ndarray,
        char_box: BoundingBox,
        bubble_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extract clean character foreground mask `(H, W)` uint8 inside `char_box`."""
        return self.segment_characters_batch(page_rgb, [char_box], bubble_mask=bubble_mask)[0]
