"""CLI & End-to-End 6-Stage Synthetic Manga Chapter Demo for MangaIRO-Studio."""

from __future__ import annotations

import argparse
import colorsys
import gc
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from mangairo_studio.model_registry import configure_model_environment, verify_models_available
from mangairo_studio.stage1_ingest import (
    SpreadMetadata,
    descreen_halftone_fft,
    descreen_page_image,
    detect_and_stitch_double_spread,
    iter_chapter_canvases,
    iter_chapter_pages,
    load_chapter_pages,
    split_stitched_spread,
)
from mangairo_studio.stage2_masks import (
    BoundingBox,
    ComicTextDetectorWrapper,
    MagiV3Analyzer,
    PageLayoutGraph,
    ToonOutSegmenter,
    compute_panel_background_mask,
    flood_fill_speech_bubble_mask,
    sort_panels_r2l_reading_order,
)
from mangairo_studio.stage3_reid import (
    AnimeFaceDetectorONNX,
    CharacterMemoryBank,
    CharacterObservation,
    DINOv3Extractor,
    InsightFaceExtractor,
    compute_anchor_quality_score,
    compute_crop_quality_heuristic,
    is_official_color_page,
)
from mangairo_studio.stage4_colorize import (
    Flux3KleinColorizer,
    PanelJob,
    QuantMode,
    TwoPhaseVRAMManager,
    apply_reinhard_scene_illuminant_transfer,
    assign_resolution_bucket,
    group_panels_into_batches,
    group_panels_into_scenes,
)
from mangairo_studio.stage5_composite import (
    BlendMode,
    composite_zero_bleed_page,
    compute_character_delta_e2000,
    compute_edge_ssim,
    compute_mean_bubble_chroma,
    detect_white_void_ratio,
    fuse_luminance_line_art,
    pre_inpaint_sfx_telea,
)
from mangairo_studio.stage6_pdf import (
    ChapterBookmark,
    assemble_lossless_r2l_manga_pdf,
    export_cbz_archive,
    generate_character_cast_sheet,
    generate_character_cast_sheets,
    verify_manga_pdf_metadata,
)
from mangairo_studio.telemetry import PipelineTelemetry


_ORIG_PHASE1_SYMBOLS = (
    iter_chapter_pages,
    MagiV3Analyzer,
    ComicTextDetectorWrapper,
    ToonOutSegmenter,
    DINOv3Extractor,
    InsightFaceExtractor,
)
_ORIG_ITER_CANVASES = iter_chapter_canvases


def generate_synthetic_manga_spread_pair(
    height: int = 360, width: int = 250
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Synthesize a 2-page grayscale manga chapter (`P_0` right, `P_1` left) with:

    - Continuous inner-margin artwork so Stage 1 stitches `[P_1 || P_0]`
    - Periodic halftone screentone dots
    - Crisp dark ink line-art strokes
    - A closed white speech balloon on `P_0` containing dark dialogue strokes
    """
    full_w = width * 2
    yy, xx = np.mgrid[0:height, 0:full_w]

    # Base continuous shading gradient + periodic 2D halftone dot screen
    base = 135.0 + 45.0 * np.sin(yy / 28.0) + 25.0 * np.cos(xx / 45.0)
    halftone = 28.0 * np.sin(2.0 * np.pi * yy / 6.0) * np.sin(2.0 * np.pi * xx / 6.0)
    canvas = np.clip(base + halftone, 55, 225).astype(np.uint8)

    # Outer border ink frame (leave inner seam between P_1 and P_0 continuous without white gutter)
    canvas[:6, :] = 20
    canvas[-6:, :] = 20
    canvas[:, :6] = 20
    canvas[:, -6:] = 20

    # Draw character silhouette & crisp ink contours across the spread
    char_ring = ((yy - 190) ** 2 + (xx - 250) ** 2 >= 58**2) & (
        (yy - 190) ** 2 + (xx - 250) ** 2 <= 64**2
    )
    canvas[char_ring] = 12
    # Cross-seam katana / action ink lines
    diag_line = np.abs((yy - 190) - 0.45 * (xx - 250)) <= 2
    canvas[diag_line] = 15

    # Closed speech balloon on the right page P_0
    local_bx0 = min(110, max(20, width // 3))
    local_bx1 = min(218, width - 16)
    bx0, bx1 = width + local_bx0, width + local_bx1
    by0, by1 = 36, min(118, height - 20)
    canvas[by0:by1, bx0:bx1] = 255  # Pure white speech balloon interior
    # 3px black ink balloon border
    canvas[by0 : by0 + 3, bx0:bx1] = 10
    canvas[by1 - 3 : by1, bx0:bx1] = 10
    canvas[by0:by1, bx0 : bx0 + 3] = 10
    canvas[by0:by1, bx1 - 3 : bx1] = 10

    # Crisp black Japanese/vertical dialogue bars inside the speech balloon
    bw_inner = bx1 - bx0
    canvas[by0 + 16 : by1 - 16, bx0 + bw_inner // 4 : bx0 + bw_inner // 4 + 4] = 0
    canvas[by0 + 20 : by1 - 20, bx0 + bw_inner // 2 : bx0 + bw_inner // 2 + 4] = 0
    canvas[by0 + 16 : by1 - 18, bx0 + (3 * bw_inner) // 4 : bx0 + (3 * bw_inner) // 4 + 4] = 0

    page_left = canvas[:, :width].copy()   # P_1
    page_right = canvas[:, width:].copy()  # P_0
    # Seed inside white region of speech balloon on P_0 (local coordinates)
    bubble_seed_local = (local_bx0 + 8, by0 + 10)
    return page_right, page_left, bubble_seed_local


def run_demo_pipeline(output_dir: Path) -> Dict[str, object]:
    """Execute the complete 6-stage MangaIRO-Studio pipeline on a synthetic 2-page chapter."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vram_mgr = TwoPhaseVRAMManager(vram_budget_gb=7.2)

    # --- PHASE I: Perception, Ingestion, Masking & Re-ID Indexing ---
    vram_mgr.start_phase1_perception()

    page_r, page_l, local_seed = generate_synthetic_manga_spread_pair()

    # Stage 1: Detect & stitch double-page spread + FFT halftone descreening
    canvases, spread_metas = detect_and_stitch_double_spread(
        page_right=page_r, page_left=page_l, page_idx_right=0, page_idx_left=1
    )
    assert len(canvases) == 1 and spread_metas[0].is_stitched_spread
    stitched_gray = canvases[0]
    meta = spread_metas[0]
    shade_map, line_map = descreen_halftone_fft(stitched_gray)

    # Stage 2: R2L panel ordering + speech-bubble flood-fill + background mask algebra
    h, w = stitched_gray.shape[:2]
    panels = sort_panels_r2l_reading_order(
        [
            BoundingBox(0, 0, w // 2, h),
            BoundingBox(w // 2, 0, w, h),
        ]
    )
    global_seed = ( (meta.seam_x or 0) + local_seed[0], local_seed[1] )
    bubble_mask = flood_fill_speech_bubble_mask(stitched_gray, [global_seed])

    yy, xx = np.mgrid[0:h, 0:w]
    char_mask = (((yy - 190) ** 2 + (xx - 250) ** 2) <= 62**2).astype(np.uint8)
    full_panel_mask = np.ones((h, w), dtype=np.uint8)
    bg_mask, clean_char_masks = compute_panel_background_mask(
        panel_mask=full_panel_mask,
        bubble_mask=bubble_mask,
        character_masks=[char_mask],
    )

    # Stage 3: Multi-Vector Re-ID clustering & crop quality heuristic
    memory = CharacterMemoryBank()
    rng = np.random.default_rng(42)
    v_magi = rng.normal(size=256).astype(np.float32)
    v_dino = rng.normal(size=768).astype(np.float32)
    v_face = rng.normal(size=512).astype(np.float32)

    char_schema, is_hit_p1, _ = memory.match_or_register(
        v_magi, v_dino, v_face, has_face=True, page_number=1
    )
    # Query same protagonist on Panel 2 in Chibi mode (face missing, speaker-linked)
    _, is_hit_chibi, chibi_score = memory.match_or_register(
        v_magi * 0.95,
        v_dino * 0.92,
        None,
        has_face=False,
        is_chibi_or_speaker_linked=True,
        page_number=2,
    )
    crop_q = compute_crop_quality_heuristic(stitched_gray, clean_char_masks[0], has_frontal_face=True)

    # Teardown Phase I before Phase II generative colorization
    vram_mgr.teardown_active_phase()

    # --- PHASE II: Bucketed Colorization, Line-Art Fusion & Lossless R2L PDF ---
    vram_mgr.start_phase2_colorization()
    batches = group_panels_into_batches(
        [
            PanelJob("panel_r2l_01", width=panels[0].width, height=panels[0].height, num_characters=1),
            PanelJob("panel_r2l_02", width=panels[1].width, height=panels[1].height, num_characters=1),
        ]
    )

    # Synthesize vibrant colorized canvas (deliberately coloring over the speech bubble prior to Stage 5)
    color_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    color_canvas[..., 0] = np.clip(shade_map * 0.85 + 35, 0, 255).astype(np.uint8)  # Warm sunset R
    color_canvas[..., 1] = np.clip(shade_map * 0.65 + 20, 0, 255).astype(np.uint8)  # G
    color_canvas[..., 2] = np.clip(shade_map * 0.95 + 45, 0, 255).astype(np.uint8)  # B
    # Paint character crimson coat & navy hair inside clean_char_masks[0]
    c_bool = clean_char_masks[0] > 0
    color_canvas[c_bool] = np.array([220, 55, 70], dtype=np.uint8)

    # Apply Reinhard scene background illuminant consistency across left/right halves
    color_canvas = apply_reinhard_scene_illuminant_transfer(
        panel_rgb=color_canvas,
        anchor_rgb=color_canvas,
        panel_bg_mask=bg_mask,
        anchor_bg_mask=bg_mask,
        blend_weight=0.35,
    )

    # Stage 5: CIE L*a*b* luminance line-art fusion + 0.0% bleed speech-bubble restoration
    fused_rgb = fuse_luminance_line_art(color_canvas, line_map, gamma=1.15)
    final_stitched_rgb = composite_zero_bleed_page(
        orig_high_dpi=stitched_gray,
        fused_color_rgb=fused_rgb,
        bubble_mask=bubble_mask,
    )

    mean_bubble_chroma = compute_mean_bubble_chroma(final_stitched_rgb, bubble_mask)
    vram_mgr.teardown_active_phase()

    # Split stitched spread back at exact seam before Stage 6 PDF assembly
    final_page_r, final_page_l = split_stitched_spread(final_stitched_rgb, meta)

    # Stage 6: Lossless img2pdf + pikepdf /Direction /R2L & /TwoPageRight reconstruction
    pdf_out = output_dir / "demo_chapter_colorized_r2l.pdf"
    bookmarks = [
        ChapterBookmark("Chapter 1: Crimson Blade (R2L Spread)", 0),
        ChapterBookmark("Double-Page Spread Left Half", 1),
    ]
    assemble_lossless_r2l_manga_pdf(
        pages_rgb=[final_page_r, final_page_l],
        output_pdf_path=pdf_out,
        dpi=300,
        bookmarks=bookmarks,
        two_page_right_layout=True,
    )
    pdf_meta = verify_manga_pdf_metadata(pdf_out)

    report: Dict[str, object] = {
        "output_pdf": str(pdf_out),
        "spread_stitched": meta.is_stitched_spread,
        "spread_border_correlation": round(meta.border_correlation, 4),
        "reid_character_id": char_schema.character_id,
        "reid_initial_hit": is_hit_p1,
        "reid_chibi_fallback_hit": is_hit_chibi,
        "reid_chibi_score": round(chibi_score, 4),
        "crop_quality_q": round(crop_q, 2),
        "small_bucket_batches": len(batches["small_512x512"]),
        "bubble_pixel_count": int(np.sum(bubble_mask > 0)),
        "mean_bubble_chroma_cab": mean_bubble_chroma,
        "pdf_verification": pdf_meta,
    }
    return report


_DEFAULT_PALETTE_HINTS: List[Tuple[str, Dict[str, List[int]]]] = [
    (
        "jet-black hair, warm natural peach skin, dark brown eyes, deep indigo-navy outfit",
        {"hair": [220, 35, 14], "skin": [24, 24, 92], "eyes": [25, 45, 28], "primary_outfit": [224, 62, 36]},
    ),
    (
        "dark espresso-brown hair, warm natural tan skin, hazel eyes, rich forest-emerald clothing",
        {"hair": [24, 48, 26], "skin": [26, 28, 88], "eyes": [35, 52, 44], "primary_outfit": [142, 54, 42]},
    ),
    (
        "glossy black hair, luminous warm porcelain skin, dark eyes, warm cream-sand attire with slate trim",
        {"hair": [210, 18, 16], "skin": [22, 20, 95], "eyes": [28, 35, 24], "primary_outfit": [42, 24, 88]},
    ),
    (
        "dark chestnut hair, warm sunlit tan skin, brown eyes, steel-slate blue jacket",
        {"hair": [22, 42, 30], "skin": [25, 26, 86], "eyes": [24, 50, 32], "primary_outfit": [208, 48, 46]},
    ),
    (
        "raven-black hair, warm natural skin, dark eyes, deep burgundy-crimson outfit",
        {"hair": [230, 22, 15], "skin": [23, 25, 90], "eyes": [24, 42, 26], "primary_outfit": [350, 62, 44]},
    ),
    (
        "deep charcoal-black hair, weathered natural skin, dark brown eyes, deep teal-slate attire",
        {"hair": [220, 24, 14], "skin": [24, 26, 82], "eyes": [26, 40, 26], "primary_outfit": [188, 44, 34]},
    ),
    (
        "warm auburn-brown hair, natural peach skin, hazel eyes, warm ochre-amber clothing",
        {"hair": [26, 46, 28], "skin": [22, 22, 93], "eyes": [32, 48, 38], "primary_outfit": [36, 56, 62]},
    ),
    (
        "glossy slate-black hair, warm fair skin, dark eyes, deep plum-violet outfit with pale sash",
        {"hair": [225, 25, 16], "skin": [21, 20, 94], "eyes": [26, 38, 24], "primary_outfit": [282, 45, 38]},
    ),
]


def _is_historical_japanese_style(style_prompt: str) -> bool:
    s = style_prompt.lower()
    return any(tok in s for tok in ("edo", "samurai", "kimono", "ukiyo", "feudal japan", "historical japan"))


def _garment_tone_clause(
    torso_rgb: np.ndarray, char_mask: Optional[np.ndarray], style_prompt: str = ""
) -> str:
    """Infer B&W garment lightness in genre-neutral terms (or Edo terminology when requested)."""
    hist_jp = _is_historical_japanese_style(style_prompt)
    if torso_rgb.size == 0:
        return "rich traditional Edo kimono" if hist_jp else "richly colored layered outfit"
    gray = torso_rgb.mean(axis=-1) if torso_rgb.ndim == 3 else torso_rgb
    h = gray.shape[0]
    lower = gray[int(h * 0.40) :]
    if lower.size == 0:
        lower = gray
    if char_mask is not None and char_mask.shape[:2] == gray.shape[:2]:
        m_low = char_mask[int(h * 0.40) :] > 0
        vals = lower[m_low]
        mean_l = float(np.mean(vals)) if vals.size >= 16 else float(np.mean(lower))
    else:
        mean_l = float(np.mean(lower))
    if mean_l < 110.0:
        return "deep indigo-navy or charcoal kimono" if hist_jp else "deep indigo-navy or charcoal attire"
    if mean_l > 165.0:
        return "warm cream-ivory patterned kimono with rich obi" if hist_jp else "warm cream-ivory and sand-toned clothing"
    return "rich forest-green or slate-blue kimono" if hist_jp else "rich forest-green or slate-blue outfit"


def _rgb_to_hsv_deg(rgb_vec: np.ndarray) -> List[int]:
    h, s, v = colorsys.rgb_to_hsv(
        float(np.clip(rgb_vec[0] / 255.0, 0.0, 1.0)),
        float(np.clip(rgb_vec[1] / 255.0, 0.0, 1.0)),
        float(np.clip(rgb_vec[2] / 255.0, 0.0, 1.0)),
    )
    return [int(round(h * 360.0)), int(round(s * 100.0)), int(round(v * 100.0))]


def _name_rgb_color(rgb_vec: np.ndarray, is_hair: bool = False) -> str:
    """Map an RGB centroid into a concise human color name covering the full spectrum."""
    h_deg, s_pct, v_pct = _rgb_to_hsv_deg(rgb_vec)
    if v_pct < 24:
        return "jet-black" if is_hair else "deep charcoal-black"
    if s_pct < 16:
        if v_pct > 76:
            return "silver-blonde" if is_hair else "warm cream-ivory"
        if v_pct > 48:
            return "ash-grey" if is_hair else "warm slate-grey"
        return "charcoal-grey" if is_hair else "dark charcoal"
    if h_deg < 14 or h_deg >= 342:
        if v_pct > 72 and s_pct < 55:
            return "soft rose-pink"
        return "deep crimson" if v_pct < 55 else "vivid crimson-red"
    if h_deg < 36:
        if v_pct < 44:
            return "dark espresso-brown" if is_hair else "rich chestnut-brown"
        if v_pct < 68 and s_pct < 65:
            return "warm chestnut-brown"
        return "auburn-ginger" if is_hair else "terracotta-rust"
    if h_deg < 62:
        return "golden blonde" if is_hair else ("warm amber-gold" if v_pct > 62 else "deep olive-ochre")
    if h_deg < 155:
        return "emerald-green" if is_hair else ("deep forest-emerald" if v_pct < 50 else "rich moss-green")
    if h_deg < 198:
        return "deep teal" if v_pct < 55 else "bright teal-cyan"
    if h_deg < 252:
        return "midnight-navy" if v_pct < 46 else "vivid cobalt-blue" if s_pct > 55 else "steel-slate blue"
    if h_deg < 292:
        return "deep plum-violet" if v_pct < 55 else "soft lavender-violet"
    return "deep magenta-rose" if v_pct < 60 else "pastel pink"


def _kmeans_top_colors(pixels_rgb: np.ndarray, k: int = 2, iters: int = 6) -> List[Tuple[np.ndarray, float]]:
    """Fast numpy k-means returning up to `k` `(rgb_center, share_fraction)` sorted descending."""
    pts = np.asarray(pixels_rgb, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return []
    if pts.shape[0] > 2048:
        step = max(1, pts.shape[0] // 2048)
        pts = pts[::step]
    eff_k = min(max(1, k), pts.shape[0])
    if eff_k == 1:
        return [(pts.mean(axis=0), 1.0)]

    # Deterministic spread init by luminance quantiles
    luma = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
    order = np.argsort(luma)
    init_idxs = [int(order[int((i + 0.5) * len(order) / eff_k)]) for i in range(eff_k)]
    centers = pts[init_idxs].copy()

    labels = np.zeros(pts.shape[0], dtype=np.int32)
    for _ in range(iters):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        for ci in range(eff_k):
            members = pts[labels == ci]
            if members.shape[0] > 0:
                centers[ci] = members.mean(axis=0)

    out: List[Tuple[np.ndarray, float]] = []
    total = float(pts.shape[0])
    for ci in range(eff_k):
        cnt = int(np.count_nonzero(labels == ci))
        if cnt > 0:
            out.append((centers[ci], float(cnt) / total))
    out.sort(key=lambda pair: -pair[1])
    return out


def classify_observed_char_palette(
    col_crop: np.ndarray,
    box: Tuple[int, int, int, int],
    char_mask: Optional[np.ndarray] = None,
    fallback_desc: str = "",
    style_prompt: str = "",
) -> Tuple[str, Dict[str, List[int]]]:
    """Extract full-spectrum hair color, skin tone, and top-2 outfit colors via k-means."""
    x1, y1, x2, y2 = box
    crop = col_crop[y1:y2, x1:x2]
    if crop.ndim != 3 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return "", {}
    rgb = crop[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = rgb.shape[:2]
    fg = (
        (char_mask[:h, :w] > 0)
        if (char_mask is not None and char_mask.shape[:2] == (h, w) and int(np.sum(char_mask > 0)) >= 40)
        else np.ones((h, w), dtype=bool)
    )
    swatches: Dict[str, List[int]] = {}
    garment_noun = "kimono" if _is_historical_japanese_style(style_prompt) else "outfit"

    # Full-spectrum hair extraction (no upper luma=95 cap so blonde/silver/ginger/pink hair stays locked)
    top_end = max(3, int(h * 0.36))
    hair_rgb = rgb[:top_end, :]
    hair_fg = fg[:top_end, :]
    hair_l = luma[:top_end, :]
    head_skin_mask = (
        hair_fg
        & (hair_rgb[..., 0] > hair_rgb[..., 1] + 10)
        & (hair_rgb[..., 0] > hair_rgb[..., 2] + 22)
        & ((hair_rgb[..., 0] - hair_rgb[..., 1]) >= 0.45 * np.maximum(hair_rgb[..., 1] - hair_rgb[..., 2], 0.0))
        & (((hair_rgb[..., 0] - hair_rgb[..., 2]) / np.maximum(hair_rgb[..., 0], 1.0)) < 0.46)
        & (hair_l > 95)
        & (hair_l < 235)
    )
    # Exclude pure dead-black ink outlines unless the majority of hair pixels are dark
    hair_non_skin = hair_fg & (~head_skin_mask)
    hair_mid_bright = hair_non_skin & (hair_l > 22.0) & (hair_l < 252.0)
    hair_dark_frac = (
        float(np.count_nonzero(hair_non_skin & (hair_l <= 38.0))) / float(max(1, np.count_nonzero(hair_non_skin)))
    )
    hair_desc = "jet-black hair"
    if hair_dark_frac > 0.62 and int(np.count_nonzero(hair_non_skin & (hair_l <= 45.0))) >= 12:
        med_h = np.median(hair_rgb[hair_non_skin & (hair_l <= 55.0)], axis=0)
        swatches["hair"] = _rgb_to_hsv_deg(med_h)
        hair_desc = f"{_name_rgb_color(med_h, is_hair=True)} hair"
    elif int(np.count_nonzero(hair_mid_bright)) >= 12:
        top_hair = _kmeans_top_colors(hair_rgb[hair_mid_bright], k=2)
        if top_hair:
            h_center = top_hair[0][0]
            swatches["hair"] = _rgb_to_hsv_deg(h_center)
            hair_desc = f"{_name_rgb_color(h_center, is_hair=True)} hair"

    # Skin swatch across upper 55%
    skin_zone = rgb[: max(4, int(h * 0.55)), :]
    skin_fg = fg[: max(4, int(h * 0.55)), :]
    skin_l = luma[: max(4, int(h * 0.55)), :]
    skin_sel = (
        skin_fg
        & (skin_zone[..., 0] > skin_zone[..., 1] + 8)
        & (skin_zone[..., 0] > skin_zone[..., 2] + 18)
        & ((skin_zone[..., 0] - skin_zone[..., 1]) >= 0.45 * np.maximum(skin_zone[..., 1] - skin_zone[..., 2], 0.0))
        & (((skin_zone[..., 0] - skin_zone[..., 2]) / np.maximum(skin_zone[..., 0], 1.0)) < 0.46)
        & (skin_l > 95)
        & (skin_l < 236)
    )
    if int(np.sum(skin_sel)) >= 16:
        swatches["skin"] = _rgb_to_hsv_deg(np.median(skin_zone[skin_sel], axis=0))

    # Top-2 dominant outfit colors (avoids collapsing two-piece white shirt + red jacket to muddy grey)
    bot_start = min(h - 1, int(h * 0.35))
    torso = rgb[bot_start:, :]
    torso_fg = fg[bot_start:, :]
    tluma = luma[bot_start:, :]
    skin_like = (
        (torso[..., 0] > torso[..., 1] + 10)
        & (torso[..., 0] > torso[..., 2] + 22)
        & ((torso[..., 0] - torso[..., 1]) >= 0.45 * np.maximum(torso[..., 1] - torso[..., 2], 0.0))
        & (((torso[..., 0] - torso[..., 2]) / np.maximum(torso[..., 0], 1.0)) < 0.46)
        & (tluma > 95)
        & (tluma < 228)
    )
    garment_mask = torso_fg & (tluma >= 22.0) & (tluma <= 250.0) & (~skin_like)
    garment_desc = ""
    if int(np.sum(garment_mask)) >= 24:
        top_g = _kmeans_top_colors(torso[garment_mask], k=2)
        if top_g:
            c1, frac1 = top_g[0]
            swatches["primary_outfit"] = _rgb_to_hsv_deg(c1)
            name1 = _name_rgb_color(c1, is_hair=False)
            if len(top_g) >= 2 and top_g[1][1] >= 0.22:
                c2, _ = top_g[1]
                name2 = _name_rgb_color(c2, is_hair=False)
                if name2 != name1:
                    swatches["secondary_outfit"] = _rgb_to_hsv_deg(c2)
                    garment_desc = f"{name1} and {name2} {garment_noun}"
                else:
                    garment_desc = f"{name1} {garment_noun}"
            else:
                garment_desc = f"{name1} {garment_noun}"
    if not garment_desc and fallback_desc:
        parts = [p.strip() for p in fallback_desc.split(",") if p.strip()]
        if parts:
            garment_desc = parts[-1]
    return f"{hair_desc}, warm natural skin" + (f", {garment_desc}" if garment_desc else ""), swatches


def _make_comparison_strip(bw_img: np.ndarray, color_img: np.ndarray, gap: int = 16) -> np.ndarray:
    """Create side-by-side B&W input vs Colorized output showcase strip."""
    bw_rgb = np.stack([bw_img] * 3, axis=-1) if bw_img.ndim == 2 else bw_img[..., :3]
    h, w = bw_rgb.shape[:2]
    strip = np.full((h, w * 2 + gap, 3), 245, dtype=np.uint8)
    strip[:, :w] = bw_rgb
    strip[:, w + gap :] = color_img[..., :3]
    return strip


def mask_character_crop_on_neutral_gray(
    col_crop: np.ndarray,
    box: Tuple[int, int, int, int],
    char_mask: Optional[np.ndarray] = None,
    bg_gray: int = 128,
) -> np.ndarray:
    """Isolate a colorized character crop onto flat mid-gray so zero background leaks into refs."""
    x1, y1, x2, y2 = box
    crop = col_crop[y1:y2, x1:x2, :3].copy()
    if crop.size == 0 or char_mask is None:
        return crop
    h, w = crop.shape[:2]
    if char_mask.shape[:2] != (h, w):
        return crop
    fg = char_mask > 0
    if int(np.count_nonzero(fg)) < 16:
        return crop
    out = np.full_like(crop, bg_gray, dtype=np.uint8)
    out[fg] = crop[fg]
    return out


def _passes_framing_gate(
    box: Optional[Tuple[int, int, int, int]],
    pan_size: Optional[Tuple[int, int]],
) -> bool:
    """Skip visual reference latents on extreme macro slivers to prevent pose copy-paste."""
    if box is None or pan_size is None:
        return True
    pw, ph = max(1, int(pan_size[0])), max(1, int(pan_size[1]))
    bw = max(0, int(box[2]) - int(box[0]))
    bh = max(0, int(box[3]) - int(box[1]))
    if bw < 8 or bh < 8:
        return False
    area_frac = float(bw * bh) / float(pw * ph)
    aspect = float(bw) / float(max(bh, 1))
    if area_frac < 0.04 and max(bw, bh) < 84:
        return False
    if aspect < 0.22 or aspect > 4.2:
        return False
    return True


def select_panel_reference_images(
    char_ids: Sequence[str],
    char_anchor_crops: Dict[str, np.ndarray],
    scene_id: Optional[int] = None,
    scene_anchor_crops: Optional[Dict[int, np.ndarray]] = None,
    is_scene_anchor: bool = False,
    max_refs: int = 3,
    char_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    pan_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[np.ndarray], List[str], bool]:
    """Select up to `max_refs` character + scene reference images for FLUX.3 Klein Pass 2."""
    refs: List[np.ndarray] = []
    ref_cids: List[str] = []
    reserve_scene = bool(
        not is_scene_anchor
        and scene_id is not None
        and scene_anchor_crops is not None
        and scene_id in scene_anchor_crops
        and scene_anchor_crops[scene_id] is not None
        and scene_anchor_crops[scene_id].size > 0
    )
    max_char_refs = max(1, max_refs - (1 if reserve_scene else 0)) if max_refs > 0 else 0
    cid_to_box: Dict[str, Tuple[int, int, int, int]] = {}
    if char_boxes is not None:
        for cid, cb in zip(char_ids, char_boxes):
            if cid not in cid_to_box:
                cid_to_box[cid] = cb

    for cid in dict.fromkeys(char_ids):
        if len(refs) >= max_char_refs:
            break
        if not _passes_framing_gate(cid_to_box.get(cid), pan_size):
            continue
        crop = char_anchor_crops.get(cid)
        if crop is not None and crop.size > 0:
            refs.append(crop)
            ref_cids.append(cid)

    has_scene_ref = False
    if len(refs) < max_refs and reserve_scene and scene_anchor_crops is not None and scene_id is not None:
        refs.append(scene_anchor_crops[scene_id])
        has_scene_ref = True
    return refs, ref_cids, has_scene_ref


def _spatial_position_label(box: Tuple[int, int, int, int], pan_w: int) -> str:
    cx = 0.5 * (float(box[0]) + float(box[2])) / float(max(pan_w, 1))
    if cx < 0.36:
        return "on the left"
    if cx > 0.64:
        return "on the right"
    return "in the center"


def build_panel_prompt(
    char_ids: Sequence[str],
    has_bubbles: bool,
    descriptions: Dict[str, str],
    ref_char_ids: Sequence[str] = (),
    has_scene_ref: bool = False,
    has_drawn_scenery: bool = True,
    style_prompt: str = "",
    char_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    pan_size: Optional[Tuple[int, int]] = None,
) -> str:
    """Build FLUX.3 Klein native `<ref_image_k>` + `<obj_k>` affirmative colorization prompt."""
    clean_style = style_prompt.strip().rstrip(".")
    lead_style = clean_style if clean_style else "Full-color vivid anime film illustration with rich painted shading and balanced atmospheric lighting"

    # Build character entries sorted left-to-right (up to 4 characters per panel)
    entries: List[Tuple[str, Optional[Tuple[int, int, int, int]]]] = []
    seen_cids: set[str] = set()
    if char_boxes is not None and len(char_boxes) == len(char_ids):
        paired = [(cid, cb) for cid, cb in zip(char_ids, char_boxes)]
        paired.sort(key=lambda item: (0.5 * (item[1][0] + item[1][2]), item[1][1]))
        for cid, cb in paired:
            if cid not in seen_cids:
                seen_cids.add(cid)
                entries.append((cid, cb))
    else:
        for cid in char_ids:
            if cid not in seen_cids:
                seen_cids.add(cid)
                entries.append((cid, None))
    entries = entries[:4]

    ref_idx_map: Dict[str, int] = {cid: pos for pos, cid in enumerate(ref_char_ids, start=1)}
    layout_rows: List[Dict[str, Any]] = []
    char_clauses: List[str] = []
    pw, ph = (max(1, int(pan_size[0])), max(1, int(pan_size[1]))) if pan_size is not None else (0, 0)

    for idx_e, (cid, cb) in enumerate(entries, start=1):
        desc = descriptions.get(cid, _DEFAULT_PALETTE_HINTS[0][0])
        ref_tag = f" matching palette and character colors from <ref_image_{ref_idx_map[cid]}>" if cid in ref_idx_map else ""
        if cb is not None and pw > 0 and ph > 0:
            pos_lbl = _spatial_position_label(cb, pw)
            obj_id = f"obj_{idx_e}"
            x1, y1, x2, y2 = cb
            ymin = max(0, min(1000, int(round(1000.0 * y1 / ph))))
            xmin = max(0, min(1000, int(round(1000.0 * x1 / pw))))
            ymax = max(ymin, min(1000, int(round(1000.0 * y2 / ph))))
            xmax = max(xmin, min(1000, int(round(1000.0 * x2 / pw))))
            layout_rows.append({"id": obj_id, "bbox": [ymin, xmin, ymax, xmax], "desc": desc})
            char_clauses.append(f"<{obj_id}> {pos_lbl} has {desc}{ref_tag}")
        else:
            char_clauses.append(f"character {cid} has {desc}{ref_tag}")

    scene_clause = ""
    if has_scene_ref:
        scene_ref_idx = 1 + len(ref_char_ids)
        scene_clause = f" Ambient lighting and color mood follow <ref_image_{scene_ref_idx}>."

    bg_clause = (
        "Every garment, hair lock, skin surface, prop, ground, foliage, sky, wood, and background plane is richly colored with cohesive directional lighting and smooth cel-to-painterly shading."
        if has_drawn_scenery
        else "Every character garment, hair lock, skin surface, and drawn interior detail is vividly colored with soft warm atmospheric indoor backdrop tones."
    )
    bubble_clause = " Leave printed dialogue typography clean and undisturbed." if has_bubbles else ""

    prompt = (
        f"{lead_style} faithfully colorizing the complete illustration in <ref_image_0>, "
        "preserving every exact ink line, anatomy, expression, perspective, and composition from <ref_image_0>. "
        f"{bg_clause} "
        "Smooth natural warm skin shading extends evenly across faces, noses, cheeks, necks, and hands, "
        "and every hair lock is fully colored in its character hue."
        f"{bubble_clause}{scene_clause}"
    )
    if char_clauses:
        prompt += f" Characters: {'; '.join(char_clauses)}."
    if layout_rows:
        prompt += " " + json.dumps(layout_rows, ensure_ascii=False)
    return prompt


def run_chapter_pipeline(
    input_path: Path,
    output_dir: Path,
    models_dir: Optional[Path] = None,
    steps: int = 12,
    cfg: float = 1.0,
    seed: int = 42,
    max_side: int = 768,
    dpi: int = 300,
    include_cast_sheet: bool = True,
    two_page_right_layout: bool = True,
    max_pages: Optional[int] = None,
    style_prompt: str = "",
    progress_callback: Optional[Any] = None,
    phase1_only: bool = False,
    isolate_phases: bool = True,
    quant_mode: QuantMode = "hybrid",
    stitch_spreads: bool = True,
    chunk_size: int = 20,
    color_blend_mode: BlendMode = "hybrid",
) -> Dict[str, Any]:
    """Execute the full 6-stage MangaIRO-Studio pipeline with disk-backed low-RAM volume streaming."""
    t_run_start = time.perf_counter()
    telemetry = PipelineTelemetry(sample_interval_sec=0.5)

    def _emit_progress(
        stage: str, progress: float, message: str, extra: Optional[Dict[str, Any]] = None
    ) -> None:
        if progress_callback is None:
            return
        payload: Dict[str, Any] = {
            "stage": stage,
            "progress": round(float(max(0.0, min(1.0, progress))), 4),
            "message": message,
        }
        if extra:
            payload.update(extra)
        progress_callback(payload)

    output_dir = Path(output_dir)
    pages_out_dir = output_dir / "pages"
    refs_out_dir = output_dir / "refs"
    comp_out_dir = output_dir / "comparisons"
    cache_dir = output_dir / "_stage_cache"
    for d in (output_dir, pages_out_dir, refs_out_dir, comp_out_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    models_root = configure_model_environment(models_dir)
    model_status = verify_models_available(models_root)
    phase1_state_path = cache_dir / "phase1_state.pkl"
    phase1_bank_path = cache_dir / "phase1_bank.json"

    def _load_rgb(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def _load_gray(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            return np.asarray(im.convert("L"), dtype=np.uint8)

    def _load_mask(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            return (np.asarray(im, dtype=np.uint8) > 127).astype(np.uint8)

    def _sobel_edge_density(gray_arr: np.ndarray, mask: Optional[np.ndarray] = None, thresh: float = 30.0) -> float:
        if gray_arr.size < 64 or gray_arr.shape[0] < 3 or gray_arr.shape[1] < 3:
            return 0.0
        try:
            import cv2  # type: ignore

            g_f = gray_arr.astype(np.float32)
            gx = cv2.Sobel(g_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g_f, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
        except ImportError:
            g_f = gray_arr.astype(np.float32)
            gy, gx = np.gradient(g_f)
            mag = np.hypot(gx, gy) * 2.0
        if mask is not None:
            sel = mask > 0
            if int(np.count_nonzero(sel)) < 64:
                return 0.0
            return float(np.mean(mag[sel] > thresh))
        return float(np.mean(mag > thresh))

    def _expand_panel_bbox_for_popout(
        p_box: BoundingBox,
        matched_char_boxes: Sequence[BoundingBox],
        page_w: int,
        page_h: int,
    ) -> BoundingBox:
        if not matched_char_boxes:
            return p_box
        max_pad = min(32, max(6, int(round(0.06 * min(p_box.width, p_box.height)))))
        x1, y1, x2, y2 = p_box.x1, p_box.y1, p_box.x2, p_box.y2
        for cb in matched_char_boxes:
            if cb.x1 < x1 and (x1 - cb.x1) <= max_pad:
                x1 = max(0, cb.x1)
            if cb.y1 < y1 and (y1 - cb.y1) <= max_pad:
                y1 = max(0, cb.y1)
            if cb.x2 > x2 and (cb.x2 - x2) <= max_pad:
                x2 = min(page_w, cb.x2)
            if cb.y2 > y2 and (cb.y2 - y2) <= max_pad:
                y2 = min(page_h, cb.y2)
        return BoundingBox(x1, y1, x2, y2)

    try:
        unpatched_phase1 = (
            (
                iter_chapter_pages,
                MagiV3Analyzer,
                ComicTextDetectorWrapper,
                ToonOutSegmenter,
                DINOv3Extractor,
                InsightFaceExtractor,
            )
            == _ORIG_PHASE1_SYMBOLS
            and iter_chapter_canvases is _ORIG_ITER_CANVASES
            and Flux3KleinColorizer is not None
        )

        if isolate_phases and not phase1_only and unpatched_phase1:
            cmd = [
                sys.executable,
                "-m",
                "mangairo_studio.cli",
                "--input",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--models-dir",
                str(models_root),
                "--dpi",
                str(dpi),
                "--quant-mode",
                str(quant_mode),
                "--chunk-size",
                str(chunk_size),
                "--phase1-only",
            ]
            if not stitch_spreads:
                cmd.append("--no-stitch-spreads")
            if style_prompt:
                cmd.extend(["--style", style_prompt])
            if max_pages is not None:
                cmd.extend(["--max-pages", str(max_pages)])
            subprocess.run(cmd, check=True)

        vram_mgr = TwoPhaseVRAMManager()
        official_char_cids: set[str] = set()
        char_anchor_crops: Dict[str, np.ndarray] = {}
        scene_anchor_crops: Dict[int, np.ndarray] = {}

        if not phase1_only and phase1_state_path.exists() and phase1_bank_path.exists():
            with phase1_state_path.open("rb") as fh:
                p1_state = pickle.load(fh)
            page_names = p1_state["page_names"]
            page_shapes = p1_state["page_shapes"]
            spread_metas: List[SpreadMetadata] = p1_state["spread_metas"]
            orig_page_names_per_canvas: List[Tuple[str, ...]] = p1_state["orig_page_names_per_canvas"]
            is_color_canvas: List[bool] = p1_state["is_color_canvas"]
            panel_records = p1_state["panel_records"]
            char_descriptions = p1_state["char_descriptions"]
            char_best_panel = p1_state["char_best_panel"]
            scene_groups = p1_state["scene_groups"]
            panel_to_scene: Dict[int, int] = p1_state["panel_to_scene"]
            official_char_ref_paths: Dict[str, str] = p1_state.get("official_char_ref_paths", {})
            for cid, rp in official_char_ref_paths.items():
                p_ref = Path(rp)
                if p_ref.exists():
                    char_anchor_crops[cid] = _load_rgb(p_ref)
                    official_char_cids.add(cid)
            telemetry.stages.extend(p1_state["telemetry_stages"])
            memory_bank = CharacterMemoryBank.load_from_disk(phase1_bank_path)
            del p1_state
        else:
            # Stage 1: Stream canvases with bounded 2-page spread lookahead + parallel FFT halftone descreening
            _emit_progress("stage1", 0.02, "Ingesting pages and running FFT halftone descreening...")
            page_names = []
            page_shapes = []
            spread_metas = []
            orig_page_names_per_canvas = []
            is_color_canvas = []
            raw_gray_stds: List[float] = []

            def _descreen_and_save(
                p_idx: int, raw_arr: np.ndarray, is_col: bool
            ) -> Tuple[int, Tuple[int, int], float]:
                raw_gray = raw_arr if raw_arr.ndim == 2 else np.mean(raw_arr[..., :3], axis=-1)
                raw_gray_u8 = np.clip(raw_gray, 0, 255).astype(np.uint8)
                g_std = float(np.std(raw_gray_u8))
                Image.fromarray(raw_gray_u8, mode="L").save(
                    cache_dir / f"raw_{p_idx:04d}.png", compress_level=1
                )
                if is_col:
                    col_rgb = (
                        raw_arr[..., :3].astype(np.uint8)
                        if raw_arr.ndim == 3
                        else np.stack([raw_gray_u8] * 3, axis=-1)
                    )
                    Image.fromarray(col_rgb, mode="RGB").save(
                        cache_dir / f"orig_col_{p_idx:04d}.png", compress_level=1
                    )
                    # Still save gray/lmap so perception sees clean luminance
                    gray_u8 = raw_gray_u8
                    lmap_u8 = raw_gray_u8
                else:
                    desc, lmap = descreen_page_image(raw_arr)
                    gray_u8 = (
                        desc.astype(np.uint8)
                        if desc.ndim == 2
                        else np.mean(desc[..., :3], axis=-1).astype(np.uint8)
                    )
                    lmap_u8 = lmap.astype(np.uint8)
                Image.fromarray(gray_u8, mode="L").save(
                    cache_dir / f"gray_{p_idx:04d}.png", compress_level=1
                )
                Image.fromarray(lmap_u8, mode="L").save(
                    cache_dir / f"lmap_{p_idx:04d}.png", compress_level=1
                )
                return p_idx, (int(gray_u8.shape[0]), int(gray_u8.shape[1])), g_std

            s1_workers = min(6, max(2, os.cpu_count() or 4))
            with telemetry.stage("stage1_ingest_and_descreen") as s1_m:
                with ThreadPoolExecutor(max_workers=s1_workers) as pool:
                    pending: List[Any] = []
                    results_map: Dict[int, Tuple[Tuple[int, int], float]] = {}

                    for p_idx, (name, raw, sp_meta, orig_names) in enumerate(
                        iter_chapter_canvases(
                            Path(input_path),
                            dpi=dpi,
                            max_pages=max_pages,
                            stitch_spreads=stitch_spreads,
                        )
                    ):
                        page_names.append(name)
                        spread_metas.append(sp_meta)
                        orig_page_names_per_canvas.append(orig_names)
                        is_col = bool(p_idx < 5 and is_official_color_page(raw))
                        is_color_canvas.append(is_col)
                        pending.append(pool.submit(_descreen_and_save, p_idx, raw, is_col))
                        if len(pending) >= s1_workers:
                            fut = pending.pop(0)
                            r_i, r_shape, r_std = fut.result()
                            results_map[r_i] = (r_shape, r_std)

                    for fut in pending:
                        r_i, r_shape, r_std = fut.result()
                        results_map[r_i] = (r_shape, r_std)

                    for p_idx in range(len(page_names)):
                        r_shape, r_std = results_map[p_idx]
                        page_shapes.append(r_shape)
                        raw_gray_stds.append(r_std)
                gc.collect()
                s1_m.extra["pages_loaded"] = len(page_names)
                s1_m.extra["spreads_stitched"] = sum(1 for m in spread_metas if m.is_stitched_spread)
                s1_m.extra["official_color_pages"] = sum(1 for c in is_color_canvas if c)
            _emit_progress(
                "stage1",
                0.15,
                f"Prepared {len(page_names)} canvases ({s1_m.extra['official_color_pages']} color, "
                f"{s1_m.extra['spreads_stitched']} spreads).",
            )

            # Split Phase I: Phase I-A (Magi v3 layout/detection) -> unload -> Phase I-B (CTD, ToonOut, DINOv3, Face)
            vram_mgr.start_phase1_perception()
            memory_bank = CharacterMemoryBank(face_threshold=0.74, no_face_threshold=0.75)
            panel_records = []
            char_descriptions = {}
            char_best_panel = {}
            layouts_by_page: List[PageLayoutGraph] = []

            with telemetry.stage("stage2_3_perception_and_reid") as s23_m:
                # --- Phase I-A: Magi v3 only (batch size 2 for low 8 GB VRAM) ---
                _emit_progress("phase1a_magi", 0.18, "Phase I-A: Detecting panels and characters with Magi v3...")
                magi = MagiV3Analyzer(models_root)
                try:
                    magi_batch = 2
                    for b_start in range(0, len(page_names), magi_batch):
                        b_end = min(len(page_names), b_start + magi_batch)
                        batch_rgbs: List[np.ndarray] = []
                        for p_idx in range(b_start, b_end):
                            g_arr = _load_gray(cache_dir / f"gray_{p_idx:04d}.png")
                            batch_rgbs.append(np.stack([g_arr] * 3, axis=-1))

                        layouts = magi.analyze_pages_batch(batch_rgbs, run_ocr=False)
                        for local_i, layout in enumerate(layouts):
                            if (
                                len(layout.text_blocks) >= 2
                                and len(layout.characters) == 0
                                and hasattr(magi, "detect_panel_fallback")
                            ):
                                pil_img = Image.fromarray(batch_rgbs[local_i]).convert("RGB")
                                rec_boxes: List[BoundingBox] = []
                                rec_embeds: List[np.ndarray] = []
                                for p_box in layout.panels_r2l:
                                    fb_boxes, fb_embeds = magi.detect_panel_fallback(pil_img, p_box)
                                    rec_boxes.extend(fb_boxes)
                                    rec_embeds.extend(fb_embeds)
                                if rec_boxes:
                                    layout.characters.extend(rec_boxes)
                                    layout.character_embeddings.extend(rec_embeds)
                                    while len(layout.character_cluster_labels) < len(layout.characters):
                                        layout.character_cluster_labels.append(-1)
                            layouts_by_page.append(layout)
                        del batch_rgbs
                finally:
                    if hasattr(magi, "unload"):
                        magi.unload()
                    del magi
                    vram_mgr.teardown_active_phase()
                    gc.collect()

                # --- Phase I-B: CTD + ToonOut + DINOv3 + SCRFD/ArcFace + optional AnimeFace ---
                _emit_progress(
                    "phase1b_seg_reid",
                    0.30,
                    "Phase I-B: Segmenting characters, isolating bubbles, and extracting dual-view Re-ID embeddings...",
                )
                vram_mgr.start_phase1_perception()
                ctd = ComicTextDetectorWrapper(models_root)
                toonout = ToonOutSegmenter(models_root)
                dino = DINOv3Extractor(models_root)
                insightface = InsightFaceExtractor(models_root)
                anime_face = AnimeFaceDetectorONNX(models_root)
                if hasattr(ctd, "load"):
                    ctd.load()
                if hasattr(toonout, "load"):
                    toonout.load()
                if hasattr(anime_face, "load") and getattr(anime_face, "available", False):
                    anime_face.load()

                observations: List[CharacterObservation] = []
                obs_raw_quality: Dict[int, float] = {}
                obs_has_face: Dict[int, bool] = {}

                try:
                    for p_idx in range(len(page_names)):
                        gray_page = _load_gray(cache_dir / f"gray_{p_idx:04d}.png")
                        rgb_page = np.stack([gray_page] * 3, axis=-1)
                        color_page_rgb: Optional[np.ndarray] = None
                        if is_color_canvas[p_idx] and (cache_dir / f"orig_col_{p_idx:04d}.png").exists():
                            color_page_rgb = _load_rgb(cache_dir / f"orig_col_{p_idx:04d}.png")
                        layout = layouts_by_page[p_idx]
                        ph, pw = gray_page.shape[:2]

                        bubble_mask, sfx_dilated, _ = ctd.build_bubble_and_sfx_masks(
                            gray_page, layout.text_blocks, layout.is_essential_text
                        )
                        Image.fromarray((bubble_mask > 0).astype(np.uint8) * 255, mode="L").save(
                            cache_dir / f"bmask_{p_idx:04d}.png", compress_level=1
                        )

                        inpainted_page = (
                            pre_inpaint_sfx_telea(rgb_page, sfx_dilated)
                            if (not is_color_canvas[p_idx] and int(np.sum(sfx_dilated > 0)) > 0)
                            else rgb_page
                        )

                        is_single_fullpage_fallback = (
                            len(layout.panels_r2l) == 1
                            and layout.panels_r2l[0].width >= int(0.92 * pw)
                            and layout.panels_r2l[0].height >= int(0.92 * ph)
                        )
                        page_edge_density = _sobel_edge_density(gray_page)
                        is_low_contrast_divider = bool(
                            is_single_fullpage_fallback
                            and len(layout.characters) == 0
                            and raw_gray_stds[p_idx] < 38.0
                            and page_edge_density < 0.015
                        )

                        # Suppress nested duplicate boxes on the same character (e.g., upper-bust inside full-body)
                        dedup_char_indices: List[int] = []
                        sorted_by_area = sorted(
                            range(len(layout.characters)),
                            key=lambda idx_b: layout.characters[idx_b].area,
                            reverse=True,
                        )
                        for c_idx in sorted_by_area:
                            cb = layout.characters[c_idx]
                            is_nested_dup = False
                            for kept_idx in dedup_char_indices:
                                kb = layout.characters[kept_idx]
                                ix1, iy1 = max(cb.x1, kb.x1), max(cb.y1, kb.y1)
                                ix2, iy2 = min(cb.x2, kb.x2), min(cb.y2, kb.y2)
                                if ix2 > ix1 and iy2 > iy1:
                                    inter = (ix2 - ix1) * (iy2 - iy1)
                                    if inter >= 0.72 * max(cb.area, 1):
                                        is_nested_dup = True
                                        break
                            if not is_nested_dup:
                                dedup_char_indices.append(c_idx)
                        dedup_char_indices.sort()

                        kept_c_indices: List[int] = []
                        kept_char_boxes: List[BoundingBox] = []
                        if not is_low_contrast_divider:
                            for c_idx in dedup_char_indices:
                                c_box = layout.characters[c_idx]
                                if c_box.width < 24 or c_box.height < 32 or c_box.area < 900:
                                    continue
                                kept_c_indices.append(c_idx)
                                kept_char_boxes.append(c_box)

                        # Detect faces once per page with SCRFD (+ 5-pt ArcFace alignment per box)
                        page_faces: List[Any] = []
                        if kept_char_boxes and hasattr(insightface, "detect_faces_on_page"):
                            page_faces = insightface.detect_faces_on_page(rgb_page)
                        anime_faces: List[Tuple[Tuple[int, int, int, int], float]] = []
                        if (
                            kept_char_boxes
                            and getattr(anime_face, "available", False)
                            and hasattr(anime_face, "detect_faces")
                        ):
                            anime_faces = anime_face.detect_faces(rgb_page)

                        # Batch ToonOut character matting across the whole page
                        if kept_char_boxes:
                            if hasattr(toonout, "segment_characters_batch"):
                                char_masks_full = toonout.segment_characters_batch(
                                    rgb_page, kept_char_boxes, bubble_mask=bubble_mask
                                )
                            else:
                                char_masks_full = [
                                    toonout.segment_character_in_box(
                                        rgb_page, cb, bubble_mask=bubble_mask
                                    )
                                    for cb in kept_char_boxes
                                ]
                        else:
                            char_masks_full = []

                        # Assign each kept character box to its best panel index for speaker continuity
                        char_obs_ids_page: List[int] = []
                        char_raw_quals_page: List[float] = []
                        speaker_target_indices = set(layout.speaker_links.values())

                        for vc_i, (c_idx, c_box, cmask) in enumerate(
                            zip(kept_c_indices, kept_char_boxes, char_masks_full)
                        ):
                            c_crop = rgb_page[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                            m_crop = cmask[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                            if hasattr(insightface, "extract_for_character_box"):
                                v_face, has_face = insightface.extract_for_character_box(
                                    rgb_page, c_box, page_faces
                                )
                            else:
                                v_face, has_face = insightface.extract(
                                    c_crop, allow_upper_head_fallback=False
                                )
                            has_anime_face = False
                            for (afx1, afy1, afx2, afy2), _ in anime_faces:
                                ix1, iy1 = max(c_box.x1, afx1), max(c_box.y1, afy1)
                                ix2, iy2 = min(c_box.x2, afx2), min(c_box.y2, afy2)
                                if ix2 > ix1 and iy2 > iy1:
                                    f_area = max(1, (afx2 - afx1) * (afy2 - afy1))
                                    if (ix2 - ix1) * (iy2 - iy1) >= 0.45 * f_area:
                                        has_anime_face = True
                                        break

                            if hasattr(dino, "extract_head_and_body"):
                                v_dino_head, v_dino_body = dino.extract_head_and_body(
                                    c_crop, mask=m_crop
                                )
                            else:
                                v_dino_body = dino.extract(c_crop, mask=m_crop)
                                v_dino_head = v_dino_body

                            v_magi = (
                                layout.character_embeddings[c_idx]
                                if c_idx < len(layout.character_embeddings)
                                else np.zeros(256, dtype=np.float32)
                            )
                            q_raw = compute_anchor_quality_score(
                                c_crop,
                                m_crop,
                                has_frontal_face=(has_face or has_anime_face),
                                is_solo=False,
                            )
                            magi_lbl = (
                                int(layout.character_cluster_labels[c_idx])
                                if c_idx < len(layout.character_cluster_labels)
                                else -1
                            )

                            best_pan_idx = 0
                            best_ov = -1
                            for pan_i, pb in enumerate(layout.panels_r2l):
                                ix1, iy1 = max(pb.x1, c_box.x1), max(pb.y1, c_box.y1)
                                ix2, iy2 = min(pb.x2, c_box.x2), min(pb.y2, c_box.y2)
                                if ix2 > ix1 and iy2 > iy1:
                                    ov = (ix2 - ix1) * (iy2 - iy1)
                                    if ov > best_ov:
                                        best_ov = ov
                                        best_pan_idx = pan_i

                            garment_desc = _garment_tone_clause(
                                c_crop, m_crop, style_prompt=style_prompt
                            )
                            obs_desc = ""
                            obs_swatches: Dict[str, List[int]] = {}
                            obs_ref_crop: Optional[np.ndarray] = None
                            if color_page_rgb is not None:
                                box_tuple = (c_box.x1, c_box.y1, c_box.x2, c_box.y2)
                                obs_ref_crop = mask_character_crop_on_neutral_gray(
                                    color_page_rgb, box_tuple, m_crop
                                )
                                obs_desc, obs_swatches = classify_observed_char_palette(
                                    color_page_rgb,
                                    box_tuple,
                                    m_crop,
                                    fallback_desc=garment_desc,
                                    style_prompt=style_prompt,
                                )

                            obs_id = len(observations)
                            observations.append(
                                CharacterObservation(
                                    obs_id=obs_id,
                                    page_idx=p_idx,
                                    panel_idx=best_pan_idx,
                                    magi_local_label=magi_lbl,
                                    v_magi=np.asarray(v_magi, dtype=np.float32),
                                    v_dino_body=np.asarray(v_dino_body, dtype=np.float32),
                                    v_dino_head=np.asarray(v_dino_head, dtype=np.float32),
                                    v_face=(
                                        np.asarray(v_face, dtype=np.float32)
                                        if v_face is not None
                                        else None
                                    ),
                                    has_face=bool(has_face),
                                    quality_score=float(q_raw),
                                    speaker_linked_prev_panel=bool(
                                        c_idx in speaker_target_indices and best_pan_idx > 0
                                    ),
                                    garment_desc=garment_desc,
                                    is_official_color=bool(color_page_rgb is not None),
                                    observed_color_desc=obs_desc,
                                    observed_swatches=obs_swatches,
                                    ref_crop_rgb=obs_ref_crop,
                                )
                            )
                            obs_raw_quality[obs_id] = float(q_raw)
                            obs_has_face[obs_id] = bool(has_face)
                            char_obs_ids_page.append(obs_id)
                            char_raw_quals_page.append(float(q_raw))

                        for pan_idx, p_box in enumerate(layout.panels_r2l):
                            r_idx = len(panel_records)
                            matched_boxes_raw: List[BoundingBox] = []
                            matched_vc_indices: List[int] = []
                            for vc_idx, c_box in enumerate(kept_char_boxes):
                                ix1, iy1 = max(p_box.x1, c_box.x1), max(p_box.y1, c_box.y1)
                                ix2, iy2 = min(p_box.x2, c_box.x2), min(p_box.y2, c_box.y2)
                                if ix2 > ix1 and iy2 > iy1:
                                    overlap_area = (ix2 - ix1) * (iy2 - iy1)
                                    if overlap_area >= 0.25 * max(c_box.area, 1):
                                        matched_boxes_raw.append(c_box)
                                        matched_vc_indices.append(vc_idx)

                            eff_box = _expand_panel_bbox_for_popout(p_box, matched_boxes_raw, pw, ph)
                            pan_rgb = inpainted_page[eff_box.y1 : eff_box.y2, eff_box.x1 : eff_box.x2]
                            pan_w = eff_box.x2 - eff_box.x1
                            pan_h = eff_box.y2 - eff_box.y1
                            pan_mask = np.ones((pan_h, pan_w), dtype=np.uint8)
                            pan_bubble = bubble_mask[eff_box.y1 : eff_box.y2, eff_box.x1 : eff_box.x2]

                            pan_char_obs_ids: List[int] = []
                            pan_char_masks: List[np.ndarray] = []
                            pan_char_boxes: List[Tuple[int, int, int, int]] = []
                            pan_char_quals: List[float] = []
                            for vc_idx, c_box in zip(matched_vc_indices, matched_boxes_raw):
                                ix1, iy1 = max(eff_box.x1, c_box.x1), max(eff_box.y1, c_box.y1)
                                ix2, iy2 = min(eff_box.x2, c_box.x2), min(eff_box.y2, c_box.y2)
                                if ix2 > ix1 and iy2 > iy1:
                                    pan_char_obs_ids.append(char_obs_ids_page[vc_idx])
                                    pan_char_quals.append(char_raw_quals_page[vc_idx])
                                    cm = char_masks_full[vc_idx][
                                        eff_box.y1 : eff_box.y2, eff_box.x1 : eff_box.x2
                                    ]
                                    pan_char_masks.append(cm)
                                    pan_char_boxes.append(
                                        (
                                            ix1 - eff_box.x1,
                                            iy1 - eff_box.y1,
                                            ix2 - eff_box.x1,
                                            iy2 - eff_box.y1,
                                        )
                                    )

                            bg_mask, clean_char_masks = compute_panel_background_mask(
                                pan_mask, pan_bubble, pan_char_masks
                            )
                            bg_emb = dino.extract(pan_rgb, mask=bg_mask)

                            cropped_cmasks: List[np.ndarray] = [
                                cm[cb[1] : cb[3], cb[0] : cb[2]].copy()
                                for cm, cb in zip(clean_char_masks, pan_char_boxes)
                            ]

                            Image.fromarray(pan_rgb.astype(np.uint8), mode="RGB").save(
                                cache_dir / f"bw_{r_idx:05d}.png", compress_level=1
                            )
                            Image.fromarray((bg_mask > 0).astype(np.uint8) * 255, mode="L").save(
                                cache_dir / f"bg_{r_idx:05d}.png", compress_level=1
                            )

                            is_splash = (pan_w * pan_h) >= int(0.60 * pw * ph)
                            pan_gray_cur = gray_page[eff_box.y1 : eff_box.y2, eff_box.x1 : eff_box.x2]
                            has_drawn_scenery = bool(
                                _sobel_edge_density(pan_gray_cur, mask=bg_mask, thresh=30.0) >= 0.015
                            )
                            panel_records.append(
                                {
                                    "page_idx": p_idx,
                                    "panel_idx": pan_idx,
                                    "bbox": eff_box,
                                    "bw_path": cache_dir / f"bw_{r_idx:05d}.png",
                                    "bg_path": cache_dir / f"bg_{r_idx:05d}.png",
                                    "col_path": cache_dir / f"col_{r_idx:05d}.png",
                                    "bg_emb": bg_emb,
                                    "char_obs_ids": pan_char_obs_ids,
                                    "char_ids": [],
                                    "char_quals": pan_char_quals,
                                    "char_masks_cropped": cropped_cmasks,
                                    "char_boxes": pan_char_boxes,
                                    "pan_size": (pan_w, pan_h),
                                    "has_drawn_scenery": has_drawn_scenery,
                                    "has_bubbles": bool(np.any(pan_bubble > 0)),
                                    "is_splash": bool(is_splash),
                                    "max_side": max_side if is_splash else min(max_side, 640),
                                    "prompt": "",
                                    "bucket": assign_resolution_bucket(pan_w, pan_h),
                                    "skip_diffusion": bool(
                                        is_low_contrast_divider or is_color_canvas[p_idx]
                                    ),
                                    "is_color_canvas": bool(is_color_canvas[p_idx]),
                                }
                            )
                        del gray_page, rgb_page, color_page_rgb, bubble_mask, sfx_dilated, inpainted_page
                finally:
                    for obj in (ctd, toonout, dino, insightface, anime_face):
                        if hasattr(obj, "unload"):
                            obj.unload()
                    del ctd, toonout, dino, insightface, anime_face
                    vram_mgr.teardown_active_phase()
                    gc.collect()

                # Global volume-wide ABTT mean-centered constrained clustering
                obs_to_cid = memory_bank.cluster_volume_observations(observations)
                obs_by_cid: Dict[str, List[CharacterObservation]] = {}
                for obs in observations:
                    cid = obs_to_cid.get(obs.obs_id)
                    if cid is not None:
                        obs_by_cid.setdefault(cid, []).append(obs)

                official_char_ref_paths = {}
                for cid, members in obs_by_cid.items():
                    official_members = [m for m in members if m.is_official_color and m.observed_color_desc]
                    if official_members:
                        rep = max(official_members, key=lambda m: m.quality_score)
                        char_descriptions[cid] = rep.observed_color_desc
                        if rep.ref_crop_rgb is not None and rep.ref_crop_rgb.size > 0:
                            ref_img_path = refs_out_dir / f"{cid}_ref.png"
                            Image.fromarray(rep.ref_crop_rgb, mode="RGB").save(ref_img_path, compress_level=1)
                            char_anchor_crops[cid] = rep.ref_crop_rgb.copy()
                            official_char_cids.add(cid)
                            official_char_ref_paths[cid] = str(ref_img_path)
                            if cid in memory_bank.clusters:
                                memory_bank.clusters[cid].payload.canonical_ref_image_path = str(ref_img_path)
                    else:
                        rep = max(members, key=lambda m: m.quality_score)
                        rank_num = int(cid.split("_")[-1]) - 1 if "_" in cid and cid.split("_")[-1].isdigit() else 0
                        base_desc, default_hsv = _DEFAULT_PALETTE_HINTS[rank_num % len(_DEFAULT_PALETTE_HINTS)]
                        hair_skin = base_desc.rsplit(",", 1)[0]
                        cloth_clause = rep.garment_desc or base_desc.rsplit(",", 1)[-1].strip()
                        char_descriptions[cid] = f"{hair_skin}, {cloth_clause}"
                        if cid in memory_bank.clusters and not rep.observed_swatches:
                            memory_bank.clusters[cid].payload.hsv_palette = dict(default_hsv)

                # Clear image references inside observations before GC
                for obs in observations:
                    obs.ref_crop_rgb = None
                del observations

                for r_idx, rec in enumerate(panel_records):
                    mapped_ids: List[str] = []
                    mapped_boxes: List[Tuple[int, int, int, int]] = []
                    mapped_masks: List[np.ndarray] = []
                    mapped_quals: List[float] = []
                    for oid, cb, cm, qr in zip(
                        rec["char_obs_ids"],
                        rec["char_boxes"],
                        rec["char_masks_cropped"],
                        rec["char_quals"],
                    ):
                        cid = obs_to_cid.get(oid)
                        if cid is not None:
                            mapped_ids.append(cid)
                            mapped_boxes.append(cb)
                            mapped_masks.append(cm)
                            mapped_quals.append(qr)
                    rec["char_ids"] = mapped_ids
                    rec["char_boxes"] = mapped_boxes
                    rec["char_masks_cropped"] = mapped_masks
                    rec["char_quals"] = mapped_quals
                    rec["char_obs_ids"] = []

                    if rec["skip_diffusion"] or rec["is_color_canvas"]:
                        continue
                    solo_mult = 1.35 if len(set(mapped_ids)) == 1 else 1.0
                    for cid, cb, q_raw in zip(mapped_ids, mapped_boxes, mapped_quals):
                        if (cb[2] - cb[0]) < 16 or (cb[3] - cb[1]) < 16:
                            continue
                        score = float(q_raw) * solo_mult
                        prev = char_best_panel.get(cid)
                        if prev is None or score > prev[0]:
                            char_best_panel[cid] = (score, r_idx)

                scene_groups = group_panels_into_scenes(
                    [rec["bg_emb"] for rec in panel_records],
                    sim_threshold=0.74,
                    lookback_window=8,
                )
                panel_to_scene = {}
                for s_idx, member_idxs in enumerate(scene_groups):
                    for m_idx in member_idxs:
                        panel_to_scene[m_idx] = s_idx
                for rec in panel_records:
                    rec["bg_emb"] = None
                    rec["char_quals"] = []

                memory_bank.save_to_qdrant(output_dir / "qdrant_characters")

                s23_m.extra["panels_detected"] = len(panel_records)
                s23_m.extra["scenes_grouped"] = len(scene_groups)
                s23_m.extra["characters_tracked"] = len(memory_bank.clusters)
                s23_m.extra["official_color_chars_harvested"] = len(official_char_cids)
                print(
                    f"[Stage 2/3] Detected {len(panel_records)} panels across {len(page_names)} canvases | "
                    f"{len(scene_groups)} scenes | {len(memory_bank.clusters)} characters tracked "
                    f"({len(official_char_cids)} from official color pages)",
                    flush=True,
                )

            if phase1_only:
                memory_bank.save_to_disk(phase1_bank_path)
                with phase1_state_path.open("wb") as fh:
                    pickle.dump(
                        {
                            "page_names": page_names,
                            "page_shapes": page_shapes,
                            "spread_metas": spread_metas,
                            "orig_page_names_per_canvas": orig_page_names_per_canvas,
                            "is_color_canvas": is_color_canvas,
                            "panel_records": panel_records,
                            "char_descriptions": char_descriptions,
                            "char_best_panel": char_best_panel,
                            "scene_groups": scene_groups,
                            "panel_to_scene": panel_to_scene,
                            "official_char_ref_paths": official_char_ref_paths,
                            "telemetry_stages": telemetry.stages,
                        },
                        fh,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                return {"phase1_state": str(phase1_state_path)}

        # Seed initial scene anchors from official color pages if present
        for s_idx, member_idxs in enumerate(scene_groups):
            first_idx = member_idxs[0]
            rec0 = panel_records[first_idx]
            if rec0.get("is_color_canvas"):
                p_idx0 = rec0["page_idx"]
                col_p = cache_dir / f"orig_col_{p_idx0:04d}.png"
                if col_p.exists():
                    b0 = rec0["bbox"]
                    orig_col = _load_rgb(col_p)
                    scene_anchor_crops[s_idx] = orig_col[b0.y1 : b0.y2, b0.x1 : b0.x2].copy()

        # Build initial Pass 1 prompts using native <ref_image_0> + <obj_k> layout table
        for rec in panel_records:
            rec["prompt"] = build_panel_prompt(
                rec["char_ids"],
                rec["has_bubbles"],
                char_descriptions,
                has_drawn_scenery=rec.get("has_drawn_scenery", True),
                style_prompt=style_prompt,
                char_boxes=rec["char_boxes"],
                pan_size=rec["pan_size"],
            )

        # Phase II: Chunked Disk-Backed FLUX.3 Image Klein Hybrid/GGUF Colorization
        vram_mgr.start_phase2_colorization()
        colorizer = Flux3KleinColorizer(
            model_dir=models_root,
            steps=steps,
            cfg=cfg,
            seed=seed,
            enable_model_cpu_offload=True,
            enable_vae_tiling=True,
            quant_mode=quant_mode,
            ref_max_side=320,
            enable_small_batching=True,
        )

        recorded_char_anchors: set[str] = set(official_char_cids)
        panel_done: List[bool] = [False] * len(panel_records)

        def _record_char_anchors(
            r_idx: int, rec: Dict[str, Any], col_crop: np.ndarray, force: bool = False
        ) -> None:
            cmasks = rec.get("char_masks_cropped", [])
            for c_pos, (cid, cbox) in enumerate(zip(rec["char_ids"], rec["char_boxes"])):
                if cid in official_char_cids:
                    continue
                x1, y1, x2, y2 = cbox
                if x2 - x1 < 16 or y2 - y1 < 16:
                    continue
                best_idx = char_best_panel.get(cid, (-1.0, -1))[1]
                should_lock = (r_idx == best_idx and cid not in recorded_char_anchors) or (
                    force and cid not in recorded_char_anchors
                )
                if not should_lock:
                    continue
                recorded_char_anchors.add(cid)
                cmask = cmasks[c_pos] if c_pos < len(cmasks) else None
                masked_crop = mask_character_crop_on_neutral_gray(col_crop, cbox, cmask)
                char_anchor_crops[cid] = masked_crop
                observed_desc, observed_swatches = classify_observed_char_palette(
                    col_crop,
                    cbox,
                    cmask,
                    fallback_desc=char_descriptions.get(cid, ""),
                    style_prompt=style_prompt,
                )
                if observed_desc:
                    char_descriptions[cid] = observed_desc
                ref_img_path = refs_out_dir / f"{cid}_ref.png"
                Image.fromarray(masked_crop, mode="RGB").save(ref_img_path, compress_level=1)
                if cid in memory_bank.clusters:
                    memory_bank.clusters[cid].payload.canonical_ref_image_path = str(ref_img_path)
                    if observed_swatches:
                        memory_bank.clusters[cid].payload.hsv_palette.update(observed_swatches)

            s_id = panel_to_scene.get(r_idx)
            if (
                s_id is not None
                and s_id not in scene_anchor_crops
                and scene_groups[s_id][0] == r_idx
            ):
                scene_anchor_crops[s_id] = col_crop.copy()

        def _run_colorize_pass(
            pass_indices: List[int],
            reference_lists: Optional[List[List[np.ndarray]]] = None,
            item_steps: Optional[List[int]] = None,
            seeds_override: Optional[List[int]] = None,
            record_anchors: bool = True,
            stage_tag: str = "stage4",
            prog_start: float = 0.40,
            prog_end: float = 0.80,
        ) -> None:
            if not pass_indices:
                return
            refs_for_pass = (
                reference_lists if reference_lists is not None else [[] for _ in pass_indices]
            )
            eff_seeds = seeds_override if seeds_override is not None else [seed + i for i in pass_indices]

            def _on_chunk_complete(start: int, end: int, chunk_outs: List[np.ndarray]) -> None:
                for idx, col_crop in zip(pass_indices[start:end], chunk_outs):
                    rec = panel_records[idx]
                    Image.fromarray(col_crop, mode="RGB").save(rec["col_path"], compress_level=1)
                    panel_done[idx] = True
                    if record_anchors:
                        _record_char_anchors(idx, rec, col_crop)
                frac = float(end) / float(max(1, len(pass_indices)))
                _emit_progress(
                    stage_tag,
                    prog_start + frac * (prog_end - prog_start),
                    f"{stage_tag}: {end}/{len(pass_indices)} panels complete",
                )

            colorizer.colorize_batch(
                line_art_images=[panel_records[i]["bw_path"] for i in pass_indices],
                prompts=[panel_records[i]["prompt"] for i in pass_indices],
                reference_lists=refs_for_pass,
                max_side=max_side,
                seeds=eff_seeds,
                max_sides=[panel_records[i]["max_side"] for i in pass_indices],
                chunk_size=chunk_size,
                on_chunk_complete=_on_chunk_complete,
                item_steps=item_steps,
            )

        gc.collect()
        with telemetry.stage("stage4_colorization") as s4_m:
            try:
                t_p1 = time.perf_counter()
                # Pass 1 runs canonical anchors (excluding chars already harvested from official color pages)
                # plus non-character scene openers
                pass1_set = {
                    p_idx
                    for cid, (_, p_idx) in char_best_panel.items()
                    if cid not in official_char_cids
                }
                for member_idxs in scene_groups:
                    first_idx = member_idxs[0]
                    rec0 = panel_records[first_idx]
                    if not rec0["skip_diffusion"] and not rec0["char_ids"]:
                        pass1_set.add(first_idx)
                pass1_indices = sorted(
                    idx
                    for idx in pass1_set
                    if 0 <= idx < len(panel_records) and not panel_records[idx]["skip_diffusion"]
                )
                if not pass1_indices:
                    pass1_indices = [
                        idx for idx, rec in enumerate(panel_records) if not rec["skip_diffusion"]
                    ][:1]

                pass1_steps = [min(16, max(steps + 4, 12))] * len(pass1_indices)
                _emit_progress(
                    "stage4_pass1",
                    0.40,
                    f"Stage 4 Pass 1: Colorizing {len(pass1_indices)} canonical anchor/opener panels...",
                )
                print(
                    f"[Stage 4] Pass 1 starting ({len(pass1_indices)} anchor/opener panels, "
                    f"steps={pass1_steps[0] if pass1_steps else steps}, quant={quant_mode})...",
                    flush=True,
                )
                _run_colorize_pass(
                    pass1_indices,
                    item_steps=pass1_steps,
                    record_anchors=True,
                    stage_tag="stage4_pass1",
                    prog_start=0.40,
                    prog_end=0.56,
                )
                s4_m.extra["pass1_panels"] = len(pass1_indices)
                s4_m.extra["pass1_sec"] = round(time.perf_counter() - t_p1, 3)

                # Pass 2 re-enables masked neutral-gray character refs + scene anchor refs with framing gate
                t_p2 = time.perf_counter()
                pass2_indices = [
                    i
                    for i in range(len(panel_records))
                    if not panel_done[i] and not panel_records[i]["skip_diffusion"]
                ]
                pass2_refs: List[List[np.ndarray]] = []
                pass2_steps: List[int] = []
                for idx in pass2_indices:
                    rec = panel_records[idx]
                    s_id = panel_to_scene.get(idx)
                    is_s_anchor = bool(s_id is not None and scene_groups[s_id][0] == idx)
                    refs, ref_cids, has_scene = select_panel_reference_images(
                        char_ids=rec["char_ids"],
                        char_anchor_crops=char_anchor_crops,
                        scene_id=s_id,
                        scene_anchor_crops=scene_anchor_crops,
                        is_scene_anchor=is_s_anchor,
                        max_refs=3,
                        char_boxes=rec["char_boxes"],
                        pan_size=rec["pan_size"],
                    )
                    pass2_refs.append(refs)
                    rec["prompt"] = build_panel_prompt(
                        rec["char_ids"],
                        rec["has_bubbles"],
                        char_descriptions,
                        ref_char_ids=ref_cids,
                        has_scene_ref=has_scene,
                        has_drawn_scenery=rec.get("has_drawn_scenery", True),
                        style_prompt=style_prompt,
                        char_boxes=rec["char_boxes"],
                        pan_size=rec["pan_size"],
                    )
                    pass2_steps.append(
                        min(16, max(steps + 2, 12)) if rec.get("is_splash") else steps
                    )

                _emit_progress(
                    "stage4_pass2",
                    0.56,
                    f"Stage 4 Pass 2: Colorizing {len(pass2_indices)} panels with reference locking...",
                )
                print(
                    f"[Stage 4] Pass 2 starting ({len(pass2_indices)} remaining panels)...",
                    flush=True,
                )
                _run_colorize_pass(
                    pass2_indices,
                    reference_lists=pass2_refs,
                    item_steps=pass2_steps,
                    record_anchors=False,
                    stage_tag="stage4_pass2",
                    prog_start=0.56,
                    prog_end=0.78,
                )
                s4_m.extra["pass2_panels"] = len(pass2_indices)
                s4_m.extra["pass2_sec"] = round(time.perf_counter() - t_p2, 3)
                s4_m.extra["skipped_divider_panels"] = sum(
                    1 for r in panel_records if r["skip_diffusion"] and not r.get("is_color_canvas")
                )

                # Selective White-Void Retry: catch washed-out panels & retry with +4 steps and shifted seed
                t_retry = time.perf_counter()
                void_candidates: List[Tuple[float, int]] = []
                for idx, rec in enumerate(panel_records):
                    if not panel_done[idx] or rec["skip_diffusion"] or rec.get("is_color_canvas"):
                        continue
                    p_i = rec["page_idx"]
                    b = rec["bbox"]
                    col_arr = _load_rgb(rec["col_path"])
                    gray_crop = _load_gray(cache_dir / f"gray_{p_i:04d}.png")[b.y1 : b.y2, b.x1 : b.x2]
                    bmask_crop = _load_mask(cache_dir / f"bmask_{p_i:04d}.png")[b.y1 : b.y2, b.x1 : b.x2]
                    ratio = detect_white_void_ratio(col_arr, gray_crop, bubble_mask=bmask_crop)
                    if ratio > 0.42:
                        void_candidates.append((ratio, idx))

                void_candidates.sort(key=lambda pair: -pair[0])
                max_retries = max(2, int(0.15 * len(panel_records)))
                selected_retries = void_candidates[:max_retries]
                improved_count = 0
                if selected_retries:
                    retry_indices = [idx for _, idx in selected_retries]
                    old_ratios = {idx: ratio for ratio, idx in selected_retries}
                    prev_col_bytes: Dict[int, np.ndarray] = {
                        idx: _load_rgb(panel_records[idx]["col_path"]) for idx in retry_indices
                    }
                    retry_refs: List[List[np.ndarray]] = []
                    for idx in retry_indices:
                        rec = panel_records[idx]
                        s_id = panel_to_scene.get(idx)
                        is_s_anchor = bool(s_id is not None and scene_groups[s_id][0] == idx)
                        r_imgs, r_cids, has_scene = select_panel_reference_images(
                            char_ids=rec["char_ids"],
                            char_anchor_crops=char_anchor_crops,
                            scene_id=s_id,
                            scene_anchor_crops=scene_anchor_crops,
                            is_scene_anchor=is_s_anchor,
                            max_refs=3,
                            char_boxes=rec["char_boxes"],
                            pan_size=rec["pan_size"],
                        )
                        retry_refs.append(r_imgs)
                        rec["prompt"] = build_panel_prompt(
                            rec["char_ids"],
                            rec["has_bubbles"],
                            char_descriptions,
                            ref_char_ids=r_cids,
                            has_scene_ref=has_scene,
                            has_drawn_scenery=rec.get("has_drawn_scenery", True),
                            style_prompt=style_prompt,
                            char_boxes=rec["char_boxes"],
                            pan_size=rec["pan_size"],
                        )
                    retry_steps = [min(16, steps + 4)] * len(retry_indices)
                    retry_seeds = [seed + 7919 + idx for idx in retry_indices]
                    _emit_progress(
                        "stage4_retry",
                        0.78,
                        f"Stage 4 Retry: Re-rendering {len(retry_indices)} washed-out panels with higher steps...",
                    )
                    print(
                        f"[Stage 4] White-void retry for {len(retry_indices)} panels "
                        f"(steps={retry_steps[0]}, seed+7919)...",
                        flush=True,
                    )
                    _run_colorize_pass(
                        retry_indices,
                        reference_lists=retry_refs,
                        item_steps=retry_steps,
                        seeds_override=retry_seeds,
                        record_anchors=False,
                        stage_tag="stage4_retry",
                        prog_start=0.78,
                        prog_end=0.84,
                    )
                    for idx in retry_indices:
                        rec = panel_records[idx]
                        p_i = rec["page_idx"]
                        b = rec["bbox"]
                        new_col = _load_rgb(rec["col_path"])
                        gray_crop = _load_gray(cache_dir / f"gray_{p_i:04d}.png")[b.y1 : b.y2, b.x1 : b.x2]
                        bmask_crop = _load_mask(cache_dir / f"bmask_{p_i:04d}.png")[b.y1 : b.y2, b.x1 : b.x2]
                        new_ratio = detect_white_void_ratio(new_col, gray_crop, bubble_mask=bmask_crop)
                        if new_ratio < old_ratios[idx]:
                            improved_count += 1
                        else:
                            Image.fromarray(prev_col_bytes[idx], mode="RGB").save(
                                rec["col_path"], compress_level=1
                            )
                s4_m.extra["white_void_retried"] = len(selected_retries)
                s4_m.extra["white_void_improved"] = improved_count
                s4_m.extra["retry_sec"] = round(time.perf_counter() - t_retry, 3)
            finally:
                del colorizer
                vram_mgr.teardown_active_phase()
                del recorded_char_anchors, char_anchor_crops, scene_anchor_crops
                gc.collect()

            # Apply Reinhard scene illuminant transfer inside multi-panel scenes (skip official color pages)
            t_reinhard = time.perf_counter()
            for s_idx, member_idxs in enumerate(scene_groups):
                if len(member_idxs) <= 1:
                    continue
                anchor_idx = member_idxs[0]
                anchor_rec = panel_records[anchor_idx]
                if anchor_rec.get("is_color_canvas"):
                    p_i0 = anchor_rec["page_idx"]
                    col_p0 = cache_dir / f"orig_col_{p_i0:04d}.png"
                    if not col_p0.exists():
                        continue
                    b0 = anchor_rec["bbox"]
                    anchor_rgb = _load_rgb(col_p0)[b0.y1 : b0.y2, b0.x1 : b0.x2]
                elif panel_done[anchor_idx]:
                    anchor_rgb = _load_rgb(anchor_rec["col_path"])
                else:
                    continue
                anchor_bg_mask = _load_mask(anchor_rec["bg_path"])
                for m_idx in member_idxs[1:]:
                    m_rec = panel_records[m_idx]
                    if not panel_done[m_idx] or m_rec.get("is_color_canvas"):
                        continue
                    cur_rgb = _load_rgb(m_rec["col_path"])
                    cur_bg_mask = _load_mask(m_rec["bg_path"])
                    updated = apply_reinhard_scene_illuminant_transfer(
                        panel_rgb=cur_rgb,
                        anchor_rgb=anchor_rgb,
                        panel_bg_mask=cur_bg_mask,
                        anchor_bg_mask=anchor_bg_mask,
                        blend_weight=0.25,
                    )
                    Image.fromarray(updated, mode="RGB").save(m_rec["col_path"], compress_level=1)
            s4_m.extra["reinhard_sec"] = round(time.perf_counter() - t_reinhard, 3)

        # Stage 5: Parallel CPU line-art fusion & raw-scan zero-bleed bubble compositing
        _emit_progress("stage5", 0.85, "Stage 5: Fusing line art and restoring untouched speech bubbles...")
        color_page_paths: List[Path] = []
        bubble_chromas: List[float] = []
        edge_ssims: List[float] = []
        delta_es: Dict[str, float] = {}

        panels_by_page: Dict[int, List[int]] = {}
        for r_idx, rec in enumerate(panel_records):
            panels_by_page.setdefault(rec["page_idx"], []).append(r_idx)

        def _composite_one_page(
            p_idx: int,
        ) -> Tuple[int, Path, float, float, List[Tuple[str, np.ndarray, np.ndarray]]]:
            out_page_path = pages_out_dir / f"page_{p_idx + 1:03d}_color.png"
            raw_gray = _load_gray(cache_dir / f"raw_{p_idx:04d}.png")
            raw_rgb = np.stack([raw_gray] * 3, axis=-1)
            local_de_samples: List[Tuple[str, np.ndarray, np.ndarray]] = []

            if is_color_canvas[p_idx] and (cache_dir / f"orig_col_{p_idx:04d}.png").exists():
                final_page = _load_rgb(cache_dir / f"orig_col_{p_idx:04d}.png")
                Image.fromarray(final_page, mode="RGB").save(out_page_path, compress_level=1)
                strip = _make_comparison_strip(raw_rgb, final_page)
                Image.fromarray(strip, mode="RGB").save(
                    comp_out_dir / f"comparison_page_{p_idx + 1:03d}.png", compress_level=1
                )
                return p_idx, out_page_path, 0.0, 1.0, local_de_samples

            gray_page = _load_gray(cache_dir / f"gray_{p_idx:04d}.png")
            lmap = _load_gray(cache_dir / f"lmap_{p_idx:04d}.png")
            bmask = _load_mask(cache_dir / f"bmask_{p_idx:04d}.png")

            h, w = raw_rgb.shape[:2]
            page_color = raw_rgb.copy()
            written_mask = np.zeros((h, w), dtype=bool)
            panel_union = np.zeros((h, w), dtype=np.uint8)
            any_colored_panel = False

            # Paint larger panels first, smaller insets on top, preserving existing art against gutter margins
            p_r_indices = sorted(
                panels_by_page.get(p_idx, []),
                key=lambda ri: panel_records[ri]["bbox"].area,
                reverse=True,
            )
            for r_idx in p_r_indices:
                rec = panel_records[r_idx]
                b = rec["bbox"]
                panel_union[b.y1 : b.y2, b.x1 : b.x2] = 1
                if not panel_done[r_idx]:
                    continue
                any_colored_panel = True
                col_crop = _load_rgb(rec["col_path"])
                dst_written = written_mask[b.y1 : b.y2, b.x1 : b.x2]
                g_slice = gray_page[b.y1 : b.y2, b.x1 : b.x2]
                write_sel = (~dst_written) | (g_slice < 238)
                dst_view = page_color[b.y1 : b.y2, b.x1 : b.x2]
                dst_view[write_sel] = col_crop[write_sel]
                dst_written |= write_sel

                for cid, cbox, cropped_cm in zip(
                    rec["char_ids"], rec["char_boxes"], rec["char_masks_cropped"]
                ):
                    x1, y1, x2, y2 = cbox
                    if x2 > x1 and y2 > y1 and int(np.sum(cropped_cm > 0)) > 16:
                        local_de_samples.append((cid, col_crop[y1:y2, x1:x2].copy(), cropped_cm))

            if any_colored_panel:
                # Preserve every pixel outside detected panel bboxes verbatim from the raw scan
                gutter_mask = (panel_union == 0).astype(np.uint8)
                fused = fuse_luminance_line_art(
                    page_color,
                    lmap,
                    gamma=1.15,
                    blend_mode=color_blend_mode,
                    base_gray=raw_gray,
                )
                final_page = composite_zero_bleed_page(
                    orig_high_dpi=raw_rgb,
                    fused_color_rgb=fused,
                    bubble_mask=bmask,
                    gutter_mask=gutter_mask,
                )
            else:
                final_page = raw_rgb

            cab = compute_mean_bubble_chroma(final_page, bmask)
            essim = (
                compute_edge_ssim(raw_gray, final_page, bubble_mask=bmask)
                if any_colored_panel
                else 1.0
            )
            Image.fromarray(final_page, mode="RGB").save(out_page_path, compress_level=1)
            strip = _make_comparison_strip(raw_rgb, final_page)
            Image.fromarray(strip, mode="RGB").save(
                comp_out_dir / f"comparison_page_{p_idx + 1:03d}.png", compress_level=1
            )
            return p_idx, out_page_path, cab, essim, local_de_samples

        with telemetry.stage("stage5_fusion_and_composite") as s5_m:
            char_samples_for_delta_e: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
            s5_workers = min(4, max(1, os.cpu_count() or 2))
            with ThreadPoolExecutor(max_workers=s5_workers) as pool:
                comp_results = list(pool.map(_composite_one_page, range(len(page_names))))
            for p_idx, out_p, cab, essim, local_samples in comp_results:
                color_page_paths.append(out_p)
                bubble_chromas.append(cab)
                edge_ssims.append(essim)
                for cid, rgb_c, m_c in local_samples:
                    if len(char_samples_for_delta_e.get(cid, [])) < 6:
                        char_samples_for_delta_e.setdefault(cid, []).append((rgb_c, m_c))
            for rec in panel_records:
                rec["char_masks_cropped"] = []

            # Cross-page Delta E_2000 for recurring characters
            for cid, samples in char_samples_for_delta_e.items():
                if len(samples) >= 2:
                    anchor_rgb_c, anchor_m_c = samples[0]
                    vals = []
                    for other_rgb_c, other_m_c in samples[1:]:
                        if other_rgb_c.shape[:2] != anchor_rgb_c.shape[:2]:
                            resized_rgb = np.asarray(
                                Image.fromarray(other_rgb_c).resize(
                                    (anchor_rgb_c.shape[1], anchor_rgb_c.shape[0]),
                                    Image.Resampling.BILINEAR,
                                )
                            )
                            resized_m = np.asarray(
                                Image.fromarray(other_m_c).resize(
                                    (anchor_rgb_c.shape[1], anchor_rgb_c.shape[0]),
                                    Image.Resampling.NEAREST,
                                )
                            )
                            vals.append(
                                compute_character_delta_e2000(
                                    anchor_rgb_c, anchor_m_c, resized_rgb, resized_m
                                )
                            )
                        else:
                            vals.append(
                                compute_character_delta_e2000(
                                    anchor_rgb_c, anchor_m_c, other_rgb_c, other_m_c
                                )
                            )
                    delta_es[cid] = round(float(np.mean(vals)), 3)
            s5_m.extra["pages_composited"] = len(color_page_paths)
            del char_samples_for_delta_e
            gc.collect()

        # Stage 6: Split any stitched spreads back to match input page count, then assemble R2L PDF & CBZ
        _emit_progress("stage6", 0.93, "Stage 6: Splitting spreads and assembling lossless R2L PDF/CBZ...")
        with telemetry.stage("stage6_pdf_cbz_assembly") as s6_m:
            bank_path = output_dir / "character_memory_bank.json"
            memory_bank.save_to_disk(bank_path)

            final_pdf_page_paths: List[Path] = []
            bookmarks: List[ChapterBookmark] = []
            out_idx = 0
            for c_idx, canvas_path in enumerate(color_page_paths):
                sp_meta = spread_metas[c_idx]
                orig_names = orig_page_names_per_canvas[c_idx]
                if sp_meta.is_stitched_spread and len(orig_names) == 2:
                    canvas_rgb = _load_rgb(canvas_path)
                    page_r, page_l = split_stitched_spread(canvas_rgb, sp_meta)
                    pr_path = pages_out_dir / f"split_{c_idx + 1:03d}_r.png"
                    pl_path = pages_out_dir / f"split_{c_idx + 1:03d}_l.png"
                    Image.fromarray(page_r, mode="RGB").save(pr_path, compress_level=1)
                    Image.fromarray(page_l, mode="RGB").save(pl_path, compress_level=1)
                    final_pdf_page_paths.extend([pr_path, pl_path])
                    bookmarks.append(ChapterBookmark(f"Page {out_idx + 1}: {orig_names[0]}", out_idx))
                    bookmarks.append(ChapterBookmark(f"Page {out_idx + 2}: {orig_names[1]}", out_idx + 1))
                    out_idx += 2
                else:
                    final_pdf_page_paths.append(canvas_path)
                    label = orig_names[0] if orig_names else page_names[c_idx]
                    bookmarks.append(ChapterBookmark(f"Page {out_idx + 1}: {label}", out_idx))
                    out_idx += 1

            pdf_inputs: List[Any] = list(final_pdf_page_paths)
            cast_sheet_path: Optional[Path] = None
            if include_cast_sheet and page_shapes:
                ph, pw = page_shapes[0]
                sheet_w = max(pw, 1200)
                sheet_h = max(ph, int(round(sheet_w * (ph / max(pw, 1)))))
                cast_sheets = generate_character_cast_sheets(memory_bank, width=sheet_w, height=sheet_h)
                cast_paths: List[Path] = []
                cast_bookmarks: List[ChapterBookmark] = []
                for cs_idx, cs_img in enumerate(cast_sheets):
                    cs_path = (
                        output_dir / "character_cast_sheet.png"
                        if cs_idx == 0
                        else output_dir / f"character_cast_sheet_p{cs_idx + 1:02d}.png"
                    )
                    Image.fromarray(cs_img, mode="RGB").save(cs_path)
                    cast_paths.append(cs_path)
                    bm_title = (
                        "Dramatis Personae (Character Palette Index)"
                        if len(cast_sheets) == 1
                        else f"Dramatis Personae ({cs_idx + 1}/{len(cast_sheets)})"
                    )
                    cast_bookmarks.append(ChapterBookmark(bm_title, cs_idx))
                cast_sheet_path = cast_paths[0]
                shift = len(cast_paths)
                pdf_inputs = cast_paths + pdf_inputs
                bookmarks = cast_bookmarks + [
                    ChapterBookmark(bm.title, bm.page_index + shift) for bm in bookmarks
                ]

            pdf_out = output_dir / "chapter_colorized_r2l.pdf"
            cbz_out = output_dir / "chapter_colorized.cbz"
            assemble_lossless_r2l_manga_pdf(
                pages_rgb=pdf_inputs,
                output_pdf_path=pdf_out,
                dpi=dpi,
                bookmarks=bookmarks,
                two_page_right_layout=two_page_right_layout,
            )
            export_cbz_archive(pdf_inputs, cbz_out)
            pdf_meta = verify_manga_pdf_metadata(pdf_out)
            s6_m.extra["pdf_pages"] = len(pdf_inputs)

        total_sec = time.perf_counter() - t_run_start
        telemetry_summary = telemetry.build_summary(total_duration_sec=total_sec)

        report: Dict[str, Any] = {
            "input_path": str(input_path),
            "style_prompt": style_prompt,
            "quant_mode": quant_mode,
            "color_blend_mode": color_blend_mode,
            "output_pdf": str(pdf_out),
            "output_cbz": str(cbz_out),
            "cast_sheet_path": str(cast_sheet_path) if cast_sheet_path else None,
            "num_input_pages": len(final_pdf_page_paths),
            "num_canvases": len(color_page_paths),
            "num_panels": len(panel_records),
            "num_scenes": len(scene_groups),
            "num_characters_tracked": len(memory_bank.clusters),
            "mean_bubble_chroma_cab": round(float(np.mean(bubble_chromas)), 4) if bubble_chromas else 0.0,
            "per_page_bubble_chroma_cab": [round(x, 4) for x in bubble_chromas],
            "mean_edge_ssim": round(float(np.mean(edge_ssims)), 4) if edge_ssims else 1.0,
            "per_page_edge_ssim": [round(x, 4) for x in edge_ssims],
            "cross_page_character_delta_e2000": delta_es,
            "pdf_verification": pdf_meta,
            "models_verified_count": sum(1 for v in model_status.values() if v.get("exists")),
            **telemetry_summary,
        }
        (output_dir / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _emit_progress("complete", 1.0, "Completed colorization pipeline.", {"report": report})
        return report
    finally:
        if not phase1_only:
            shutil.rmtree(cache_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MangaIRO-Studio: 6-Stage Volume-Scale Manga PDF/CBZ Colorization Pipeline"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end 6-stage synthetic manga chapter demo and verify R2L PDF & 0.0 bubble bleed.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the interactive MangaIRO-Studio local web UI for custom aesthetic prompting & batch rendering.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for --ui local web server (default: 8765).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input B&W manhwa/manga chapter folder, PDF, or CBZ archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/chapter_colorized"),
        help="Directory for generated PDF, CBZ, pages, comparison strips, and metrics_report.json.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Root models directory (defaults to MANGAIRO_MODELS_DIR or D:\\models).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="",
        help="Custom look, color palette, lighting, and aesthetic prompt (e.g. 'Studio Ghibli painterly Edo watercolor').",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=12,
        help="FLUX.3 Image Klein sampling steps (default: 12 balanced; official distilled schedule: 16).",
    )
    parser.add_argument(
        "--quant-mode",
        type=str,
        choices=["hybrid", "gguf", "int8", "auto"],
        default="hybrid",
        help="Quantization strategy for Stage 4 (default: hybrid = Qwen3-VL Q4_K GGUF + Klein INT8/GGUF).",
    )
    parser.add_argument(
        "--color-blend-mode",
        type=str,
        choices=["hybrid", "chroma_lock", "multiply"],
        default="hybrid",
        help="Stage 5 base-page preservation mode (default: hybrid = lock ink/shading to raw scan + tint flat white).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=20,
        help="Stage 4 chunk size for prompt-encoding and disk-backed checkpointing (default: 20).",
    )
    parser.add_argument(
        "--no-stitch-spreads",
        action="store_true",
        help="Disable R2L double-page spread detection and stitching.",
    )
    parser.add_argument("--cfg", type=float, default=1.0, help="CFG scale (default: 1.0 for Klein distilled).")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--max-side", type=int, default=768, help="Max diffusion working side (multiple of 16).")
    parser.add_argument("--dpi", type=int, default=300, help="Target PDF resolution DPI.")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap on number of pages to process (default: all pages).",
    )
    parser.add_argument(
        "--no-cast-sheet",
        action="store_true",
        help="Disable Dramatis Personae front-matter cast sheet generation.",
    )
    parser.add_argument(
        "--phase1-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.ui:
        from mangairo_studio.studio_ui import launch_studio_ui

        launch_studio_ui(
            port=args.port,
            default_models_dir=str(args.models_dir or r"D:\models"),
            default_output_dir=str(args.output_dir),
            default_style=args.style,
        )
    elif args.demo:
        report = run_demo_pipeline(args.output_dir)
        print(json.dumps(report, indent=2))
        assert report["mean_bubble_chroma_cab"] == 0.0, "Expected 0.00 chroma bleed inside bubble!"
        pdf_ver = report["pdf_verification"]
        assert isinstance(pdf_ver, dict) and pdf_ver["direction"] == "/R2L", "Expected /R2L PDF!"
    elif args.input is not None:
        report = run_chapter_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            models_dir=args.models_dir,
            steps=args.steps,
            cfg=args.cfg,
            seed=args.seed,
            max_side=args.max_side,
            dpi=args.dpi,
            include_cast_sheet=not args.no_cast_sheet,
            max_pages=args.max_pages,
            style_prompt=args.style,
            phase1_only=args.phase1_only,
            quant_mode=args.quant_mode,
            stitch_spreads=not args.no_stitch_spreads,
            chunk_size=args.chunk_size,
            color_blend_mode=args.color_blend_mode,
        )
        print(json.dumps(report, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
