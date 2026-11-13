"""CLI & End-to-End 6-Stage Synthetic Manga Chapter Demo for MangaIRO-Studio."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from mangairo_studio.model_registry import configure_model_environment, verify_models_available
from mangairo_studio.stage1_ingest import (
    descreen_halftone_fft,
    descreen_page_image,
    detect_and_stitch_double_spread,
    iter_chapter_pages,
    load_chapter_pages,
    split_stitched_spread,
)
from mangairo_studio.stage2_masks import (
    BoundingBox,
    ComicTextDetectorWrapper,
    MagiV3Analyzer,
    ToonOutSegmenter,
    compute_panel_background_mask,
    flood_fill_speech_bubble_mask,
    sort_panels_r2l_reading_order,
)
from mangairo_studio.stage3_reid import (
    CharacterMemoryBank,
    DINOv3Extractor,
    InsightFaceExtractor,
    compute_crop_quality_heuristic,
)
from mangairo_studio.stage4_colorize import (
    Flux3KleinColorizer,
    PanelJob,
    TwoPhaseVRAMManager,
    apply_reinhard_scene_illuminant_transfer,
    assign_resolution_bucket,
    group_panels_into_batches,
    group_panels_into_scenes,
)
from mangairo_studio.stage5_composite import (
    composite_zero_bleed_page,
    compute_character_delta_e2000,
    compute_edge_ssim,
    compute_mean_bubble_chroma,
    fuse_luminance_line_art,
    pre_inpaint_sfx_telea,
)
from mangairo_studio.stage6_pdf import (
    ChapterBookmark,
    assemble_lossless_r2l_manga_pdf,
    export_cbz_archive,
    generate_character_cast_sheet,
    verify_manga_pdf_metadata,
)
from mangairo_studio.telemetry import PipelineTelemetry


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
        "dark midnight-blue spiky hair, luminous warm fair skin, amber eyes, crimson-black martial coat",
        {"hair": [222, 72, 24], "skin": [24, 22, 95], "eyes": [34, 82, 88], "primary_outfit": [354, 78, 68]},
    ),
    (
        "warm silver-ash bob hair, porcelain peach skin, azure blue eyes, cobalt trimmed ivory jacket",
        {"hair": [212, 18, 82], "skin": [22, 18, 97], "eyes": [210, 76, 86], "primary_outfit": [218, 65, 58]},
    ),
    (
        "chestnut brown tousled hair, warm tan skin, emerald green eyes, forest olive cloak",
        {"hair": [25, 58, 42], "skin": [26, 32, 86], "eyes": [145, 72, 68], "primary_outfit": [132, 48, 42]},
    ),
]


def _make_comparison_strip(bw_img: np.ndarray, color_img: np.ndarray, gap: int = 16) -> np.ndarray:
    """Create side-by-side B&W input vs Colorized output showcase strip."""
    bw_rgb = np.stack([bw_img] * 3, axis=-1) if bw_img.ndim == 2 else bw_img[..., :3]
    h, w = bw_rgb.shape[:2]
    strip = np.full((h, w * 2 + gap, 3), 245, dtype=np.uint8)
    strip[:, :w] = bw_rgb
    strip[:, w + gap :] = color_img[..., :3]
    return strip


def run_chapter_pipeline(
    input_path: Path,
    output_dir: Path,
    models_dir: Optional[Path] = None,
    steps: int = 6,
    cfg: float = 1.0,
    seed: int = 42,
    max_side: int = 768,
    dpi: int = 300,
    include_cast_sheet: bool = True,
    two_page_right_layout: bool = True,
    max_pages: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the full 6-stage MangaIRO-Studio pipeline with disk-backed low-RAM volume streaming."""
    t_run_start = time.perf_counter()
    telemetry = PipelineTelemetry(sample_interval_sec=0.5)

    output_dir = Path(output_dir)
    pages_out_dir = output_dir / "pages"
    refs_out_dir = output_dir / "refs"
    comp_out_dir = output_dir / "comparisons"
    cache_dir = output_dir / "_stage_cache"
    for d in (output_dir, pages_out_dir, refs_out_dir, comp_out_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    models_root = configure_model_environment(models_dir)
    model_status = verify_models_available(models_root)

    try:
        # Stage 1: Stream pages one-by-one -> FFT halftone descreening -> save Stage-1 cache to disk
        page_names: List[str] = []
        page_shapes: List[Tuple[int, int]] = []

        with telemetry.stage("stage1_ingest_and_descreen") as s1_m:
            for p_idx, (name, raw) in enumerate(
                iter_chapter_pages(Path(input_path), dpi=dpi, max_pages=max_pages)
            ):
                page_names.append(name)
                desc, lmap = descreen_page_image(raw)
                gray = desc.astype(np.uint8) if desc.ndim == 2 else np.mean(desc[..., :3], axis=-1).astype(np.uint8)
                lmap_u8 = lmap.astype(np.uint8)
                page_shapes.append((gray.shape[0], gray.shape[1]))
                Image.fromarray(gray, mode="L").save(cache_dir / f"gray_{p_idx:04d}.png")
                Image.fromarray(lmap_u8, mode="L").save(cache_dir / f"lmap_{p_idx:04d}.png")
                del raw, desc, gray, lmap, lmap_u8
            gc.collect()
            s1_m.extra["pages_loaded"] = len(page_names)

        # Phase I: Perception & Multimodal Character Re-ID (< 3.5 GB VRAM)
        vram_mgr = TwoPhaseVRAMManager()
        vram_mgr.start_phase1_perception()

        magi = MagiV3Analyzer(models_root)
        ctd = ComicTextDetectorWrapper(models_root)
        toonout = ToonOutSegmenter(models_root)
        dino = DINOv3Extractor(models_root)
        insightface = InsightFaceExtractor(models_root)
        memory_bank = CharacterMemoryBank()

        panel_records: List[Dict[str, Any]] = []
        char_descriptions: Dict[str, str] = {}

        with telemetry.stage("stage2_3_perception_and_reid") as s23_m:
            try:
                for p_idx in range(len(page_names)):
                    with Image.open(cache_dir / f"gray_{p_idx:04d}.png") as g_im:
                        gray_page = np.asarray(g_im, dtype=np.uint8)
                    ph, pw = gray_page.shape[:2]
                    rgb_page = np.stack([gray_page] * 3, axis=-1)

                    layout = magi.analyze_page(rgb_page, run_ocr=False)
                    bubble_mask, sfx_dilated, _ = ctd.build_bubble_and_sfx_masks(
                        gray_page, layout.text_blocks, layout.is_essential_text
                    )
                    Image.fromarray((bubble_mask > 0).astype(np.uint8) * 255, mode="L").save(
                        cache_dir / f"bmask_{p_idx:04d}.png"
                    )

                    inpainted_page = (
                        pre_inpaint_sfx_telea(rgb_page, sfx_dilated)
                        if int(np.sum(sfx_dilated > 0)) > 0
                        else rgb_page
                    )

                    is_single_fullpage_fallback = (
                        len(layout.panels_r2l) == 1
                        and layout.panels_r2l[0].width >= int(0.92 * pw)
                        and layout.panels_r2l[0].height >= int(0.92 * ph)
                    )
                    page_gray_std = float(np.std(gray_page))

                    char_masks_full: List[np.ndarray] = []
                    char_ids_page: List[str] = []
                    valid_char_boxes: List[Any] = []
                    for c_idx, c_box in enumerate(layout.characters):
                        if c_box.width < 24 or c_box.height < 32 or c_box.area < 1200:
                            continue
                        c_crop = rgb_page[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                        v_face, has_face = insightface.extract(c_crop, allow_upper_head_fallback=True)
                        is_speaker_linked = c_idx in layout.speaker_links.values()
                        # Ignore tiny spurious silhouettes (e.g. small logos/birds on TOC/title pages) without a face
                        if is_single_fullpage_fallback and not has_face and c_box.area < int(0.08 * pw * ph):
                            continue

                        cmask = toonout.segment_character_in_box(rgb_page, c_box, bubble_mask=bubble_mask)
                        char_masks_full.append(cmask)
                        valid_char_boxes.append(c_box)
                        m_crop = cmask[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                        v_magi = layout.character_embeddings[c_idx]
                        v_dino = dino.extract(c_crop, mask=m_crop)

                        preset_idx = len(memory_bank.clusters) % len(_DEFAULT_PALETTE_HINTS)
                        desc_hint, default_hsv = _DEFAULT_PALETTE_HINTS[preset_idx]
                        schema, is_hit, _ = memory_bank.match_or_register(
                            v_magi=v_magi,
                            v_dino=v_dino,
                            v_face=v_face,
                            has_face=has_face,
                            is_chibi_or_speaker_linked=is_speaker_linked,
                            page_number=p_idx + 1,
                            default_hsv_palette=default_hsv,
                        )
                        if not is_hit and schema.character_id not in char_descriptions:
                            char_descriptions[schema.character_id] = desc_hint
                        char_ids_page.append(schema.character_id)

                    for pan_idx, p_box in enumerate(layout.panels_r2l):
                        r_idx = len(panel_records)
                        pan_rgb = inpainted_page[p_box.y1 : p_box.y2, p_box.x1 : p_box.x2]
                        pan_w = p_box.x2 - p_box.x1
                        pan_h = p_box.y2 - p_box.y1
                        pan_mask = np.ones((pan_h, pan_w), dtype=np.uint8)
                        pan_bubble = bubble_mask[p_box.y1 : p_box.y2, p_box.x1 : p_box.x2]

                        pan_char_ids: List[str] = []
                        pan_char_masks: List[np.ndarray] = []
                        pan_char_boxes: List[Tuple[int, int, int, int]] = []
                        for vc_idx, c_box in enumerate(valid_char_boxes):
                            ix1, iy1 = max(p_box.x1, c_box.x1), max(p_box.y1, c_box.y1)
                            ix2, iy2 = min(p_box.x2, c_box.x2), min(p_box.y2, c_box.y2)
                            if ix2 > ix1 and iy2 > iy1:
                                overlap_area = (ix2 - ix1) * (iy2 - iy1)
                                if overlap_area >= 0.25 * c_box.area:
                                    pan_char_ids.append(char_ids_page[vc_idx])
                                    cm = char_masks_full[vc_idx][p_box.y1 : p_box.y2, p_box.x1 : p_box.x2]
                                    pan_char_masks.append(cm)
                                    pan_char_boxes.append(
                                        (ix1 - p_box.x1, iy1 - p_box.y1, ix2 - p_box.x1, iy2 - p_box.y1)
                                    )

                        bg_mask, clean_char_masks = compute_panel_background_mask(
                            pan_mask, pan_bubble, pan_char_masks
                        )
                        bg_emb = dino.extract(pan_rgb, mask=bg_mask)

                        # Store tightly cropped character masks on disk-lean bounds (zero full-panel masks)
                        cropped_cmasks: List[np.ndarray] = [
                            cm[cb[1] : cb[3], cb[0] : cb[2]].copy()
                            for cm, cb in zip(clean_char_masks, pan_char_boxes)
                        ]

                        has_bubbles = bool(np.any(pan_bubble > 0))
                        bubble_clause = " Keep all speech bubble interiors pure white." if has_bubbles else ""
                        unique_cids = list(dict.fromkeys(pan_char_ids))
                        if unique_cids:
                            char_clauses = "; ".join(
                                f"{cid}: {char_descriptions.get(cid, _DEFAULT_PALETTE_HINTS[0][0])}"
                                for cid in unique_cids[:2]
                            )
                            prompt = (
                                "Colorize Image 1 strictly preserving every exact ink line, pose, anatomy, composition, "
                                "and shading from Image 1 in vibrant cel-shaded anime style without adding any new figures, "
                                f"objects, or speech bubbles.{bubble_clause} Apply palette colors: {char_clauses}."
                            )
                        else:
                            prompt = (
                                "Colorize Image 1 strictly preserving every exact ink line, texture, typography, perspective, "
                                "and composition from Image 1 in realistic atmospheric color without adding any new figures, "
                                f"characters, objects, or speech bubbles.{bubble_clause}"
                            )

                        Image.fromarray(pan_rgb.astype(np.uint8), mode="RGB").save(
                            cache_dir / f"bw_{r_idx:05d}.png"
                        )
                        Image.fromarray((bg_mask > 0).astype(np.uint8) * 255, mode="L").save(
                            cache_dir / f"bg_{r_idx:05d}.png"
                        )

                        panel_records.append(
                            {
                                "page_idx": p_idx,
                                "panel_idx": pan_idx,
                                "bbox": p_box,
                                "bw_path": cache_dir / f"bw_{r_idx:05d}.png",
                                "bg_path": cache_dir / f"bg_{r_idx:05d}.png",
                                "col_path": cache_dir / f"col_{r_idx:05d}.png",
                                "bg_emb": bg_emb,
                                "char_ids": pan_char_ids,
                                "char_masks_cropped": cropped_cmasks,
                                "char_boxes": pan_char_boxes,
                                "prompt": prompt,
                                "bucket": assign_resolution_bucket(pan_w, pan_h),
                                "skip_diffusion": bool(
                                    is_single_fullpage_fallback and not pan_char_ids and page_gray_std < 36.0
                                ),
                            }
                        )
                    del gray_page, rgb_page, bubble_mask, sfx_dilated, inpainted_page, char_masks_full
            finally:
                magi.unload()
                vram_mgr.teardown_active_phase()
                gc.collect()

            scene_groups = group_panels_into_scenes([rec["bg_emb"] for rec in panel_records], sim_threshold=0.85)
            panel_to_scene: Dict[int, int] = {}
            for s_idx, member_idxs in enumerate(scene_groups):
                for m_idx in member_idxs:
                    panel_to_scene[m_idx] = s_idx
            for rec in panel_records:
                rec["bg_emb"] = None
            s23_m.extra["panels_detected"] = len(panel_records)
            s23_m.extra["scenes_grouped"] = len(scene_groups)
            s23_m.extra["characters_tracked"] = len(memory_bank.clusters)

        def _extract_char_ref(col_crop: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
            x1, y1, x2, y2 = box
            return col_crop[y1:y2, x1:x2].copy()

        def _load_rgb(p: Path) -> np.ndarray:
            with Image.open(p) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)

        def _load_mask(p: Path) -> np.ndarray:
            with Image.open(p) as im:
                return (np.asarray(im, dtype=np.uint8) > 127).astype(np.uint8)

        # Phase II: Chunked Disk-Backed FLUX.3 Image Klein INT8 Colorization
        vram_mgr.start_phase2_colorization()
        colorizer = Flux3KleinColorizer(
            model_dir=models_root, steps=steps, cfg=cfg, seed=seed, enable_model_cpu_offload=True, enable_vae_tiling=True
        )

        char_anchor_crops: Dict[str, np.ndarray] = {}
        scene_anchor_crops: Dict[int, np.ndarray] = {}
        panel_done: List[bool] = [False] * len(panel_records)

        with telemetry.stage("stage4_colorization") as s4_m:
            try:
                t_p1 = time.perf_counter()
                pass1_indices = [
                    idx
                    for idx, rec in enumerate(panel_records)
                    if not rec["skip_diffusion"]
                    and (rec["page_idx"] == 0 or scene_groups[panel_to_scene[idx]][0] == idx)
                ]
                if not pass1_indices:
                    pass1_indices = [idx for idx, rec in enumerate(panel_records) if not rec["skip_diffusion"]][:1]

                if pass1_indices:
                    batch_sz = 64
                    for b_start in range(0, len(pass1_indices), batch_sz):
                        chunk_idxs = pass1_indices[b_start : b_start + batch_sz]
                        p1_outs = colorizer.colorize_batch(
                            line_art_images=[_load_rgb(panel_records[i]["bw_path"]) for i in chunk_idxs],
                            prompts=[panel_records[i]["prompt"] for i in chunk_idxs],
                            reference_lists=[[] for _ in chunk_idxs],
                            max_side=max_side,
                            seeds=[seed + i for i in chunk_idxs],
                        )
                        for idx, col_crop in zip(chunk_idxs, p1_outs):
                            rec = panel_records[idx]
                            Image.fromarray(col_crop, mode="RGB").save(rec["col_path"])
                            panel_done[idx] = True
                            s_idx = panel_to_scene[idx]
                            if not rec["char_ids"]:
                                scene_anchor_crops.setdefault(s_idx, col_crop)
                            for cid, cbox in zip(rec["char_ids"], rec["char_boxes"]):
                                x1, y1, x2, y2 = cbox
                                if cid not in char_anchor_crops and x2 - x1 >= 16 and y2 - y1 >= 16:
                                    crop = _extract_char_ref(col_crop, cbox)
                                    char_anchor_crops[cid] = crop
                                    ref_img_path = refs_out_dir / f"{cid}_ref.png"
                                    Image.fromarray(crop).save(ref_img_path)
                                    if cid in memory_bank.clusters:
                                        memory_bank.clusters[cid].payload.canonical_ref_image_path = str(ref_img_path)
                        del p1_outs
                        gc.collect()
                s4_m.extra["pass1_panels"] = len(pass1_indices)
                s4_m.extra["pass1_sec"] = round(time.perf_counter() - t_p1, 3)

                t_p2 = time.perf_counter()
                pass2_indices = [
                    i for i in range(len(panel_records)) if not panel_done[i] and not panel_records[i]["skip_diffusion"]
                ]
                if pass2_indices:
                    # Process Pass 2 in disk-backed batches of <= 64 panels for flat peak RAM
                    batch_sz = 64
                    for b_start in range(0, len(pass2_indices), batch_sz):
                        chunk_idxs = pass2_indices[b_start : b_start + batch_sz]
                        ref_lists_p2: List[List[np.ndarray]] = []
                        for idx in chunk_idxs:
                            rec = panel_records[idx]
                            refs: List[np.ndarray] = []
                            seen_cids = set()
                            for cid in rec["char_ids"]:
                                if cid in char_anchor_crops and cid not in seen_cids:
                                    refs.append(char_anchor_crops[cid])
                                    seen_cids.add(cid)
                            s_idx = panel_to_scene[idx]
                            if not refs and s_idx in scene_anchor_crops:
                                refs.append(scene_anchor_crops[s_idx])
                            ref_lists_p2.append(refs[:2])

                        p2_outs = colorizer.colorize_batch(
                            line_art_images=[_load_rgb(panel_records[i]["bw_path"]) for i in chunk_idxs],
                            prompts=[panel_records[i]["prompt"] for i in chunk_idxs],
                            reference_lists=ref_lists_p2,
                            max_side=max_side,
                            seeds=[seed + i for i in chunk_idxs],
                        )
                        for idx, col_crop in zip(chunk_idxs, p2_outs):
                            rec = panel_records[idx]
                            Image.fromarray(col_crop, mode="RGB").save(rec["col_path"])
                            panel_done[idx] = True
                            s_idx = panel_to_scene[idx]
                            if not rec["char_ids"]:
                                scene_anchor_crops.setdefault(s_idx, col_crop)
                            for cid, cbox in zip(rec["char_ids"], rec["char_boxes"]):
                                x1, y1, x2, y2 = cbox
                                if cid not in char_anchor_crops and x2 - x1 >= 16 and y2 - y1 >= 16:
                                    crop = _extract_char_ref(col_crop, cbox)
                                    char_anchor_crops[cid] = crop
                                    ref_img_path = refs_out_dir / f"{cid}_ref.png"
                                    Image.fromarray(crop).save(ref_img_path)
                                    if cid in memory_bank.clusters:
                                        memory_bank.clusters[cid].payload.canonical_ref_image_path = str(ref_img_path)
                        del p2_outs, ref_lists_p2
                        gc.collect()
                s4_m.extra["pass2_panels"] = len(pass2_indices)
                s4_m.extra["pass2_sec"] = round(time.perf_counter() - t_p2, 3)
                s4_m.extra["skipped_divider_panels"] = sum(1 for r in panel_records if r["skip_diffusion"])
            finally:
                vram_mgr.teardown_active_phase()
                del char_anchor_crops, scene_anchor_crops
                gc.collect()

            # Apply Reinhard scene illuminant transfer inside multi-panel scenes
            t_reinhard = time.perf_counter()
            for s_idx, member_idxs in enumerate(scene_groups):
                if len(member_idxs) <= 1:
                    continue
                anchor_idx = member_idxs[0]
                if not panel_done[anchor_idx]:
                    continue
                anchor_rgb = _load_rgb(panel_records[anchor_idx]["col_path"])
                anchor_bg_mask = _load_mask(panel_records[anchor_idx]["bg_path"])
                for m_idx in member_idxs[1:]:
                    if not panel_done[m_idx]:
                        continue
                    cur_rgb = _load_rgb(panel_records[m_idx]["col_path"])
                    cur_bg_mask = _load_mask(panel_records[m_idx]["bg_path"])
                    updated = apply_reinhard_scene_illuminant_transfer(
                        panel_rgb=cur_rgb,
                        anchor_rgb=anchor_rgb,
                        panel_bg_mask=cur_bg_mask,
                        anchor_bg_mask=anchor_bg_mask,
                        blend_weight=0.25,
                    )
                    Image.fromarray(updated, mode="RGB").save(panel_records[m_idx]["col_path"])
            s4_m.extra["reinhard_sec"] = round(time.perf_counter() - t_reinhard, 3)

        # Stage 5: Stream page-by-page line-art fusion & zero-bleed bubble compositing
        color_page_paths: List[Path] = []
        bubble_chromas: List[float] = []
        edge_ssims: List[float] = []
        delta_es: Dict[str, float] = {}

        with telemetry.stage("stage5_fusion_and_composite") as s5_m:
            char_samples_for_delta_e: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}

            for p_idx in range(len(page_names)):
                with Image.open(cache_dir / f"gray_{p_idx:04d}.png") as im:
                    gray_page = np.asarray(im, dtype=np.uint8)
                with Image.open(cache_dir / f"lmap_{p_idx:04d}.png") as im:
                    lmap = np.asarray(im, dtype=np.uint8)
                bmask = _load_mask(cache_dir / f"bmask_{p_idx:04d}.png")

                orig_rgb = np.stack([gray_page] * 3, axis=-1)
                h, w = orig_rgb.shape[:2]
                page_color = orig_rgb.copy()

                for r_idx, rec in enumerate(panel_records):
                    if rec["page_idx"] != p_idx or not panel_done[r_idx]:
                        continue
                    col_crop = _load_rgb(rec["col_path"])
                    b = rec["bbox"]
                    page_color[b.y1 : b.y2, b.x1 : b.x2] = col_crop
                    for cid, cbox, cropped_cm in zip(rec["char_ids"], rec["char_boxes"], rec["char_masks_cropped"]):
                        x1, y1, x2, y2 = cbox
                        if x2 > x1 and y2 > y1 and int(np.sum(cropped_cm > 0)) > 16:
                            char_samples_for_delta_e.setdefault(cid, []).append(
                                (col_crop[y1:y2, x1:x2].copy(), cropped_cm)
                            )
                    rec["char_masks_cropped"] = []

                panel_union = np.zeros((h, w), dtype=np.uint8)
                for rec in panel_records:
                    if rec["page_idx"] == p_idx:
                        b = rec["bbox"]
                        panel_union[b.y1 : b.y2, b.x1 : b.x2] = 1
                gutter_mask = ((panel_union == 0) & (gray_page >= 235)).astype(np.uint8)

                fused = fuse_luminance_line_art(page_color, lmap, gamma=1.15)
                final_page = composite_zero_bleed_page(
                    orig_high_dpi=orig_rgb,
                    fused_color_rgb=fused,
                    bubble_mask=bmask,
                    gutter_mask=gutter_mask,
                )

                cab = compute_mean_bubble_chroma(final_page, bmask)
                essim = compute_edge_ssim(gray_page, final_page, bubble_mask=bmask)
                bubble_chromas.append(cab)
                edge_ssims.append(essim)

                out_page_path = pages_out_dir / f"page_{p_idx + 1:03d}_color.png"
                Image.fromarray(final_page, mode="RGB").save(out_page_path)
                color_page_paths.append(out_page_path)

                strip = _make_comparison_strip(orig_rgb, final_page)
                Image.fromarray(strip, mode="RGB").save(comp_out_dir / f"comparison_page_{p_idx + 1:03d}.png")

                del gray_page, lmap, bmask, orig_rgb, page_color, fused, final_page, strip

            # Cross-page Delta E_2000 for recurring characters
            for cid, samples in char_samples_for_delta_e.items():
                if len(samples) >= 2:
                    anchor_rgb_c, anchor_m_c = samples[0]
                    vals = []
                    for other_rgb_c, other_m_c in samples[1:]:
                        if other_rgb_c.shape[:2] != anchor_rgb_c.shape[:2]:
                            resized_rgb = np.asarray(
                                Image.fromarray(other_rgb_c).resize(
                                    (anchor_rgb_c.shape[1], anchor_rgb_c.shape[0]), Image.Resampling.BILINEAR
                                )
                            )
                            resized_m = np.asarray(
                                Image.fromarray(other_m_c).resize(
                                    (anchor_rgb_c.shape[1], anchor_rgb_c.shape[0]), Image.Resampling.NEAREST
                                )
                            )
                            vals.append(compute_character_delta_e2000(anchor_rgb_c, anchor_m_c, resized_rgb, resized_m))
                        else:
                            vals.append(compute_character_delta_e2000(anchor_rgb_c, anchor_m_c, other_rgb_c, other_m_c))
                    delta_es[cid] = round(float(np.mean(vals)), 3)
            s5_m.extra["pages_composited"] = len(color_page_paths)
            del char_samples_for_delta_e
            gc.collect()

        # Save character bank & Stage 6 PDF / CBZ / Cast Sheet (streaming directly from saved PNG paths)
        with telemetry.stage("stage6_pdf_cbz_assembly") as s6_m:
            bank_path = output_dir / "character_memory_bank.json"
            memory_bank.save_to_disk(bank_path)

            pdf_inputs: List[Any] = list(color_page_paths)
            bookmarks: List[ChapterBookmark] = [
                ChapterBookmark(f"Page {i + 1}: {page_names[i]}", i) for i in range(len(color_page_paths))
            ]
            cast_sheet_path: Optional[Path] = None
            if include_cast_sheet and page_shapes:
                ph, pw = page_shapes[0]
                cast_sheet = generate_character_cast_sheet(memory_bank, width=pw, height=ph)
                cast_sheet_path = output_dir / "character_cast_sheet.png"
                Image.fromarray(cast_sheet, mode="RGB").save(cast_sheet_path)
                pdf_inputs = [cast_sheet_path] + pdf_inputs
                bookmarks = [ChapterBookmark("Dramatis Personae (Character Palette Index)", 0)] + [
                    ChapterBookmark(bm.title, bm.page_index + 1) for bm in bookmarks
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
            "output_pdf": str(pdf_out),
            "output_cbz": str(cbz_out),
            "cast_sheet_path": str(cast_sheet_path) if cast_sheet_path else None,
            "num_input_pages": len(color_page_paths),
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
        return report
    finally:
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
    parser.add_argument("--steps", type=int, default=6, help="FLUX.3 Image Klein sampling steps (default: 6).")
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
    args = parser.parse_args()

    if args.demo:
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
        )
        print(json.dumps(report, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
