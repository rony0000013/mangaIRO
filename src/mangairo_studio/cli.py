"""CLI & End-to-End 6-Stage Synthetic Manga Chapter Demo for MangaIRO-Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mangairo_studio.stage1_ingest import (
    descreen_halftone_fft,
    detect_and_stitch_double_spread,
    split_stitched_spread,
)
from mangairo_studio.stage2_masks import (
    BoundingBox,
    compute_panel_background_mask,
    flood_fill_speech_bubble_mask,
    sort_panels_r2l_reading_order,
)
from mangairo_studio.stage3_reid import (
    CharacterMemoryBank,
    compute_crop_quality_heuristic,
)
from mangairo_studio.stage4_colorize import (
    PanelJob,
    TwoPhaseVRAMManager,
    apply_reinhard_scene_illuminant_transfer,
    group_panels_into_batches,
)
from mangairo_studio.stage5_composite import (
    composite_zero_bleed_page,
    compute_mean_bubble_chroma,
    fuse_luminance_line_art,
)
from mangairo_studio.stage6_pdf import (
    ChapterBookmark,
    assemble_lossless_r2l_manga_pdf,
    verify_manga_pdf_metadata,
)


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
        "--output-dir",
        type=Path,
        default=Path("output/demo"),
        help="Directory for generated demo PDF artifacts.",
    )
    args = parser.parse_args()

    if args.demo:
        report = run_demo_pipeline(args.output_dir)
        print(json.dumps(report, indent=2))
        assert report["mean_bubble_chroma_cab"] == 0.0, "Expected 0.00 chroma bleed inside bubble!"
        pdf_ver = report["pdf_verification"]
        assert isinstance(pdf_ver, dict) and pdf_ver["direction"] == "/R2L", "Expected /R2L PDF!"
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
