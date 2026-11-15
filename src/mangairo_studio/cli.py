"""CLI & End-to-End 6-Stage Synthetic Manga Chapter Demo for MangaIRO-Studio."""

from __future__ import annotations

import argparse
import colorsys
import gc
import json
import pickle
import shutil
import subprocess
import sys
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
        "jet-black hair, warm natural peach-tan skin, dark brown eyes, deep indigo-navy traditional kimono",
        {"hair": [220, 35, 14], "skin": [24, 24, 92], "eyes": [25, 45, 28], "primary_outfit": [224, 62, 36]},
    ),
    (
        "dark espresso-brown hair, warm natural tan skin, hazel eyes, rich forest-emerald kosode robe",
        {"hair": [24, 48, 26], "skin": [26, 28, 88], "eyes": [35, 52, 44], "primary_outfit": [142, 54, 42]},
    ),
    (
        "black neatly tied hair, luminous warm porcelain skin, dark eyes, cream-ivory floral patterned kimono",
        {"hair": [210, 18, 16], "skin": [22, 20, 95], "eyes": [28, 35, 24], "primary_outfit": [42, 24, 88]},
    ),
    (
        "dark chestnut hair, warm sunlit tan skin, brown eyes, steel-slate blue haori jacket",
        {"hair": [22, 42, 30], "skin": [25, 26, 86], "eyes": [24, 50, 32], "primary_outfit": [208, 48, 46]},
    ),
    (
        "raven-black hair, warm natural skin, dark eyes, deep burgundy-crimson samurai haori",
        {"hair": [230, 22, 15], "skin": [23, 25, 90], "eyes": [24, 42, 26], "primary_outfit": [350, 62, 44]},
    ),
    (
        "deep charcoal-black hair, weathered natural skin, dark brown eyes, deep teal-charcoal monk robe",
        {"hair": [220, 24, 14], "skin": [24, 26, 82], "eyes": [26, 40, 26], "primary_outfit": [188, 44, 34]},
    ),
    (
        "warm dark-brown hair, natural peach skin, hazel eyes, warm ochre-amber patterned kosode",
        {"hair": [26, 46, 28], "skin": [22, 22, 93], "eyes": [32, 48, 38], "primary_outfit": [36, 56, 62]},
    ),
    (
        "glossy black hair, warm fair skin, dark eyes, deep plum-violet kimono with pale sash",
        {"hair": [225, 25, 16], "skin": [21, 20, 94], "eyes": [26, 38, 24], "primary_outfit": [282, 45, 38]},
    ),
]


def _garment_tone_clause(torso_rgb: np.ndarray, char_mask: Optional[np.ndarray]) -> str:
    """Infer B&W garment lightness so prompts stay faithful to inked vs white robes."""
    if torso_rgb.size == 0:
        return "rich traditional Edo kimono"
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
        return "deep indigo-navy or charcoal traditional robe"
    if mean_l > 165.0:
        return "warm cream-ivory patterned kimono with colorful obi"
    return "rich forest-green or slate-blue traditional robe"


def _make_comparison_strip(bw_img: np.ndarray, color_img: np.ndarray, gap: int = 16) -> np.ndarray:
    """Create side-by-side B&W input vs Colorized output showcase strip."""
    bw_rgb = np.stack([bw_img] * 3, axis=-1) if bw_img.ndim == 2 else bw_img[..., :3]
    h, w = bw_rgb.shape[:2]
    strip = np.full((h, w * 2 + gap, 3), 245, dtype=np.uint8)
    strip[:, :w] = bw_rgb
    strip[:, w + gap :] = color_img[..., :3]
    return strip


def select_panel_reference_images(
    char_ids: Sequence[str],
    char_anchor_crops: Dict[str, np.ndarray],
    scene_id: Optional[int] = None,
    scene_anchor_crops: Optional[Dict[int, np.ndarray]] = None,
    is_scene_anchor: bool = False,
    max_refs: int = 3,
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
    for cid in dict.fromkeys(char_ids):
        if len(refs) >= max_char_refs:
            break
        crop = char_anchor_crops.get(cid)
        if crop is not None and crop.size > 0:
            refs.append(crop)
            ref_cids.append(cid)

    has_scene_ref = False
    if len(refs) < max_refs and reserve_scene and scene_anchor_crops is not None and scene_id is not None:
        refs.append(scene_anchor_crops[scene_id])
        has_scene_ref = True
    return refs, ref_cids, has_scene_ref


def build_panel_prompt(
    char_ids: Sequence[str],
    has_bubbles: bool,
    descriptions: Dict[str, str],
    ref_char_ids: Sequence[str] = (),
    has_scene_ref: bool = False,
    has_drawn_scenery: bool = True,
    style_prompt: str = "",
) -> str:
    """Build FLUX.3 Klein colorization prompt with explicit aesthetics & `Image 2..N` reference bindings."""
    bubble_clause = " Keep all speech bubble interiors pure white." if has_bubbles else ""
    unique_cids = list(dict.fromkeys(char_ids))
    clean_style = style_prompt.strip().rstrip(".")
    style_prefix = f"Aesthetic & Color Style: {clean_style}. " if clean_style else ""
    lead_style = clean_style if clean_style else "Full-color vivid anime film illustration"

    ref_clauses: List[str] = []
    for ref_pos, cid in enumerate(ref_char_ids, start=2):
        ref_clauses.append(
            f"match {cid}'s hair, skin, and kimono palette from Image {ref_pos} without copying background objects"
        )
    if has_scene_ref:
        scene_img_idx = 2 + len(ref_char_ids)
        ref_clauses.append(
            f"match ambient lighting palette from Image {scene_img_idx}"
        )
    ref_suffix = f" Reference lock: {'; '.join(ref_clauses)}." if ref_clauses else ""
    bg_clause = (
        "Fill every garment, hair lock, ground, foliage, sky, wood, armor, and drawn background cleanly "
        "with rich balanced colors and atmospheric lighting, leaving zero uncolored grey or blank white voids outside speech bubbles."
        if has_drawn_scenery
        else "Color every garment, every hair strand, props, and drawn interior details richly while keeping empty "
        "minimalist paper backgrounds clean warm off-white or soft ambient indoor tones without inventing outdoor skies, trees, or scenery."
    )
    hair_skin_rule = (
        "Apply uniform warm natural skin tones seamlessly across face, nose, cheeks, neck, exposed chest, and hands even over grey screentone shading. "
        "Always color ALL hair locks and thin illuminated hair strands completely dark black or dark brown (never leave white hair or pale blonde streaks unless explicitly requested in Aesthetic & Color Style)."
    )

    if unique_cids:
        char_clauses = "; ".join(
            f"{cid}: {descriptions.get(cid, _DEFAULT_PALETTE_HINTS[0][0])}"
            for cid in unique_cids[:2]
        )
        return (
            f"{style_prefix}{lead_style} seamlessly colorizing Image 1 while strictly preserving "
            "every exact ink line, pose, anatomy, expression, and composition from Image 1 without adding, removing, "
            f"or blending any figures, faces, or speech bubbles.{bubble_clause} {hair_skin_rule} {bg_clause} "
            f"Character palette lock: {char_clauses}.{ref_suffix}"
        )
    return (
        f"{style_prefix}{lead_style} seamlessly colorizing Image 1 while strictly preserving "
        "every exact ink line, texture, typography, perspective, and composition from Image 1 without adding "
        f"new figures, objects, or speech bubbles.{bubble_clause} {hair_skin_rule} {bg_clause}{ref_suffix}"
    )


def run_chapter_pipeline(
    input_path: Path,
    output_dir: Path,
    models_dir: Optional[Path] = None,
    steps: int = 8,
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
    phase1_state_path = cache_dir / "phase1_state.pkl"
    phase1_bank_path = cache_dir / "phase1_bank.json"

    try:
        unpatched_phase1 = (
            iter_chapter_pages,
            MagiV3Analyzer,
            ComicTextDetectorWrapper,
            ToonOutSegmenter,
            DINOv3Extractor,
            InsightFaceExtractor,
        ) == _ORIG_PHASE1_SYMBOLS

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
                "--phase1-only",
            ]
            if max_pages is not None:
                cmd.extend(["--max-pages", str(max_pages)])
            subprocess.run(cmd, check=True)

        vram_mgr = TwoPhaseVRAMManager()
        if not phase1_only and phase1_state_path.exists() and phase1_bank_path.exists():
            with phase1_state_path.open("rb") as fh:
                p1_state = pickle.load(fh)
            page_names = p1_state["page_names"]
            page_shapes = p1_state["page_shapes"]
            panel_records = p1_state["panel_records"]
            char_descriptions = p1_state["char_descriptions"]
            char_best_panel = p1_state["char_best_panel"]
            scene_groups = p1_state["scene_groups"]
            telemetry.stages.extend(p1_state["telemetry_stages"])
            memory_bank = CharacterMemoryBank.load_from_disk(phase1_bank_path)
            del p1_state
        else:
            # Stage 1: Stream pages one-by-one -> FFT halftone descreening -> save Stage-1 cache to disk
            page_names = []
            page_shapes = []
            raw_gray_stds: List[float] = []

            with telemetry.stage("stage1_ingest_and_descreen") as s1_m:
                for p_idx, (name, raw) in enumerate(
                    iter_chapter_pages(Path(input_path), dpi=dpi, max_pages=max_pages)
                ):
                    page_names.append(name)
                    raw_gray = raw if raw.ndim == 2 else raw[..., :3].mean(axis=-1)
                    raw_gray_stds.append(float(np.std(raw_gray)))
                    desc, lmap = descreen_page_image(raw)
                    gray = desc.astype(np.uint8) if desc.ndim == 2 else np.mean(desc[..., :3], axis=-1).astype(np.uint8)
                    lmap_u8 = lmap.astype(np.uint8)
                    page_shapes.append((gray.shape[0], gray.shape[1]))
                    Image.fromarray(gray, mode="L").save(cache_dir / f"gray_{p_idx:04d}.png", compress_level=1)
                    Image.fromarray(lmap_u8, mode="L").save(cache_dir / f"lmap_{p_idx:04d}.png", compress_level=1)
                    del raw, raw_gray, desc, gray, lmap, lmap_u8
                gc.collect()
                s1_m.extra["pages_loaded"] = len(page_names)

            # Phase I: Perception & Multimodal Character Re-ID (< 3.5 GB VRAM)
            vram_mgr.start_phase1_perception()

            magi = MagiV3Analyzer(models_root)
            ctd = ComicTextDetectorWrapper(models_root)
            toonout = ToonOutSegmenter(models_root)
            dino = DINOv3Extractor(models_root)
            insightface = InsightFaceExtractor(models_root)
            memory_bank = CharacterMemoryBank(face_threshold=0.74, no_face_threshold=0.75)

            panel_records: List[Dict[str, Any]] = []
            char_descriptions: Dict[str, str] = {}
            char_best_panel: Dict[str, Tuple[float, int]] = {}

            with telemetry.stage("stage2_3_perception_and_reid") as s23_m:
                try:
                    magi_batch = 4
                    for b_start in range(0, len(page_names), magi_batch):
                        b_end = min(len(page_names), b_start + magi_batch)
                        batch_grays: List[np.ndarray] = []
                        batch_rgbs: List[np.ndarray] = []
                        for p_idx in range(b_start, b_end):
                            with Image.open(cache_dir / f"gray_{p_idx:04d}.png") as g_im:
                                g_arr = np.asarray(g_im, dtype=np.uint8)
                            batch_grays.append(g_arr)
                            batch_rgbs.append(np.stack([g_arr] * 3, axis=-1))

                        layouts = magi.analyze_pages_batch(batch_rgbs, run_ocr=False)

                        for local_i, p_idx in enumerate(range(b_start, b_end)):
                            gray_page = batch_grays[local_i]
                            rgb_page = batch_rgbs[local_i]
                            layout = layouts[local_i]
                            ph, pw = gray_page.shape[:2]

                            bubble_mask, sfx_dilated, _ = ctd.build_bubble_and_sfx_masks(
                                gray_page, layout.text_blocks, layout.is_essential_text
                            )
                            Image.fromarray((bubble_mask > 0).astype(np.uint8) * 255, mode="L").save(
                                cache_dir / f"bmask_{p_idx:04d}.png", compress_level=1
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
                            is_low_contrast_divider = is_single_fullpage_fallback and raw_gray_stds[p_idx] < 38.0
                            page_has_faces = (
                                False
                                if is_low_contrast_divider or not layout.characters
                                else insightface.page_has_face_candidates(rgb_page)
                            )

                            char_masks_full: List[np.ndarray] = []
                            char_ids_page: List[str] = []
                            char_qualities_page: List[float] = []
                            valid_char_boxes: List[Any] = []
                            # Track Magi within-page cluster labels -> assigned global IDs to isolate side-by-side characters
                            local_cluster_to_cid: Dict[int, str] = {}
                            used_cids_on_page: set[str] = set()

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

                            for c_idx in dedup_char_indices:
                                c_box = layout.characters[c_idx]
                                if is_low_contrast_divider:
                                    continue
                                if c_box.width < 36 or c_box.height < 48 or c_box.area < 2000:
                                    continue
                                c_crop = rgb_page[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                                v_face, has_face = insightface.extract(
                                    c_crop,
                                    allow_upper_head_fallback=True,
                                    precomputed_page_has_faces=page_has_faces,
                                )
                                if not has_face and (c_box.width < 46 or c_box.height < 58 or c_box.area < 3200):
                                    continue
                                if is_single_fullpage_fallback and not has_face and c_box.area < int(0.08 * pw * ph):
                                    continue

                                cmask = toonout.segment_character_in_box(rgb_page, c_box, bubble_mask=bubble_mask)
                                m_crop = cmask[c_box.y1 : c_box.y2, c_box.x1 : c_box.x2]
                                v_magi = layout.character_embeddings[c_idx]
                                v_dino = dino.extract(c_crop, mask=m_crop)
                                q_score = compute_crop_quality_heuristic(c_crop, m_crop, has_frontal_face=has_face)

                                magi_lbl = (
                                    layout.character_cluster_labels[c_idx]
                                    if c_idx < len(layout.character_cluster_labels)
                                    else -1
                                )
                                if magi_lbl >= 0 and magi_lbl in local_cluster_to_cid:
                                    cid = local_cluster_to_cid[magi_lbl]
                                    if cid in memory_bank.clusters:
                                        memory_bank.clusters[cid].payload.appearance_count += 1
                                else:
                                    exclude = (
                                        used_cids_on_page - {local_cluster_to_cid[magi_lbl]}
                                        if magi_lbl >= 0 and magi_lbl in local_cluster_to_cid
                                        else used_cids_on_page
                                    )
                                    preset_idx = len(memory_bank.clusters) % len(_DEFAULT_PALETTE_HINTS)
                                    base_desc, default_hsv = _DEFAULT_PALETTE_HINTS[preset_idx]
                                    cloth_clause = _garment_tone_clause(c_crop, m_crop)
                                    schema, is_hit, _ = memory_bank.match_or_register(
                                        v_magi=v_magi,
                                        v_dino=v_dino,
                                        v_face=v_face,
                                        has_face=has_face,
                                        is_chibi_or_speaker_linked=bool(
                                            c_idx in layout.speaker_links.values()
                                            and (has_face or c_box.area >= 4800)
                                        ),
                                        page_number=p_idx + 1,
                                        default_hsv_palette=default_hsv,
                                        exclude_ids=exclude if len(layout.characters) <= 6 else None,
                                    )
                                    cid = schema.character_id
                                    if not is_hit and cid not in char_descriptions:
                                        hair_skin = base_desc.rsplit(",", 1)[0]
                                        char_descriptions[cid] = f"{hair_skin}, {cloth_clause}"
                                    if magi_lbl >= 0:
                                        local_cluster_to_cid[magi_lbl] = cid
                                    used_cids_on_page.add(cid)

                                char_masks_full.append(cmask)
                                valid_char_boxes.append(c_box)
                                char_ids_page.append(cid)
                                char_qualities_page.append(q_score)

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
                                pan_char_quals: List[float] = []
                                for vc_idx, c_box in enumerate(valid_char_boxes):
                                    ix1, iy1 = max(p_box.x1, c_box.x1), max(p_box.y1, c_box.y1)
                                    ix2, iy2 = min(p_box.x2, c_box.x2), min(p_box.y2, c_box.y2)
                                    if ix2 > ix1 and iy2 > iy1:
                                        overlap_area = (ix2 - ix1) * (iy2 - iy1)
                                        if overlap_area >= 0.25 * c_box.area:
                                            pan_char_ids.append(char_ids_page[vc_idx])
                                            pan_char_quals.append(char_qualities_page[vc_idx])
                                            cm = char_masks_full[vc_idx][p_box.y1 : p_box.y2, p_box.x1 : p_box.x2]
                                            pan_char_masks.append(cm)
                                            pan_char_boxes.append(
                                                (ix1 - p_box.x1, iy1 - p_box.y1, ix2 - p_box.x1, iy2 - p_box.y1)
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
                                bg_vals = (
                                    (pan_rgb.mean(axis=-1) if pan_rgb.ndim == 3 else pan_rgb)[bg_mask > 0]
                                )
                                has_drawn_scenery = bool(
                                    bg_vals.size >= 64
                                    and float(np.mean((bg_vals >= 85.0) & (bg_vals <= 234.0))) >= 0.10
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
                                        "char_quals": pan_char_quals,
                                        "char_masks_cropped": cropped_cmasks,
                                        "char_boxes": pan_char_boxes,
                                        "pan_size": (pan_w, pan_h),
                                        "has_drawn_scenery": has_drawn_scenery,
                                        "has_bubbles": bool(np.any(pan_bubble > 0)),
                                        "max_side": max_side if is_splash else min(max_side, 640),
                                        "prompt": "",
                                        "bucket": assign_resolution_bucket(pan_w, pan_h),
                                        "skip_diffusion": bool(is_low_contrast_divider),
                                    }
                                )
                        del batch_grays, batch_rgbs
                finally:
                    magi.unload()
                    del magi, ctd, toonout, dino, insightface
                    vram_mgr.teardown_active_phase()
                    gc.collect()

                # Consolidate fragmented single/profile clusters into recurring major characters
                merge_map = memory_bank.consolidate_minor_clusters(min_major_appearances=3, merge_threshold=0.74)
                for r_idx, rec in enumerate(panel_records):
                    if merge_map:
                        rec["char_ids"] = [merge_map.get(cid, cid) for cid in rec["char_ids"]]
                    solo_bonus = 0.25 if len(set(rec["char_ids"])) == 1 else 0.0
                    for cid, q_val in zip(rec["char_ids"], rec["char_quals"]):
                        if rec["skip_diffusion"]:
                            continue
                        prev = char_best_panel.get(cid)
                        score = float(q_val) + solo_bonus
                        if prev is None or score > prev[0]:
                            char_best_panel[cid] = (score, r_idx)

                scene_groups = group_panels_into_scenes([rec["bg_emb"] for rec in panel_records], sim_threshold=0.84)
                panel_to_scene: Dict[int, int] = {}
                for s_idx, member_idxs in enumerate(scene_groups):
                    for m_idx in member_idxs:
                        panel_to_scene[m_idx] = s_idx
                for rec in panel_records:
                    rec["bg_emb"] = None
                    rec["char_quals"] = []
                s23_m.extra["panels_detected"] = len(panel_records)
                s23_m.extra["scenes_grouped"] = len(scene_groups)
                s23_m.extra["characters_tracked"] = len(memory_bank.clusters)
                s23_m.extra["clusters_consolidated"] = len(merge_map)
                print(
                    f"[Stage 2/3] Detected {len(panel_records)} panels across {len(page_names)} pages | "
                    f"{len(scene_groups)} scenes | {len(memory_bank.clusters)} characters tracked",
                    flush=True,
                )

            if phase1_only:
                memory_bank.save_to_disk(phase1_bank_path)
                with phase1_state_path.open("wb") as fh:
                    pickle.dump(
                        {
                            "page_names": page_names,
                            "page_shapes": page_shapes,
                            "panel_records": panel_records,
                            "char_descriptions": char_descriptions,
                            "char_best_panel": char_best_panel,
                            "scene_groups": scene_groups,
                            "telemetry_stages": telemetry.stages,
                        },
                        fh,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                return {"phase1_state": str(phase1_state_path)}

        def _rgb_to_hsv_deg(rgb_vec: np.ndarray) -> List[int]:
            h, s, v = colorsys.rgb_to_hsv(
                float(np.clip(rgb_vec[0] / 255.0, 0.0, 1.0)),
                float(np.clip(rgb_vec[1] / 255.0, 0.0, 1.0)),
                float(np.clip(rgb_vec[2] / 255.0, 0.0, 1.0)),
            )
            return [int(round(h * 360.0)), int(round(s * 100.0)), int(round(v * 100.0))]

        def _classify_observed_char_palette(
            col_crop: np.ndarray,
            box: Tuple[int, int, int, int],
            char_mask: Optional[np.ndarray] = None,
            fallback_desc: str = "",
        ) -> Tuple[str, Dict[str, List[int]]]:
            x1, y1, x2, y2 = box
            crop = col_crop[y1:y2, x1:x2]
            if crop.ndim != 3 or crop.shape[0] < 8 or crop.shape[1] < 8:
                return "", {}
            rgb = crop.astype(np.float32)
            luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            h, w = rgb.shape[:2]
            fg = (char_mask[:h, :w] > 0) if (char_mask is not None and char_mask.shape[:2] == (h, w) and int(np.sum(char_mask > 0)) >= 40) else np.ones((h, w), dtype=bool)
            swatches: Dict[str, List[int]] = {}

            top_end = max(2, h // 3)
            hair_zone = rgb[:top_end, :]
            hair_fg = fg[:top_end, :]
            hair_luma = luma[:top_end, :]
            hair_mask = hair_fg & (hair_luma >= 8.0) & (hair_luma <= 95.0)
            hair_desc = "jet-black hair"
            if int(np.sum(hair_mask)) >= 16:
                med_h = np.median(hair_zone[hair_mask], axis=0)
                swatches["hair"] = _rgb_to_hsv_deg(med_h)
                hr, hg, hb = med_h
                if hr - hb > 18 and hr > 55:
                    hair_desc = "warm chestnut-brown hair"
                elif max(hr, hg, hb) > 80 and abs(hr - hb) < 12:
                    hair_desc = "charcoal-grey hair"
                elif hr - hb > 8 and hr > 42:
                    hair_desc = "dark espresso-brown hair"

            head_skin = (
                fg[: max(4, int(h * 0.55)), :]
                & (rgb[: max(4, int(h * 0.55)), :, 0] > rgb[: max(4, int(h * 0.55)), :, 1] + 8)
                & (rgb[: max(4, int(h * 0.55)), :, 0] > rgb[: max(4, int(h * 0.55)), :, 2] + 18)
                & (luma[: max(4, int(h * 0.55)), :] > 95)
                & (luma[: max(4, int(h * 0.55)), :] < 232)
            )
            if int(np.sum(head_skin)) >= 16:
                swatches["skin"] = _rgb_to_hsv_deg(np.median(rgb[: max(4, int(h * 0.55)), :][head_skin], axis=0))

            bot_start = min(h - 1, int(h * 0.35))
            torso = rgb[bot_start:, :]
            torso_fg = fg[bot_start:, :]
            tluma = luma[bot_start:, :]
            skin_like = (torso[..., 0] > torso[..., 1] + 8) & (torso[..., 0] > torso[..., 2] + 20) & (tluma > 95) & (tluma < 225)
            garment_mask = torso_fg & (tluma >= 28.0) & (tluma <= 238.0) & (~skin_like)
            garment_desc = ""
            if int(np.sum(garment_mask)) >= 24:
                med_g = np.median(torso[garment_mask], axis=0)
                swatches["primary_outfit"] = _rgb_to_hsv_deg(med_g)
                gr, gg, gb = med_g
                gl = 0.299 * gr + 0.587 * gg + 0.114 * gb
                c_max = max(gr, gg, gb)
                c_min = min(gr, gg, gb)
                sat = (c_max - c_min) / max(c_max, 1.0)
                if sat < 0.14:
                    garment_desc = "warm cream-ivory kimono" if gl > 165 else (
                        "charcoal-black kimono" if gl < 95 else "warm slate-grey kimono"
                    )
                elif gg >= gr + 6 and gg >= gb + 6:
                    garment_desc = "deep forest-emerald kimono" if gl < 115 else "rich moss-green kimono"
                elif gb >= gr + 8 and gb >= gg + 2:
                    garment_desc = "deep navy-indigo kimono" if gl < 120 else "slate-blue kimono"
                elif gr >= gg + 18 and gr >= gb + 18:
                    garment_desc = "rich crimson-burgundy kimono" if gl < 115 else "terracotta-rust kimono"
                elif gr >= gb + 12:
                    garment_desc = "warm amber-ochre kimono" if gl > 155 else "warm chestnut-brown kimono"
                else:
                    garment_desc = "traditional Edo kimono"
            if not garment_desc and fallback_desc:
                parts = [p.strip() for p in fallback_desc.split(",") if p.strip()]
                if parts:
                    garment_desc = parts[-1]
            return f"{hair_desc}, warm natural skin" + (f", {garment_desc}" if garment_desc else ""), swatches

        for rec in panel_records:
            rec["prompt"] = build_panel_prompt(
                rec["char_ids"],
                rec["has_bubbles"],
                char_descriptions,
                has_drawn_scenery=rec.get("has_drawn_scenery", True),
                style_prompt=style_prompt,
            )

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

        recorded_char_anchors: set[str] = set()
        panel_done: List[bool] = [False] * len(panel_records)

        def _record_char_anchors(rec: Dict[str, Any], col_crop: np.ndarray) -> None:
            cmasks = rec.get("char_masks_cropped", [])
            for c_pos, (cid, cbox) in enumerate(zip(rec["char_ids"], rec["char_boxes"])):
                x1, y1, x2, y2 = cbox
                if cid not in recorded_char_anchors and x2 - x1 >= 16 and y2 - y1 >= 16:
                    recorded_char_anchors.add(cid)
                    crop = _extract_char_ref(col_crop, cbox)
                    cmask = cmasks[c_pos] if c_pos < len(cmasks) else None
                    observed_desc, observed_swatches = _classify_observed_char_palette(
                        col_crop, cbox, cmask, fallback_desc=char_descriptions.get(cid, "")
                    )
                    if observed_desc:
                        char_descriptions[cid] = observed_desc
                    ref_img_path = refs_out_dir / f"{cid}_ref.png"
                    Image.fromarray(crop).save(ref_img_path, compress_level=1)
                    if cid in memory_bank.clusters:
                        memory_bank.clusters[cid].payload.canonical_ref_image_path = str(ref_img_path)
                        if observed_swatches:
                            memory_bank.clusters[cid].payload.hsv_palette.update(observed_swatches)

        def _run_colorize_pass(
            pass_indices: List[int],
            reference_lists: Optional[List[List[np.ndarray]]] = None,
        ) -> None:
            if not pass_indices:
                return
            refs_for_pass = (
                reference_lists
                if reference_lists is not None
                else [[] for _ in pass_indices]
            )

            def _on_chunk_complete(start: int, end: int, chunk_outs: List[np.ndarray]) -> None:
                for idx, col_crop in zip(pass_indices[start:end], chunk_outs):
                    rec = panel_records[idx]
                    Image.fromarray(col_crop, mode="RGB").save(rec["col_path"], compress_level=1)
                    panel_done[idx] = True
                    _record_char_anchors(rec, col_crop)

            colorizer.colorize_batch(
                line_art_images=[panel_records[i]["bw_path"] for i in pass_indices],
                prompts=[panel_records[i]["prompt"] for i in pass_indices],
                reference_lists=refs_for_pass,
                max_side=max_side,
                seeds=[seed + i for i in pass_indices],
                max_sides=[panel_records[i]["max_side"] for i in pass_indices],
                chunk_size=48,
                on_chunk_complete=_on_chunk_complete,
            )

        gc.collect()
        with telemetry.stage("stage4_colorization") as s4_m:
            try:
                t_p1 = time.perf_counter()
                # Pass 1 runs ONLY canonical character anchors (1 best panel per character) + non-character scene openers
                pass1_set = {p_idx for _, p_idx in char_best_panel.values()}
                for member_idxs in scene_groups:
                    first_idx = member_idxs[0]
                    if not panel_records[first_idx]["skip_diffusion"] and not panel_records[first_idx]["char_ids"]:
                        pass1_set.add(first_idx)
                pass1_indices = sorted(
                    idx for idx in pass1_set if 0 <= idx < len(panel_records) and not panel_records[idx]["skip_diffusion"]
                )
                if not pass1_indices:
                    pass1_indices = [idx for idx, rec in enumerate(panel_records) if not rec["skip_diffusion"]][:1]

                print(f"[Stage 4] Pass 1 starting ({len(pass1_indices)} anchor/opener panels)...", flush=True)
                _run_colorize_pass(pass1_indices)
                s4_m.extra["pass1_panels"] = len(pass1_indices)
                s4_m.extra["pass1_sec"] = round(time.perf_counter() - t_p1, 3)

                t_p2 = time.perf_counter()
                pass2_indices = [
                    i for i in range(len(panel_records)) if not panel_done[i] and not panel_records[i]["skip_diffusion"]
                ]
                pass2_refs: List[List[np.ndarray]] = []
                for idx in pass2_indices:
                    rec = panel_records[idx]
                    # Use observed Pass-1 text palette lock cleanly without image-reference compositing,
                    # preventing FLUX.3 Klein reference_latents from pasting portraits/bodies over close-ups.
                    pass2_refs.append([])
                    rec["prompt"] = build_panel_prompt(
                        rec["char_ids"],
                        rec["has_bubbles"],
                        char_descriptions,
                        ref_char_ids=(),
                        has_scene_ref=False,
                        has_drawn_scenery=rec.get("has_drawn_scenery", True),
                        style_prompt=style_prompt,
                    )

                print(f"[Stage 4] Pass 2 starting ({len(pass2_indices)} remaining panels)...", flush=True)
                _run_colorize_pass(pass2_indices, reference_lists=pass2_refs)
                s4_m.extra["pass2_panels"] = len(pass2_indices)
                s4_m.extra["pass2_sec"] = round(time.perf_counter() - t_p2, 3)
                s4_m.extra["skipped_divider_panels"] = sum(1 for r in panel_records if r["skip_diffusion"])
            finally:
                del colorizer
                vram_mgr.teardown_active_phase()
                del recorded_char_anchors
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
                    Image.fromarray(updated, mode="RGB").save(panel_records[m_idx]["col_path"], compress_level=1)
            s4_m.extra["reinhard_sec"] = round(time.perf_counter() - t_reinhard, 3)

        # Stage 5: Stream page-by-page line-art fusion & zero-bleed bubble compositing
        color_page_paths: List[Path] = []
        bubble_chromas: List[float] = []
        edge_ssims: List[float] = []
        delta_es: Dict[str, float] = {}

        panels_by_page: Dict[int, List[int]] = {}
        for r_idx, rec in enumerate(panel_records):
            panels_by_page.setdefault(rec["page_idx"], []).append(r_idx)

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

                any_colored_panel = False
                panel_union = np.zeros((h, w), dtype=np.uint8)
                for r_idx in panels_by_page.get(p_idx, []):
                    rec = panel_records[r_idx]
                    b = rec["bbox"]
                    panel_union[b.y1 : b.y2, b.x1 : b.x2] = 1
                    if not panel_done[r_idx]:
                        continue
                    any_colored_panel = True
                    col_crop = _load_rgb(rec["col_path"])
                    page_color[b.y1 : b.y2, b.x1 : b.x2] = col_crop
                    for cid, cbox, cropped_cm in zip(rec["char_ids"], rec["char_boxes"], rec["char_masks_cropped"]):
                        x1, y1, x2, y2 = cbox
                        if (
                            len(char_samples_for_delta_e.get(cid, [])) < 6
                            and x2 > x1
                            and y2 > y1
                            and int(np.sum(cropped_cm > 0)) > 16
                        ):
                            char_samples_for_delta_e.setdefault(cid, []).append(
                                (col_crop[y1:y2, x1:x2].copy(), cropped_cm)
                            )
                    rec["char_masks_cropped"] = []

                if any_colored_panel:
                    gutter_mask = ((panel_union == 0) & (gray_page >= 235)).astype(np.uint8)
                    fused = fuse_luminance_line_art(page_color, lmap, gamma=1.15)
                    final_page = composite_zero_bleed_page(
                        orig_high_dpi=orig_rgb,
                        fused_color_rgb=fused,
                        bubble_mask=bmask,
                        gutter_mask=gutter_mask,
                    )
                    del fused, gutter_mask
                else:
                    final_page = orig_rgb

                cab = compute_mean_bubble_chroma(final_page, bmask)
                essim = compute_edge_ssim(gray_page, final_page, bubble_mask=bmask) if any_colored_panel else 1.0
                bubble_chromas.append(cab)
                edge_ssims.append(essim)

                out_page_path = pages_out_dir / f"page_{p_idx + 1:03d}_color.png"
                Image.fromarray(final_page, mode="RGB").save(out_page_path, compress_level=1)
                color_page_paths.append(out_page_path)

                strip = _make_comparison_strip(orig_rgb, final_page)
                Image.fromarray(strip, mode="RGB").save(
                    comp_out_dir / f"comparison_page_{p_idx + 1:03d}.png", compress_level=1
                )

                del gray_page, lmap, bmask, orig_rgb, page_color, final_page, strip, panel_union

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
        if progress_callback is not None:
            progress_callback({"stage": "complete", "progress": 1.0, "report": report})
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
        default=8,
        help="FLUX.3 Image Klein sampling steps (default: 8 balanced vivid mode; official distilled schedule: 16).",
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
        )
        print(json.dumps(report, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
