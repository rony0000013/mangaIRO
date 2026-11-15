"""Comprehensive pytest suite for MangaIRO-Studio (Stages 1 to 6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mangairo_studio.cli import (
    build_panel_prompt,
    generate_synthetic_manga_spread_pair,
    run_demo_pipeline,
    select_panel_reference_images,
)
from mangairo_studio.model_registry import resolve_model_paths, verify_models_available
from mangairo_studio.stage1_ingest import (
    compute_page_aspect_ratio,
    descreen_halftone_fft,
    descreen_page_image,
    detect_and_stitch_double_spread,
    extract_pdf_pages,
    parse_page_index,
    split_stitched_spread,
)
from mangairo_studio.stage2_masks import (
    BoundingBox,
    compute_panel_background_mask,
    compute_sfx_halo_masks,
    flood_fill_speech_bubble_mask,
    sort_panels_r2l_reading_order,
)
from mangairo_studio.stage3_reid import (
    CharacterMemoryBank,
    DINOv3Extractor,
    InsightFaceExtractor,
    compute_crop_quality_heuristic,
    compute_reid_fusion_score,
    is_official_color_page,
    update_ema_centroid,
)
from mangairo_studio.stage4_colorize import (
    PanelJob,
    TwoPhaseVRAMManager,
    apply_reinhard_scene_illuminant_transfer,
    assign_resolution_bucket,
    compute_multidiffusion_tiles,
    group_panels_into_batches,
    group_panels_into_scenes,
    route_panel_colorizer_path,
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


def test_stage1_double_spread_stitch_and_split_roundtrip() -> None:
    page_r, page_l, _ = generate_synthetic_manga_spread_pair(height=360, width=250)
    assert 0.64 <= compute_page_aspect_ratio(page_r) <= 0.75

    canvases, metas = detect_and_stitch_double_spread(page_r, page_l, 0, 1)
    assert len(canvases) == 1
    assert metas[0].is_stitched_spread is True
    assert metas[0].border_white_ratio < 0.08
    assert metas[0].border_correlation > 0.65
    assert 1.28 <= metas[0].aspect_ratio <= 1.50

    rec_r, rec_l = split_stitched_spread(canvases[0], metas[0])
    assert np.array_equal(rec_r, page_r)
    assert np.array_equal(rec_l, page_l)


def test_stage1_separate_pages_with_white_gutter_do_not_stitch() -> None:
    page_r = np.full((360, 250), 250, dtype=np.uint8)
    page_l = np.full((360, 250), 250, dtype=np.uint8)
    canvases, metas = detect_and_stitch_double_spread(page_r, page_l, 0, 1)
    assert len(canvases) == 2
    assert metas[0].is_stitched_spread is False
    assert metas[1].is_stitched_spread is False


def test_stage1_descreen_halftone_fft_reduces_periodic_variance() -> None:
    yy, xx = np.mgrid[0:128, 0:128]
    halftone = (150.0 + 45.0 * np.sin(2.0 * np.pi * yy / 5.0) * np.sin(2.0 * np.pi * xx / 5.0)).astype(
        np.uint8
    )
    halftone[60:68, 20:108] = 15  # Dark ink stroke
    shade, line = descreen_halftone_fft(halftone)
    assert shade.shape == halftone.shape
    assert line.shape == halftone.shape
    # Periodic high-frequency variance in non-ink area should drop significantly
    assert float(np.std(shade[:50, :50])) < float(np.std(halftone[:50, :50]))
    # Dark ink stroke must remain dark in line map
    assert float(np.mean(line[62:66, 30:90])) <= 20.0


def test_stage2_r2l_panel_order_and_mask_algebra() -> None:
    p_top_left = BoundingBox(10, 10, 110, 100)
    p_top_right = BoundingBox(120, 12, 230, 98)
    p_bottom = BoundingBox(10, 120, 230, 220)
    ordered = sort_panels_r2l_reading_order([p_bottom, p_top_left, p_top_right])
    assert ordered == [p_top_right, p_top_left, p_bottom]

    panel_mask = np.ones((64, 64), dtype=np.uint8)
    bubble_mask = np.zeros((64, 64), dtype=np.uint8)
    bubble_mask[10:25, 10:25] = 1
    char_mask = np.zeros((64, 64), dtype=np.uint8)
    char_mask[18:45, 18:45] = 1

    bg_mask, clean_chars = compute_panel_background_mask(panel_mask, bubble_mask, [char_mask])
    # Character mask must exclude overlapping speech bubble pixels
    assert int(np.sum(clean_chars[0] & bubble_mask)) == 0
    # Background, bubble, and clean character masks must partition the panel cleanly
    assert int(np.sum(bg_mask & bubble_mask)) == 0
    assert int(np.sum(bg_mask & clean_chars[0])) == 0
    assert np.array_equal(bg_mask | bubble_mask | clean_chars[0], panel_mask)

    sfx = np.zeros((32, 32), dtype=np.uint8)
    sfx[16, 16] = 1
    dilated_sfx, halo = compute_sfx_halo_masks(sfx, dilation_px=3, halo_px=4)
    assert int(np.sum(dilated_sfx & halo)) == 0
    assert int(np.sum(halo)) > int(np.sum(dilated_sfx))


def test_stage3_reid_math_chibi_fallback_and_ema() -> None:
    rng = np.random.default_rng(7)
    v_m = rng.normal(size=256).astype(np.float32)
    v_d = rng.normal(size=768).astype(np.float32)
    v_f = rng.normal(size=512).astype(np.float32)

    score_exact, thresh_std = compute_reid_fusion_score(v_m, v_d, v_f, v_m, v_d, v_f, has_face=True)
    assert np.isclose(score_exact, 1.0, atol=1e-5)
    assert np.isclose(thresh_std, 0.78)

    # Simulate Chibi / SD deformation where Magi + DINOv2 moderately match (~0.68) and face is opposite
    v_m_chibi = 0.68 * v_m + 0.73 * rng.normal(size=256).astype(np.float32)
    v_d_chibi = 0.68 * v_d + 0.73 * rng.normal(size=768).astype(np.float32)
    score_no_fallback, thresh_hi = compute_reid_fusion_score(
        v_m_chibi, v_d_chibi, -v_f, v_m, v_d, v_f, has_face=True, is_chibi_or_speaker_linked=False
    )
    assert score_no_fallback < thresh_hi  # Fails standard 0.78 threshold

    score_chibi, thresh_chibi = compute_reid_fusion_score(
        v_m_chibi, v_d_chibi, -v_f, v_m, v_d, v_f, has_face=True, is_chibi_or_speaker_linked=True
    )
    assert np.isclose(thresh_chibi, 0.52)
    assert score_chibi >= thresh_chibi  # Succeeds with Chibi speaker-graph fallback!

    updated = update_ema_centroid(v_m, -v_m, alpha=0.10)
    assert np.isclose(np.linalg.norm(updated), 1.0, atol=1e-5)

    # Crop quality heuristic & official color page detection
    crop = np.zeros((32, 32), dtype=np.uint8)
    crop[::2, ::2] = 250
    cmask = np.ones((32, 32), dtype=np.uint8)
    q_no_face = compute_crop_quality_heuristic(crop, cmask, has_frontal_face=False)
    q_face = compute_crop_quality_heuristic(crop, cmask, has_frontal_face=True)
    assert np.isclose(q_face, 1.5 * q_no_face)

    color_cover = np.zeros((32, 32, 3), dtype=np.uint8)
    color_cover[..., 0] = 240
    color_cover[..., 1] = 40
    color_cover[..., 2] = 60
    bw_page = np.full((32, 32, 3), 180, dtype=np.uint8)
    assert is_official_color_page(color_cover) is True
    assert is_official_color_page(bw_page) is False


def test_stage4_vram_phases_buckets_and_reinhard_transfer() -> None:
    mgr = TwoPhaseVRAMManager()
    mgr.start_phase1_perception()
    assert mgr.active_phase == "phase1_perception"
    mgr.start_phase2_colorization()
    assert mgr.active_phase == "phase2_colorization"
    mgr.teardown_active_phase()
    assert mgr.active_phase == "idle" and len(mgr.loaded_models) == 0

    assert assign_resolution_bucket(480, 500) == "small_512x512"
    assert assign_resolution_bucket(512, 768) == "medium_512x768"
    assert assign_resolution_bucket(1024, 1024) == "large_1024x1024"

    jobs = [PanelJob(f"p_{i}", 400, 400, num_characters=1) for i in range(5)]
    jobs.append(PanelJob("p_crowd", 1536, 1536, num_characters=4))
    batched = group_panels_into_batches(jobs)
    assert len(batched["small_512x512"]) == 3  # 2 + 2 + 1 (max B=2)
    assert route_panel_colorizer_path(jobs[0]) == "flux3_klein_single_pass"
    assert route_panel_colorizer_path(jobs[-1]) == "flux3_klein_multidiffusion_tiled"

    # Scene grouping with DINOv3 similarity >= 0.72
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.95, 0.31, 0.0], dtype=np.float32)
    e3 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert group_panels_into_scenes([e1, e2, e3], sim_threshold=0.72) == [[0, 1], [2]]

    tiles = compute_multidiffusion_tiles(1536, 2048, tile_px=1024, overlap_px=256)
    assert len(tiles) >= 4

    anchor = np.full((32, 32, 3), [220, 140, 80], dtype=np.uint8)
    panel = np.full((32, 32, 3), [90, 150, 220], dtype=np.uint8)
    mask = np.ones((32, 32), dtype=np.uint8)
    aligned = apply_reinhard_scene_illuminant_transfer(panel, anchor, mask, mask, blend_weight=0.35)
    # Red channel warmth should shift toward anchor
    assert float(aligned[..., 0].mean()) > float(panel[..., 0].mean())


def test_stage5_zero_chroma_bleed_and_stage6_r2l_pdf(tmp_path: Path) -> None:
    page_r, _, seed = generate_synthetic_manga_spread_pair(height=240, width=180)
    bubble_mask = flood_fill_speech_bubble_mask(page_r, [seed])
    assert int(np.sum(bubble_mask)) > 100

    _, line_map = descreen_halftone_fft(page_r)
    saturated_color = np.full((240, 180, 3), [240, 50, 120], dtype=np.uint8)
    fused = fuse_luminance_line_art(saturated_color, line_map, gamma=1.15)
    final_page = composite_zero_bleed_page(page_r, fused, bubble_mask)

    # Mean CIE L*a*b* chroma inside speech bubble MUST be strictly 0.00
    assert compute_mean_bubble_chroma(final_page, bubble_mask) == 0.0
    # Outside bubble must retain color saturation
    outside_mask = 1 - bubble_mask
    assert compute_mean_bubble_chroma(final_page, outside_mask) > 15.0

    pdf_path = tmp_path / "test_r2l.pdf"
    assemble_lossless_r2l_manga_pdf(
        [final_page],
        pdf_path,
        dpi=300,
        bookmarks=[ChapterBookmark("Chapter 1", 0)],
    )
    meta = verify_manga_pdf_metadata(pdf_path)
    assert meta["num_pages"] == 1
    assert meta["direction"] == "/R2L"
    assert meta["page_layout"] == "/TwoPageRight"
    assert meta["bookmarks"] == ["Chapter 1"]

    extracted = extract_pdf_pages(pdf_path)
    assert len(extracted) == 1
    assert np.array_equal(extracted[0], final_page)


def test_end_to_end_cli_demo_pipeline(tmp_path: Path) -> None:
    report = run_demo_pipeline(tmp_path)
    assert report["spread_stitched"] is True
    assert report["reid_chibi_fallback_hit"] is True
    assert report["mean_bubble_chroma_cab"] == 0.0
    pdf_ver = report["pdf_verification"]
    assert isinstance(pdf_ver, dict)
    assert pdf_ver["direction"] == "/R2L"
    assert pdf_ver["page_layout"] == "/TwoPageRight"
    assert pdf_ver["num_pages"] == 2


def test_model_registry_and_new_stage_helpers(tmp_path: Path) -> None:
    paths = resolve_model_paths()
    assert paths.magiv3_dir.name == "magiv3"
    avail = verify_models_available()
    assert "magi_v3" in avail
    assert "flux3_klein_gguf" in avail

    # Stage 1 helpers
    assert parse_page_index("chapter_01_page_12.png") < parse_page_index("chapter_01_page_100.png")
    yy, xx = np.mgrid[0:64, 0:64]
    halftone = (140.0 + 40.0 * np.sin(2.0 * np.pi * yy / 4.0) * np.sin(2.0 * np.pi * xx / 4.0)).astype(
        np.uint8
    )
    halftone[20:28, 10:50] = 20
    clean_rgb, line_map = descreen_page_image(halftone)
    assert clean_rgb.shape == (64, 64)
    assert line_map.shape == (64, 64)

    # Stage 3 memory bank persistence
    bank = CharacterMemoryBank()
    rng = np.random.default_rng(12)
    vm = rng.normal(size=256).astype(np.float32)
    vd = rng.normal(size=768).astype(np.float32)
    vf = rng.normal(size=512).astype(np.float32)
    schema, _, _ = bank.match_or_register(
        v_magi=vm,
        v_dino=vd,
        v_face=vf,
        has_face=True,
    )
    bank_path = tmp_path / "bank.json"
    bank.save_to_disk(bank_path)
    loaded = CharacterMemoryBank.load_from_disk(bank_path)
    assert schema.character_id in loaded.clusters
    assert loaded.clusters[schema.character_id].payload.initialized is True

    # Stage 5 Telea pre-inpainting, Edge-SSIM, and Delta E_2000
    sfx_img = np.full((64, 64, 3), 200, dtype=np.uint8)
    sfx_img[28:36, 28:36] = 10
    sfx_mask = np.zeros((64, 64), dtype=np.uint8)
    sfx_mask[27:37, 27:37] = 1
    inpainted = pre_inpaint_sfx_telea(sfx_img, sfx_mask)
    assert float(inpainted[28:36, 28:36].mean()) > 150.0

    gray = np.full((64, 64), 220, dtype=np.uint8)
    gray[20:44, 20:22] = 10
    rgb_same = np.stack([gray, gray, gray], axis=-1)
    assert compute_edge_ssim(gray, rgb_same) >= 0.99

    c1 = np.full((32, 32, 3), [120, 160, 220], dtype=np.uint8)
    c2 = np.full((32, 32, 3), [122, 160, 218], dtype=np.uint8)
    m = np.ones((32, 32), dtype=np.uint8)
    assert compute_character_delta_e2000(c1, m, c2, m) < 2.0

    # Stage 6 CBZ + cast sheet
    cbz_path = tmp_path / "chapter.cbz"
    export_cbz_archive([c1, c2], cbz_path)
    assert cbz_path.exists() and cbz_path.stat().st_size > 0
    cast_sheet = generate_character_cast_sheet(loaded, width=400, height=560)
    assert cast_sheet.shape == (560, 400, 3)


def test_stage3_onnx_extractors_if_models_present() -> None:
    paths = resolve_model_paths()
    rec_path = paths.insightface_buffalo_s_dir / "w600k_mbf.onnx"
    if not paths.dinov3_onnx_path.exists() or not rec_path.exists():
        return
    img = np.full((128, 128, 3), 180, dtype=np.uint8)
    img[30:90, 40:80] = [210, 170, 140]
    dino = DINOv3Extractor(paths.models_root)
    emb = dino.extract(img)
    assert emb.shape == (768,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-4)

    face_ext = InsightFaceExtractor(paths.models_root)
    f_emb, _ = face_ext.extract(img, allow_upper_head_fallback=True)
    if f_emb is not None:
        assert f_emb.shape == (512,)
        assert np.isclose(np.linalg.norm(f_emb), 1.0, atol=1e-4)


def test_pass2_reference_selection_and_prompt_binding() -> None:
    char_crops = {
        "char_001": np.full((32, 32, 3), [200, 50, 50], dtype=np.uint8),
        "char_002": np.full((32, 32, 3), [50, 50, 200], dtype=np.uint8),
        "char_003": np.full((32, 32, 3), [50, 200, 50], dtype=np.uint8),
    }
    scene_crops = {0: np.full((48, 48, 3), [120, 130, 140], dtype=np.uint8)}
    refs, ref_cids, has_scene = select_panel_reference_images(
        char_ids=["char_001", "char_002", "char_001", "char_003"],
        char_anchor_crops=char_crops,
        scene_id=0,
        scene_anchor_crops=scene_crops,
        is_scene_anchor=False,
        max_refs=3,
    )
    assert len(refs) == 3
    assert ref_cids == ["char_001", "char_002"]
    assert has_scene is True

    prompt = build_panel_prompt(
        char_ids=["char_001", "char_002"],
        has_bubbles=True,
        descriptions={"char_001": "black hair, dark kimono", "char_002": "brown hair, olive robe"},
        ref_char_ids=ref_cids,
        has_scene_ref=has_scene,
    )
    assert "Image 2" in prompt and "char_001" in prompt
    assert "Image 3" in prompt and "char_002" in prompt
    assert "Image 4" in prompt


def test_extract_pdf_pages_without_deprecation_warnings(tmp_path: Path) -> None:
    import warnings

    page_r, page_l, _ = generate_synthetic_manga_spread_pair(height=180, width=120)
    rgb_r = np.stack([page_r] * 3, axis=-1)
    rgb_l = np.stack([page_l] * 3, axis=-1)
    pdf_path = tmp_path / "clean_r2l.pdf"
    assemble_lossless_r2l_manga_pdf([rgb_r, rgb_l], pdf_path, dpi=300)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        pages = extract_pdf_pages(pdf_path)

    assert len(pages) == 2
    pikepdf_deprecations = [
        w for w in caught if issubclass(w.category, DeprecationWarning) and "Page.images" in str(w.message)
    ]
    assert pikepdf_deprecations == []


def test_cast_sheet_pagination_and_dark_sfx_preservation(tmp_path: Path) -> None:
    from mangairo_studio.stage2_masks import ComicTextDetectorWrapper

    bank = CharacterMemoryBank()
    rng = np.random.default_rng(99)
    for idx in range(24):
        vm = rng.normal(size=256).astype(np.float32)
        vd = rng.normal(size=768).astype(np.float32)
        vf = rng.normal(size=512).astype(np.float32)
        bank.match_or_register(vm, vd, vf, has_face=True, page_number=idx + 1)

    sheets = generate_character_cast_sheets(bank, width=1200, height=1680)
    assert len(sheets) >= 2
    assert sheets[0].shape == (1680, 1200, 3)

    # Dark night sky with white floating SFX lettering should protect only white strokes, not dark sky
    dark_page = np.full((128, 128), 18, dtype=np.uint8)
    dark_page[40:56, 40:88] = 242
    sfx_box = BoundingBox(30, 30, 98, 66)
    ctd = ComicTextDetectorWrapper()
    preserve, sfx_dilated, _ = ctd.build_bubble_and_sfx_masks(dark_page, [sfx_box], [False])
    # Corner of dark sky inside box must remain unmasked (0) so Telea/Stage5 don't smear a grey rectangle
    assert int(sfx_dilated[31, 31]) == 0
    assert int(preserve[48, 64]) == 1


def test_custom_style_prompt_studio_ui_and_open_hair_leak_guard() -> None:
    from mangairo_studio.stage2_masks import ComicTextDetectorWrapper
    from mangairo_studio.studio_ui import STYLE_PRESETS, render_studio_html

    custom = "Studio Ghibli painterly Edo watercolor aesthetic with warm golden sunlight"
    prompt = build_panel_prompt(
        char_ids=["char_001"],
        has_bubbles=True,
        descriptions={"char_001": "jet-black hair, warm skin, indigo kimono"},
        style_prompt=custom,
    )
    assert custom in prompt
    assert "never leave white hair" in prompt

    html = render_studio_html(default_style=custom)
    assert 'id="stylePrompt"' in html
    assert custom in html
    assert len(STYLE_PRESETS) >= 3

    # Open white paper / hair strands around boundaryless essential dialogue must NOT be masked beyond 6px glyph halo
    open_page = np.full((256, 256), 250, dtype=np.uint8)
    # Dark text glyphs centered inside tb (100..150, 100..140)
    open_page[115:125, 115:135] = 20
    tb = BoundingBox(100, 100, 150, 140)
    ctd = ComicTextDetectorWrapper()
    preserve, _, _ = ctd.build_bubble_and_sfx_masks(open_page, [tb], [True])
    # Adjacent white halo touching glyph stays protected (1), while open distant white hair (e.g. y=20, x=120) stays unmasked (0)
    assert int(preserve[114, 120]) == 1
    assert int(preserve[20, 120]) == 0
