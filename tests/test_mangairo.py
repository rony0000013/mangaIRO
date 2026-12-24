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
    assert "<ref_image_0>" in prompt
    assert "<ref_image_1>" in prompt and "char_001" in prompt
    assert "<ref_image_2>" in prompt and "char_002" in prompt
    assert "<ref_image_3>" in prompt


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
    assert "<ref_image_0>" in prompt
    assert "every hair lock is fully colored" in prompt
    assert "pure white" not in prompt.lower()
    assert "blank white" not in prompt.lower()
    assert "never leave white" not in prompt.lower()

    html = render_studio_html(default_style=custom)
    assert 'id="stylePrompt"' in html
    assert custom in html
    assert len(STYLE_PRESETS) >= 3

    # Open white paper / hair strands around boundaryless essential dialogue must NOT be masked beyond 2px glyph halo
    open_page = np.full((256, 256), 250, dtype=np.uint8)
    # Dark text glyphs centered inside tb (100..150, 100..140)
    open_page[115:125, 115:135] = 20
    tb = BoundingBox(100, 100, 150, 140)
    ctd = ComicTextDetectorWrapper()
    preserve, _, _ = ctd.build_bubble_and_sfx_masks(open_page, [tb], [True])
    # Adjacent white halo touching glyph stays protected (1), while open distant white hair (e.g. y=20, x=120) stays unmasked (0)
    assert int(preserve[114, 120]) == 1
    assert int(preserve[20, 120]) == 0


def test_stage5_smooth_non_brightening_fusion_and_white_void_ratio() -> None:
    from mangairo_studio.stage5_composite import detect_white_void_ratio, rgb_to_lab

    # Dark base RGB across a full 0..255 line-art ramp (width=256)
    color = np.full((16, 256, 3), [40, 35, 30], dtype=np.uint8)
    ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :], (16, 1))
    fused = fuse_luminance_line_art(color, ramp, gamma=1.15)

    orig_l = float(rgb_to_lab(color)[0, 0, 0])
    fused_lab = rgb_to_lab(fused)
    row_l = fused_lab[8, :, 0]
    assert float(np.max(row_l)) <= orig_l + 0.5
    # Verify C1 continuity across the legacy discontinuity window (134..140)
    diffs = np.abs(np.diff(row_l[130:145]))
    assert float(np.max(diffs)) < 3.0
    # Pure black ink (<= 45) must have zero chroma
    dark_chroma = np.sqrt(fused_lab[:, :46, 1] ** 2 + fused_lab[:, :46, 2] ** 2)
    assert float(np.max(dark_chroma)) < 0.5

    # White-void detector distinguishes washed-out white vs vivid color (ignoring bubbles and ink)
    orig_gray = np.full((64, 64), 180, dtype=np.uint8)
    orig_gray[:8, :] = 10  # Ink lines ignored
    bubble = np.zeros((64, 64), dtype=np.uint8)
    bubble[8:20, 8:20] = 1
    washed = np.full((64, 64, 3), 252, dtype=np.uint8)
    vivid = np.full((64, 64, 3), [210, 65, 95], dtype=np.uint8)
    vivid[bubble > 0] = 255
    assert detect_white_void_ratio(washed, orig_gray, bubble_mask=bubble) > 0.8
    assert detect_white_void_ratio(vivid, orig_gray, bubble_mask=bubble) < 0.05


def test_stage3_volume_clustering_25_characters_anisotropic() -> None:
    from mangairo_studio.stage3_reid import CharacterObservation

    rng = np.random.default_rng(2026)
    shared_mu_m = rng.normal(size=256).astype(np.float32)
    shared_mu_m /= np.linalg.norm(shared_mu_m)
    shared_mu_d = rng.normal(size=768).astype(np.float32)
    shared_mu_d /= np.linalg.norm(shared_mu_d)

    num_chars = 25
    protos_m = []
    protos_d = []
    for _ in range(num_chars):
        pm = rng.normal(size=256).astype(np.float32)
        pm /= np.linalg.norm(pm)
        pd = rng.normal(size=768).astype(np.float32)
        pd /= np.linalg.norm(pd)
        protos_m.append(pm)
        protos_d.append(pd)

    observations = []
    obs_id = 0
    panel_obs_map: dict[tuple[int, int], list[int]] = {}
    for c_i in range(num_chars):
        for app in range(4):
            # Co-occur pairs on the same panel to exercise hard cannot-link constraints
            page_idx = app * 5 + (c_i // 5)
            panel_idx = (c_i // 2) % 3
            nm = rng.normal(size=256).astype(np.float32)
            nm /= np.linalg.norm(nm)
            nb = rng.normal(size=768).astype(np.float32)
            nb /= np.linalg.norm(nb)
            nh = rng.normal(size=768).astype(np.float32)
            nh /= np.linalg.norm(nh)
            vm = 0.80 * shared_mu_m + 0.20 * protos_m[c_i] + 0.05 * nm
            vb = 0.80 * shared_mu_d + 0.20 * protos_d[c_i] + 0.05 * nb
            vh = 0.80 * shared_mu_d + 0.20 * protos_d[c_i] + 0.05 * nh
            observations.append(
                CharacterObservation(
                    obs_id=obs_id,
                    page_idx=page_idx,
                    panel_idx=panel_idx,
                    magi_local_label=-1,
                    v_magi=vm,
                    v_dino_body=vb,
                    v_dino_head=vh,
                    quality_score=float(100 + app),
                )
            )
            panel_obs_map.setdefault((page_idx, panel_idx), []).append(obs_id)
            obs_id += 1

    bank = CharacterMemoryBank()
    obs_to_cid = bank.cluster_volume_observations(observations)
    assert 20 <= len(bank.clusters) <= 25
    # Verify zero same-panel cannot-link violations
    for _, oids in panel_obs_map.items():
        assigned = [obs_to_cid[oid] for oid in oids]
        assert len(assigned) == len(set(assigned))


def test_stage2_roi_open_bubble_boundary_leak_rejection() -> None:
    from mangairo_studio.stage2_masks import ComicTextDetectorWrapper

    # White canvas with an open partial frame that leaks straight out to the ROI boundary
    page = np.full((300, 300), 250, dtype=np.uint8)
    page[100:104, 100:180] = 15  # Top wall only
    page[100:170, 100:104] = 15  # Left wall only (bottom & right wide open!)
    page[125:145, 125:155] = 20  # Text glyphs
    tb = BoundingBox(110, 110, 175, 165)

    ctd = ComicTextDetectorWrapper()
    roi_comp = ctd._roi_closed_bubble_fill(page, tb, ink_contour_threshold=125, max_comp_px=12000)
    assert int(np.count_nonzero(roi_comp)) == 0

    preserve, _, _ = ctd.build_bubble_and_sfx_masks(page, [tb], [True])
    assert int(preserve[15, 15]) == 0
    assert int(preserve[260, 260]) == 0


def test_stage4_area_budget_snap_and_sliding_window_scenes() -> None:
    from mangairo_studio.stage4_colorize import _snap_to_multiple_of_16

    orig_w, orig_h = 1200, 280
    tw, th = _snap_to_multiple_of_16(orig_w, orig_h, max_side=640)
    assert tw % 16 == 0 and th % 16 == 0
    orig_ar = orig_w / orig_h
    new_ar = tw / th
    assert abs(new_ar - orig_ar) / orig_ar < 0.10

    # Shot / reverse-shot cutback [A, B, A] re-joins into [[0, 2], [1]]
    e_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert group_panels_into_scenes([e_a, e_b, e_a], sim_threshold=0.74, lookback_window=8) == [[0, 2], [1]]


def test_palette_classifier_full_spectrum_and_layout_json() -> None:
    import json

    from mangairo_studio.cli import classify_observed_char_palette

    # Synthetic character crop: bright golden-blonde hair (top 36%), skin face, red jacket + ivory shirt
    crop = np.full((120, 80, 3), 128, dtype=np.uint8)
    mask = np.zeros((120, 80), dtype=np.uint8)
    mask[4:116, 10:70] = 1
    crop[4:40, 12:68] = [240, 210, 110]  # Light blonde hair (luma >> 95)
    crop[40:54, 24:56] = [235, 190, 160]  # Warm skin
    crop[54:116, 10:48] = [200, 40, 45]  # Red jacket (dominant)
    crop[54:116, 48:70] = [235, 232, 222]  # Ivory shirt (secondary)

    desc, swatches = classify_observed_char_palette(crop, (0, 0, 80, 120), char_mask=mask)
    assert "hair" in swatches
    assert any(tok in desc.lower() for tok in ("blonde", "golden", "amber"))
    assert any(tok in desc.lower() for tok in ("red", "crimson", "burgundy"))
    assert any(tok in desc.lower() for tok in ("ivory", "cream", "white", "silver", "grey"))

    # Pass right char first, left char second -> build_panel_prompt must sort left-to-right (<obj_1>, <obj_2>)
    prompt = build_panel_prompt(
        char_ids=["char_right", "char_left"],
        has_bubbles=False,
        descriptions={"char_left": "blonde hair, red jacket", "char_right": "black hair, blue coat"},
        ref_char_ids=["char_left", "char_right"],
        char_boxes=[(260, 40, 380, 280), (20, 30, 150, 270)],
        pan_size=(400, 300),
    )
    assert prompt.index("<obj_1>") < prompt.index("<obj_2>")
    assert "on the left" in prompt and "on the right" in prompt
    json_tail = prompt[prompt.index('[{"id":') :]
    rows = json.loads(json_tail)
    assert len(rows) == 2
    assert rows[0]["id"] == "obj_1" and rows[1]["id"] == "obj_2"
    for row in rows:
        ymin, xmin, ymax, xmax = row["bbox"]
        assert 0 <= ymin <= ymax <= 1000
        assert 0 <= xmin <= xmax <= 1000
    assert rows[0]["bbox"][1] < rows[1]["bbox"][1]


def test_studio_ui_controls_and_image_403_guard(tmp_path: Path) -> None:
    import threading
    import urllib.error
    import urllib.parse
    import urllib.request
    from http.server import ThreadingHTTPServer

    from PIL import Image

    from mangairo_studio.studio_ui import StudioJobManager, make_studio_handler, render_studio_html

    html = render_studio_html()
    assert 'id="quantMode"' in html
    assert 'id="progressBar"' in html
    assert 'value="12"' in html

    out_dir = tmp_path / "allowed_out"
    other_dir = tmp_path / "outside"
    out_dir.mkdir()
    other_dir.mkdir()
    ok_img = out_dir / "ok.png"
    bad_img = other_dir / "secret.png"
    Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(ok_img)
    Image.fromarray(np.full((16, 16, 3), 240, dtype=np.uint8)).save(bad_img)

    mgr = StudioJobManager(initial_output_dir=out_dir)
    handler = make_studio_handler(mgr, html.encode("utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Allowed path inside active_output_dir -> 200
        ok_url = f"http://127.0.0.1:{port}/api/image?path={urllib.parse.quote(str(ok_img))}"
        with urllib.request.urlopen(ok_url, timeout=5) as resp:
            assert resp.status == 200

        # Outside path -> 403
        bad_url = f"http://127.0.0.1:{port}/api/image?path={urllib.parse.quote(str(bad_img))}"
        raised_403 = False
        try:
            urllib.request.urlopen(bad_url, timeout=5)
        except urllib.error.HTTPError as exc:
            raised_403 = exc.code == 403
        assert raised_403 is True
    finally:
        server.shutdown()
        server.server_close()


def test_end_to_end_mocked_chapter_pipeline_on_sample(tmp_path: Path, monkeypatch) -> None:
    import zipfile

    from PIL import Image

    import mangairo_studio.cli as cli_mod
    from mangairo_studio.stage2_masks import PageLayoutGraph

    sample_dir = Path(__file__).resolve().parents[1] / "samples" / "bw_manhwa_chapter"
    in_dir = tmp_path / "in_chapter"
    out_dir = tmp_path / "out_chapter"
    in_dir.mkdir()

    # Load sample B&W pages and create a 3-page chapter: 1 official color page + 2 B&W sample pages
    p1_bw = np.asarray(Image.open(sample_dir / "page_001.png").convert("RGB"), dtype=np.uint8)
    p2_bw = np.asarray(Image.open(sample_dir / "page_002.png").convert("RGB"), dtype=np.uint8)
    h, w = p1_bw.shape[:2]

    col_page = np.full((h, w, 3), [40, 120, 215], dtype=np.uint8)
    # Draw character silhouette region on color page (high saturation => kanto-kara)
    cy1, cy2 = int(0.15 * h), int(0.75 * h)
    cx1, cx2 = int(0.20 * w), int(0.55 * w)
    col_page[cy1 : cy1 + (cy2 - cy1) // 3, cx1:cx2] = [235, 200, 95]  # Blonde hair
    col_page[cy1 + (cy2 - cy1) // 3 : cy2, cx1:cx2] = [195, 45, 50]  # Red outfit

    Image.fromarray(col_page, mode="RGB").save(in_dir / "001_color.png")
    Image.fromarray(p1_bw, mode="RGB").save(in_dir / "002_page.png")
    Image.fromarray(p2_bw, mode="RGB").save(in_dir / "003_page.png")

    shared_vec_m = np.zeros(256, dtype=np.float32)
    shared_vec_m[0] = 1.0
    shared_vec_m_hero2 = np.zeros(256, dtype=np.float32)
    shared_vec_m_hero2[1] = 1.0
    shared_vec_d = np.zeros(768, dtype=np.float32)
    shared_vec_d[0] = 1.0
    shared_vec_d_hero2 = np.zeros(768, dtype=np.float32)
    shared_vec_d_hero2[1] = 1.0

    class MockMagi:
        def __init__(self, model_dir=None) -> None:
            self.call_idx = 0

        def analyze_pages_batch(self, pages_rgb, run_ocr=False):
            out = []
            for p_arr in pages_rgb:
                ph, pw = p_arr.shape[:2]
                c_hero1 = BoundingBox(int(0.20 * pw), int(0.15 * ph), int(0.55 * pw), int(0.75 * ph))
                c_hero2 = BoundingBox(int(0.58 * pw), int(0.20 * ph), int(0.88 * pw), int(0.80 * ph))
                pan = BoundingBox(10, 10, pw - 10, ph - 10)
                if self.call_idx == 0:
                    # Official color page contains Hero 1
                    out.append(
                        PageLayoutGraph(
                            panels_r2l=[pan],
                            characters=[c_hero1],
                            text_blocks=[],
                            speaker_links={},
                            character_cluster_labels=[0],
                            is_essential_text=[],
                            ocr_texts=[],
                            character_embeddings=[shared_vec_m.copy()],
                        )
                    )
                else:
                    # B&W pages contain BOTH Hero 1 (harvested from color page) and Hero 2 (anchored in Pass 1)
                    out.append(
                        PageLayoutGraph(
                            panels_r2l=[pan],
                            characters=[c_hero1, c_hero2],
                            text_blocks=[],
                            speaker_links={},
                            character_cluster_labels=[0, 1],
                            is_essential_text=[],
                            ocr_texts=[],
                            character_embeddings=[shared_vec_m.copy(), shared_vec_m_hero2.copy()],
                        )
                    )
                self.call_idx += 1
            return out

        def unload(self) -> None:
            pass

    class MockToonOut:
        def __init__(self, model_dir=None) -> None:
            pass

        def load(self) -> str:
            return "mock"

        def unload(self) -> None:
            pass

        def segment_characters_batch(self, page_rgb, char_boxes, bubble_mask=None, context_pad_ratio=0.10):
            ph, pw = page_rgb.shape[:2]
            masks = []
            for cb in char_boxes:
                m = np.zeros((ph, pw), dtype=np.uint8)
                # Leave a 4px border unmasked inside cb so neutral-gray ref masking is verifiable
                m[cb.y1 + 4 : max(cb.y1 + 5, cb.y2 - 4), cb.x1 + 4 : max(cb.x1 + 5, cb.x2 - 4)] = 1
                masks.append(m)
            return masks

    class MockDINO:
        def __init__(self, model_dir=None) -> None:
            pass

        def unload(self) -> None:
            pass

        def extract_head_and_body(self, crop, mask=None):
            # Use mean red channel to separate Hero 1 vs Hero 2 consistently across color & B&W
            if float(crop[..., 0].mean()) > 170.0:
                return shared_vec_d.copy(), shared_vec_d.copy()
            # Use bbox width ratio? Even simpler: check shape/content with deterministic fallback via x-width
            return shared_vec_d_hero2.copy(), shared_vec_d_hero2.copy()

        def extract(self, crop, mask=None):
            return shared_vec_d.copy()

    class MockInsightFace:
        def __init__(self, model_dir=None) -> None:
            pass

        def unload(self) -> None:
            pass

        def detect_faces_on_page(self, page_rgb):
            return []

        def extract_for_character_box(self, page_rgb, char_box, page_faces):
            return None, False

    colorizer_calls = []

    class MockColorizer:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def colorize_batch(
            self,
            line_art_images,
            prompts,
            reference_lists=None,
            max_side=768,
            seeds=None,
            max_sides=None,
            chunk_size=20,
            on_chunk_complete=None,
            item_steps=None,
        ):
            call_num = len(colorizer_calls) + 1
            colorizer_calls.append(
                {
                    "prompts": list(prompts),
                    "reference_lists": reference_lists,
                    "seeds": seeds,
                    "item_steps": item_steps,
                }
            )
            outs = []
            for img_p in line_art_images:
                with Image.open(img_p) as im:
                    iw, ih = im.size
                if call_num == 2:
                    # Force washed-out white output on Pass 2 to trigger selective white-void retry
                    outs.append(np.full((ih, iw, 3), 252, dtype=np.uint8))
                else:
                    outs.append(np.full((ih, iw, 3), [75, 130, 210], dtype=np.uint8))
            if on_chunk_complete is not None:
                on_chunk_complete(0, len(outs), outs)
            return outs

    # Return identical Hero 1 embedding whenever the mock box is placed on the left half of the page
    def _hero_aware_extract_head_and_body(self, crop, mask=None):
        v = shared_vec_d.copy() if crop.shape[1] >= int(0.32 * w) else shared_vec_d_hero2.copy()
        return v, v

    monkeypatch.setattr(MockDINO, "extract_head_and_body", _hero_aware_extract_head_and_body)
    monkeypatch.setattr(cli_mod, "MagiV3Analyzer", MockMagi)
    monkeypatch.setattr(cli_mod, "ToonOutSegmenter", MockToonOut)
    monkeypatch.setattr(cli_mod, "DINOv3Extractor", MockDINO)
    monkeypatch.setattr(cli_mod, "InsightFaceExtractor", MockInsightFace)
    monkeypatch.setattr(cli_mod, "Flux3KleinColorizer", MockColorizer)

    events = []
    report = cli_mod.run_chapter_pipeline(
        input_path=in_dir,
        output_dir=out_dir,
        steps=12,
        stitch_spreads=False,
        progress_callback=lambda ev: events.append(ev),
    )

    assert report["num_input_pages"] == 3
    assert report["mean_bubble_chroma_cab"] == 0.0
    assert report["pdf_verification"]["direction"] == "/R2L"
    assert report["pdf_verification"]["page_layout"] == "/TwoPageRight"
    cbz_path = Path(report["output_cbz"])
    assert cbz_path.exists() and cbz_path.stat().st_size > 0
    with zipfile.ZipFile(cbz_path) as zf:
        assert len(zf.namelist()) >= 3

    # Verify official color page preserved untouched
    saved_col = np.asarray(Image.open(out_dir / "pages" / "page_001_color.png").convert("RGB"))
    assert np.array_equal(saved_col, col_page)

    # Verify kanto-kara harvesting, Pass 2 refs, and white-void retry metrics
    stage_extras = {s["name"]: s.get("extra", {}) for s in report["stage_telemetry"]}
    assert stage_extras["stage2_3_perception_and_reid"]["official_color_chars_harvested"] >= 1
    assert stage_extras["stage4_colorization"]["white_void_retried"] >= 1
    assert stage_extras["stage4_colorization"]["white_void_improved"] >= 1

    # Pass 1, Pass 2, and Retry all fired
    assert len(colorizer_calls) == 3
    p2_call = colorizer_calls[1]
    assert p2_call["reference_lists"] and len(p2_call["reference_lists"][0]) >= 1
    # Verify masked neutral-gray border on the visual ref crop
    first_ref = p2_call["reference_lists"][0][0]
    assert np.array_equal(first_ref[0, 0], np.array([128, 128, 128], dtype=np.uint8))
    assert "<ref_image_1>" in p2_call["prompts"][0]
    assert "<obj_1>" in p2_call["prompts"][0]
    assert '"bbox":' in p2_call["prompts"][0]

    retry_call = colorizer_calls[2]
    assert retry_call["item_steps"][0] == 16
    assert retry_call["seeds"][0] >= 42 + 7919

    emitted_stages = [ev["stage"] for ev in events]
    for required in ("stage1", "phase1a_magi", "phase1b_seg_reid", "stage4_pass1", "stage4_pass2", "stage4_retry", "stage5", "stage6", "complete"):
        assert required in emitted_stages


def test_stage5_pixel_perfect_chroma_lock_and_hybrid_modes() -> None:
    from mangairo_studio.stage5_composite import rgb_to_lab
    from mangairo_studio.studio_ui import render_studio_html

    # Base scan: dark ink (15), mid-tone shading (120), flat white area (250)
    base_gray = np.full((32, 96), 120, dtype=np.uint8)
    base_gray[:, :24] = 15
    base_gray[:, 64:] = 250
    # Simulated diffusion output with deliberately shifted brightness & vivid red color
    color_shifted = np.full((32, 96, 3), [220, 45, 55], dtype=np.uint8)
    color_shifted[:, 24:64] = [250, 210, 210]  # Much brighter than base mid-tone (120)

    # Strict chroma_lock MUST preserve base_gray L* everywhere (ink, mid-tone, white)
    locked = fuse_luminance_line_art(
        color_shifted, base_gray, blend_mode="chroma_lock", base_gray=base_gray
    )
    base_l = rgb_to_lab(base_gray)[..., 0]
    locked_lab = rgb_to_lab(locked)
    assert float(np.max(np.abs(locked_lab[:, :24, 0] - base_l[:, :24]))) < 1.5
    assert float(np.max(np.abs(locked_lab[:, 24:64, 0] - base_l[:, 24:64]))) < 2.0
    assert float(np.max(np.abs(locked_lab[:, 64:, 0] - base_l[:, 64:]))) < 1.5
    # Ink stays pure zero-chroma black
    ink_chroma = np.hypot(locked_lab[:, :24, 1], locked_lab[:, :24, 2])
    assert float(np.max(ink_chroma)) < 0.5

    # Hybrid locks ink & mid-tone shading to base_gray, while dipping flat white so red color shows visibly
    hybrid = fuse_luminance_line_art(
        color_shifted, base_gray, blend_mode="hybrid", base_gray=base_gray
    )
    hybrid_lab = rgb_to_lab(hybrid)
    assert float(np.max(np.abs(hybrid_lab[:, :24, 0] - base_l[:, :24]))) < 1.5
    assert float(np.max(np.abs(hybrid_lab[:, 24:64, 0] - base_l[:, 24:64]))) < 2.0
    assert float(np.mean(hybrid_lab[:, 64:, 0])) < float(np.mean(base_l[:, 64:])) - 5.0
    assert float(np.mean(np.hypot(hybrid_lab[:, 64:, 1], hybrid_lab[:, 64:, 2]))) > 15.0

    html = render_studio_html()
    assert 'id="colorBlendMode"' in html
    assert 'value="chroma_lock"' in html


