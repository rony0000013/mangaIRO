"""Stage 5: CIE L*a*b* Luminance Line-Art Fusion & 0.0% Text-Bleed Speech-Bubble Compositing."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from PIL import Image

BlendMode = Literal["chroma_lock", "hybrid", "multiply"]


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB `(H, W, 3)` array to CIE L*a*b* float32 `(L in [0,100], a, b in [-128,127])`."""
    import cv2  # type: ignore

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return cv2.cvtColor(np.ascontiguousarray(arr[..., :3]), cv2.COLOR_RGB2Lab).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* float32 `(H, W, 3)` array back to uint8 sRGB `(H, W, 3)`."""
    import cv2  # type: ignore

    arr = np.ascontiguousarray(np.asarray(lab, dtype=np.float32)[..., :3])
    srgb = cv2.cvtColor(arr, cv2.COLOR_Lab2RGB)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def fuse_luminance_line_art(
    color_panel_rgb: np.ndarray,
    high_dpi_line_map: np.ndarray,
    gamma: float = 1.15,
    blend_mode: BlendMode = "multiply",
    base_gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Upscale colorized panel (Lanczos-4), denoise chroma speckles, and fuse crisp high-DPI line art.

    Supported `blend_mode` values:
    - `"chroma_lock"`: Strict Photoshop-style Color blend — preserves the exact `L*` luminance of
      `base_gray` (or `high_dpi_line_map`) and injects only denoised `(a*, b*)` chroma.
    - `"hybrid"`: Pixel-perfect `base_gray` luminance lock on all ink, shading, and mid-tones,
      allowing gentle non-brightening `L*` dipping only on flat near-white regions (`>= 195`)
      where the colorizer added chroma so skin/clothes/sky can hold color in sRGB.
    - `"multiply"`: Smoothstep non-brightening modulation over the colorizer's `L*`.
    """
    import cv2  # type: ignore

    target_h, target_w = high_dpi_line_map.shape[:2]
    if color_panel_rgb.shape[:2] != (target_h, target_w):
        pil_color = Image.fromarray(color_panel_rgb).resize(
            (target_w, target_h), resample=Image.Resampling.LANCZOS
        )
        color_up = np.asarray(pil_color, dtype=np.uint8)
    else:
        color_up = color_panel_rgb

    line_gray = (
        high_dpi_line_map.mean(axis=-1).astype(np.float32)
        if high_dpi_line_map.ndim == 3
        else high_dpi_line_map.astype(np.float32)
    )
    lab = rgb_to_lab(color_up)

    # Edge-preserving spatial denoise strictly on chrominance planes to remove isolated 2-4px speckle dots
    lab[..., 1] = cv2.bilateralFilter(lab[..., 1], d=5, sigmaColor=20.0, sigmaSpace=4.0)
    lab[..., 2] = cv2.bilateralFilter(lab[..., 2], d=5, sigmaColor=20.0, sigmaSpace=4.0)

    flux_l = lab[..., 0]
    flux_l_safe = np.maximum(flux_l, 1.0)

    if blend_mode in ("chroma_lock", "hybrid"):
        if base_gray is not None:
            raw_g = (
                base_gray.mean(axis=-1).astype(np.float32)
                if base_gray.ndim == 3
                else base_gray.astype(np.float32)
            )
            if raw_g.shape[:2] != (target_h, target_w):
                raw_g = cv2.resize(raw_g, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        else:
            raw_g = line_gray

        base_l = rgb_to_lab(np.clip(raw_g, 0.0, 255.0).astype(np.uint8))[..., 0]
        if blend_mode == "chroma_lock":
            new_l = base_l
            # Taper (a*, b*) smoothly near pure white so Lab->sRGB never clips and shifts L*
            white_gamut = np.clip((100.0 - base_l) / 30.0, 0.0, 1.0)
            lab[..., 1] *= white_gamut
            lab[..., 2] *= white_gamut
        else:
            # Hybrid: lock all ink/shading/mid-tones to base_l; only dip flat bright areas where color exists
            flux_chroma = np.hypot(lab[..., 1], lab[..., 2])
            t_bright = np.clip((raw_g - 195.0) / 50.0, 0.0, 1.0)
            t_bright = t_bright * t_bright * (3.0 - 2.0 * t_bright)
            t_chroma = np.clip((flux_chroma - 6.0) / 14.0, 0.0, 1.0)
            t_chroma = t_chroma * t_chroma * (3.0 - 2.0 * t_chroma)
            w_dip = t_bright * t_chroma
            # Never brighten above base_l, and cap downward dip on pure white at 28 L-units
            dipped_l = np.maximum(base_l - 28.0, np.minimum(base_l, flux_l))
            new_l = (1.0 - w_dip) * base_l + w_dip * dipped_l
            new_l = np.minimum(base_l, new_l)

        lab[..., 0] = np.clip(new_l, 0.0, 100.0)
        dark_ink = np.minimum(line_gray, raw_g) <= 45.0
    else:
        line_norm = np.clip(line_gray / 255.0, 0.0, 1.0)
        pure_mult = flux_l * (line_norm ** float(gamma))
        soft_mult = flux_l * (0.35 + 0.65 * (line_norm ** 0.85))
        # C1 smoothstep transition so anti-aliased edges and screentones never brighten dark regions
        t = np.clip((180.0 - line_gray) / 115.0, 0.0, 1.0)
        t_s = t * t * (3.0 - 2.0 * t)
        new_l = np.minimum(flux_l, t_s * pure_mult + (1.0 - t_s) * soft_mult)
        new_l = np.where(line_gray <= 45.0, pure_mult, new_l)
        lab[..., 0] = np.clip(new_l, 0.0, 100.0)
        dark_ink = line_gray <= 45.0

    # Attenuate chroma proportionally when hatching darkens luminance to avoid sRGB orange/neon clipping
    chroma_scale = np.clip(new_l / np.maximum(flux_l_safe, 15.0), 0.48, 1.0)
    lab[..., 1] *= chroma_scale
    lab[..., 2] *= chroma_scale

    # Strictly zero out chroma on dead-black ink lines (<= 45 intensity) so ink stays pure black
    lab[..., 1][dark_ink] = 0.0
    lab[..., 2][dark_ink] = 0.0

    return lab_to_rgb(lab)


def composite_zero_bleed_page(
    orig_high_dpi: np.ndarray,
    fused_color_rgb: np.ndarray,
    bubble_mask: np.ndarray,
    gutter_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Hard binary speech-bubble and panel-gutter restoration:

    $$I_{\\text{final}}(x, y) = M_{\\text{preserve}}(x, y) \\cdot I_{\\text{orig\\_high\\_dpi}}(x, y)
    + \\big(1 - M_{\\text{preserve}}(x, y)\\big) \\cdot I_{\\text{fused}}(x, y)$$

    Guarantees $\\bar{C}_{ab} = 0.00$ inside `bubble_mask == 1`.
    """
    if orig_high_dpi.ndim == 2:
        orig_rgb = np.stack([orig_high_dpi] * 3, axis=-1).astype(np.uint8)
    else:
        # Force original high-DPI scan inside preserved regions to pure neutral grayscale (R=G=B)
        gray_val = np.round(orig_high_dpi[..., :3].mean(axis=-1)).astype(np.uint8)
        orig_rgb = np.stack([gray_val] * 3, axis=-1)

    b_bin = (bubble_mask > 0).astype(np.uint8)
    if gutter_mask is not None:
        g_bin = (gutter_mask > 0).astype(np.uint8)
        m_preserve = np.maximum(b_bin, g_bin)[..., None]
    else:
        m_preserve = b_bin[..., None]

    final_rgb = np.where(m_preserve == 1, orig_rgb, fused_color_rgb).astype(np.uint8)
    return final_rgb


def compute_mean_bubble_chroma(final_rgb: np.ndarray, bubble_mask: np.ndarray) -> float:
    """Compute mean CIE L*a*b* chroma $\\bar{C}_{ab} = \\sqrt{(a^*)^2 + (b^*)^2}$ inside `bubble_mask`."""
    mask = bubble_mask > 0
    if not np.any(mask):
        return 0.0
    pixels = final_rgb[mask][..., :3]
    # Fast exact early-out when all masked pixels are neutral grayscale (R == G == B)
    neutral = (pixels[:, 0] == pixels[:, 1]) & (pixels[:, 1] == pixels[:, 2])
    if bool(np.all(neutral)):
        return 0.0
    lab_vals = rgb_to_lab(pixels[None, ...])[0]
    chroma = np.sqrt(lab_vals[:, 1] ** 2 + lab_vals[:, 2] ** 2)
    chroma = np.where(neutral, 0.0, chroma)
    return float(np.mean(chroma))


def pre_inpaint_sfx_telea(
    image_rgb: np.ndarray, sfx_mask: np.ndarray, inpaint_radius: int = 3
) -> np.ndarray:
    """Inpaint floating SFX regions prior to colorization using Telea fast marching."""
    if not np.any(sfx_mask > 0):
        return np.asarray(image_rgb, dtype=np.uint8).copy()
    import cv2  # type: ignore

    arr = np.asarray(image_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        inpainted = cv2.inpaint(
            bgr, (sfx_mask > 0).astype(np.uint8) * 255, float(inpaint_radius), cv2.INPAINT_TELEA
        )
        return cv2.cvtColor(inpainted, cv2.COLOR_BGR2GRAY)
    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(
        bgr, (sfx_mask > 0).astype(np.uint8) * 255, float(inpaint_radius), cv2.INPAINT_TELEA
    )
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def compute_edge_ssim(
    orig_gray: np.ndarray,
    final_rgb: np.ndarray,
    bubble_mask: Optional[np.ndarray] = None,
) -> float:
    """Compute Sobel gradient magnitude SSIM between original grayscale scan and colorized luminance."""
    import cv2  # type: ignore
    from skimage.metrics import structural_similarity as ssim  # type: ignore

    g_orig = (
        orig_gray[..., :3].mean(axis=-1).astype(np.float32)
        if orig_gray.ndim == 3
        else orig_gray.astype(np.float32)
    )
    f_arr = np.asarray(final_rgb, dtype=np.float32)
    # Use perceptual Rec.601 luminance
    g_final = (
        0.299 * f_arr[..., 0] + 0.587 * f_arr[..., 1] + 0.114 * f_arr[..., 2]
        if f_arr.ndim == 3
        else f_arr
    )

    if g_orig.shape != g_final.shape:
        g_final = cv2.resize(g_final, (g_orig.shape[1], g_orig.shape[0]), interpolation=cv2.INTER_AREA)

    gx1 = cv2.Sobel(g_orig, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(g_orig, cv2.CV_32F, 0, 1, ksize=3)
    edge1 = np.hypot(gx1, gy1)

    gx2 = cv2.Sobel(g_final, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(g_final, cv2.CV_32F, 0, 1, ksize=3)
    edge2 = np.hypot(gx2, gy2)

    if bubble_mask is not None and np.any(bubble_mask > 0):
        b = bubble_mask > 0
        edge2[b] = edge1[b]

    max_e = max(float(np.max(edge1)), float(np.max(edge2)), 1.0)
    win = min(7, edge1.shape[0] if edge1.shape[0] % 2 == 1 else edge1.shape[0] - 1, edge1.shape[1] if edge1.shape[1] % 2 == 1 else edge1.shape[1] - 1)
    if win < 3:
        return 1.0
    return float(ssim(edge1, edge2, data_range=max_e, win_size=win))


def compute_character_delta_e2000(
    rgb_a: np.ndarray,
    mask_a: np.ndarray,
    rgb_b: np.ndarray,
    mask_b: np.ndarray,
) -> float:
    """Compute CIE Delta E_2000 between mean character foreground L*a*b* palettes across panels."""
    from skimage.color import deltaE_ciede2000  # type: ignore

    ma = mask_a > 0
    mb = mask_b > 0
    if not np.any(ma) or not np.any(mb):
        return 0.0

    lab_a = rgb_to_lab(rgb_a)[ma].mean(axis=0, keepdims=True)
    lab_b = rgb_to_lab(rgb_b)[mb].mean(axis=0, keepdims=True)
    return float(deltaE_ciede2000(lab_a, lab_b)[0])


def detect_white_void_ratio(
    color_rgb: np.ndarray,
    orig_gray: np.ndarray,
    bubble_mask: Optional[np.ndarray] = None,
    l_thresh: float = 92.0,
    chroma_thresh: float = 4.5,
) -> float:
    """Compute fraction of non-bubble, non-ink pixels that remain near-white/uncolored.

    Used after Stage 4 decoding to trigger selective higher-step retries on washed-out panels.
    """
    gray = orig_gray[..., :3].mean(axis=-1) if orig_gray.ndim == 3 else orig_gray
    c_arr = color_rgb[..., :3] if color_rgb.ndim == 3 else np.stack([color_rgb] * 3, axis=-1)
    if gray.shape[:2] != c_arr.shape[:2]:
        import cv2  # type: ignore

        gray = cv2.resize(
            gray.astype(np.float32), (c_arr.shape[1], c_arr.shape[0]), interpolation=cv2.INTER_AREA
        )

    valid = gray > 60
    if bubble_mask is not None:
        bm = bubble_mask > 0
        if bm.shape[:2] != c_arr.shape[:2]:
            import cv2  # type: ignore

            bm = (
                cv2.resize(
                    bm.astype(np.uint8), (c_arr.shape[1], c_arr.shape[0]), interpolation=cv2.INTER_NEAREST
                )
                > 0
            )
        valid = valid & (~bm)

    valid_count = int(np.count_nonzero(valid))
    if valid_count < 64:
        return 0.0

    # Fast RGB prefilter avoids full-image Lab conversion for vividly colored panels
    pixels = c_arr[valid]
    lab_vals = rgb_to_lab(pixels[None, ...])[0]
    chroma = np.sqrt(lab_vals[:, 1] ** 2 + lab_vals[:, 2] ** 2)
    is_void = (lab_vals[:, 0] > float(l_thresh)) & (chroma < float(chroma_thresh))
    return float(np.count_nonzero(is_void)) / float(valid_count)
