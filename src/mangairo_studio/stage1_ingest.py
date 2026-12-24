"""Stage 1: High-DPI PDF/CBZ Ingestion, Double-Page Spread Stitching & Halftone Descreening."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pikepdf
from PIL import Image


@dataclass
class SpreadMetadata:
    """Tracks whether an image is a single page or a stitched R2L double-page spread."""

    page_indices: Tuple[int, ...]
    is_stitched_spread: bool
    seam_x: Optional[int] = None
    border_white_ratio: float = 1.0
    border_correlation: float = 0.0
    aspect_ratio: float = 0.70


def _natural_sort_key(name: str) -> List[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def extract_cbz_pages(cbz_path: Path) -> List[np.ndarray]:
    """Extract sorted page arrays (RGB uint8) directly from a .cbz / .zip archive."""
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    pages: List[np.ndarray] = []
    with zipfile.ZipFile(cbz_path, "r") as zf:
        members = [
            m
            for m in zf.namelist()
            if not m.endswith("/") and Path(m).suffix.lower() in valid_exts
        ]
        members.sort(key=_natural_sort_key)
        for member in members:
            raw = zf.read(member)
            with Image.open(io.BytesIO(raw)) as img:
                pages.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
    return pages


def extract_pdf_pages(pdf_path: Path, dpi: int = 300, max_pages: Optional[int] = None) -> List[np.ndarray]:
    """Extract pages from a PDF via pikepdf raw raster stream inspection or pypdfium2 fallback."""
    pages: List[np.ndarray] = []
    with pikepdf.open(pdf_path) as pdf:
        limit = min(len(pdf.pages), max_pages) if (max_pages is not None and max_pages > 0) else len(pdf.pages)
        for idx in range(limit):
            page = pdf.pages[idx]
            images = list(page.get_images().values())
            if len(images) == 1:
                pdf_img = pikepdf.PdfImage(images[0])
                pil_img = pdf_img.as_pil_image().convert("RGB")
                pages.append(np.asarray(pil_img, dtype=np.uint8))
            else:
                try:
                    import pypdfium2 as pdfium  # type: ignore

                    doc = pdfium.PdfDocument(str(pdf_path))
                    scale = dpi / 72.0
                    lim2 = min(len(doc), max_pages) if (max_pages is not None and max_pages > 0) else len(doc)
                    pages = [
                        doc[i].render(scale=scale).to_pil().convert("RGB")  # type: ignore
                        for i in range(lim2)
                    ]
                    return [np.asarray(p, dtype=np.uint8) for p in pages]
                except ImportError as exc:
                    raise RuntimeError(
                        "Complex multi-object PDF page requires pypdfium2 (`uv sync`)."
                    ) from exc
    return pages


def compute_page_aspect_ratio(image: np.ndarray) -> float:
    """Return W / H aspect ratio. Standard single pages: [0.64, 0.75]; spreads: [1.28, 1.50]."""
    h, w = image.shape[:2]
    return float(w) / float(max(h, 1))


def detect_and_stitch_double_spread(
    page_right: np.ndarray,
    page_left: np.ndarray,
    page_idx_right: int = 0,
    page_idx_left: int = 1,
    strip_width: int = 4,
    max_white_gutter_ratio: float = 0.08,
    min_gradient_correlation: float = 0.65,
) -> Tuple[List[np.ndarray], List[SpreadMetadata]]:
    """Detect split R2L double-page spreads and stitch `[P_{2k+1} || P_{2k}]` if continuous.

    In Japanese right-to-left (R2L) tankobon order:
    - `page_right` is $P_{2k}$ (read first, sits on the right side of the open spread).
    - `page_left` is $P_{2k+1}$ (read second, sits on the left side of the open spread).
    - The inner binding seam joins the LEFT edge of $P_{2k}$ with the RIGHT edge of $P_{2k+1}$.
    """
    if page_right.shape[0] != page_left.shape[0]:
        return (
            [page_right, page_left],
            [
                SpreadMetadata((page_idx_right,), False, aspect_ratio=compute_page_aspect_ratio(page_right)),
                SpreadMetadata((page_idx_left,), False, aspect_ratio=compute_page_aspect_ratio(page_left)),
            ],
        )

    gray_r = page_right.mean(axis=-1) if page_right.ndim == 3 else page_right.astype(np.float32)
    gray_l = page_left.mean(axis=-1) if page_left.ndim == 3 else page_left.astype(np.float32)

    w = max(1, min(strip_width, gray_r.shape[1] // 4, gray_l.shape[1] // 4))
    inner_strip_r = gray_r[:, :w]   # Left border of right page P_{2k}
    inner_strip_l = gray_l[:, -w:]  # Right border of left page P_{2k+1}

    combined_seam = np.concatenate([inner_strip_l, inner_strip_r], axis=1)
    white_ratio = float(np.mean(combined_seam >= 240.0))

    # Row-wise intensity & vertical gradient continuity across the inner margin
    prof_l = inner_strip_l.mean(axis=1)
    prof_r = inner_strip_r.mean(axis=1)
    grad_l = np.gradient(prof_l)
    grad_r = np.gradient(prof_r)

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        std_a, std_b = float(np.std(a)), float(np.std(b))
        if std_a < 1e-6 or std_b < 1e-6:
            return 1.0 if float(np.mean(np.abs(a - b))) < 5.0 else 0.0
        return float(np.corrcoef(a, b)[0, 1])

    corr_intensity = _safe_corr(prof_l, prof_r)
    corr_grad = _safe_corr(grad_l, grad_r)
    corr = max(corr_intensity, corr_grad)

    if white_ratio < max_white_gutter_ratio and corr > min_gradient_correlation:
        stitched = np.concatenate([page_left, page_right], axis=1)
        meta = SpreadMetadata(
            page_indices=(page_idx_right, page_idx_left),
            is_stitched_spread=True,
            seam_x=page_left.shape[1],
            border_white_ratio=white_ratio,
            border_correlation=corr,
            aspect_ratio=compute_page_aspect_ratio(stitched),
        )
        return [stitched], [meta]

    return (
        [page_right, page_left],
        [
            SpreadMetadata(
                (page_idx_right,),
                False,
                border_white_ratio=white_ratio,
                border_correlation=corr,
                aspect_ratio=compute_page_aspect_ratio(page_right),
            ),
            SpreadMetadata(
                (page_idx_left,),
                False,
                border_white_ratio=white_ratio,
                border_correlation=corr,
                aspect_ratio=compute_page_aspect_ratio(page_left),
            ),
        ],
    )


def split_stitched_spread(
    stitched_canvas: np.ndarray, meta: SpreadMetadata
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a stitched R2L double-page spread `[P_{2k+1} || P_{2k}]` back into `(P_{2k}, P_{2k+1})`."""
    if not meta.is_stitched_spread or meta.seam_x is None:
        raise ValueError("Canvas is not a stitched spread or is missing seam_x.")
    page_left = stitched_canvas[:, : meta.seam_x].copy()
    page_right = stitched_canvas[:, meta.seam_x :].copy()
    return page_right, page_left


def descreen_halftone_fft(
    gray_page: np.ndarray,
    dc_radius: int = 14,
    spike_percentile: float = 99.4,
    ink_threshold: int = 65,
) -> Tuple[np.ndarray, np.ndarray]:
    """2D FFT spectral peak-suppression filter separating halftone dots from ink line art.

    Returns:
        Tuple `(I_shade, I_line)` as uint8 arrays in `[0, 255]`:
        - `I_shade`: Descreened continuous-tone grayscale shading map (Moiré-free).
        - `I_line`: Crisp structural line-art luminance map preserving dark ink strokes.

    TODO(agent): Load `ScreenVAE` (`msxie92/ScreenStyle`) / `MangaRestoration` weights when
    available on GPU for learned screentone-to-shading translation.
    """
    if gray_page.ndim == 3:
        gray = gray_page.mean(axis=-1).astype(np.float32)
    else:
        gray = gray_page.astype(np.float32)

    h, w = gray.shape
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f_shift))

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    axis_guard = (np.abs(yy - cy) > 4) & (np.abs(xx - cx) > 4)
    high_freq_mask = ((yy - cy) ** 2 + (xx - cx) ** 2 > (dc_radius**2)) & axis_guard

    if np.any(high_freq_mask):
        thresh = float(np.percentile(mag[high_freq_mask], spike_percentile))
        notch_mask = high_freq_mask & (mag > thresh)
        f_shift_filtered = f_shift.copy()
        f_shift_filtered[notch_mask] *= 0.05
        shade = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift_filtered)))
    else:
        shade = gray.copy()

    shade_u8 = np.clip(shade, 0, 255).astype(np.uint8)

    # Preserve crisp ink strokes in I_line while keeping non-ink regions clean white (255)
    line_map = np.full_like(shade_u8, 255, dtype=np.uint8)
    ink_mask = gray <= ink_threshold
    line_map[ink_mask] = np.clip(gray[ink_mask], 0, 255).astype(np.uint8)
    # Smooth transition band for anti-aliased ink edges (ink_threshold < gray <= 160)
    mid_mask = (gray > ink_threshold) & (gray <= 160)
    line_map[mid_mask] = np.clip(
        65.0 + (gray[mid_mask] - ink_threshold) * (190.0 / (160.0 - ink_threshold)),
        0,
        255,
    ).astype(np.uint8)

    return shade_u8, line_map


def parse_page_index(filename: str) -> int:
    """Extract numeric page index from a filename (defaults to 0 if no digits)."""
    matches = re.findall(r"\d+", Path(filename).stem)
    return int(matches[-1]) if matches else 0


def iter_chapter_pages(
    input_path: Path, dpi: int = 300, max_pages: Optional[int] = None
):
    """Yield `(name, rgb_uint8)` chapter pages one at a time for memory-safe volume ingestion."""
    input_path = Path(input_path)
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    if input_path.is_dir():
        files = [
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts
        ]
        files.sort(key=lambda p: _natural_sort_key(p.name))
        if max_pages is not None and max_pages > 0:
            files = files[:max_pages]
        for fpath in files:
            with Image.open(fpath) as img:
                yield (fpath.name, np.asarray(img.convert("RGB"), dtype=np.uint8))
        return

    suffix = input_path.suffix.lower()
    if suffix in {".cbz", ".zip"}:
        with zipfile.ZipFile(input_path, "r") as zf:
            members = [
                m
                for m in zf.namelist()
                if not m.endswith("/") and Path(m).suffix.lower() in valid_exts
            ]
            members.sort(key=_natural_sort_key)
            if max_pages is not None and max_pages > 0:
                members = members[:max_pages]
            for i, member in enumerate(members):
                with Image.open(io.BytesIO(zf.read(member))) as img:
                    yield (f"page_{i:04d}.png", np.asarray(img.convert("RGB"), dtype=np.uint8))
        return

    if suffix == ".pdf":
        with pikepdf.open(input_path) as pdf:
            limit = min(len(pdf.pages), max_pages) if (max_pages is not None and max_pages > 0) else len(pdf.pages)
            pdfium_doc = None
            try:
                for i in range(limit):
                    page = pdf.pages[i]
                    images = list(page.get_images().values())
                    if len(images) == 1:
                        pil_img = pikepdf.PdfImage(images[0]).as_pil_image().convert("RGB")
                        yield (f"page_{i:04d}.png", np.asarray(pil_img, dtype=np.uint8))
                    else:
                        if pdfium_doc is None:
                            import pypdfium2 as pdfium  # type: ignore

                            pdfium_doc = pdfium.PdfDocument(str(input_path))
                        pil_img = pdfium_doc[i].render(scale=dpi / 72.0).to_pil().convert("RGB")  # type: ignore
                        yield (f"page_{i:04d}.png", np.asarray(pil_img, dtype=np.uint8))
            finally:
                if pdfium_doc is not None and hasattr(pdfium_doc, "close"):
                    pdfium_doc.close()
        return

    if suffix in valid_exts:
        with Image.open(input_path) as img:
            yield (input_path.name, np.asarray(img.convert("RGB"), dtype=np.uint8))
        return

    raise ValueError(f"Unsupported input path for chapter ingestion: {input_path}")


def load_chapter_pages(
    input_path: Path, dpi: int = 300, max_pages: Optional[int] = None
) -> List[Tuple[str, np.ndarray]]:
    """Load sorted chapter pages `(name, rgb_uint8)` from an image directory, `.cbz`/`.zip`, or `.pdf`."""
    return list(iter_chapter_pages(input_path, dpi=dpi, max_pages=max_pages))


def iter_chapter_canvases(
    input_path: Path,
    dpi: int = 300,
    max_pages: Optional[int] = None,
    stitch_spreads: bool = True,
):
    """Yield `(canvas_name, canvas_rgb, spread_meta, orig_page_names)` with 2-page spread stitching.

    Uses a bounded 2-page lookahead buffer so volume-scale archives stay memory-safe.
    """
    page_iter = iter(iter_chapter_pages(input_path, dpi=dpi, max_pages=max_pages))
    idx = 0
    buffered: Optional[Tuple[str, np.ndarray]] = None

    while True:
        if buffered is not None:
            name_r, img_r = buffered
            buffered = None
        else:
            try:
                name_r, img_r = next(page_iter)
            except StopIteration:
                break

        ar_r = compute_page_aspect_ratio(img_r)
        if stitch_spreads and 0.58 <= ar_r <= 0.85:
            try:
                name_l, img_l = next(page_iter)
            except StopIteration:
                meta = SpreadMetadata(page_indices=(idx,), is_stitched_spread=False, aspect_ratio=ar_r)
                yield (name_r, img_r, meta, (name_r,))
                idx += 1
                break

            ar_l = compute_page_aspect_ratio(img_l)
            if 0.58 <= ar_l <= 0.85 and img_r.shape[0] == img_l.shape[0]:
                canvases, metas = detect_and_stitch_double_spread(
                    page_right=img_r,
                    page_left=img_l,
                    page_idx_right=idx,
                    page_idx_left=idx + 1,
                )
                if len(canvases) == 1 and metas[0].is_stitched_spread:
                    canvas_name = f"spread_{idx:04d}_{idx + 1:04d}.png"
                    yield (canvas_name, canvases[0], metas[0], (name_r, name_l))
                    idx += 2
                    continue
                # Not a spread: yield right page now, keep left page buffered to pair with next page
                yield (name_r, img_r, metas[0], (name_r,))
                buffered = (name_l, img_l)
                idx += 1
                continue

            # Left page isn't single-page aspect ratio or height mismatch: emit right page and buffer left
            meta_r = SpreadMetadata(page_indices=(idx,), is_stitched_spread=False, aspect_ratio=ar_r)
            yield (name_r, img_r, meta_r, (name_r,))
            buffered = (name_l, img_l)
            idx += 1
            continue

        meta = SpreadMetadata(page_indices=(idx,), is_stitched_spread=False, aspect_ratio=ar_r)
        yield (name_r, img_r, meta, (name_r,))
        idx += 1


def descreen_page_image(
    image: np.ndarray,
    r_min: int = 18,
    percentile: float = 99.5,
    bilateral_d: int = 5,
    ink_threshold: int = 65,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine 2D FFT spectral notch descreening with edge-preserving bilateral smoothing.

    Produces clean continuous-tone shading `I_clean` while keeping ink strokes in `I_line` sharp.
    """
    shade_u8, line_map = descreen_halftone_fft(
        image,
        dc_radius=r_min,
        spike_percentile=percentile,
        ink_threshold=ink_threshold,
    )
    try:
        import cv2  # type: ignore

        smoothed = cv2.bilateralFilter(
            shade_u8, d=bilateral_d, sigmaColor=24.0, sigmaSpace=float(bilateral_d)
        )
        # Preserve sharp dark ink lines and pure white paper margins unblurred
        gray = image.mean(axis=-1) if image.ndim == 3 else image.astype(np.float32)
        ink_mask = gray <= ink_threshold
        paper_mask = gray >= 235
        clean_u8 = np.where(ink_mask | paper_mask, np.clip(gray, 0, 255).astype(np.uint8), smoothed)
    except ImportError:
        clean_u8 = shade_u8

    return clean_u8, line_map
