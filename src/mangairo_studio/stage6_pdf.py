"""Stage 6: Lossless img2pdf Raster Stream Wrapping & pikepdf R2L / Bookmark Reconstruction."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import img2pdf
import numpy as np
import pikepdf
from PIL import Image


@dataclass(frozen=True)
class ChapterBookmark:
    """PDF outline bookmark entry targeting a zero-indexed page number."""

    title: str
    page_index: int


def assemble_lossless_r2l_manga_pdf(
    pages_rgb: List[np.ndarray],
    output_pdf_path: Path,
    dpi: int = 300,
    bookmarks: Optional[List[ChapterBookmark]] = None,
    two_page_right_layout: bool = True,
) -> Path:
    """Losslessly wrap sRGB pages into a right-to-left (`/R2L`) bookmarked print-ready PDF.

    1. Saves each page as an uncompressed/lossless 8-bit sRGB PNG with embedded `(dpi, dpi)` metadata.
    2. Wraps the raw PNG streams via `img2pdf` at fixed `(dpi, dpi)` layout with zero re-compression.
    3. Opens the container in `pikepdf` and sets:
       - `/ViewerPreferences`: `{"/Direction": pikepdf.Name("/R2L")}`
       - `/PageLayout`: `pikepdf.Name("/TwoPageRight")`
       - `/Outlines`: Hierarchical chapter & spread bookmarks.
    """
    if not pages_rgb:
        raise ValueError("pages_rgb must contain at least one page image.")

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        png_paths: List[str] = []
        for idx, arr in enumerate(pages_rgb):
            png_path = tmp_dir / f"page_{idx:04d}.png"
            pil_img = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB")
            pil_img.save(png_path, format="PNG", dpi=(dpi, dpi), optimize=False)
            png_paths.append(str(png_path))

        layout_fun = img2pdf.get_fixed_dpi_layout_fun((dpi, dpi))
        raw_pdf_bytes = img2pdf.convert(png_paths, layout_fun=layout_fun)

        raw_pdf_path = tmp_dir / "raw_container.pdf"
        raw_pdf_path.write_bytes(raw_pdf_bytes)

        with pikepdf.open(raw_pdf_path) as pdf:
            pdf.Root.ViewerPreferences = pikepdf.Dictionary(
                {"/Direction": pikepdf.Name("/R2L")}
            )
            if two_page_right_layout:
                pdf.Root.PageLayout = pikepdf.Name("/TwoPageRight")

            if bookmarks:
                with pdf.open_outline() as outline:
                    for bm in bookmarks:
                        clamped_idx = max(0, min(bm.page_index, len(pdf.pages) - 1))
                        outline.root.append(pikepdf.OutlineItem(bm.title, clamped_idx))

            pdf.save(output_pdf_path)

    return output_pdf_path


def verify_manga_pdf_metadata(pdf_path: Path) -> Dict[str, object]:
    """Inspect a generated PDF with `pikepdf` and return R2L, PageLayout, page count, and bookmarks."""
    with pikepdf.open(pdf_path) as pdf:
        vp = pdf.Root.get("/ViewerPreferences", {})
        direction = str(vp.get("/Direction", "")) if vp else ""
        page_layout = str(pdf.Root.get("/PageLayout", ""))
        num_pages = len(pdf.pages)

        outline_titles: List[str] = []
        with pdf.open_outline() as outline:
            for item in outline.root:
                outline_titles.append(str(item.title))

    return {
        "num_pages": num_pages,
        "direction": direction,
        "page_layout": page_layout,
        "bookmarks": outline_titles,
    }
