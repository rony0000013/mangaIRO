"""Stage 6: Lossless img2pdf Raster Stream Wrapping & pikepdf R2L / Bookmark Reconstruction."""

from __future__ import annotations

import colorsys
import io
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import img2pdf
import numpy as np
import pikepdf
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ChapterBookmark:
    """PDF outline bookmark entry targeting a zero-indexed page number."""

    title: str
    page_index: int


def assemble_lossless_r2l_manga_pdf(
    pages_rgb: Sequence[Union[np.ndarray, Path, str]],
    output_pdf_path: Path,
    dpi: int = 300,
    bookmarks: Optional[List[ChapterBookmark]] = None,
    two_page_right_layout: bool = True,
) -> Path:
    """Losslessly wrap sRGB pages (arrays or PNG file paths) into a right-to-left (`/R2L`) PDF."""
    if not pages_rgb:
        raise ValueError("pages_rgb must contain at least one page image.")

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        png_paths: List[str] = []
        for idx, item in enumerate(pages_rgb):
            png_path = tmp_dir / f"page_{idx:04d}.png"
            if isinstance(item, (Path, str)):
                with Image.open(item) as im:
                    im.convert("RGB").save(png_path, format="PNG", dpi=(dpi, dpi), optimize=False)
            else:
                pil_img = Image.fromarray(np.asarray(item, dtype=np.uint8), mode="RGB")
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


def export_cbz_archive(pages_rgb: Sequence[Union[np.ndarray, Path, str]], output_cbz_path: Path) -> Path:
    """Export sRGB colorized chapter pages into a lossless PNG-packed `.cbz` archive."""
    if not pages_rgb:
        raise ValueError("pages_rgb must contain at least one page image.")
    output_cbz_path = Path(output_cbz_path)
    output_cbz_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_cbz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, page in enumerate(pages_rgb):
            if isinstance(page, (Path, str)) and Path(page).suffix.lower() == ".png":
                zf.write(page, arcname=f"page_{idx + 1:04d}.png")
            else:
                buf = io.BytesIO()
                arr = np.asarray(Image.open(page).convert("RGB")) if isinstance(page, (Path, str)) else np.asarray(page, dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
                zf.writestr(f"page_{idx + 1:04d}.png", buf.getvalue())
    return output_cbz_path


def _hsv_deg_to_rgb(hsv: List[int]) -> Tuple[int, int, int]:
    """Convert `[H (0..360), S (0..100), V (0..100)]` palette entry to sRGB `(R, G, B)` uint8."""
    h = (float(hsv[0]) % 360.0) / 360.0
    s = max(0.0, min(1.0, float(hsv[1]) / 100.0))
    v = max(0.0, min(1.0, float(hsv[2]) / 100.0))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def generate_character_cast_sheet(
    memory_bank: Any,
    width: int = 800,
    height: int = 1120,
    title: str = "DRAMATIS PERSONAE - CHARACTER COLOR PALETTE INDEX",
) -> np.ndarray:
    """Render a front-matter Dramatis Personae palette & portrait sheet from `CharacterMemoryBank`."""
    canvas = Image.new("RGB", (width, height), (248, 247, 243))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Header bar
    draw.rectangle([0, 0, width, 74], fill=(24, 28, 38))
    draw.text((28, 28), title, fill=(245, 245, 250), font=font)

    clusters = list(getattr(memory_bank, "clusters", {}).values())
    if not clusters:
        draw.text((32, 110), "No recurring character clusters registered.", fill=(80, 80, 90), font=font)
        return np.asarray(canvas, dtype=np.uint8)

    y_cursor = 96
    card_h = 180
    for idx, rec in enumerate(clusters):
        if y_cursor + card_h > height - 30:
            break
        payload = rec.payload
        x0, y0, x1, y1 = 28, y_cursor, width - 28, y_cursor + card_h - 14
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 208, 218), width=2)

        # Thumbnail portrait on the left if canonical ref exists on disk
        thumb_box = (x0 + 14, y0 + 14, x0 + 146, y1 - 14)
        ref_path = Path(payload.canonical_ref_image_path)
        if ref_path.exists():
            try:
                with Image.open(ref_path) as ref_img:
                    thumb = ref_img.convert("RGB").resize((132, thumb_box[3] - thumb_box[1]), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (thumb_box[0], thumb_box[1]))
                draw.rectangle(thumb_box, outline=(60, 65, 80), width=1)
            except Exception:
                draw.rectangle(thumb_box, fill=(230, 232, 238), outline=(140, 145, 160), width=1)
        else:
            draw.rectangle(thumb_box, fill=(230, 232, 238), outline=(140, 145, 160), width=1)
            draw.text((thumb_box[0] + 28, thumb_box[1] + 58), payload.character_id, fill=(70, 75, 90), font=font)

        # Metadata text & color swatches
        info_x = x0 + 168
        draw.text(
            (info_x, y0 + 16),
            f"{payload.character_id.upper()}   |   First Seen: Page {payload.first_seen_page}   |   Appearances: {payload.appearance_count}",
            fill=(25, 28, 36),
            font=font,
        )

        sx = info_x
        sy = y0 + 52
        for slot_name, hsv_val in payload.hsv_palette.items():
            rgb = _hsv_deg_to_rgb(hsv_val)
            hex_code = f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
            draw.rectangle([sx, sy, sx + 48, sy + 48], fill=rgb, outline=(40, 40, 50), width=1)
            draw.text((sx, sy + 54), f"{slot_name}", fill=(55, 60, 70), font=font)
            draw.text((sx, sy + 68), hex_code, fill=(95, 100, 115), font=font)
            sx += 135
            if sx + 120 > x1 - 12:
                break

        y_cursor += card_h

    return np.asarray(canvas, dtype=np.uint8)
