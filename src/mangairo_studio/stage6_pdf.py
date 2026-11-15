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


def _load_cast_font(size: int) -> Any:
    """Load crisp default font at requested pixel size with older-Pillow fallback."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_cast_sheet_page(
    clusters: Sequence[Any],
    width: int,
    height: int,
    title: str,
) -> np.ndarray:
    """Render one responsive Dramatis Personae page without text clipping or row truncation."""
    canvas = Image.new("RGB", (width, height), (248, 247, 243))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_cast_font(max(13, min(22, width // 48)))
    head_font = _load_cast_font(max(11, min(16, width // 68)))
    small_font = _load_cast_font(max(10, min(13, width // 82)))

    header_h = 68 if width >= 760 else 54
    draw.rectangle([0, 0, width, header_h], fill=(24, 28, 38))
    draw.text((24, max(14, (header_h - 18) // 2)), title, fill=(245, 245, 250), font=title_font)

    if not clusters:
        draw.text((28, header_h + 24), "No recurring character clusters registered.", fill=(80, 80, 90), font=head_font)
        return np.asarray(canvas, dtype=np.uint8)

    cols = 2 if width >= 760 else 1
    margin_x = 22
    col_gap = 16
    row_gap = 12
    top_y = header_h + 16
    avail_h = max(140, height - top_y - 18)
    target_row_h = 148 if width >= 760 else 132
    rows = max(1, avail_h // target_row_h)
    card_h = max(112, (avail_h - row_gap * (rows - 1)) // rows)
    card_w = (width - 2 * margin_x - col_gap * (cols - 1)) // cols

    slot_short = {"hair": "Hair", "skin": "Skin", "eyes": "Eyes", "primary_outfit": "Robe"}
    for idx, rec in enumerate(clusters[: cols * rows]):
        row = idx // cols
        col = idx % cols
        x0 = margin_x + col * (card_w + col_gap)
        y0 = top_y + row * (card_h + row_gap)
        x1 = x0 + card_w
        y1 = y0 + card_h
        if y1 > height - 10:
            break

        payload = rec.payload
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 208, 218), width=2)

        pad = 10
        thumb_h = max(48, card_h - 2 * pad)
        thumb_w = max(54, min(int(thumb_h * 0.85), card_w // 4))
        thumb_box = (x0 + pad, y0 + pad, x0 + pad + thumb_w, y0 + pad + thumb_h)
        ref_path = Path(payload.canonical_ref_image_path)
        if ref_path.exists():
            try:
                with Image.open(ref_path) as ref_img:
                    im_rgb = ref_img.convert("RGB")
                    rw, rh = im_rgb.size
                    scale = min(thumb_w / max(rw, 1), thumb_h / max(rh, 1))
                    nw = max(1, int(round(rw * scale)))
                    nh = max(1, int(round(rh * scale)))
                    thumb = im_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                draw.rectangle(thumb_box, fill=(242, 243, 246), outline=(140, 145, 160), width=1)
                ox = thumb_box[0] + (thumb_w - nw) // 2
                oy = thumb_box[1] + (thumb_h - nh) // 2
                canvas.paste(thumb, (ox, oy))
            except Exception:
                draw.rectangle(thumb_box, fill=(230, 232, 238), outline=(140, 145, 160), width=1)
        else:
            draw.rectangle(thumb_box, fill=(230, 232, 238), outline=(140, 145, 160), width=1)
            draw.text((thumb_box[0] + 10, thumb_box[1] + thumb_h // 2 - 6), payload.character_id, fill=(70, 75, 90), font=small_font)

        info_x = thumb_box[2] + 12
        info_w = max(80, x1 - info_x - 10)
        draw.text(
            (info_x, y0 + 10),
            f"{payload.character_id.upper()}  |  Page {payload.first_seen_page}  |  Seen {payload.appearance_count}x",
            fill=(25, 28, 36),
            font=head_font,
        )

        items = list(payload.hsv_palette.items())[:4]
        swatch_step = max(44, info_w // max(1, len(items)))
        swatch_sz = max(24, min(36, swatch_step - 14, card_h - 76))
        sy = y0 + 36
        for s_idx, (slot_name, hsv_val) in enumerate(items):
            sx = info_x + s_idx * swatch_step
            if sx + swatch_sz > x1 - 8:
                break
            rgb = _hsv_deg_to_rgb(hsv_val)
            hex_code = f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
            draw.rectangle([sx, sy, sx + swatch_sz, sy + swatch_sz], fill=rgb, outline=(40, 40, 50), width=1)
            label = slot_short.get(slot_name, slot_name[:6])
            draw.text((sx, sy + swatch_sz + 4), label, fill=(45, 50, 62), font=small_font)
            if swatch_step >= 64:
                draw.text((sx, sy + swatch_sz + 18), hex_code, fill=(100, 105, 118), font=small_font)

    return np.asarray(canvas, dtype=np.uint8)


def generate_character_cast_sheets(
    memory_bank: Any,
    width: int = 1200,
    height: int = 1680,
    title: str = "DRAMATIS PERSONAE - CHARACTER COLOR PALETTE INDEX",
) -> List[np.ndarray]:
    """Render one or more sorted, paginated Dramatis Personae sheets covering all tracked characters."""
    clusters = sorted(
        getattr(memory_bank, "clusters", {}).values(),
        key=lambda rec: (
            -int(getattr(rec.payload, "appearance_count", 0)),
            int(getattr(rec.payload, "first_seen_page", 0)),
            str(getattr(rec.payload, "character_id", "")),
        ),
    )
    if not clusters:
        return [_render_cast_sheet_page([], width=width, height=height, title=title)]

    cols = 2 if width >= 760 else 1
    header_h = 68 if width >= 760 else 54
    avail_h = max(140, height - (header_h + 16) - 18)
    target_row_h = 148 if width >= 760 else 132
    per_page = max(1, cols * max(1, avail_h // target_row_h))

    total_pages = (len(clusters) + per_page - 1) // per_page
    pages: List[np.ndarray] = []
    for p_idx in range(total_pages):
        chunk = clusters[p_idx * per_page : (p_idx + 1) * per_page]
        page_title = title if total_pages == 1 else f"{title} ({p_idx + 1}/{total_pages})"
        pages.append(_render_cast_sheet_page(chunk, width=width, height=height, title=page_title))
    return pages


def generate_character_cast_sheet(
    memory_bank: Any,
    width: int = 800,
    height: int = 1120,
    title: str = "DRAMATIS PERSONAE - CHARACTER COLOR PALETTE INDEX",
) -> np.ndarray:
    """Render a front-matter Dramatis Personae palette & portrait sheet from `CharacterMemoryBank`."""
    return generate_character_cast_sheets(memory_bank, width=width, height=height, title=title)[0]
