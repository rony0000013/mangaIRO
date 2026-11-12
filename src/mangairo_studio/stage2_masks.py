"""Stage 2: Multi-Modal Manga Segmentation, Reading-Order DAG & Binary Mask Algebra."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box `(x1, y1, x2, y2)` in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class PageLayoutGraph:
    """Output of Magi v2/v3 layout & speaker-association detection on a single page."""

    panels_r2l: List[BoundingBox]
    characters: List[BoundingBox]
    text_blocks: List[BoundingBox]
    speaker_links: Dict[int, int] = field(default_factory=dict)  # text_idx -> char_idx


def sort_panels_r2l_reading_order(
    panels: List[BoundingBox], row_overlap_ratio: float = 0.35
) -> List[BoundingBox]:
    """Sort manga panels in topological Japanese right-to-left (top-to-bottom, right-to-left) order.

    TODO(agent): Replace heuristic sorter with `Magi v3` (`ragavsachdeva/magiv3`) directed
    acyclic graph (DAG) predictions when running with GPU weights.
    """
    if not panels:
        return []

    # Group panels into horizontal rows by vertical overlap, then sort each row right-to-left
    sorted_by_top = sorted(panels, key=lambda b: (b.y1, -b.x2))
    rows: List[List[BoundingBox]] = []
    for box in sorted_by_top:
        placed = False
        for row in rows:
            ref = row[0]
            overlap = min(box.y2, ref.y2) - max(box.y1, ref.y1)
            min_h = max(1, min(box.height, ref.height))
            if overlap / float(min_h) >= row_overlap_ratio:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered: List[BoundingBox] = []
    for row in rows:
        row.sort(key=lambda b: -b.x2)
        ordered.extend(row)
    return ordered


def flood_fill_speech_bubble_mask(
    gray_page: np.ndarray,
    text_seeds: List[Tuple[int, int]],
    ink_contour_threshold: int = 90,
) -> np.ndarray:
    """Flood-fill closed white speech balloons from text centroids + keep interior crisp text.

    Returns binary mask `M_bubble` in `{0, 1}` of shape `(H, W)` (`uint8`).

    TODO(agent): Wire `comic-text-detector` (`mayocream/comic-text-detector`) UNet + DBNet
    masks alongside contour flood-fill.
    """
    gray = gray_page.mean(axis=-1) if gray_page.ndim == 3 else gray_page
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for sx, sy in text_seeds:
        if not (0 <= sx < w and 0 <= sy < h):
            continue
        visited = np.zeros((h, w), dtype=bool)
        q: deque[Tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        component: List[Tuple[int, int]] = []
        leaked_to_border = False

        while q:
            cy, cx = q.popleft()
            component.append((cy, cx))
            if cy == 0 or cy == h - 1 or cx == 0 or cx == w - 1:
                leaked_to_border = True
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    if gray[ny, nx] > ink_contour_threshold:
                        visited[ny, nx] = True
                        q.append((ny, nx))

        if not leaked_to_border and component:
            ys, xs = zip(*component)
            comp_mask = np.zeros((h, w), dtype=np.uint8)
            comp_mask[ys, xs] = 1
            # Fill interior dark text characters inside the bounding box of the closed balloon
            y_min, y_max = min(ys), max(ys)
            x_min, x_max = min(xs), max(xs)
            for row in range(y_min, y_max + 1):
                active_cols = np.where(comp_mask[row, x_min : x_max + 1] == 1)[0]
                if active_cols.size >= 2:
                    c_start = x_min + int(active_cols[0])
                    c_end = x_min + int(active_cols[-1])
                    comp_mask[row, c_start : c_end + 1] = 1
            mask = np.maximum(mask, comp_mask)

    return mask


def binary_dilate_disk(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Pure-NumPy morphological dilation for SFX stroke masks (`radius=3`) and halos (`radius=4`)."""
    if radius <= 0:
        return (mask > 0).astype(np.uint8)
    base = (mask > 0).astype(np.uint8)
    h, w = base.shape
    padded = np.pad(base, radius, mode="constant", constant_values=0)
    out = np.zeros_like(base)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                out = np.maximum(out, padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w])
    return out


def compute_sfx_halo_masks(
    sfx_stroke_mask: np.ndarray, dilation_px: int = 3, halo_px: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate dilated SFX mask (`3px`) and surrounding white-outline halo mask (`4px`)."""
    dilated_sfx = binary_dilate_disk(sfx_stroke_mask, radius=dilation_px)
    outer = binary_dilate_disk(dilated_sfx, radius=halo_px)
    halo_only = np.clip(outer.astype(np.int16) - dilated_sfx.astype(np.int16), 0, 1).astype(np.uint8)
    return dilated_sfx, halo_only


def compute_panel_background_mask(
    panel_mask: np.ndarray,
    bubble_mask: np.ndarray,
    character_masks: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute clean character masks (`M_char \\ M_bubble`) and panel background mask:

    $$M_{\\text{bg}}^{(m)} = M_{\\text{panel}}^{(m)} \\setminus \\left( M_{\\text{bubble}} \\cup \\bigcup_{k \\in p_m} M_{\\text{char}}^{(k)} \\right)$$

    TODO(agent): Load `SkyTNT/anime-segmentation` (`isnet_is.ckpt`) or `SAM2-UNet` to produce
    raw character foreground masks before applying this exact mask algebra.
    """
    p_bin = (panel_mask > 0).astype(np.uint8)
    b_bin = (bubble_mask > 0).astype(np.uint8)

    trimmed_chars: List[np.ndarray] = []
    char_union = np.zeros_like(p_bin, dtype=np.uint8)

    for c_mask in character_masks or []:
        c_bin = (c_mask > 0).astype(np.uint8)
        # Subtract overlapping speech bubbles from character torso/face mask
        c_clean = (c_bin & (1 - b_bin) & p_bin).astype(np.uint8)
        trimmed_chars.append(c_clean)
        char_union = np.maximum(char_union, c_clean)

    exclusion = np.maximum(b_bin, char_union)
    bg_mask = (p_bin & (1 - exclusion)).astype(np.uint8)
    return bg_mask, trimmed_chars
