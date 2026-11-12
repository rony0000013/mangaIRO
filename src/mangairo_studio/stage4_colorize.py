"""Stage 4: Two-Phase 8GB VRAM Manager, Resolution-Bucket Batching & Dual-Path FP8 Colorizer."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Tuple

import numpy as np

from mangairo_studio.stage5_composite import lab_to_rgb, rgb_to_lab

BucketName = Literal["small_512x512", "medium_512x768", "large_1024x1024"]

BUCKET_MAX_BATCH_SIZE: Dict[BucketName, int] = {
    "small_512x512": 4,
    "medium_512x768": 2,
    "large_1024x1024": 1,
}

BUCKET_TARGET_RESOLUTION: Dict[BucketName, Tuple[int, int]] = {
    "small_512x512": (512, 512),
    "medium_512x768": (512, 768),
    "large_1024x1024": (1024, 1024),
}


@dataclass
class PanelJob:
    """Single manga panel queued for resolution-bucketed diffusion colorization."""

    panel_id: str
    width: int
    height: int
    num_characters: int = 1
    scene_group_id: str = "scene_001"


@dataclass
class TwoPhaseVRAMManager:
    """Enforces sequential Phase I (~2.4 GB) -> empty_cache() -> Phase II (~6.6 GB) on 8GB RTX 4060."""

    vram_budget_gb: float = 7.2
    active_phase: Literal["idle", "phase1_perception", "phase2_colorization"] = "idle"
    loaded_models: List[str] = field(default_factory=list)

    def start_phase1_perception(self) -> None:
        if self.active_phase == "phase2_colorization":
            self.teardown_active_phase()
        self.active_phase = "phase1_perception"
        self.loaded_models = ["magi-v3-fp16", "comic-text-detector", "anime-segmentation", "dinov2-base"]

    def teardown_active_phase(self) -> None:
        self.loaded_models.clear()
        self.active_phase = "idle"
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def start_phase2_colorization(self) -> None:
        if self.active_phase != "idle":
            self.teardown_active_phase()
        self.active_phase = "phase2_colorization"
        self.loaded_models = ["sdxl-base-1.0-fp8", "controlnet-union-sdxl-fp8", "manganinja-ref-unet"]


def assign_resolution_bucket(width: int, height: int) -> BucketName:
    """Assign a panel `(width, height)` to one of the three 8GB-VRAM resolution buckets."""
    pixels = width * height
    if pixels <= 512 * 560:
        return "small_512x512"
    if pixels <= 768 * 800:
        return "medium_512x768"
    return "large_1024x1024"


def group_panels_into_batches(jobs: List[PanelJob]) -> Dict[BucketName, List[List[PanelJob]]]:
    """Group panels into resolution buckets and chunk by hardware-safe batch size (B=4, B=2, B=1)."""
    grouped: Dict[BucketName, List[PanelJob]] = {
        "small_512x512": [],
        "medium_512x768": [],
        "large_1024x1024": [],
    }
    for job in jobs:
        bucket = assign_resolution_bucket(job.width, job.height)
        grouped[bucket].append(job)

    batched: Dict[BucketName, List[List[PanelJob]]] = {}
    for bucket, bucket_jobs in grouped.items():
        b_size = BUCKET_MAX_BATCH_SIZE[bucket]
        batched[bucket] = [
            bucket_jobs[i : i + b_size] for i in range(0, len(bucket_jobs), b_size)
        ]
    return batched


def route_panel_colorizer_path(job: PanelJob) -> Literal["path_a_manganinja_dacon", "path_b_sdxl_regional"]:
    """Dual-path routing: Path A (1-2 chars) vs Path B (multi-character or wide environment > 1024)."""
    if job.num_characters <= 2 and max(job.width, job.height) <= 1024:
        return "path_a_manganinja_dacon"
    return "path_b_sdxl_regional"


def compute_multidiffusion_tiles(
    canvas_h: int,
    canvas_w: int,
    tile_px: int = 1024,
    overlap_px: int = 256,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping pixel tile coordinates `(x1, y1, x2, y2)` for oversized spreads (>1024x1024).

    Corresponds to latent tile size `128x128` (`1024x1024` px) with stride `96` (`overlap 32` = `256` px).
    """
    stride = max(1, tile_px - overlap_px)
    xs = list(range(0, max(1, canvas_w - tile_px + 1), stride))
    if not xs or xs[-1] + tile_px < canvas_w:
        xs.append(max(0, canvas_w - tile_px))
    ys = list(range(0, max(1, canvas_h - tile_px + 1), stride))
    if not ys or ys[-1] + tile_px < canvas_h:
        ys.append(max(0, canvas_h - tile_px))

    tiles: List[Tuple[int, int, int, int]] = []
    for y1 in ys:
        for x1 in xs:
            tiles.append((x1, y1, min(canvas_w, x1 + tile_px), min(canvas_h, y1 + tile_px)))
    return tiles


def apply_reinhard_scene_illuminant_transfer(
    panel_rgb: np.ndarray,
    anchor_rgb: np.ndarray,
    panel_bg_mask: np.ndarray,
    anchor_bg_mask: np.ndarray,
    blend_weight: float = 0.35,
) -> np.ndarray:
    """Transfer anchor panel background CIE L*a*b* `(a*, b*)` statistics to subsequent scene panels.

    Prevents cross-panel scene background flickering while preserving foreground characters.

    TODO(agent): Combine with `StoryDiffusion` Consistent Self-Attention across `[K_1 || K_{m-1} || K_m]`
    inside the UNet upsampling blocks during diffusion sampling.
    """
    p_lab = rgb_to_lab(panel_rgb)
    a_lab = rgb_to_lab(anchor_rgb)

    p_mask = panel_bg_mask > 0
    a_mask = anchor_bg_mask > 0
    if not np.any(p_mask) or not np.any(a_mask):
        return panel_rgb.copy()

    out_lab = p_lab.copy()
    for ch in (1, 2):  # a* and b* chrominance channels
        src_vals = p_lab[..., ch][p_mask]
        ref_vals = a_lab[..., ch][a_mask]
        mu_s, std_s = float(np.mean(src_vals)), max(float(np.std(src_vals)), 1e-4)
        mu_r, std_r = float(np.mean(ref_vals)), max(float(np.std(ref_vals)), 1e-4)

        transferred = (src_vals - mu_s) * (std_r / std_s) + mu_r
        blended = (1.0 - blend_weight) * src_vals + blend_weight * transferred
        ch_plane = out_lab[..., ch].copy()
        ch_plane[p_mask] = np.clip(blended, -128.0, 127.0)
        out_lab[..., ch] = ch_plane

    return lab_to_rgb(out_lab)


def build_8gb_colorizer_pipeline() -> Any:
    """Initialize 8GB VRAM-safe FP8 quantized SDXL + ControlNet-Union pipeline.

    TODO(agent): Load `MangaNinja` (`ali-vilab/MangaNinjia`) & `DACoN` (`kzmngt/DACoN`) checkpoints
    for Path A alongside this SDXL ControlNet-Union FP8 pipeline for Path B.
    """
    import torch  # type: ignore
    from diffusers import (  # type: ignore
        AutoencoderKL,
        ControlNetUnionModel,
        StableDiffusionXLControlNetUnionPipeline,
    )
    from torchao.quantization import float8_weight_only, quantize_  # type: ignore

    controlnet = ControlNetUnionModel.from_pretrained(
        "xinsir/controlnet-union-sdxl-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
    )
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix",
        torch_dtype=torch.float16,
    )
    pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        vae=vae,
        torch_dtype=torch.float16,
        variant="fp16",
    )
    quantize_(pipe.unet, float8_weight_only())
    quantize_(pipe.controlnet, float8_weight_only())
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=False)
    return pipe
