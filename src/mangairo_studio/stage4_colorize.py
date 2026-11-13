"""Stage 4: Two-Phase 8GB VRAM Manager, Resolution-Bucket Batching & FLUX.3 Klein Colorizer."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from mangairo_studio.model_registry import resolve_model_paths
from mangairo_studio.stage3_reid import cosine_similarity
from mangairo_studio.stage5_composite import lab_to_rgb, rgb_to_lab

BucketName = Literal["small_512x512", "medium_512x768", "large_1024x1024"]

BUCKET_MAX_BATCH_SIZE: Dict[BucketName, int] = {
    "small_512x512": 2,
    "medium_512x768": 1,
    "large_1024x1024": 1,
}

BUCKET_TARGET_RESOLUTION: Dict[BucketName, Tuple[int, int]] = {
    "small_512x512": (512, 512),
    "medium_512x768": (512, 768),
    "large_1024x1024": (1024, 1024),
}


@dataclass
class PanelJob:
    """Single manga panel queued for resolution-bucketed FLUX.3 Klein colorization."""

    panel_id: str
    width: int
    height: int
    num_characters: int = 1
    scene_group_id: str = "scene_001"
    prompt: str = ""
    reference_images: List[np.ndarray] = field(default_factory=list)


@dataclass
class TwoPhaseVRAMManager:
    """Enforces sequential Phase I (<3.5 GB) -> empty_cache() -> Phase II (<=6.8 GB) on 8GB RTX 4060."""

    vram_budget_gb: float = 7.2
    active_phase: Literal["idle", "phase1_perception", "phase2_colorization"] = "idle"
    loaded_models: List[str] = field(default_factory=list)

    def start_phase1_perception(self) -> None:
        if self.active_phase == "phase2_colorization":
            self.teardown_active_phase()
        self.active_phase = "phase1_perception"
        self.loaded_models = [
            "magi-v3-q4",
            "comic-text-detector",
            "birefnet-toonout-fp16",
            "dinov3-vits16-onnx",
            "insightface-cheetah_s",
        ]

    def teardown_active_phase(self) -> None:
        self.loaded_models.clear()
        self.active_phase = "idle"
        gc.collect()
        try:
            import comfy.model_management as mm  # type: ignore

            mm.cleanup_models()
            mm.soft_empty_cache()
        except Exception:
            pass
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
        self.loaded_models = [
            "flux3-image-klein-int8",
            "qwen3-vl-4b-int8",
            "flux2-vae",
        ]


def assign_resolution_bucket(width: int, height: int) -> BucketName:
    """Assign a panel `(width, height)` to one of the three 8GB-VRAM resolution buckets."""
    pixels = width * height
    if pixels <= 512 * 560:
        return "small_512x512"
    if pixels <= 768 * 800:
        return "medium_512x768"
    return "large_1024x1024"


def group_panels_into_batches(jobs: List[PanelJob]) -> Dict[BucketName, List[List[PanelJob]]]:
    """Group panels into resolution buckets and chunk by hardware-safe batch size (B=2, B=1, B=1)."""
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


def select_flux3_klein_mode(
    job: PanelJob,
) -> Literal["single_pass", "tiled_multidiffusion"]:
    """Select single-pass FLUX.3 Klein vs overlapping MultiDiffusion tiling for oversized spreads."""
    if max(job.width, job.height) <= 1024:
        return "single_pass"
    return "tiled_multidiffusion"


def route_panel_colorizer_path(
    job: PanelJob,
) -> Literal["flux3_klein_single_pass", "flux3_klein_multidiffusion_tiled"]:
    """Single-backbone FLUX.3 Klein routing (standard bucketed pass vs tiled spread mode)."""
    if select_flux3_klein_mode(job) == "single_pass":
        return "flux3_klein_single_pass"
    return "flux3_klein_multidiffusion_tiled"


def group_panels_into_scenes(
    bg_embeddings: Sequence[np.ndarray],
    sim_threshold: float = 0.72,
) -> List[List[int]]:
    """Group consecutive panels into coherent SceneGroups when DINOv3 bg cosine >= `0.72`."""
    if not bg_embeddings:
        return []
    scenes: List[List[int]] = [[0]]
    anchor_emb = np.asarray(bg_embeddings[0], dtype=np.float32)

    for idx in range(1, len(bg_embeddings)):
        emb = np.asarray(bg_embeddings[idx], dtype=np.float32)
        if cosine_similarity(anchor_emb, emb) >= sim_threshold:
            scenes[-1].append(idx)
        else:
            scenes.append([idx])
            anchor_emb = emb
    return scenes


def compute_multidiffusion_tiles(
    canvas_h: int,
    canvas_w: int,
    tile_px: int = 1024,
    overlap_px: int = 256,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping pixel tile coordinates `(x1, y1, x2, y2)` for oversized spreads (>1024x1024)."""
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
    """Transfer anchor panel background CIE L*a*b* `(a*, b*)` statistics to subsequent scene panels."""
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


def _snap_to_multiple_of_16(w: int, h: int, max_side: int = 896) -> Tuple[int, int]:
    """Scale `(w, h)` so max dimension <= `max_side` and both dims are multiples of 16."""
    scale = min(1.0, float(max_side) / float(max(w, h, 1)))
    nw = max(256, int(round((w * scale) / 16.0)) * 16)
    nh = max(256, int(round((h * scale) / 16.0)) * 16)
    return nw, nh


class Flux3KleinColorizer:
    """Sequential 8GB-VRAM ComfyUI executor for FLUX.3 Image Klein + Qwen3-VL-4B + FLUX.2 VAE."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        steps: int = 6,
        cfg: float = 1.0,
        seed: int = 42,
        enable_model_cpu_offload: bool = True,
        enable_vae_tiling: bool = True,
    ) -> None:
        self.paths = resolve_model_paths(model_dir)
        self.steps = steps
        self.cfg = cfg
        self.seed = seed
        self.enable_model_cpu_offload = enable_model_cpu_offload
        self.enable_vae_tiling = enable_vae_tiling

    def _load_flux2_vae(self) -> Any:
        """Load FLUX.2 VAE via ComfyUI's metadata-aware safetensors loader."""
        import comfy.sd  # type: ignore
        import comfy.utils  # type: ignore

        vae_sd, vae_meta = comfy.utils.load_torch_file(
            str(self.paths.flux2_vae_path), safe_load=True, return_metadata=True
        )
        return comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)

    def _encode_prompts_stage4a(self, prompts: List[str]) -> List[Tuple[Any, Any]]:
        """Stage 4A: Load Qwen3-VL-4B on GPU, encode all prompts, then evict CLIP to reclaim VRAM."""
        import comfy.model_management as mm  # type: ignore
        import comfy.sd  # type: ignore
        import torch  # type: ignore

        clip = comfy.sd.load_clip(
            ckpt_paths=[str(self.paths.qwen3_vl_4b_int8_path)],
            embedding_directory=str(self.paths.models_root),
            clip_type=comfy.sd.CLIPType.FLUX3,
        )
        encoded_pairs: List[Tuple[Any, Any]] = []
        prompt_cache: Dict[str, Any] = {}
        with torch.inference_mode():
            base_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
            for prompt in prompts:
                pos = prompt_cache.get(prompt)
                if pos is None:
                    tokens = clip.tokenize(prompt)
                    pos = clip.encode_from_tokens_scheduled(tokens)
                    prompt_cache[prompt] = pos
                encoded_pairs.append((pos, base_neg))

        del clip
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return encoded_pairs

    def colorize_batch(
        self,
        line_art_images: Sequence[Any],
        prompts: List[str],
        reference_lists: Optional[List[List[np.ndarray]]] = None,
        max_side: int = 768,
        seeds: Optional[List[int]] = None,
        max_sides: Optional[List[int]] = None,
        chunk_size: int = 48,
        on_chunk_complete: Optional[Any] = None,
    ) -> List[np.ndarray]:
        """Execute Stage 4A -> Stage 4B -> Stage 4C end-to-end across a batch of panels/sheets.

        `line_art_images` items may be RGB/gray `np.ndarray` or filesystem paths loaded lazily per chunk.
        When `on_chunk_complete(start, end, chunk_outputs)` is provided, chunks are streamed without
        retaining all decoded images in RAM.
        """
        if not line_art_images:
            return []
        if len(line_art_images) != len(prompts):
            raise ValueError("line_art_images and prompts must have equal length.")

        # Stage 4A: Encode all prompts once with Qwen3-VL-4B INT8 and offload immediately
        prompt_conds = self._encode_prompts_stage4a(prompts)

        eff_chunk = max(1, int(chunk_size))
        all_outputs: List[np.ndarray] = []
        for start in range(0, len(line_art_images), eff_chunk):
            end = min(len(line_art_images), start + eff_chunk)
            sub_refs = reference_lists[start:end] if reference_lists else None
            sub_seeds = seeds[start:end] if seeds else None
            sub_sides = max_sides[start:end] if max_sides else None
            chunk_outs = self._colorize_encoded_chunk(
                line_art_images=list(line_art_images[start:end]),
                prompt_conds=prompt_conds[start:end],
                reference_lists=sub_refs,
                max_side=max_side,
                seeds=sub_seeds,
                max_sides=sub_sides,
            )
            for p_idx in range(start, end):
                prompt_conds[p_idx] = None  # type: ignore[call-overload]
            if on_chunk_complete is not None:
                on_chunk_complete(start, end, chunk_outs)
            else:
                all_outputs.extend(chunk_outs)
            del chunk_outs
            gc.collect()
        return all_outputs

    def _colorize_encoded_chunk(
        self,
        line_art_images: List[Any],
        prompt_conds: List[Tuple[Any, Any]],
        reference_lists: Optional[List[List[np.ndarray]]],
        max_side: int,
        seeds: Optional[List[int]],
        max_sides: Optional[List[int]] = None,
    ) -> List[np.ndarray]:
        """Run Stage 4B (VAE encode) -> Stage 4C (DiT sample) -> VAE decode for a chunk <= 48 items."""
        import comfy.model_management as mm  # type: ignore
        import comfy.samplers  # type: ignore
        import comfy.sd  # type: ignore
        import torch  # type: ignore
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, SamplerCustomAdvanced  # type: ignore
        from comfy_extras.nodes_edit_model import ReferenceLatent  # type: ignore
        from comfy_extras.nodes_flux import Flux2Scheduler  # type: ignore

        # Stage 4B: Load FLUX.2 VAE and encode reference latents
        vae = self._load_flux2_vae()

        def _rgb_to_flux_tensor(arr: np.ndarray, tw: int, th: int) -> torch.Tensor:
            if arr.ndim == 2:
                rgb = np.stack([arr] * 3, axis=-1)
            else:
                rgb = arr[..., :3]
            resized = np.asarray(
                Image.fromarray(rgb.astype(np.uint8)).resize((tw, th), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
            return torch.from_numpy(resized)[None, ...]  # [1, H, W, 3]

        prepared_items: List[Tuple[int, int, int, int, Any, Any]] = []
        with torch.inference_mode():
            for idx, (img_item, (pos, neg)) in enumerate(zip(line_art_images, prompt_conds)):
                if isinstance(img_item, (str, Path)):
                    with Image.open(img_item) as im:
                        img_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                else:
                    img_arr = img_item
                orig_h, orig_w = img_arr.shape[:2]
                cur_max_side = max_sides[idx] if max_sides and idx < len(max_sides) else max_side
                tw, th = _snap_to_multiple_of_16(orig_w, orig_h, max_side=cur_max_side)

                pos_cur, neg_cur = pos, neg
                refs = reference_lists[idx] if reference_lists and idx < len(reference_lists) else []
                # Image 1 is always the target line-art / grayscale image to preserve structure
                all_ref_imgs = [img_arr] + list(refs)
                for r_idx, r_img in enumerate(all_ref_imgs):
                    rw, rh = _snap_to_multiple_of_16(r_img.shape[1], r_img.shape[0], max_side=cur_max_side)
                    r_tensor = _rgb_to_flux_tensor(r_img, tw if r_idx == 0 else rw, th if r_idx == 0 else rh)
                    r_latent = vae.encode(r_tensor[..., :3])
                    pos_cur = ReferenceLatent.execute(pos_cur, {"samples": r_latent})[0]
                    neg_cur = ReferenceLatent.execute(neg_cur, {"samples": r_latent})[0]

                prepared_items.append((orig_w, orig_h, tw, th, pos_cur, neg_cur))

        del vae
        mm.unload_all_models()
        mm.cleanup_models()
        mm.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stage 4C: Load FLUX.3 Klein INT8 DiT, run sampling, then offload DiT before VAE decode
        unet = comfy.sd.load_diffusion_model(str(self.paths.flux3_klein_int8_path))
        sampled_latents: List[Tuple[int, int, torch.Tensor]] = []
        sampler = comfy.samplers.sampler_object("euler")
        try:
            with torch.inference_mode():
                for idx in range(len(prepared_items)):
                    orig_w, orig_h, tw, th, pos_cur, neg_cur = prepared_items[idx]
                    prepared_items[idx] = None  # type: ignore[call-overload]
                    cur_seed = seeds[idx] if seeds and idx < len(seeds) else (self.seed + idx)
                    empty_latent = torch.zeros(
                        [1, 128, th // 16, tw // 16], device=mm.intermediate_device()
                    )
                    sigmas = Flux2Scheduler.execute(self.steps, tw, th)[0]
                    guider = comfy.samplers.CFGGuider(unet)
                    guider.set_conds(pos_cur, neg_cur)
                    guider.set_cfg(self.cfg)
                    noise_obj = Noise_RandomNoise(cur_seed)
                    _, out_denoised = SamplerCustomAdvanced.execute(
                        noise=noise_obj,
                        guider=guider,
                        sampler=sampler,
                        sigmas=sigmas,
                        latent_image={"samples": empty_latent},
                    )
                    sampled_latents.append((orig_w, orig_h, out_denoised["samples"].detach().cpu()))
                    del pos_cur, neg_cur, guider, empty_latent, sigmas, noise_obj, out_denoised
        finally:
            del prepared_items, unet
            mm.unload_all_models()
            mm.cleanup_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Decode sampled latents with FLUX.2 VAE
        vae = self._load_flux2_vae()
        outputs: List[np.ndarray] = []
        try:
            with torch.inference_mode():
                for orig_w, orig_h, lat_samples in sampled_latents:
                    if self.enable_vae_tiling and hasattr(vae, "decode_tiled"):
                        decoded = vae.decode_tiled(lat_samples)
                    else:
                        decoded = vae.decode(lat_samples)
                    img_np = np.clip(decoded[0].detach().cpu().numpy() * 255.0, 0, 255).round().astype(np.uint8)
                    pil_out = Image.fromarray(img_np).resize((orig_w, orig_h), Image.Resampling.LANCZOS)
                    outputs.append(np.asarray(pil_out, dtype=np.uint8))
        finally:
            del vae
            mm.unload_all_models()
            mm.cleanup_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return outputs


def build_8gb_colorizer_pipeline(
    model_dir: Path | str | None = None,
    steps: int = 6,
    cfg: float = 1.0,
) -> Flux3KleinColorizer:
    """Initialize 8GB VRAM-safe FLUX.3 Image Klein INT8 + Qwen3-VL-4B + FLUX.2 VAE colorizer."""
    return Flux3KleinColorizer(
        model_dir=model_dir,
        steps=steps,
        cfg=cfg,
        enable_model_cpu_offload=True,
        enable_vae_tiling=True,
    )
