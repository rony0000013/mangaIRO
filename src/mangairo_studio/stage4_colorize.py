"""Stage 4: Two-Phase 8GB VRAM Manager, Resolution-Bucket Batching & FLUX.3 Klein Colorizer."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from mangairo_studio.model_registry import resolve_model_paths
from mangairo_studio.stage3_reid import cosine_similarity
from mangairo_studio.stage5_composite import lab_to_rgb, rgb_to_lab

BucketName = Literal["small_512x512", "medium_512x768", "large_1024x1024"]
QuantMode = Literal["hybrid", "gguf", "int8", "auto"]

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


def evict_comfy_models() -> None:
    """Aggressively unload ComfyUI models, clear strong LoadedModel refs, and release pinned host buffers.

    ComfyUI's `unload_all_models()` offloads weights to CPU RAM while `current_loaded_models` retains
    strong `LoadedModel` wrappers and `comfy_aimdo` dynamic pin buffers. Explicitly unloading and
    clearing those wrappers plus freeing pin registrations prevents CPU virtual commit OOM on Windows
    across multi-stage 8GB pipelines.
    """
    try:
        import comfy.model_management as mm  # type: ignore

        mm.unload_all_models()
        for loaded_model in list(getattr(mm, "current_loaded_models", [])):
            try:
                loaded_model.model_unload()
            except Exception:
                pass
        if hasattr(mm, "current_loaded_models"):
            mm.current_loaded_models.clear()
        if hasattr(mm, "free_pins"):
            mm.free_pins(10**15, evict_active=True, loaded=True)
        if hasattr(mm, "free_registrations"):
            mm.free_registrations(10**15)
        if hasattr(mm, "reset_cast_buffers"):
            mm.reset_cast_buffers()
        mm.cleanup_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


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
            "magi-v3-fp16",
            "comic-text-detector",
            "birefnet-toonout",
            "dinov3-vits16-onnx",
            "insightface-buffalo_s",
        ]

    def teardown_active_phase(self) -> None:
        self.loaded_models.clear()
        self.active_phase = "idle"
        evict_comfy_models()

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
    sim_threshold: float = 0.74,
    lookback_window: int = 8,
) -> List[List[int]]:
    """Group panels into coherent SceneGroups via sliding-window lookback over recent scene anchors.

    Handles manga shot/reverse-shot cutbacks (A -> B -> A) while preserving consecutive grouping.
    """
    if not bg_embeddings:
        return []
    scenes: List[List[int]] = [[0]]
    scene_anchors: List[np.ndarray] = [np.asarray(bg_embeddings[0], dtype=np.float32)]

    for idx in range(1, len(bg_embeddings)):
        emb = np.asarray(bg_embeddings[idx], dtype=np.float32)
        start_s = max(0, len(scene_anchors) - max(1, int(lookback_window)))
        best_s = -1
        best_sim = float(sim_threshold) - 1e-9
        for s_idx in range(len(scene_anchors) - 1, start_s - 1, -1):
            sim = cosine_similarity(scene_anchors[s_idx], emb)
            if sim >= float(sim_threshold) and sim > best_sim:
                best_sim = sim
                best_s = s_idx
        if best_s >= 0:
            scenes[best_s].append(idx)
        else:
            scenes.append([idx])
            scene_anchors.append(emb)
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


def _snap_to_multiple_of_16(
    w: int, h: int, max_side: int = 896, min_side: int = 160
) -> Tuple[int, int]:
    """Size `(w, h)` by pixel-area budget (`max_side^2`) preserving exact aspect ratio.

    Avoids distorting wide reaction strips or tall narrow panels while bounding DiT token count.
    """
    src_w = float(max(w, 1))
    src_h = float(max(h, 1))
    area_budget = float(max(min_side, max_side)) ** 2
    scale = min(1.0, math.sqrt(area_budget / (src_w * src_h)))
    # Keep extreme panoramic banners bounded to 1.5x max_side
    longest_cap = float(max(min_side, int(round(max_side * 1.5))))
    if max(src_w, src_h) * scale > longest_cap:
        scale = longest_cap / max(src_w, src_h)

    nw = max(min_side, int(round((src_w * scale) / 16.0)) * 16)
    nh = max(min_side, int(round((src_h * scale) / 16.0)) * 16)
    # Prevent single-axis inflation on very small crops while keeping multiples of 16
    if nw < 16:
        nw = 16
    if nh < 16:
        nh = 16
    return nw, nh


def _discover_comfy_gguf_module() -> Optional[Any]:
    """Locate `ComfyUI-GGUF` module (`city96/ComfyUI-GGUF`) without requiring hard installation."""
    for name in ("ComfyUI-GGUF", "comfyui_gguf", "custom_nodes.ComfyUI-GGUF"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "loader") and hasattr(mod, "nodes"):
            return mod

    search_roots: List[Path] = []
    env_comfy = os.environ.get("COMFYUI_DIR")
    if env_comfy:
        search_roots.append(Path(env_comfy))
    search_roots.extend(
        [
            Path("D:/ComfyUI"),
            Path("D:/ComfyUI/ComfyUI"),
            Path("D:/ComfyUI/ComfyUI/ComfyUI/ComfyUI"),
        ]
    )
    for root in search_roots:
        gguf_dir = root / "custom_nodes" / "ComfyUI-GGUF"
        init_py = gguf_dir / "__init__.py"
        if init_py.exists() and (gguf_dir / "loader.py").exists() and (gguf_dir / "nodes.py").exists():
            try:
                spec = importlib.util.spec_from_file_location(
                    "mangairo_comfyui_gguf",
                    str(init_py),
                    submodule_search_locations=[str(gguf_dir)],
                )
                if spec is None or spec.loader is None:
                    continue
                pkg = importlib.util.module_from_spec(spec)
                sys.modules["mangairo_comfyui_gguf"] = pkg
                spec.loader.exec_module(pkg)
                loader_mod = importlib.import_module("mangairo_comfyui_gguf.loader")
                ops_mod = importlib.import_module("mangairo_comfyui_gguf.ops")
                nodes_mod = importlib.import_module("mangairo_comfyui_gguf.nodes")
                return {
                    "gguf_sd_loader": loader_mod.gguf_sd_loader,
                    "gguf_clip_loader": loader_mod.gguf_clip_loader,
                    "GGMLOps": ops_mod.GGMLOps,
                    "GGUFModelPatcher": nodes_mod.GGUFModelPatcher,
                }
            except Exception as exc:
                print(f"[Stage 4 GGUF] Found ComfyUI-GGUF at {gguf_dir} but import failed: {exc}", flush=True)
    return None


def _get_free_cuda_vram_gb() -> float:
    """Return free CUDA VRAM in GiB, or 0.0 if CUDA is unavailable."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            return float(free_b) / (1024.0**3)
    except Exception:
        pass
    return 0.0


def _merge_cond_pair(cond_a: Any, cond_b: Any) -> Optional[Any]:
    """Attempt to batch two ComfyUI conditioning lists along batch dim for B=2 sampling."""
    try:
        import torch  # type: ignore

        if not (isinstance(cond_a, list) and isinstance(cond_b, list) and len(cond_a) == len(cond_b) == 1):
            return None
        t_a, d_a = cond_a[0]
        t_b, d_b = cond_b[0]
        if not (isinstance(t_a, torch.Tensor) and isinstance(t_b, torch.Tensor)):
            return None
        if t_a.shape != t_b.shape:
            return None
        merged_t = torch.cat([t_a, t_b], dim=0)
        merged_d: Dict[str, Any] = {}
        for k, va in d_a.items():
            vb = d_b.get(k)
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor) and va.shape == vb.shape:
                merged_d[k] = torch.cat([va, vb], dim=0)
            elif k == "reference_latents":
                if not (isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb)):
                    return None
                merged_refs = []
                for ra, rb in zip(va, vb):
                    if isinstance(ra, torch.Tensor) and isinstance(rb, torch.Tensor) and ra.shape == rb.shape:
                        merged_refs.append(torch.cat([ra, rb], dim=0))
                    else:
                        return None
                merged_d[k] = merged_refs
            elif va == vb:
                merged_d[k] = va
            else:
                return None
        return [[merged_t, merged_d]]
    except Exception:
        return None


class Flux3KleinColorizer:
    """Sequential 8GB-VRAM ComfyUI executor for FLUX.3 Image Klein + Qwen3-VL-4B + FLUX.2 VAE.

    Supports `quant_mode`:
    - `"hybrid"` (default): Qwen3-VL-4B Q4_K GGUF (2.37 GiB) + FLUX.3 Klein INT8 DiT (5.56 GiB)
    - `"gguf"`: Both Qwen3-VL-4B Q4_K and FLUX.3 Klein Q4_K GGUF (lowest VRAM, fits desktop open)
    - `"int8"`: Native ComfyUI INT8 safetensors for both models
    - `"auto"`: Selects GGUF DiT if free CUDA VRAM < 6.2 GiB, else INT8 DiT (with GGUF encoder)
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        steps: int = 12,
        cfg: float = 1.0,
        seed: int = 42,
        enable_model_cpu_offload: bool = True,
        enable_vae_tiling: bool = True,
        quant_mode: QuantMode = "hybrid",
        ref_max_side: int = 320,
        enable_small_batching: bool = True,
    ) -> None:
        self.paths = resolve_model_paths(model_dir)
        self.steps = steps
        self.cfg = cfg
        self.seed = seed
        self.enable_model_cpu_offload = enable_model_cpu_offload
        self.enable_vae_tiling = enable_vae_tiling
        self.quant_mode: QuantMode = quant_mode
        self.ref_max_side = int(ref_max_side)
        self.enable_small_batching = bool(enable_small_batching)

    def _load_flux2_vae(self) -> Any:
        """Load FLUX.2 VAE via ComfyUI's metadata-aware safetensors loader."""
        import comfy.sd  # type: ignore
        import comfy.utils  # type: ignore

        vae_sd, vae_meta = comfy.utils.load_torch_file(
            str(self.paths.flux2_vae_path), safe_load=True, return_metadata=True
        )
        return comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)

    @staticmethod
    def _offload_vae_to_cpu(vae: Any) -> None:
        try:
            import comfy.model_management as mm  # type: ignore
            import torch  # type: ignore

            if hasattr(vae, "first_stage_model") and vae.first_stage_model is not None:
                vae.first_stage_model.to("cpu")
            mm.soft_empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _load_clip_encoder(self) -> Any:
        """Load Qwen3-VL-4B text encoder (GGUF Q4_K in hybrid/gguf/auto, INT8 fallback)."""
        import comfy.model_management as mm  # type: ignore
        import comfy.sd  # type: ignore

        want_gguf = self.quant_mode in ("hybrid", "gguf", "auto")
        if want_gguf and self.paths.qwen3_vl_4b_gguf_path.exists():
            gguf_api = _discover_comfy_gguf_module()
            if isinstance(gguf_api, dict):
                try:
                    sd = gguf_api["gguf_clip_loader"](str(self.paths.qwen3_vl_4b_gguf_path))
                    clip = comfy.sd.load_text_encoder_state_dicts(
                        clip_type=comfy.sd.CLIPType.FLUX3,
                        state_dicts=[sd],
                        model_options={
                            "custom_operations": gguf_api["GGMLOps"],
                            "initial_device": mm.text_encoder_offload_device(),
                        },
                        embedding_directory=str(self.paths.models_root),
                    )
                    clip.patcher = gguf_api["GGUFModelPatcher"].clone(clip.patcher)
                    print("[Stage 4A] Loaded Qwen3-VL-4B Q4_K GGUF encoder.", flush=True)
                    return clip
                except Exception as exc:
                    print(f"[Stage 4A] GGUF encoder load failed ({exc}); falling back to INT8.", flush=True)
            else:
                print(
                    "[Stage 4A] ComfyUI-GGUF not found; falling back to Qwen3-VL-4B INT8 safetensors.",
                    flush=True,
                )

        return comfy.sd.load_clip(
            ckpt_paths=[str(self.paths.qwen3_vl_4b_int8_path)],
            embedding_directory=str(self.paths.models_root),
            clip_type=comfy.sd.CLIPType.FLUX3,
        )

    def _load_dit_model(self) -> Any:
        """Load FLUX.3 Klein DiT (GGUF Q4_K in gguf/auto-low-VRAM, INT8 otherwise)."""
        import comfy.sd  # type: ignore

        use_gguf = self.quant_mode == "gguf"
        if self.quant_mode == "auto":
            free_gb = _get_free_cuda_vram_gb()
            if 0.0 < free_gb < 6.2:
                use_gguf = True

        if use_gguf and self.paths.flux3_klein_gguf_path.exists():
            gguf_api = _discover_comfy_gguf_module()
            if isinstance(gguf_api, dict):
                try:
                    loaded = gguf_api["gguf_sd_loader"](str(self.paths.flux3_klein_gguf_path))
                    if isinstance(loaded, tuple) and len(loaded) == 2:
                        sd, extra = loaded
                    else:
                        sd, extra = loaded, {}
                    kwargs_dm: Dict[str, Any] = {
                        "model_options": {"custom_operations": gguf_api["GGMLOps"]},
                    }
                    if isinstance(extra, dict) and extra.get("metadata"):
                        kwargs_dm["metadata"] = extra["metadata"]
                    model = comfy.sd.load_diffusion_model_state_dict(sd, **kwargs_dm)
                    if model is not None:
                        model = gguf_api["GGUFModelPatcher"].clone(model)
                        print("[Stage 4C] Loaded FLUX.3 Klein Q4_K GGUF DiT.", flush=True)
                        return model
                except Exception as exc:
                    print(f"[Stage 4C] GGUF DiT load failed ({exc}); falling back to INT8.", flush=True)
            else:
                print(
                    "[Stage 4C] ComfyUI-GGUF not found; falling back to FLUX.3 Klein INT8 safetensors.",
                    flush=True,
                )

        return comfy.sd.load_diffusion_model(str(self.paths.flux3_klein_int8_path))

    def _encode_prompts_stage4a(self, prompts: List[str]) -> List[Tuple[Any, Any]]:
        """Stage 4A: Load Qwen3-VL-4B on GPU, encode all unique prompts, then evict CLIP to reclaim VRAM."""
        import torch  # type: ignore

        clip = self._load_clip_encoder()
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
        evict_comfy_models()
        return encoded_pairs

    def _encode_prompts_isolated(self, prompts: List[str]) -> List[Tuple[Any, Any]]:
        """Run Stage 4A in a fresh worker process so Qwen3-VL-4B Windows commit drops to 0 after exit."""
        import torch  # type: ignore

        unique_prompts = list(dict.fromkeys(prompts))
        prompt_to_idx = {p: i for i, p in enumerate(unique_prompts)}
        with tempfile.TemporaryDirectory(prefix="mangairo_s4a_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            in_json = tmp_path / "prompts.json"
            out_pt = tmp_path / "conds.pt"
            in_json.write_text(json.dumps(unique_prompts), encoding="utf-8")
            cmd = [
                sys.executable,
                "-m",
                "mangairo_studio.stage4_colorize",
                "--encode-json",
                str(in_json),
                "--out-pt",
                str(out_pt),
                "--model-dir",
                str(self.paths.models_root),
                "--quant-mode",
                self.quant_mode,
            ]
            subprocess.run(cmd, check=True)
            payload = torch.load(out_pt, weights_only=False)
        unique_pos = payload["unique_pos"]
        base_neg = payload["base_neg"]
        return [(unique_pos[prompt_to_idx[p]], base_neg) for p in prompts]

    def colorize_batch(
        self,
        line_art_images: Sequence[Any],
        prompts: List[str],
        reference_lists: Optional[List[List[np.ndarray]]] = None,
        max_side: int = 768,
        seeds: Optional[List[int]] = None,
        max_sides: Optional[List[int]] = None,
        chunk_size: int = 20,
        on_chunk_complete: Optional[Any] = None,
        item_steps: Optional[List[int]] = None,
    ) -> List[np.ndarray]:
        """Execute Stage 4A -> Stage 4B -> Stage 4C end-to-end across a batch of panels/sheets.

        Reuses a single CPU-offloaded FLUX.2 VAE across chunks to eliminate redundant safetensors disk reads.
        """
        if not line_art_images:
            return []
        if len(line_art_images) != len(prompts):
            raise ValueError("line_art_images and prompts must have equal length.")

        t_enc = time.perf_counter()
        print(
            f"[Stage 4A] Encoding {len(prompts)} prompts with Qwen3-VL-4B ({self.quant_mode})...",
            flush=True,
        )
        if type(self)._encode_prompts_stage4a is Flux3KleinColorizer._encode_prompts_stage4a:
            prompt_conds = self._encode_prompts_isolated(prompts)
        else:
            prompt_conds = self._encode_prompts_stage4a(prompts)
        print(
            f"[Stage 4A] Prompt encoding finished in {time.perf_counter() - t_enc:.1f}s.",
            flush=True,
        )

        eff_chunk = max(1, int(chunk_size))
        total_items = len(line_art_images)
        total_chunks = (total_items + eff_chunk - 1) // eff_chunk
        all_outputs: List[np.ndarray] = []
        t_chunks = time.perf_counter()
        persistent_vae = None
        try:
            persistent_vae = self._load_flux2_vae()
        except Exception:
            persistent_vae = None

        try:
            for chunk_idx, start in enumerate(range(0, total_items, eff_chunk), start=1):
                t_c = time.perf_counter()
                end = min(total_items, start + eff_chunk)
                sub_refs = reference_lists[start:end] if reference_lists else None
                sub_seeds = seeds[start:end] if seeds else None
                sub_sides = max_sides[start:end] if max_sides else None
                sub_steps = item_steps[start:end] if item_steps else None
                chunk_outs = self._colorize_encoded_chunk(
                    line_art_images=list(line_art_images[start:end]),
                    prompt_conds=prompt_conds[start:end],
                    reference_lists=sub_refs,
                    max_side=max_side,
                    seeds=sub_seeds,
                    max_sides=sub_sides,
                    item_steps=sub_steps,
                    vae=persistent_vae,
                )
                for p_idx in range(start, end):
                    prompt_conds[p_idx] = None  # type: ignore[call-overload]
                if on_chunk_complete is not None:
                    on_chunk_complete(start, end, chunk_outs)
                else:
                    all_outputs.extend(chunk_outs)
                del chunk_outs
                gc.collect()
                elapsed = time.perf_counter() - t_chunks
                rate = end / max(elapsed, 1e-6)
                eta = (total_items - end) / max(rate, 1e-6)
                print(
                    f"[Stage 4C] Chunk {chunk_idx}/{total_chunks} ({end}/{total_items} panels) "
                    f"in {time.perf_counter() - t_c:.1f}s | elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                    flush=True,
                )
        finally:
            if persistent_vae is not None:
                del persistent_vae
            evict_comfy_models()
        return all_outputs

    def _colorize_encoded_chunk(
        self,
        line_art_images: List[Any],
        prompt_conds: List[Tuple[Any, Any]],
        reference_lists: Optional[List[List[np.ndarray]]],
        max_side: int,
        seeds: Optional[List[int]],
        max_sides: Optional[List[int]] = None,
        item_steps: Optional[List[int]] = None,
        vae: Any = None,
    ) -> List[np.ndarray]:
        """Run Stage 4B (VAE encode) -> Stage 4C (DiT sample, B=2 where safe) -> VAE decode."""
        import comfy.model_management as mm  # type: ignore
        import comfy.samplers  # type: ignore
        import torch  # type: ignore
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, SamplerCustomAdvanced  # type: ignore
        from comfy_extras.nodes_edit_model import ReferenceLatent  # type: ignore
        from comfy_extras.nodes_flux import Flux2Scheduler  # type: ignore

        owns_vae = vae is None
        cur_vae = self._load_flux2_vae() if owns_vae else vae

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

        prepared_items: List[Tuple[int, int, int, int, int, int, Any, Any]] = []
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
                cur_steps = int(item_steps[idx]) if item_steps and idx < len(item_steps) else int(self.steps)

                pos_cur, neg_cur = pos, neg
                refs = reference_lists[idx] if reference_lists and idx < len(reference_lists) else []
                # Image 0 (<ref_image_0>) is target line-art; compact char/scene refs use ref_max_side (320px)
                all_ref_imgs = [img_arr] + list(refs)
                for r_idx, r_img in enumerate(all_ref_imgs):
                    if r_idx == 0:
                        rw, rh = tw, th
                    else:
                        rw, rh = _snap_to_multiple_of_16(
                            r_img.shape[1], r_img.shape[0], max_side=self.ref_max_side, min_side=128
                        )
                    r_tensor = _rgb_to_flux_tensor(r_img, rw, rh)
                    r_latent = cur_vae.encode(r_tensor[..., :3])
                    pos_cur = ReferenceLatent.execute(pos_cur, {"samples": r_latent})[0]
                    neg_cur = ReferenceLatent.execute(neg_cur, {"samples": r_latent})[0]

                prepared_items.append((orig_w, orig_h, tw, th, cur_steps, len(refs), pos_cur, neg_cur))

        if owns_vae:
            del cur_vae
            evict_comfy_models()
        else:
            self._offload_vae_to_cpu(cur_vae)

        # Stage 4C: Load FLUX.3 Klein DiT (INT8 or GGUF Q4_K)
        unet = self._load_dit_model()
        sampled_latents: List[Optional[Tuple[int, int, torch.Tensor]]] = [None] * len(prepared_items)
        sampler = comfy.samplers.sampler_object("euler")
        processed = [False] * len(prepared_items)

        def _sample_single(idx: int) -> None:
            orig_w, orig_h, tw, th, cur_steps, _, pos_cur, neg_cur = prepared_items[idx]
            cur_seed = seeds[idx] if seeds and idx < len(seeds) else (self.seed + idx)
            empty_latent = torch.zeros(
                [1, 128, th // 16, tw // 16], device=mm.intermediate_device()
            )
            sigmas = Flux2Scheduler.execute(cur_steps, tw, th)[0]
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
            sampled_latents[idx] = (orig_w, orig_h, out_denoised["samples"].detach().cpu())
            processed[idx] = True
            prepared_items[idx] = None  # type: ignore[call-overload]
            del pos_cur, neg_cur, guider, empty_latent, sigmas, noise_obj, out_denoised

        try:
            with torch.inference_mode():
                for idx in range(len(prepared_items)):
                    if processed[idx]:
                        continue
                    item_i = prepared_items[idx]
                    orig_w_i, orig_h_i, tw_i, th_i, st_i, nrefs_i, pos_i, neg_i = item_i

                    # Attempt true B=2 batching for identical-size small panels with <= 1 ref
                    pair_idx = -1
                    if self.enable_small_batching and tw_i * th_i <= 512 * 560 and nrefs_i <= 1:
                        for j in range(idx + 1, len(prepared_items)):
                            if processed[j]:
                                continue
                            it_j = prepared_items[j]
                            if it_j[2] == tw_i and it_j[3] == th_i and it_j[4] == st_i and it_j[5] == nrefs_i:
                                pair_idx = j
                                break

                    if pair_idx >= 0:
                        it_j = prepared_items[pair_idx]
                        m_pos = _merge_cond_pair(pos_i, it_j[6])
                        m_neg = _merge_cond_pair(neg_i, it_j[7])
                        if m_pos is not None and m_neg is not None:
                            try:
                                cur_seed = seeds[idx] if seeds and idx < len(seeds) else (self.seed + idx)
                                empty_lat2 = torch.zeros(
                                    [2, 128, th_i // 16, tw_i // 16], device=mm.intermediate_device()
                                )
                                sigmas2 = Flux2Scheduler.execute(st_i, tw_i, th_i)[0]
                                guider2 = comfy.samplers.CFGGuider(unet)
                                guider2.set_conds(m_pos, m_neg)
                                guider2.set_cfg(self.cfg)
                                noise2 = Noise_RandomNoise(cur_seed)
                                _, out2 = SamplerCustomAdvanced.execute(
                                    noise=noise2,
                                    guider=guider2,
                                    sampler=sampler,
                                    sigmas=sigmas2,
                                    latent_image={"samples": empty_lat2},
                                )
                                lat2 = out2["samples"].detach().cpu()
                                sampled_latents[idx] = (orig_w_i, orig_h_i, lat2[0:1])
                                sampled_latents[pair_idx] = (it_j[0], it_j[1], lat2[1:2])
                                processed[idx] = True
                                processed[pair_idx] = True
                                prepared_items[idx] = None  # type: ignore[call-overload]
                                prepared_items[pair_idx] = None  # type: ignore[call-overload]
                                del m_pos, m_neg, guider2, empty_lat2, sigmas2, noise2, out2, lat2
                                continue
                            except RuntimeError:
                                mm.soft_empty_cache()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                    _sample_single(idx)
        finally:
            del prepared_items, unet
            evict_comfy_models()

        # Decode sampled latents with FLUX.2 VAE
        dec_vae = self._load_flux2_vae() if owns_vae else vae
        outputs: List[np.ndarray] = []
        try:
            with torch.inference_mode():
                for entry in sampled_latents:
                    assert entry is not None
                    orig_w, orig_h, lat_samples = entry
                    if self.enable_vae_tiling and hasattr(dec_vae, "decode_tiled"):
                        decoded = dec_vae.decode_tiled(lat_samples)
                    else:
                        decoded = dec_vae.decode(lat_samples)
                    img_np = np.clip(decoded[0].detach().cpu().numpy() * 255.0, 0, 255).round().astype(np.uint8)
                    pil_out = Image.fromarray(img_np).resize((orig_w, orig_h), Image.Resampling.LANCZOS)
                    outputs.append(np.asarray(pil_out, dtype=np.uint8))
        finally:
            if owns_vae:
                del dec_vae
                evict_comfy_models()
            else:
                self._offload_vae_to_cpu(dec_vae)

        return outputs


def build_8gb_colorizer_pipeline(
    model_dir: Path | str | None = None,
    steps: int = 12,
    cfg: float = 1.0,
    quant_mode: QuantMode = "hybrid",
    ref_max_side: int = 320,
    enable_small_batching: bool = True,
) -> Flux3KleinColorizer:
    """Initialize 8GB VRAM-safe FLUX.3 Image Klein + Qwen3-VL-4B + FLUX.2 VAE colorizer."""
    return Flux3KleinColorizer(
        model_dir=model_dir,
        steps=steps,
        cfg=cfg,
        enable_model_cpu_offload=True,
        enable_vae_tiling=True,
        quant_mode=quant_mode,
        ref_max_side=ref_max_side,
        enable_small_batching=enable_small_batching,
    )


def _worker_main() -> None:
    import argparse
    import torch  # type: ignore

    parser = argparse.ArgumentParser(description="Isolated Stage 4A prompt encoder worker.")
    parser.add_argument("--encode-json", type=Path, required=True)
    parser.add_argument("--out-pt", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument(
        "--quant-mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "gguf", "int8", "auto"],
    )
    args = parser.parse_args()

    unique_prompts: List[str] = json.loads(args.encode_json.read_text(encoding="utf-8"))
    colorizer = Flux3KleinColorizer(model_dir=args.model_dir, quant_mode=args.quant_mode)  # type: ignore[arg-type]
    pairs = colorizer._encode_prompts_stage4a(unique_prompts)
    unique_pos = [pos for pos, _ in pairs]
    base_neg = pairs[0][1] if pairs else None
    torch.save({"unique_pos": unique_pos, "base_neg": base_neg}, args.out_pt)


if __name__ == "__main__":
    _worker_main()
