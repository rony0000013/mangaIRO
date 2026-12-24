"""Canonical model path registry and environment guardrails for D:\\models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict


def get_models_root() -> Path:
    """Return the root model directory, defaulting to D:\\models."""
    return Path(os.environ.get("MANGAIRO_MODELS_DIR", "D:/models"))


def configure_model_environment(models_dir: Path | str | None = None) -> Path:
    """Force all model caches and runtimes onto D:\\models instead of C:\\."""
    root = Path(models_dir) if models_dir is not None else get_models_root()
    os.environ["MANGAIRO_MODELS_DIR"] = str(root)
    os.environ.setdefault("HF_HOME", str(root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(root / "torch"))
    os.environ.setdefault("INSIGHTFACE_HOME", str(root / "mangairo" / "insightface"))
    return root


@dataclass(frozen=True)
class ModelPaths:
    """Resolved filesystem paths for all MangaIRO-Studio Phase I & Phase II models."""

    models_root: Path
    magiv3_dir: Path
    comic_text_detector_dir: Path
    toonout_checkpoint: Path
    dinov3_onnx_path: Path
    insightface_buffalo_s_dir: Path
    flux3_klein_int8_path: Path
    flux3_klein_gguf_path: Path
    qwen3_vl_4b_int8_path: Path
    qwen3_vl_4b_gguf_path: Path
    flux2_vae_path: Path
    toonout_onnx_path: Path | None = None
    ctd_onnx_path: Path | None = None
    anime_face_onnx_path: Path | None = None


def resolve_model_paths(models_dir: Path | str | None = None) -> ModelPaths:
    """Build resolved `ModelPaths` rooted at `D:\\models` (or override)."""
    root = configure_model_environment(models_dir)
    mangairo_dir = root / "mangairo"
    flux_dir = mangairo_dir / "flux3-klein"
    return ModelPaths(
        models_root=root,
        magiv3_dir=mangairo_dir / "magiv3",
        comic_text_detector_dir=mangairo_dir / "comic-text-detector",
        toonout_checkpoint=mangairo_dir / "toonout" / "birefnet_finetuned_toonout.pth",
        dinov3_onnx_path=mangairo_dir / "dinov3-vits16-onnx" / "onnx" / "model.onnx",
        insightface_buffalo_s_dir=mangairo_dir / "insightface" / "buffalo_s",
        flux3_klein_int8_path=flux_dir / "flux3-image-klein-int8-convrot.safetensors",
        flux3_klein_gguf_path=flux_dir / "FLUX-3-Image-Klein-AD-Q4_K.gguf",
        qwen3_vl_4b_int8_path=flux_dir / "qwen3vl_4b_int8_convrot.safetensors",
        qwen3_vl_4b_gguf_path=flux_dir / "Qwen3-VL-4B-Instruct-AD-Q4_K.gguf",
        flux2_vae_path=flux_dir / "flux2-vae.safetensors",
        toonout_onnx_path=mangairo_dir / "toonout" / "birefnet-toonout-fp16.onnx",
        ctd_onnx_path=mangairo_dir / "comic-text-detector" / "comictextdetector.onnx",
        anime_face_onnx_path=mangairo_dir / "anime-face" / "face_detect_v1.4_s.onnx",
    )


def verify_models_available(models_dir: Path | str | None = None) -> Dict[str, Dict[str, object]]:
    """Verify presence and size (MB) of every required model checkpoint under `D:\\models`."""
    paths = resolve_model_paths(models_dir)
    checks = {
        "magi_v3": paths.magiv3_dir / "model.safetensors",
        "comic_text_detector_unet": paths.comic_text_detector_dir / "unet.safetensors",
        "comic_text_detector_dbnet": paths.comic_text_detector_dir / "dbnet.safetensors",
        "comic_text_detector_yolo": paths.comic_text_detector_dir / "yolo-v5.safetensors",
        "toonout_birefnet": paths.toonout_checkpoint,
        "dinov3_vits16_onnx": paths.dinov3_onnx_path,
        "insightface_det_500m": paths.insightface_buffalo_s_dir / "det_500m.onnx",
        "insightface_w600k_mbf": paths.insightface_buffalo_s_dir / "w600k_mbf.onnx",
        "flux3_klein_int8": paths.flux3_klein_int8_path,
        "flux3_klein_gguf": paths.flux3_klein_gguf_path,
        "qwen3_vl_4b_int8": paths.qwen3_vl_4b_int8_path,
        "qwen3_vl_4b_gguf": paths.qwen3_vl_4b_gguf_path,
        "flux2_vae": paths.flux2_vae_path,
    }
    report: Dict[str, Dict[str, object]] = {}
    for name, file_path in checks.items():
        exists = file_path.exists() and file_path.is_file()
        size_mb = round(file_path.stat().st_size / (1024.0 * 1024.0), 2) if exists else 0.0
        report[name] = {
            "path": str(file_path),
            "exists": exists,
            "size_mb": size_mb,
        }
    return report
