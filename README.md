# MangaIRO-Studio

**End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline**

`MangaIRO-Studio` upgrades single-panel GAN colorizers into a 6-stage **PDF/CBZ-to-PDF** production studio designed for **8GB VRAM consumer GPUs** (RTX 4060 Laptop GPU 8GB, CUDA 13.x, 32GB system RAM) with a scale-up path to 24GB+ workstations:

1. **Stage 1 (`stage1_ingest.py`) — High-DPI Ingestion, Double-Page Spread Stitching & Parallel Descreening:** Bounded 2-page lookahead canvas iterator (`iter_chapter_canvases`) detects & stitches split right-to-left double-page spreads $[P_{2k+1} \parallel P_{2k}]$ via inner-margin gutter continuity ($<8\%$ white pixels, $\rho > 0.65$), preserves untouched raw grayscale pages (`raw_*.png`) for Stage 5 bubble restoration, detects *kantō-karā* official color pages (first 5 canvases), and runs parallel 2D FFT spectral notch filtering (`descreen_page_image`).
2. **Stage 2 (`stage2_masks.py`) — Split Phase I-A / I-B Segmentation & ROI Bubble Algebra:** Phase I-A runs `Magi v3` (`batch_sz=2`, `max_new_tokens=1024`, mid-gray square letterboxing, native 256-d embedding reuse, single-panel fallback) and fully unloads before Phase I-B. Phase I-B runs `comic-text-detector` (`ctd_onnx` → `ctd_pytorch` → ROI-bounded closed-contour flood fill that rejects boundary leaks, 1px edge dilation, 2px glyph halo, dark-bg white SFX strokes), `BiRefNet + ToonOut` batched matting (`toonout_onnx` → `toonout_birefnet_pth` → GrabCut fallback, `+10%` context padding), and exact background mask algebra $M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus (M_{\text{bubble}} \cup \bigcup M_{\text{char}}^{(k)})$.
3. **Stage 3 (`stage3_reid.py`) — Global ABTT Volume Clustering & Dual-View Re-ID:** Replaces greedy online matching with volume-wide **ABTT mean-centered constrained agglomerative clustering** (`cluster_volume_observations`) using dual-view `DINOv3 ViT-S/16` (head upper-45% + masked body), `Magi v3` 256-d descriptors, and 5-point aligned `SCRFD + MobileFaceNet` embeddings (hard cannot-link for same panel / distinct Magi local labels, complete-linkage floor `0.22`), optional `AnimeFaceDetectorONNX` frontal-face quality boost, balanced `compute_anchor_quality_score`, *kantō-karā* color harvesting, and optional local-disk `qdrant-client` HNSW persistence.
4. **Stage 4 (`stage4_colorize.py`) — FLUX.3 Klein Hybrid GGUF/INT8 Colorization & Scene Continuity:** Single backbone — **FLUX.3 Image Klein** (BFL, Oct 2026, 5.6B, FLUX Kommunity License). Supports `--quant-mode hybrid` (default: `Qwen3-VL-4B Q4_K` GGUF + `Klein INT8`), `gguf` (both Q4_K via `city96/ComfyUI-GGUF`), `int8`, and `auto`. Reuses a single CPU-offloaded FLUX.2 VAE per batch, enables `B=2` small-panel batching with OOM fallback, area-budget aspect-preserving snapping, sliding-window scene cutback grouping (`lookback_window=8`), masked neutral-gray Pass 2 visual refs with framing gate, native `<ref_image_k>` + `<obj_k>` 0–1000 JSON layout prompts (affirmative-only, zero `"white"` priming), adaptive `steps=12` default (+4 on Pass 1 anchors, +2 on splashes), and selective white-void retry (`ratio > 0.42`).
5. **Stage 5 (`stage5_composite.py`) — Smooth Non-Brightening Luminance Fusion & Raw Bubble Composite:** $C^1$ smoothstep luminance modulation strictly clamped $\le L_{\text{orig}}$ (no mid-tone brightening discontinuity), pure black ink desaturation, `detect_white_void_ratio`, overlap-safe panel compositing, parallel CPU execution, and untouched raw-scan bubble restoration guaranteeing **$\bar{C}_{ab} = 0.00$ chroma bleed**.
6. **Stage 6 (`stage6_pdf.py`) — Spread Split & Lossless R2L PDF/CBZ Reconstruction:** Splits stitched spreads back to match input page count, embeds lossless PNG streams at 300 DPI via `img2pdf`, and injects `/ViewerPreferences {"/Direction": "/R2L"}`, `/PageLayout "/TwoPageRight"`, and chapter `/Outlines` bookmarks via `pikepdf`.

---

## Late-2026 Model Stack Evaluation (8 GB RTX 4060 Laptop)

| Role | Current Model | Late-2026 Verdict | Notes / Alternative |
| :--- | :--- | :--- | :--- |
| Colorizer DiT | **FLUX.3 Image Klein** (5.6B, Oct 2026) | **Best speed / 8 GB fit** | Native `<ref_image_0..9>`, native `<obj_k>` layout JSON, 16-step distilled schedule (default `12`). Alternatives: `Qwen-Image-2.1` (7B, higher editing fidelity but much slower under 8 GB CPU offload), `FLUX.2 [klein] 9B + manga-colorization LoRA` (tighter on 8 GB), `MangaNinja` (SD1.5 single-ref point control only). |
| Text Encoder | **Qwen3-VL-4B-Instruct** (Q4_K GGUF / INT8) | **Keep (use Q4_K GGUF)** | `2.37 GiB` Q4_K eliminates the 31 GB RAM spike seen with INT8 (`4.63 GiB`) during isolated Stage 4A encoding. |
| VAE | **FLUX.2 VAE** (`321 MiB`) | **Keep** | Single persistent VAE instance CPU-offloaded during DiT steps. |
| Layout / Detection | **Magi v3** (`1.59 GiB` FP16) | **SOTA unified detector** | Beats Magi v1/v2 & Florence-2 on PopManga/Manga109 detection & clustering. Always run in isolated Phase I-A (`batch_sz=2`). |
| Text / Balloon | **comic-text-detector** (`76 MiB`) | **Keep** | Standard lightweight YOLOv5+UNet+DBNet balloon detector. |
| Character Matting | **BiRefNet + ToonOut** | **SOTA anime matting** | 99.5% vs 95.3% pixel accuracy. Prefer pre-exported ONNX (`sprited/birefnet-toonout-onnx`, `birefnet-toonout-fp16.onnx`) to skip PyTorch `deform_conv2d` export. |
| Body/Head/Scene Re-ID | **DINOv3 ViT-S/16 ONNX** (`82.5 MiB`) | **Keep** | Fast CPU descriptor; ABTT mean-centering + dual head/body views fix B&W manga cluster collapse. |
| Face Re-ID | **InsightFace `buffalo_s`** (SCRFD + MobileFaceNet) | **Partial fit (human-trained)** | Real 5-point alignment now wired, but weak on stylized B&W manga faces. Optional drop-in slot wired for DeepGHS YOLOv8 anime face detector (`face_detect_v1.4_s.onnx`). |

---

## Hardware Profile (measured 2026-11-13)

| Component | Measured |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 4060 Laptop, **8,188 MiB** total |
| Driver / CUDA | 621.14 / CUDA 13.5 (Toolkit 13.3) |
| Free VRAM (desktop idle) | **~4.5 GB** — close WhatsApp/Zed/IDE before Phase II |
| System RAM | 32 GB (33.6 GB total) |
| D: free | 77 GB (`HF_HOME=D:\models\huggingface`, `TORCH_HOME=D:\models\torch`) |
| ComfyUI | `D:\ComfyUI` — install `city96/ComfyUI-GGUF` for `--quant-mode hybrid` / `gguf` |

**Verification status:** All Tiers 1–3 pipeline upgrades are verified offline via `uv run pytest` (CPU-only, zero GPU). End-to-end visual quality ($\Delta E_{2000}$, white-void retry rate) and throughput (`pages/min`, peak VRAM/RAM) still require local RTX 4060 benchmarking once checkpoints are mounted.

## Quickstart (with `uv`)

```bash
# Run the test suite (offline, no GPU required)
uv run pytest

# Run the end-to-end 6-stage synthetic manga chapter demo
uv run python -m mangairo_studio.cli --demo

# Run a real chapter with hybrid GGUF encoder + Klein INT8 (default, 12 steps)
uv run python -m mangairo_studio.cli \
  --input "D:\Manga\chapter.cbz" \
  --output-dir "output/chapter_v4" \
  --quant-mode hybrid --steps 12 --chunk-size 20

# Launch the interactive Studio Web UI (includes quantMode selector + live progress bar)
uv run python -m mangairo_studio.cli --ui --port 8765

# Optional setup for GGUF loading & fast ToonOut ONNX matting:
# 1. Clone https://github.com/city96/ComfyUI-GGUF into D:\ComfyUI\custom_nodes\ComfyUI-GGUF
# 2. Download sprited/birefnet-toonout-onnx (birefnet-toonout-fp16.onnx)
#    into D:\models\mangairo\toonout\birefnet-toonout-fp16.onnx
# 3. Optional anime face detector: face_detect_v1.4_s.onnx
#    into D:\models\mangairo\anime-face\face_detect_v1.4_s.onnx
```

## Model Store

All models live in `D:\models\mangairo` (never C:):
- `D:\models\mangairo\flux3-klein\FLUX-3-Image-Klein-AD-Q4_K.gguf` (3.48 GiB)
- `D:\models\mangairo\flux3-klein\flux3-image-klein-int8-convrot.safetensors` (5.56 GiB)
- `D:\models\mangairo\flux3-klein\Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` (2.37 GiB)
- `D:\models\mangairo\flux3-klein\qwen3vl_4b_int8_convrot.safetensors` (4.63 GiB)
- `D:\models\mangairo\flux3-klein\flux2-vae.safetensors` (321 MiB)
- `D:\models\mangairo\magiv3\model.safetensors` (1.59 GiB FP16)
- `D:\models\mangairo\toonout\birefnet-toonout-fp16.onnx` (optional, preferred) / `birefnet_finetuned_toonout.pth` (844 MiB)
- `D:\models\mangairo\comic-text-detector\comictextdetector.onnx` (optional) / `{unet,dbnet,yolo-v5}.safetensors` (76 MiB total)
- `D:\models\mangairo\dinov3-vits16-onnx\onnx\model.onnx` + `model.onnx_data` (82.5 MiB)
- `D:\models\mangairo\insightface\buffalo_s\` (`det_500m.onnx`, `w600k_mbf.onnx`)
- `D:\models\mangairo\anime-face\face_detect_v1.4_s.onnx` (optional DeepGHS anime face detector)

```bash
hf download black-forest-labs/flux-3-image-klein-comfy \
  diffusion_models/flux3-image-klein-int8-convrot.safetensors \
  text_encoders/qwen3vl_4b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir "D:/ComfyUI/ComfyUI/ComfyUI/ComfyUI/models"
```

## Documentation

* [`07_MangaIRO_Studio_Specification.md`](./07_MangaIRO_Studio_Specification.md) — Full architectural specification, literature references, failure modes, and benchmarks.
* [`DESIGN_SPEC.md`](./DESIGN_SPEC.md) — Mathematical invariants, VRAM staging plan, and late-2026 implementation status.
