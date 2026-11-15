# MangaIRO-Studio

**End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline**

`MangaIRO-Studio` upgrades single-panel GAN colorizers into a 6-stage **PDF/CBZ-to-PDF** production studio designed for **8GB VRAM consumer GPUs** (RTX 4060 Laptop GPU 8GB, CUDA 13.x, 32GB system RAM) with a scale-up path to 24GB+ workstations:

1. **Stage 1 (`stage1_ingest.py`) — High-DPI Ingestion, Double-Page Spread Stitching & Descreening:** Extracts 300–600 DPI pages from `.cbz`/`.pdf`, detects & stitches split right-to-left double-page spreads $[P_{2k+1} \parallel P_{2k}]$ via inner-margin gutter continuity ($<8\%$ white pixels, $\rho > 0.65$), and suppresses periodic halftone screentone dots via 2D FFT spectral notch filtering (`descreen_halftone_fft`) and `ScreenVAE` (lightweight VAE, ~50M params, <0.5GB VRAM in ONNX FP16).
2. **Stage 2 (`stage2_masks.py`) — Multi-Modal Segmentation & Binary Mask Algebra:** Topological R2L reading-order panel DAGs (`Magi v3` unified VLM, Q4 GGUF ~1.7GB / INT8 ~2GB), pixel-exact flood-filled speech-bubble masks (`comic-text-detector` YOLOv5+UNet+DBNet, safetensors ~0.4GB), character masks (`BiRefNet + ToonOut` anime fine-tune, ONNX FP16 ~0.9GB, 99.5% pixel accuracy), and exact panel background mask algebra $M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus (M_{\text{bubble}} \cup \bigcup M_{\text{char}}^{(k)})$.
3. **Stage 3 (`stage3_reid.py`) — Cross-Page Character Clustering & Qdrant Palette Lookup:** Weighted multi-vector cosine similarity ($0.55\text{ Magi} + 0.30\text{ DINOv3} + 0.15\text{ Face}$) with Chibi/SD speaker-graph fallback (`0.52` threshold, face bypass), EMA cluster centroid updates ($\alpha = 0.1$), crop quality heuristic $Q(c_k)$, and *kantō-karā* official color page harvesting.
4. **Stage 4 (`stage4_colorize.py`) — Single-Backbone FLUX.3 Klein Colorization & Scene Continuity:** One model for all panels — **FLUX.3 Image Klein** (BFL, Oct 2026, 5.6B params, FLUX Kommunity License) in INT8 (5.56 GiB / 5.83 GB) or GGUF Q4_K (3.48 GiB / 3.65 GB in `D:\models\mangairo\flux3-klein`). Native multi-reference editing (up to 10 refs), 16-step official distilled schedule (`--steps 6` fast default), Qwen3-VL-4B text encoder (4.63 GiB INT8 / 2.37 GiB Q4_K GGUF), FLUX.2 VAE (321 MiB). Resolution-bucketed panel batching, Reinhard CIE $L^*a^*b^*$ scene illuminant transfer ($\lambda = 0.35$). MangaNinja / DACoN / MangaDiT / SDXL / FLUX.1 all removed — see spec §1 for rationale.
5. **Stage 5 (`stage5_composite.py`) — CIE $L^*a^*b^*$ Luminance Line-Art Fusion & 0.0% Bleed Bubble Compositing:** Modulates luminance via $L_{\text{final}} = L_{\text{color}} \cdot (I_{\text{line}}/255)^{1.15}$ and performs hard binary restoration of speech bubbles and gutters ($I_{\text{final}} = M_{\text{preserve}} \cdot I_{\text{orig}} + (1 - M_{\text{preserve}}) \cdot I_{\text{fused}}$), guaranteeing **$\bar{C}_{ab} = 0.00$ chroma bleed** inside speech balloons.
6. **Stage 6 (`stage6_pdf.py`) — Lossless Print-Ready PDF Reconstruction:** Embeds lossless PNG streams at 300 DPI via `img2pdf` and injects `/ViewerPreferences {"/Direction": "/R2L"}`, `/PageLayout "/TwoPageRight"`, and chapter `/Outlines` bookmarks via `pikepdf`.

---

## Hardware Profile (measured 2026-11-13)

| Component | Measured |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 4060 Laptop, **8,188 MiB** total |
| Driver / CUDA | 621.14 / CUDA 13.5 (Toolkit 13.3) |
| Free VRAM (desktop idle) | **~4.5 GB** — close WhatsApp/Zed/IDE before Phase II |
| System RAM | 32 GB (33.6 GB total) |
| D: free | 77 GB (HF_HOME=D:\models\huggingface, TORCH_HOME=D:\models\torch) |
| ComfyUI | `D:\ComfyUI` — models/ empty, ready to populate |

**Key constraint:** FLUX.3 Klein INT8 (5.83 GB) + Qwen3-VL-4B INT8 (4.86 GB) = 10.7 GB weights alone. On 8 GB you **must** use sequential unloading (encoder → DiT) or GGUF Q4_K (3.65 + 2.49 = 6.14 GB) with CPU offload. See DESIGN_SPEC §2 for the exact staging plan.

## Quickstart (with `uv`)

```bash
# Run the test suite
uv run pytest

# Run the end-to-end 6-stage synthetic manga chapter demo
uv run python -m mangairo_studio.cli --demo

# ComfyUI FLUX.3 Klein setup (INT8, 8GB-safe)
# 1. Download from gated repo black-forest-labs/flux-3-image-klein-comfy (accept license)
# 2. diffusion_models/flux3-image-klein-int8-convrot.safetensors (5.83 GB)
# 3. text_encoders/qwen3vl_4b_int8_convrot.safetensors (4.86 GB) -> load, encode, offload to CPU before DiT steps
# 4. vae/flux2-vae.safetensors (321 MiB)
# OR use the GGUF checkpoint: D:\models\mangairo\flux3-klein\FLUX-3-Image-Klein-AD-Q4_K.gguf
```

## Model Store

All models live in `D:\models\mangairo` (never C:). Already verified on disk:
- `D:\models\mangairo\flux3-klein\FLUX-3-Image-Klein-AD-Q4_K.gguf` (3.48 GiB)
- `D:\models\mangairo\flux3-klein\flux3-image-klein-int8-convrot.safetensors` (5.56 GiB)
- `D:\models\mangairo\flux3-klein\Qwen3-VL-4B-Instruct-AD-Q4_K.gguf` (2.37 GiB)
- `D:\models\mangairo\flux3-klein\qwen3vl_4b_int8_convrot.safetensors` (4.63 GiB)
- `D:\models\mangairo\flux3-klein\flux2-vae.safetensors` (321 MiB)
- `D:\models\mangairo\magiv3\model.safetensors` (1.59 GiB FP16)
- `D:\models\mangairo\toonout\birefnet_finetuned_toonout.pth` (844 MiB)
- `D:\models\mangairo\comic-text-detector\{unet,dbnet,yolo-v5}.safetensors` (76 MiB total)
- `D:\models\mangairo\dinov3-vits16-onnx\onnx\model.onnx` + `model.onnx_data` (82.5 MiB)
- `D:\models\mangairo\insightface\buffalo_s\` (`det_500m.onnx`, `w600k_mbf.onnx`)

```bash
hf download black-forest-labs/flux-3-image-klein-comfy \
  diffusion_models/flux3-image-klein-int8-convrot.safetensors \
  text_encoders/qwen3vl_4b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir "D:/ComfyUI/ComfyUI/ComfyUI/ComfyUI/models"
```

## Documentation

* [`07_MangaIRO_Studio_Specification.md`](./07_MangaIRO_Studio_Specification.md) — Full architectural specification, literature references, failure modes, and benchmarks.
* [`DESIGN_SPEC.md`](./DESIGN_SPEC.md) — Mathematical invariants, VRAM staging plan, and `TODO(agent)` continuation matrix.
