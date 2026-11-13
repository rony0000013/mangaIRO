# MangaIRO-Studio — Architectural & Mathematical Design Specification (`DESIGN_SPEC.md`)

> **Target System:** End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline  
> **Primary Specification Reference:** [`07_MangaIRO_Studio_Specification.md`](./07_MangaIRO_Studio_Specification.md)  
> **Hardware Constraint:** Local execution on **8GB VRAM consumer GPU** (NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, driver 621.14, CUDA 13.5; 32GB system RAM; measured free VRAM ~4.5GB at desktop idle 2026-11-13) with scale-up path to 24GB+ workstations.  
> **Package & Environment Manager:** `uv` (`pyproject.toml`)  
> **Backbone:** Single model for all panels — **FLUX.3 Image Klein** (BFL, Oct 2026, 5.6B, FLUX Kommunity License) in INT8 (5.83GB) or GGUF Q4_K (3.65GB, already in `D:\models\diffusion`). MangaNinja / DACoN / MangaDiT / SDXL / FLUX.1 / FLUX.2 klein removed (see spec §1).

---

## 1. Complete 6-Stage PDF/CBZ-to-PDF Architecture

```
[Input PDF / CBZ Volume]
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: High-DPI Ingestion, Double-Page Spread Stitching & Descreening │
│  • Module: src/mangairo_studio/stage1_ingest.py                         │
│  • CBZ native stream extraction / pikepdf raw raster / pypdfium2 300-600│
│  • Aspect-ratio AR ∈ [0.64,0.75] vs [1.28,1.50] + gutter continuity     │
│    (white ratio < 8%, gradient correlation ρ > 0.65) → [P_{2k+1} ∥ P_2k]│
│  • 2D FFT Spectral Peak-Suppression (CPU) + ScreenVAE ONNX (if needed)   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Multi-Modal Manga Segmentation & Binary Mask Algebra           │
│  • Module: src/mangairo_studio/stage2_masks.py                          │
│  • Magi v3 (Q4 GGUF ~1.7GB) → R2L Panel DAG, Character & Text BBoxes     │
│  • comic-text-detector (UNet+DBNet ~0.4GB) → Flood-fill Bubble Mask     │
│    M_bubble + 3px SFX dilation + 4px SFX white outline halo M_halo      │
│  • BiRefNet + ToonOut (ONNX FP16 ~0.9GB) → M_char^(k) \ M_bubble         │
│  • Panel Background Mask: M_bg^(m) = M_panel^(m) \ (M_bubble ∪ ⋃ M_char)│
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Multi-Vector Character Re-ID & Qdrant Palette Memory           │
│  • Module: src/mangairo_studio/stage3_reid.py                           │
│  • Multi-Vector Embedding: v_magi (256d), v_dino (768d), v_face (512d)  │
│  • Weighted Cosine Fusion Score: 0.55*Magi + 0.30*DINOv3 + 0.15*Face    │
│  • Chibi / SD Fallback: speaker-graph/scene match → threshold 0.52,     │
│    bypass face-ID (I_face = 0)                                          │
│  • EMA Centroid Update (α = 0.1 for S >= 0.85) & Crop Heuristic Q(c_k)  │
│  • Zero-Shot Harvesting: Kantō-karā (S_bar > 0.18) or FLUX.3 sheet      │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: Single-Backbone FLUX.3 Klein Colorization & Scene Continuity   │
│  • Module: src/mangairo_studio/stage4_colorize.py                       │
│  • Two-Phase 8GB VRAM Staging (Phase I ~3.9GB → Phase II ~7.0-7.1GB)    │
│  • Buckets: S 512x512 B=2, M 512x768 B=1, L 1024x1024 B=1 + tiling      │
│  • FLUX.3 Klein INT8 (5.83GB) or GGUF Q4_K (3.65GB) + Qwen3-VL-4B      │
│  • Multi-ref: ref_image_0..N = character sheets; 16-step distilled      │
│  • Scene Continuity: anchor-ref + Reinhard CIE L*a*b* transfer (λ=0.35) │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 5: CIE L*a*b* Luminance Line-Art Fusion & 0.0% Bleed Compositing  │
│  • Module: src/mangairo_studio/stage5_composite.py                      │
│  • Lanczos-4 Upscale → CIE L*a*b* conversion                            │
│  • Luminance Modulation: L_final = L_color * (I_line / 255)^1.15        │
│  • Hard Binary Speech-Bubble & Gutter Restoration:                      │
│    I_final = M_preserve * I_orig + (1 - M_preserve) * I_fused           │
│  • Guarantees C_ab = 0.00 chroma bleed inside speech bubbles            │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 6: Lossless img2pdf Stream Wrapping & pikepdf R2L Reconstruction  │
│  • Module: src/mangairo_studio/stage6_pdf.py                            │
│  • img2pdf lossless 300-600 DPI fixed-layout container generation       │
│  • pikepdf /ViewerPreferences {\"/Direction\": \"/R2L\"} & /TwoPageRight    │
│  • Hierarchical /Outlines chapter/spread bookmarks + WeasyPrint cast    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Two-Phase Sequential VRAM Staging for 8GB RTX 4060 Laptop

**Measured baseline (2026-11-13):** 3.6GB VRAM already consumed by desktop (WhatsApp, Zed, explorer) → ~4.5GB free at idle. Close desktop apps before Phase II. Peak budget assumes ~7.0GB available with desktop closed.

### 2.1 VRAM Budget Table — Every Model (Quantized, Inference Only)

| Model | Quant | Weights | Peak VRAM (1024×1024) | Fits alone on 8GB? | Parallel with | Must be staged after |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Magi v3 | Q4 GGUF | 1.7 GB | ~2.5 GB | Yes | All Phase I | — |
| comic-text-detector | safetensors FP16 | 0.4 GB | ~0.8 GB | Yes | All Phase I | — |
| BiRefNet+ToonOut | ONNX FP16 | 0.9 GB | ~1.5 GB | Yes | All Phase I | — |
| DINOv3 ViT-S/16 | ONNX FP16 | 0.08 GB | ~0.3 GB | Yes | All Phase I | — |
| InsightFace cheetah_s | ONNX | 0.16 GB | ~0.4 GB | Yes | All Phase I | — |
| ScreenVAE | ONNX FP16 | <0.5 GB | ~0.7 GB | Yes | All Phase I (or CPU) | — |
| Qwen3-VL-4B encoder | INT8 | 4.86 GB | ~5.5 GB | Yes, alone | **Nothing in Phase II** | Evict before DiT loads |
| FLUX.3 Klein DiT | INT8 | 5.83 GB | ~7.0 GB | Yes, alone | VAE only | After encoder evicted |
| FLUX.3 Klein DiT | GGUF Q4_K | 3.65 GB | ~5.0 GB | Yes, with encoder | Qwen3-VL-4B Q4_K (2.49 GB) | — |
| FLUX.2 VAE | FP16 | 0.34 GB | ~0.6 GB tiled | Yes | DiT (both builds) | — |
| Qwen3.5-9B Prompt UPS | w4a8 | 6.7 GB | ~7.5 GB | Alone | **Nothing** | **Don't use on 8GB** |

**Phase I total:** ~3.9GB (all perception models) → fits in 4.5GB free at desktop idle. For safety, load Magi v3 first, run a batch, then add CTD + ToonOut. DINOv3 + cheetah_s are negligible.

**Phase II totals:**
- **INT8 path:** 5.83 (DiT) + 0.34 (VAE) + ~0.8 (activations) = **~7.0GB** — fits only if encoder fully offloaded to CPU and desktop apps closed. Prompt upsampler must not be loaded.
- **GGUF Q4_K path (preferred):** 3.65 (DiT) + 2.49 (encoder) + 0.34 (VAE) + ~0.6 (activations) = **~7.1GB** — fits with encoder resident, no per-panel swap. **Preferred on this card for simplicity.**
- **Throughput:** ~12–15s/panel at 1024² on 4060 Laptop → **~1.0–1.5 pages/min** (5 panels/page). Old SDXL-based "3.5–5.2 pages/min" claim retracted.

### 2.2 Staging Plan

```
Phase I (Perception & Indexing) ── sequential unload ── Phase II (Colorization)
  Magi v3 (Q4)              ┐
  comic-text-detector       ├─ run together (~3.9GB) ──┐
  ToonOut / BiRefNet        ┘                          │  del + gc + empty_cache()
  DINOv3 + cheetah_s        ┘                          ▼
                                           FLUX.3 Klein INT8 (5.83) ──► single model run
                                           or GGUF Q4_K (3.65+2.49)
                                           VAE tiled throughout
```

1. **Phase I:** Load Magi v3 → CTD → ToonOut → DINOv3 → cheetah_s. Process all pages. Write RLE masks + Qdrant vectors to disk. `del; gc.collect(); torch.cuda.empty_cache()`. Verify VRAM → ~0.
2. **Phase II (INT8):** Load Qwen3-VL-4B INT8 → encode all prompts/refs (batch by bucket) → offload encoder to CPU → load FLUX.3 Klein INT8 DiT → denoise buckets (S B=2, M B=1, L B=1) → VAE tile-decode.
   **Phase II (GGUF Q4_K, preferred):** Load DiT + encoder together (6.14GB resident) → encode + denoise without swapping.
3. **Always:** `pipe.vae.enable_tiling(); pipe.vae.enable_slicing()`. Close WhatsApp/Zed/browser before Phase II. Keep D: free ≥ 20GB for Qdrant + panel cache.

```python
# Phase II — GGUF Q4_K build (preferred on 8GB: no encoder/DiT swap)
# ComfyUI: UnetLoaderGGUF(FLUX-3-Image-Klein-AD-Q4_K.gguf) + CLIPLoaderGGUF(Qwen3-VL-4B...)
# INT8 alternative (ComfyUI native):
#   diffusion_models/flux3-image-klein-int8-convrot.safetensors (5.83 GB)
#   text_encoders/qwen3vl_4b_int8_convrot.safetensors (4.86 GB) -> encode -> CPU offload
#   vae/flux2-vae.safetensors (336 MB)
```

---

## 3. Core Mathematical Invariants

### 3.1 Double-Page Spread Inner-Margin Continuity (Stage 1)
For consecutive single pages $(P_{2k}, P_{2k+1})$ in right-to-left (R2L) reading order, $P_{2k}$ sits on the **right** and $P_{2k+1}$ sits on the **left**. Consequently, the inner binding seam joins the **left border strip** of $P_{2k}$ ($S_R = P_{2k}[:, :w]$) and the **right border strip** of $P_{2k+1}$ ($S_L = P_{2k+1}[:, -w:]$) with strip width $w = 4\text{ px}$:
* **Aspect Ratio Check:** Single pages satisfy $\text{AR} = W/H \in [0.64, 0.75]$; stitched spreads satisfy $\text{AR} \in [1.28, 1.50]$.
* **White Gutter Fraction:**
  $$f_{\text{white}} = \frac{1}{2 H w} \sum_{y,x} \mathbb{I}\big([S_L \parallel S_R](y,x) \ge 240\big) < 0.08$$
* **Row-Mean Gradient / Intensity Pearson Correlation:**
  $$\rho(r_L, r_R) = \frac{\text{Cov}(r_L, r_R)}{\sigma_{r_L} \sigma_{r_R}} > 0.65$$
* **Stitching & Lossless Split:** Stitch horizontally as $I_{\text{spread}} = [P_{2k+1} \parallel P_{2k}]$ before Stage 2, and split at exact column $W_{2k+1}$ before Stage 6 PDF assembly.

### 3.2 Multi-Vector Character Re-ID Score & Chibi Fallback (Stage 3)
Given candidate crop $c_k$ with unit-normalized vectors $(v_{\text{magi}} \in \mathbb{R}^{256}, v_{\text{dino}} \in \mathbb{R}^{768}, v_{\text{face}} \in \mathbb{R}^{512})$ and cluster centroid $\text{Cluster}_j$:
$$S(c_k, \text{Cluster}_j) = 0.55 \cdot \cos(v_{\text{magi}}, \mu_{\text{magi}}^{(j)}) + 0.30 \cdot \cos(v_{\text{dino}}, \mu_{\text{dino}}^{(j)}) + 0.15 \cdot \mathbb{I}_{\text{face}} \cos(v_{\text{face}}, \mu_{\text{face}}^{(j)})$$
* **Standard Match Threshold:** $S \ge 0.78$ (High-confidence EMA update threshold: $S \ge 0.85$ with $\mu^{(j)} \leftarrow \text{norm}((1-\alpha)\mu^{(j)} + \alpha v)$, $\alpha = 0.10$).
* **Chibi / Super-Deformed (SD) Fallback:** When `speaker_graph_match=True` or `scene_outfit_match=True`, set $\mathbb{I}_{\text{face}} = 0$, re-normalize active weights ($0.55 / 0.85$ and $0.30 / 0.85$ or raw weighted sum against lowered threshold), and lower match threshold to $0.52$.

### 3.3 Character Crop Quality Heuristic for Zero-Shot Sheet Synthesis (Stage 3)
$$Q(c_k) = \text{Area}\big(M_{\text{char}}^{(k)}\big) \cdot \text{Sharpness}_{\text{Laplacian}}(c_k) \cdot \big(1 + 0.5 \cdot \mathbb{I}_{\text{frontal\_face}}\big)$$
where $\text{Sharpness}_{\text{Laplacian}}(c_k) = \text{Var}(\nabla^2 I_{\text{gray}}(c_k))$.

### 3.4 Cross-Panel Scene Continuity & Reinhard Lab Illuminant Transfer (Stage 4)
* **Anchor-reference continuity (replaces StoryDiffusion CSA):** FLUX.3 Klein is a DiT (rectified flow) — UNet self-attention hooks don't apply. Instead, pass the anchor panel $p_1$'s colorized background as an additional `ref_image` for every subsequent panel in `SceneGroup` $S_r = \{p_1, \dots, p_L\}$. This gives native reference continuity without attention surgery.
* **Scene grouping:** DINOv3 patch-token average over $M_{\text{bg}}^{(m)}$; panels with background cosine $\ge 0.72$ form a `SceneGroup`.
* **Reinhard Chromaticity Anchor Transfer ($\lambda = 0.35$):** For channel $c \in \{a^*, b^*\}$ inside $M_{\text{bg}}^{(m)}$:
  $$c_{\text{aligned}} = (1 - \lambda) c_m + \lambda \left( \frac{\sigma_c^{(1)}}{\sigma_c^{(m)}} (c_m - \mu_c^{(m)}) + \mu_c^{(1)} \right)$$

### 3.5 CIE $L^*a^*b^*$ Luminance Line-Art Fusion & Hard Binary Bubble Composite (Stage 5)
1. **Luminance Modulation ($\gamma = 1.15$):**
   $$L_{\text{final}}(x,y) = L_{\text{color}}(x,y) \cdot \left(\frac{I_{\text{line}}(x,y)}{255}\right)^{1.15}$$
   Dark ink strokes ($I_{\text{line}} \to 0$) drive $L_{\text{final}} \to 0$, locking crisp 600-DPI line work while preserving smooth color gradients in open regions ($I_{\text{line}} \to 255$).
2. **Hard Binary Speech Bubble & Gutter Restoration:**
   $$I_{\text{final}}(x, y) = M_{\text{preserve}}(x, y) \cdot I_{\text{orig\_high\_dpi}}(x, y) + \big(1 - M_{\text{preserve}}(x, y)\big) \cdot I_{\text{fused}}(x, y)$$
   where $M_{\text{preserve}} = \max(M_{\text{bubble}}, M_{\text{gutter}})$. Inside $M_{\text{bubble}} = 1$, $I_{\text{final}}$ is strictly grayscale ($R=G=B$), guaranteeing **$\bar{C}_{ab} = \sqrt{(a^*)^2 + (b^*)^2} = 0.00$**.

---

## 4. Matrix of Implemented Baseline Modules vs. `TODO(agent)` Continuation Tasks

| Stage / File | Implemented & Verified in Baseline Scaffold | `TODO(agent)` Continuation Tasks for Heavy GPU Weights |
| :--- | :--- | :--- |
| **Stage 1: Ingestion & Descreening**<br>`src/mangairo_studio/stage1_ingest.py` | • CBZ/ZIP & PDF raster extraction (`pikepdf` + `pypdfium2` fallback)<br>• R2L Double-Page Spread detector ($\text{AR}$, $<8\%$ white gutter, $\rho > 0.65$), stitcher $[P_{2k+1} \parallel P_{2k}]$, and exact seam splitter<br>• 2D FFT spectral peak-suppression halftone descreener (`descreen_halftone_fft`) + adaptive ink line extractor | • Wire `ScreenVAE` (`msxie92/ScreenStyle`) ONNX FP16 checkpoint inference as secondary descreener (MangaRestoration dropped — heavier, redundant with FFT) |
| **Stage 2: Segmentation & Masks**<br>`src/mangairo_studio/stage2_masks.py` | • R2L topological panel DAG sorting<br>• Exact mask set-algebra (`compute_panel_background_mask`: $M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus (M_{\text{bubble}} \cup \bigcup M_{\text{char}}^{(k)})$)<br>• Bounded flood-fill speech-bubble interior extractor & 3px SFX dilation + 4px white halo mask generator | • Wire `ragavsachdeva/magiv3` Q4 GGUF weights<br>• Wire `mayocream/comic-text-detector` SafeTensors UNet+DBNet weights<br>• Wire `joelseytre/toonout` (BiRefNet anime fine-tune) ONNX FP16 weights |
| **Stage 3: Character Re-ID & Qdrant**<br>`src/mangairo_studio/stage3_reid.py` | • Weighted multi-vector cosine scorer ($0.55\text{ Magi} + 0.30\text{ DINOv3} + 0.15\text{ Face}$)<br>• Chibi / SD speaker-graph & scene-outfit fallback (threshold `0.52`, $\mathbb{I}_{\text{face}}=0$)<br>• EMA centroid updater ($\alpha=0.1$ for $S \ge 0.85$)<br>• Crop quality heuristic $Q(c_k)$ & *kantō-karā* color page detector ($\bar{S} > 0.18$)<br>• Full Qdrant payload schema & in-memory/Qdrant registry | • Wire live `facebook/dinov3-vits16-pretrain-lvd1689m` ONNX + `insightface` `cheetah_s` extractors<br>• Wire zero-shot FLUX.3 Klein canonical sheet synthesizer (manual detailed captions; no prompt upsampler on 8GB) |
| **Stage 4: Diffusion Colorization**<br>`src/mangairo_studio/stage4_colorize.py` | • `TwoPhaseVRAMManager` enforcing Phase I $\to$ `empty_cache()` $\to$ Phase II<br>• Resolution-bucket panel batcher (`Small 512x512 B=2`, `Medium 512x768 B=1`, `Large 1024x1024 B=1`)<br>• MultiDiffusion latent tile coordinate planner (256px feathered overlap)<br>• Reinhard CIE $L^*a^*b^*$ scene background illuminant transfer ($\lambda = 0.35$)<br>• `build_8gb_colorizer_pipeline()` — wire to FLUX.3 Klein INT8/GGUF (rebuild from SDXL skeleton) | • Wire FLUX.3 Klein INT8 (`flux3-image-klein-int8-convrot.safetensors` 5.83GB) / GGUF Q4_K (3.65GB) + Qwen3-VL-4B encoder + `flux2-vae.safetensors` (336MB)<br>• Multi-ref tokenized prompts (`ref_image_0..N` = character sheets); anchor-ref for SceneGroups<br>• ComfyUI integration: `models/diffusion_models/`, `models/text_encoders/`, `models/vae/` on D: |
| **Stage 5: Zero-Bleed Compositing**<br>`src/mangairo_studio/stage5_composite.py` | • **100% Complete:** Vectorized sRGB $\leftrightarrow$ CIE $L^*a^*b^*$ conversion<br>• Luminance-modulated line-art fusion ($L_{\text{final}} = L_{\text{color}} \cdot (I_{\text{line}}/255)^{1.15}$)<br>• Hard binary bubble & gutter restoration guaranteeing $\bar{C}_{ab} = 0.00$<br>• Soft 1.5px Gaussian outer halo feathering for floating SFX | • Optional Telea (`cv2.inpaint`) pre-colorization background inpainting under floating SFX |
| **Stage 6: Lossless PDF Assembly**<br>`src/mangairo_studio/stage6_pdf.py` | • **100% Complete:** Lossless PNG stream wrapping via `img2pdf` at fixed 300/600 DPI<br>• `pikepdf` injection of `/ViewerPreferences {\"/Direction\": \"/R2L\"}` and `/PageLayout \"/TwoPageRight\"`<br>• Hierarchical `/Outlines` bookmark tree injection & reader verification | • Optional `WeasyPrint` HTML-to-PDF front-matter "Character Palette & Cast Index" generator |

> **Removed models (do not wire):** MangaNinja, DACoN, MangaDiT (A100-80GB required), SDXL + ControlNet-Union, FLUX.1-dev, FLUX.2 klein, IP-Adapter-FaceID, StoryDiffusion/LVCD (UNet-only, DiT-incompatible), SkyTNT/anime-segmentation, MangaRestoration, DINOv2, InsightFace buffalo_l. See spec §1 for removal table.
