# MangaIRO-Studio — Architectural & Mathematical Design Specification (`DESIGN_SPEC.md`)

> **Target System:** End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline  
> **Primary Specification Reference:** [`07_MangaIRO_Studio_Specification.md`](./07_MangaIRO_Studio_Specification.md)  
> **Hardware Constraint:** Local execution on **8GB VRAM consumer GPU** (NVIDIA GeForce RTX 4060 Laptop GPU, Ada Lovelace FP8) with scale-up path to 96GB RTX PRO 6000.  
> **Package & Environment Manager:** `uv` (`pyproject.toml`)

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
│  • 2D FFT Spectral Peak-Suppression + ScreenVAE halftone descreening    │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Multi-Modal Manga Segmentation & Binary Mask Algebra           │
│  • Module: src/mangairo_studio/stage2_masks.py                          │
│  • Magi v2/v3 → R2L Topological Panel DAG, Character & Text BBoxes      │
│  • comic-text-detector (UNet+DBNet) → Flood-fill Speech Bubble Mask     │
│    M_bubble + 3px SFX dilation + 4px SFX white outline halo M_halo      │
│  • anime-segmentation / SAM2-UNet → M_char^(k) \ M_bubble               │
│  • Panel Background Mask: M_bg^(m) = M_panel^(m) \ (M_bubble ∪ ⋃ M_char)│
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Multi-Vector Character Re-ID & Qdrant Palette Memory           │
│  • Module: src/mangairo_studio/stage3_reid.py                           │
│  • Multi-Vector Embedding: v_magi (256d), v_dino (768d), v_face (512d)  │
│  • Weighted Cosine Fusion Score: 0.55*Magi + 0.30*DINOv2 + 0.15*Face    │
│  • Chibi / SD Fallback: speaker-graph/scene match → threshold 0.52,     │
│    bypass face-ID (I_face = 0)                                          │
│  • EMA Centroid Update (α = 0.1 for S >= 0.85) & Crop Heuristic Q(c_k)  │
│  • Zero-Shot Palette Harvesting: Kantō-karā (S_bar > 0.18) or SDXL sheet│
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: Dual-Path FP8 Colorization & Scene Continuity                  │
│  • Module: src/mangairo_studio/stage4_colorize.py                       │
│  • Two-Phase 8GB VRAM Offloading (Phase I ~2.4 GB → Phase II ~6.6 GB)   │
│  • Resolution Buckets: Small 512x512 (B=4), Med 512x768 (B=2),          │
│    Large 1024x1024 (B=1) + MultiDiffusion 128x128 latent tiling         │
│  • Path A (1-2 chars): MangaNinja + DACoN + DINOv2 point correspondence │
│  • Path B (Multi-char/Wide): SDXL ControlNet-Union FP8 + Regional Attn  │
│  • Scene Continuity: StoryDiffusion Consistent Self-Attention +         │
│    Reinhard CIE L*a*b* illuminant transfer (λ = 0.35)                   │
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
│  • pikepdf /ViewerPreferences {"/Direction": "/R2L"} & /TwoPageRight    │
│  • Hierarchical /Outlines chapter/spread bookmarks + WeasyPrint cast    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Two-Phase Sequential Model Offloading for 8GB RTX 4060

Loading `Magi v3`, `comic-text-detector`, `anime-segmentation`, `DINOv2`, `Qdrant`, and `MangaNinja` / `SDXL ControlNet-Union` simultaneously exceeds $18\text{ GB}$ VRAM. To guarantee peak VRAM stays strictly $\le 7.2\text{ GB}$ on an 8GB RTX 4060 Laptop GPU:

1. **Phase I — Perception, Masking & Re-ID Indexing Pass ($\sim 2.4\text{ GB}$ VRAM):**
   * Load `Magi v2/v3`, `comic-text-detector`, `anime-segmentation`, and `DINOv2` in `torch.float16`.
   * Process all pages in the chapter/volume sequentially or in small batches.
   * Persist panel DAGs, RLE-compressed binary masks ($M_{\text{bubble}}, M_{\text{char}}^{(k)}, M_{\text{bg}}^{(m)}$), and multi-vector character embeddings/palettes to disk and local `Qdrant`.
   * Explicitly teardown Phase I models (`del model; gc.collect(); torch.cuda.empty_cache()`) and verify allocated VRAM drops to $\approx 0\text{ MB}$ before entering Phase II.
2. **Phase II — Quantized Generative Colorization Pass ($\sim 6.6\text{ GB}$ VRAM):**
   * Load `SDXL Base 1.0` + `ControlNet-Union-Promax` (or `MangaNinja` / `DACoN`) in `torch.float16`.
   * Quantize UNet and ControlNet weights in-place to Ada Lovelace native FP8 (`torch.float8_e4m3fn`) via `torchao.quantization.quantize_(model, float8_weight_only())`, saving $\sim 2.3\text{ GB}$ VRAM.
   * Enable CPU offloading for text encoders (`pipe.enable_model_cpu_offload()`), VAE tiling (`pipe.vae.enable_tiling()`), and VAE slicing (`pipe.vae.enable_slicing()`).
   * Group panels across the chapter into three resolution buckets to prevent shape-recompilation overhead and OOM spikes:
     * **Small Bucket (`512x512`):** Max Batch Size $B = 4$
     * **Medium Bucket (`512x768` / `768x512`):** Max Batch Size $B = 2$
     * **Large Bucket (`768x1024` / `1024x1024`):** Max Batch Size $B = 1$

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
* **StoryDiffusion Consistent Self-Attention** over background tokens $M_{\text{bg}}$ in `SceneGroup` $S_r = \{p_1, \dots, p_L\}$:
  $$\text{Attn}_{\text{scene}}(Q_m, K_{1:m}, V_{1:m}) = \text{Softmax}\left(\frac{Q_m [K_1 \parallel K_{m-1} \parallel K_m]^T}{\sqrt{d}}\right)[V_1 \parallel V_{m-1} \parallel V_m]$$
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
| **Stage 1: Ingestion & Descreening**<br>`src/mangairo_studio/stage1_ingest.py` | • CBZ/ZIP & PDF raster extraction (`pikepdf` + `pypdfium2` fallback)<br>• R2L Double-Page Spread detector ($\text{AR}$, $<8\%$ white gutter, $\rho > 0.65$), stitcher $[P_{2k+1} \parallel P_{2k}]$, and exact seam splitter<br>• 2D FFT spectral peak-suppression halftone descreener (`descreen_halftone_fft`) + adaptive ink line extractor | • Integrate `ScreenVAE` (`msxie92/ScreenStyle`) / `MangaRestoration` checkpoint inference for neural screentone decomposition |
| **Stage 2: Segmentation & Masks**<br>`src/mangairo_studio/stage2_masks.py` | • R2L topological panel DAG sorting<br>• Exact mask set-algebra (`compute_panel_background_mask`: $M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus (M_{\text{bubble}} \cup \bigcup M_{\text{char}}^{(k)})$)<br>• Bounded flood-fill speech-bubble interior extractor & 3px SFX dilation + 4px white halo mask generator | • Wire `ragavsachdeva/magiv3` transformer model weights<br>• Wire `mayocream/comic-text-detector` SafeTensors UNet+DBNet weights<br>• Wire `SkyTNT/anime-segmentation` (`isnet_is.ckpt`) / `SAM2-UNet` |
| **Stage 3: Character Re-ID & Qdrant**<br>`src/mangairo_studio/stage3_reid.py` | • Weighted multi-vector cosine scorer ($0.55\text{ Magi} + 0.30\text{ DINOv2} + 0.15\text{ Face}$)<br>• Chibi / SD speaker-graph & scene-outfit fallback (threshold `0.52`, $\mathbb{I}_{\text{face}}=0$)<br>• EMA centroid updater ($\alpha=0.1$ for $S \ge 0.85$)<br>• Crop quality heuristic $Q(c_k)$ & *kantō-karā* color page detector ($\bar{S} > 0.18$)<br>• Full Qdrant payload schema & in-memory/Qdrant registry | • Wire live `facebook/dinov2-base` and `InsightFace` (`buffalo_l` / anime face) feature extractors<br>• Wire zero-shot 30-step SDXL + ControlNet-Union canonical character sheet synthesizer |
| **Stage 4: Diffusion Colorization**<br>`src/mangairo_studio/stage4_colorize.py` | • `TwoPhaseVRAMManager` enforcing Phase I $\to$ `empty_cache()` $\to$ Phase II<br>• Resolution-bucket panel batcher (`Small 512x512 B=4`, `Medium 512x768 B=2`, `Large 1024x1024 B=1`)<br>• MultiDiffusion latent tile coordinate planner ($128\times 128$ tiles, stride $32$)<br>• Reinhard CIE $L^*a^*b^*$ scene background illuminant transfer ($\lambda = 0.35$)<br>• `build_8gb_colorizer_pipeline()` TorchAO FP8 setup | • Integrate `MangaNinja` (CVPR 2025) & `DACoN` (ICCV 2025) Path A inference<br>• Integrate `Regional-Prompting-FLUX` / `Attention Couple` cross-attention hooks<br>• Integrate `StoryDiffusion` Consistent Self-Attention processor in UNet upsamplers |
| **Stage 5: Zero-Bleed Compositing**<br>`src/mangairo_studio/stage5_composite.py` | • **100% Complete:** Vectorized sRGB $\leftrightarrow$ CIE $L^*a^*b^*$ conversion<br>• Luminance-modulated line-art fusion ($L_{\text{final}} = L_{\text{color}} \cdot (I_{\text{line}}/255)^{1.15}$)<br>• Hard binary bubble & gutter restoration guaranteeing $\bar{C}_{ab} = 0.00$<br>• Soft 1.5px Gaussian outer halo feathering for floating SFX | • Optional Telea (`cv2.inpaint`) pre-colorization background inpainting under floating SFX |
| **Stage 6: Lossless PDF Assembly**<br>`src/mangairo_studio/stage6_pdf.py` | • **100% Complete:** Lossless PNG stream wrapping via `img2pdf` at fixed 300/600 DPI<br>• `pikepdf` injection of `/ViewerPreferences {"/Direction": "/R2L"}` and `/PageLayout "/TwoPageRight"`<br>• Hierarchical `/Outlines` bookmark tree injection & reader verification | • Optional `WeasyPrint` HTML-to-PDF front-matter "Character Palette & Cast Index" generator |
