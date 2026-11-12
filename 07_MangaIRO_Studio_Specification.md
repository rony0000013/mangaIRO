# 07 — MangaIRO-Studio: End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline

**Author:** Rounak Sen | **Target Roles:** Generative AI & Computer Vision Engineer, Multimodal Systems Engineer, MLOps / Inference Optimization Engineer | **Evolution:** Production Diffusion/Flow-Matching & Full-PDF Volume Upgrade of Rounak's `MangaIRO` project

---

## Executive Narrative, "Soul" & Resume Positioning

### Why Build MangaIRO-Studio? (The Personal & Engineering Story)
Your earlier `MangaIRO` project used `Pix2Pix` and `CycleGAN` to colorize individual manga panels—a great foundational project, but in real-world manga reading (and technical interviews), single-panel GAN colorizers hit three walls:
1. **GAN Mode Collapse & Cross-Page Amnesia:** `Pix2Pix`/`CycleGAN` produce washed-out sepia/muddy colors and have zero memory across pages—a protagonist's coat turns blue in Panel 1, red in Panel 2, and green on Page 5.
2. **Blurry Speech Bubbles & Moiré Screentones:** Passing an entire manga page through a neural network VAE blurs crisp 600-DPI black-and-white dialogue text inside speech balloons and turns periodic halftone dot screentones into rainbow Moiré interference patterns.
3. **Users Read Full Manga PDFs/CBZs, Not Isolated PNG Crops:** Nobody wants to manually crop 120 panels from a 24-page chapter and stitch them back together.

**MangaIRO-Studio** upgrades `MangaIRO` into a complete, 6-stage **PDF/CBZ-to-PDF** production studio. It ingests an entire grayscale Manga PDF or CBZ chapter/volume (`pypdfium2` at 300–600 DPI with automatic double-page spread stitching and `ScreenVAE` halftone descreening), detects panels, reading order, characters, and pixel-exact speech-bubble masks (`Magi v2/v3` + `comic-text-detector` + `anime-segmentation`), links character identities across the entire volume in `Qdrant` (`DINOv2` + `Magi Re-ID` + `InsightFace`), colorizes panels with `MangaNinja` (CVPR 2025) / `DACoN` (ICCV 2025) / `SDXL ControlNet-Union` + `StoryDiffusion` Consistent Self-Attention in **FP8 Torch-TensorRT** on an 8GB RTX 4060 (or 96GB RTX PRO 6000), alpha-composites the original 600-DPI razor-sharp speech bubbles and ink lines back with **0.0% text bleed**, and losslessly re-assembles a right-to-left (`/Direction /R2L`) bookmarked print-ready PDF via `img2pdf` + `pikepdf`.

### Ready-to-Use ATS Resume Bullets
* **MangaIRO-Studio -- Full-Volume Manga PDF Colorization & Identity-Consistent Diffusion Pipeline (MangaNinja, Magi v3, SDXL ControlNet-Union, Qdrant, TensorRT):** Engineered a 6-stage PDF-to-PDF generative pipeline that converts full grayscale manga volumes into print-ready colorized PDFs, combining `Magi v3` layout/speaker graphs and `Qdrant` HNSW character re-identification (`DINOv2` + `InsightFace`) with reference-guided diffusion (`MangaNinja`, `DACoN`, `StoryDiffusion` Consistent Self-Attention) to achieve $\Delta E_{2000} < 4.5$ cross-page palette consistency.
* **Zero-Bleed Typography Compositing & 8GB VRAM FP8 Optimization:** Eliminated VAE text blurring and halftone Moiré artifacts via `ScreenVAE` descreening, `comic-text-detector` binary balloon masking, and CIE $L^*a^*b^*$ luminance line-art fusion reconstructed losslessly with `img2pdf`/`pikepdf`, achieving 3.5–5.2 pages/min on an 8GB RTX 4060 via `Torch-TensorRT`/`TorchAO` FP8 quantization.

---
## Executive Summary & Architectural Philosophy

**MangaIRO-Studio** is a volume-scale Computer Vision and Generative AI pipeline engineered to ingest raw grayscale Manga archives (`PDF` or `CBZ`) and output print-ready, fully colorized `PDF` volumes with strict cross-page character palette consistency and zero degradation of original line art or typography. Unlike legacy GAN colorizers (`Pix2Pix`, `CycleGAN`) that suffer from desaturated muddy washes, mode collapse, and spatial bleeding across panel borders, MangaIRO-Studio pairs reference-guided Diffusion and Rectified Flow transformers ([MangaNinja](https://github.com/ali-vilab/MangaNinjia), [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), and [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)) with chapter-wide character re-identification ([Magi v2/v3](https://github.com/ragavsachdeva/magi)), persistent vector memory ([Qdrant](https://github.com/qdrant/qdrant)), and frequency-separated alpha compositing.

The system is architected specifically to execute locally on an **8GB VRAM consumer GPU** (specifically targeting the **NVIDIA GeForce RTX 4060 Laptop GPU** on Ubuntu Linux) via panel-level dynamic batching, [MultiDiffusion](https://github.com/omerbt/MultiDiffusion) latent tiling, and [Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/shapes_precision/quantization.html) / [TorchAO](https://github.com/sayakpaul/diffusers-torchao) FP8/INT8 quantization.

---

## 1. Exact Modern Tech Stack (2025–2026)

| Subsystem Layer | Primary Model / Library | Alternative / Fallback | Core Technical Role in MangaIRO-Studio |
| :--- | :--- | :--- | :--- |
| **Core Reference Line-Art Colorizer** | [MangaNinja (CVPR 2025)](https://github.com/ali-vilab/MangaNinjia) ([Paper](https://arxiv.org/abs/2501.08332)) | [DACoN (ICCV 2025)](https://github.com/kzmngt/DACoN) ([Paper](https://arxiv.org/abs/2509.14685)) | Patch-shuffled reference-guided diffusion colorization with point-control correspondence for extreme pose variations. |
| **Multi-Character & High-Res Diffusion Backbone** | [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) + [ControlNet-Union-Promax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) | [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) + [ControlNet-Union-Pro-2.0](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0) | Structural line-art and greyscale conditioning (`canny` / `lineart` / `tile` / `gray` modes) at 1024×1024 native panel resolution. |
| **Identity & Regional Conditioning** | [IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) ([GitHub](https://github.com/tencent-ailab/IP-Adapter)) + [Regional-Prompting-FLUX](https://github.com/instantX-research/Regional-Prompting-FLUX) | [Attention Couple](https://github.com/rei-koshka/ComfyUI-ComfyCouple) / [Diffusers Regional Prompting](https://github.com/huggingface/diffusers/blob/main/examples/community/regional_prompting_stable_diffusion.py) | Decoupled cross-attention masking so each character's reference embedding only attends to their binary segmentation mask. |
| **Scene & Temporal Panel Continuity** | [LVCD (SIGGRAPH Asia 2024)](https://github.com/luckyhzt/LVCD) ([Paper](https://arxiv.org/abs/2409.12960)) | [StoryDiffusion (NeurIPS 2024)](https://github.com/HVision-NKU/StoryDiffusion) ([Paper](https://arxiv.org/abs/2405.01434)) | Consistent Self-Attention and sequential reference propagation across consecutive panels sharing a scene/background. |
| **Manga Panel, Character & Text Detection** | [Magi v2](https://huggingface.co/ragavsachdeva/magiv2) / [Magi v3](https://huggingface.co/ragavsachdeva/magiv3) ([GitHub](https://github.com/ragavsachdeva/magi)) | [Ultralytics YOLO11](https://docs.ultralytics.com/compare/rtdetr-vs-yolo11) / [RT-DETR](https://github.com/lyuwenyu/RT-DETR) ([Repo](https://github.com/ultralytics/ultralytics)) | Joint detection of panels, character bounding boxes, speech bubbles/text blocks, reading-order graph, and speaker-to-text association. |
| **Pixel-Precise Masking & Screentone Handling** | [comic-text-detector](https://github.com/dmMaze/comic-text-detector) ([HF Safetensors](https://huggingface.co/mayocream/comic-text-detector)) + [anime-segmentation](https://github.com/SkyTNT/anime-segmentation) | [SAM2-UNet](https://github.com/WZH0120/SAM2-UNet) + [ScreenVAE](https://github.com/msxie92/ScreenStyle) / [MangaRestoration](https://github.com/msxie92/MangaRestoration) | Pixel-accurate binary masks for speech bubbles, floating SFX, character foregrounds, and descreening halftone dots into continuous gradients. |
| **Character Re-ID & Vector Memory** | [Qdrant Vector Database](https://github.com/qdrant/qdrant) ([Python Client](https://github.com/qdrant/qdrant-client)) | [DINOv2](https://github.com/facebookresearch/dinov2) ([HF Docs](https://huggingface.co/docs/transformers/en/model_doc/dinov2)) + [InsightFace](https://github.com/deepinsight/insightface) | Volume-wide storage and HNSW cosine similarity retrieval of 768-d/1024-d character crop embeddings and canonical HSV color palettes. |
| **PDF Ingestion & Lossless Reconstruction** | [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) ([PyPI](https://pypi.org/project/pypdfium2/)) + [img2pdf](https://pypi.org/project/img2pdf/) | [pikepdf](https://github.com/pikepdf/pikepdf) ([PyPI](https://pypi.org/project/pikepdf/)) + [WeasyPrint](https://pypi.org/project/weasyprint/) | High-DPI page rasterization, direct lossless PNG/JPEG2000 stream wrapping into PDF containers, and hierarchical TOC bookmark injection. |
| **8GB VRAM Inference Optimization** | [Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/shapes_precision/quantization.html) + [NVIDIA Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/diffusers/README.md) | [diffusers-torchao](https://github.com/sayakpaul/diffusers-torchao) + [ComfyUI-TiledDiffusion](https://github.com/shiimizu/ComfyUI-TiledDiffusion) | Static/dynamic graph compilation (`torch.compile`), FP8 (`float8_e4m3fn`) / INT8 PTQ weight quantization, and Tiled VAE decoding. |

### Why Each Core Component Is Selected Over Legacy Alternatives
* **Why [MangaNinja](https://arxiv.org/abs/2501.08332) and [DACoN](https://arxiv.org/abs/2509.14685) over Pix2Pix/CycleGAN:** Conditional GANs learn deterministic pixel-to-pixel mappings that fail when manga line art is sparse or contains unclosed contours. [MangaNinja](https://github.com/ali-vilab/MangaNinjia) employs a Reference U-Net alongside a Denoising U-Net with patch-shuffling and point-guided correspondence matrices, enabling exact color transfer from a single colored character sheet even when the target panel shows the character from behind or in extreme foreshortening. [DACoN](https://github.com/kzmngt/DACoN) extracts part-level semantic features using [DINOv2](https://github.com/facebookresearch/dinov2) to color enclosed line-art segments with anime paint-bucket precision before diffusion shading.
* **Why [Magi v2/v3](https://github.com/ragavsachdeva/magi) over standalone detectors:** Standard object detectors only output bounding boxes. [Magi](https://arxiv.org/abs/2401.10224) and [Magi v2](https://huggingface.co/papers/2408.00298) are transformer-based unified models trained specifically on manga pages to simultaneously predict panel bounding boxes, character boxes, text blocks, topological panel reading order, and intra-page character clustering embeddings in a single forward pass.
* **Why [img2pdf](https://pypi.org/project/img2pdf/) + [pikepdf](https://github.com/pikepdf/pikepdf) over PIL/ReportLab PDF export:** Standard image-to-PDF savers re-encode raster arrays or inflate file sizes. [img2pdf](https://pypi.org/project/img2pdf/) embeds the compressed image bitstream directly into the PDF object container with zero pixel re-encoding, and [pikepdf](https://pypi.org/project/pikepdf/) (backed by C++ `qpdf`) injects chapter bookmarks, right-to-left (`/Direction /R2L`) page-layout flags, and `/TwoPageRight` spread metadata without touching raster streams.

---

## 2. What to Build: The Complete 6-Stage PDF-to-PDF Workflow

```
[Input PDF / CBZ Volume]
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: High-DPI Ingestion, Descreening & Spread Detection             │
│  • pypdfium2 300-600 DPI extraction / CBZ unzip                         │
│  • Aspect-ratio + central gutter heuristic for Double-Page Spreads      │
│  • ScreenVAE + FFT Notch Filter → Clean Line Art + Halftone Map         │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Multi-Modal Manga Segmentation & Binary Mask Extraction        │
│  • Magi v2/v3 → Panel DAG reading order, Character & Text BBoxes        │
│  • comic-text-detector (UNet + DBNet) → Pixel-exact Speech Bubble Mask  │
│  • anime-segmentation / SAM2-UNet → Per-Character Instance Masks        │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Cross-Page Character Clustering & Qdrant Palette Lookup        │
│  • Magi Re-ID + DINOv2-base + InsightFace embeddings                    │
│  • HNSW query against Qdrant (`manga_characters` & `scene_palettes`)    │
│  • Hit (sim >= 0.78): Fetch Reference Sheet + HSV Palette + IP-Embeds   │
│  • Miss (sim < 0.78): Zero-Shot Canonical Sheet Generation & Upsert     │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: Tiled & Panel-Guided Diffusion Colorization                    │
│  • Panel-level crop batching (512x768 / 768x768) for 8GB VRAM           │
│  • MangaNinja (1-2 chars) OR SDXL + ControlNet-Union + Regional Attn    │
│  • StoryDiffusion Consistent Self-Attention across same-scene panels    │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 5: Frequency-Separated Line-Art & Speech-Bubble Compositing       │
│  • Exact binary replacement of speech bubbles & panel gutters           │
│  • Luminance-preserving Multiply/Linear-Burn line-art fusion            │
│  • Sub-pixel morphological dilation around floating SFX typography      │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 6: Lossless Print-Ready PDF Re-Assembly & R2L Bookmarking         │
│  • img2pdf zero-recompression raster embedding at 300 DPI               │
│  • pikepdf injection of TOC Outlines, /R2L ViewerPreferences & PageLays │
│  • Optional WeasyPrint front-matter character dramatis personae sheet   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
[Print-Ready Colorized Manga PDF]
```

### Stage 1: High-DPI PDF/CBZ Page Extraction & Double-Page Spread Detection
1. **Archive & Stream Ingestion:**
   * For `.cbz` / `.zip` inputs, extract native `.png` / `.webp` / `.jpg` streams directly into memory using Python `zipfile` sorted by natural alphanumeric order.
   * For `.pdf` inputs, inspect page object resources via [pikepdf](https://github.com/pikepdf/pikepdf); if pages are single embedded full-page rasters, extract the raw byte stream directly. Otherwise, render pages via [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) (`page.render(scale=300/72)`) at **300 to 600 DPI** in 24-bit RGB/8-bit Grayscale numpy arrays.
2. **Double-Page Spread Detection & Handling:**
   * Compute the page aspect ratio $\text{AR} = \frac{W}{H}$. Standard tankōbon single pages satisfy $\text{AR} \in [0.64, 0.75]$, whereas double-page spreads satisfy $\text{AR} \in [1.28, 1.50]$.
   * Detect split two-page spreads (where a single wide illustration is stored as two consecutive single pages $P_{2k}, P_{2k+1}$) by measuring edge pixel intensity continuity across the inner binding margin (left edge of $P_{2k}$ vs. right edge of $P_{2k+1}$ in right-to-left manga): if the vertical border strip ($\pm 4\text{ px}$) exhibits $<8\%$ white gutter pixels and high structural gradient correlation ($\rho > 0.65$), temporarily stitch $[P_{2k+1} \parallel P_{2k}]$ into a single canvas before Stage 2 panel detection and Stage 4 colorization, then split back at the exact seam prior to Stage 6 PDF assembly.
3. **Screentone Descreening & Normalization:**
   * Pass the grayscale page $I_{\text{gray}}$ through [ScreenVAE](https://github.com/msxie92/ScreenStyle) / [MangaRestoration](https://github.com/msxie92/MangaRestoration) (or an adaptive 2D Fast Fourier Transform notch filter combined with $L_0$ gradient smoothing) to separate high-frequency periodic halftone dots from structural ink lines, yielding a clean continuous-tone shading map $I_{\text{shade}}$ and a binary structural line-art map $I_{\text{line}}$.

### Stage 2: Panel, Character Instance, and Text/Speech-Bubble Binary Mask Extraction
1. **Structural Layout & Reading-Order Graph:**
   * Run [Magi v2](https://huggingface.co/ragavsachdeva/magiv2) / [Magi v3](https://huggingface.co/ragavsachdeva/magiv3) on the full page to extract:
     * Panel bounding boxes $\mathcal{B}_{\text{panel}} = \{p_1, \dots, p_M\}$ ordered in topological Japanese right-to-left reading sequence.
     * Character bounding boxes $\mathcal{B}_{\text{char}} = \{c_1, \dots, c_K\}$ and intra-page association links.
     * Text/speech-bubble bounding boxes $\mathcal{B}_{\text{text}} = \{t_1, \dots, t_N\}$ linked to their speaking character $c_k$.
   * For high-speed batch fallback or custom fine-tuned classes (such as floating katakana sound effects / SFX), run [Ultralytics YOLO11](https://docs.ultralytics.com/compare/rtdetr-vs-yolo11) (`yolo11m-seg`) or [RT-DETR](https://github.com/lyuwenyu/RT-DETR) (`rtdetr-l`).
2. **Pixel-Accurate Binary Mask Generation:**
   * **Speech Bubble & Text Mask ($M_{\text{bubble}}$):** Feed the page into [comic-text-detector](https://github.com/dmMaze/comic-text-detector) ([Hugging Face Safetensors](https://huggingface.co/mayocream/comic-text-detector)) to obtain the UNet text segmentation mask and DBNet text-line probability map. Apply flood-fill from detected text centroids bounded by closed contour edges to capture the entire white interior of each speech balloon, plus a 3-pixel morphological dilation (`cv2.dilate`) around unboxed floating text/SFX.
   * **Character Instance Masks ($M_{\text{char}}^{(k)}$):** Crop each character bounding box $c_k$ padded by 10% and pass through [anime-segmentation](https://github.com/SkyTNT/anime-segmentation) (`isnet_is.ckpt`) or [SAM2-UNet](https://github.com/WZH0120/SAM2-UNet) prompted with the `c_k` box to generate non-overlapping pixel-precise alpha masks $M_{\text{char}}^{(k)} \in \{0, 1\}^{H \times W}$, subtracting $M_{\text{bubble}}$ so speech bubbles overlapping a character's torso are excluded from the character mask.
   * **Panel Background Mask ($M_{\text{bg}}^{(m)}$):** Computed per panel $p_m$ as:
     $$M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus \left( M_{\text{bubble}} \cup \bigcup_{k \in p_m} M_{\text{char}}^{(k)} \right)$$

### Stage 3: Cross-Page Character Clustering & Qdrant Reference Palette Lookup
1. **Multi-Vector Identity Embedding Extraction:**
   * For every character instance $c_k$ on page $P_i$, extract three complementary feature vectors:
     * $v_{\text{magi}} \in \mathbb{R}^{256}$: The crop-embedding from [Magi v2](https://huggingface.co/ragavsachdeva/magiv2)'s character association head (trained specifically to be invariant to manga pose, back-views, and facial expressions).
     * $v_{\text{dino}} \in \mathbb{R}^{768}$: The `[CLS]` + patch-masked average token from [DINOv2](https://github.com/facebookresearch/dinov2) (`facebook/dinov2-base`), capturing clothing texture, hair silhouette, and accessory geometry.
     * $v_{\text{face}} \in \mathbb{R}^{512}$: Extracted via [InsightFace](https://github.com/deepinsight/insightface) / anime-face detector when a frontal/three-quarter face is visible (set to a zero-vector with boolean flag `has_face=False` for back-of-head crops).
2. **Qdrant Schema & Hybrid Graph-Vector Clustering:**
   * Instantiate a local [Qdrant](https://github.com/qdrant/qdrant) collection named `manga_volume_characters` using [qdrant-client](https://github.com/qdrant/qdrant-client) with named vectors (`magi_reid`, `dinov2_body`, `face_id`) configured with Cosine distance and HNSW indexing (`m=16, ef_construct=200`).
   * Query Qdrant using a weighted fusion score:
     $$S(c_k, \text{Cluster}_j) = 0.55 \cdot \cos(v_{\text{magi}}, \mu_{\text{magi}}^{(j)}) + 0.30 \cdot \cos(v_{\text{dino}}, \mu_{\text{dino}}^{(j)}) + 0.15 \cdot \mathbb{I}_{\text{face}} \cos(v_{\text{face}}, \mu_{\text{face}}^{(j)})$$
   * **Payload Schema in Qdrant:**
     ```json
     {
       "character_id": "char_001_protagonist",
       "canonical_ref_image_path": "/cache/volume_01/refs/char_001_sheet.png",
       "ip_adapter_embedding_path": "/cache/volume_01/embeds/char_001_ip.pt",
       "point_guidance_keypoints": [[128, 64, "#1B263B"], [128, 220, "#E63946"]],
       "hsv_palette": {
         "hair": [215, 68, 28],
         "skin": [24, 22, 96],
         "eyes": [190, 75, 80],
         "primary_outfit": [355, 82, 70]
       },
       "first_seen_page": 1,
       "appearance_count": 47
     }
     ```
   * Update the cluster centroid via exponential moving average ($\alpha = 0.1$) whenever a high-confidence match ($S \ge 0.85$) is processed, anchoring the canonical reference image to the highest-resolution frontal crop or official color cover page discovered in the volume.

### Stage 4: Tiled/Panel-Guided Diffusion Colorization Conditioned on Per-Character Embeddings
1. **Dual-Path Colorization Routing:**
   * **Path A — Single/Dual-Character Panels ([MangaNinja](https://github.com/ali-vilab/MangaNinjia) + [DACoN](https://github.com/kzmngt/DACoN)):**
     * Crop the panel $p_m$, feed the clean line art $I_{\text{line}}(p_m)$ into the Denoising U-Net of [MangaNinja](https://arxiv.org/abs/2501.08332), and feed the retrieved canonical character reference image $I_{\text{ref}}^{(j)}$ from Qdrant into the Reference U-Net.
     * Inject semantic correspondence points sampled from [DINOv2](https://github.com/facebookresearch/dinov2) feature-matching between $I_{\text{ref}}^{(j)}$ and $I_{\text{line}}(p_m)$ into MangaNinja's point-guidance module so hair, skin, and clothing colors lock onto the exact anatomical regions even under extreme pose shifts.
   * **Path B — Complex Multi-Character & Wide Environment Panels ([SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) / [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) + Regional Attention):**
     * Condition the base generator via [xinsir/controlnet-union-sdxl-1.0](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) (using simultaneous `lineart` scale `0.75` + `tile/gray` scale `0.35` to preserve original screentone lighting gradients) or [Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0).
     * Bind each character's retrieved [IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) / CLIP image embedding and HSV color prompt exclusively to their binary mask $M_{\text{char}}^{(k)}$ via [Regional-Prompting-FLUX](https://github.com/instantX-research/Regional-Prompting-FLUX) or [Attention Couple](https://github.com/rei-koshka/ComfyUI-ComfyCouple), while binding the scene background prompt to $M_{\text{bg}}^{(m)}$.
     * For oversized panels or double-page spreads ($>1024\times 1024$), wrap the denoising loop in [MultiDiffusion](https://github.com/omerbt/MultiDiffusion) / [ComfyUI-TiledDiffusion](https://github.com/shiimizu/ComfyUI-TiledDiffusion) with latent tile size $128\times 128$ (pixel $1024\times 1024$) and overlap stride $32$ ($256\text{ px}$ Gaussian-feathered blend).

### Stage 5: Alpha-Compositing Original Crisp Speech Bubbles & Screentone Line-Art
Diffusion VAEs inevitably soften 1-pixel ink strokes and turn crisp vector-like kanji/romaji text inside speech bubbles into blurry artifacts. Stage 5 guarantees **zero text corruption** and **razor-sharp ink lines** via deterministic mathematical compositing at the native 300–600 DPI resolution:

1. **Luminance-Preserving Lab / HSV Line-Art Fusion:**
   * Upscale the diffusion-colorized panel $I_{\text{color}}$ to the exact native pixel dimensions of the extracted page using Lanczos-4 interpolation.
   * Convert $I_{\text{color}}$ to CIE $L^*a^*b^*$ color space: $(L_{\text{color}}, a_{\text{color}}, b_{\text{color}})$.
   * Compute a modulated luminance channel $L_{\text{final}}$ that preserves thediffusion model's soft color shading in open regions while locking dark ink lines ($\le 45$ intensity in $I_{\text{gray}}$) strictly to the original high-DPI scan:
     $$L_{\text{final}}(x,y) = L_{\text{color}}(x,y) \cdot \left(\frac{I_{\text{line}}(x,y)}{255}\right)^{\gamma} \quad \text{with } \gamma = 1.15$$
   * Reconstruct the RGB layer $I_{\text{fused}} = \text{Lab2RGB}(L_{\text{final}}, a_{\text{color}}, b_{\text{color}})$.
2. **Hard Binary Speech Bubble & Gutter Restoration:**
   * Construct a composite preservation mask $M_{\text{preserve}} = \max(M_{\text{bubble}}, M_{\text{gutter}})$, smoothed with a 1.5-pixel Gaussian feather only on the outer boundary of floating text halos.
   * Composite the final page pixel-by-pixel:
     $$I_{\text{final}}(x, y) = M_{\text{preserve}}(x, y) \cdot I_{\text{orig\_high\_dpi}}(x, y) + \big(1 - M_{\text{preserve}}(x, y)\big) \cdot I_{\text{fused}}(x, y)$$
   * Because $M_{\text{preserve}} = 1$ across the entirety of every speech balloon and panel border gutter, the original 600-DPI black-and-white typography and balloon strokes are copied verbatim without ever passing through the VAE decoder.

### Stage 6: Lossless Re-Assembly into a Bookmarked, Print-Ready PDF
1. **Lossless Stream Packing:**
   * Encode each completed page $I_{\text{final}}$ as an optimized 8-bit/channel sRGB PNG (or lossless JPEG2000 `.jp2`) with embedded 300/600 DPI metadata and sRGB ICC profile.
   * Pass the ordered page list to [img2pdf](https://pypi.org/project/img2pdf/) (`img2pdf.convert(page_paths, layout_fun=img2pdf.get_fixed_dpi_layout_fun((300, 300)))`), which wraps the raw image bytes into PDF XObject streams with zero re-compression or generation loss.
2. **Manga Reading Direction & Bookmark Injection:**
   * Open the generated PDF container with [pikepdf](https://github.com/pikepdf/pikepdf) and set the root `/ViewerPreferences` dictionary to `{"/Direction": pikepdf.Name("/R2L")}` and `/PageLayout` to `pikepdf.Name("/TwoPageRight")` so PDF readers automatically display right-to-left tankōbon spreads with the cover on the right.
   * Populate the PDF `/Outlines` tree using `pikepdf.Outline` to bookmark every chapter boundary, color gallery insert, and double-page climax spread.
   * Optionally generate a 1-page visual "Character Palette & Cast Index" front-matter sheet using [WeasyPrint](https://pypi.org/project/weasyprint/) from Qdrant's discovered character clusters and prepend it via `pikepdf`.

---

## 3. Step-by-Step Implementation & Engineering Playbook

### 3.1 Handling the 8GB VRAM Constraint (RTX 4060 Laptop GPU)
Running [Magi v2](https://huggingface.co/ragavsachdeva/magiv2), [DINOv2](https://github.com/facebookresearch/dinov2), [Qdrant](https://github.com/qdrant/qdrant), and [MangaNinja](https://github.com/ali-vilab/MangaNinjia) / [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) concurrently would require $>18\text{ GB}$ VRAM if loaded naively. To stay strictly below **7.2 GB peak VRAM** on an 8GB RTX 4060:

1. **Two-Phase Sequential Model Offloading (Phase-Split Execution):**
   * **Phase I (Perception & Indexing Pass — ~2.4 GB VRAM):** Load [Magi v2](https://huggingface.co/ragavsachdeva/magiv2), [comic-text-detector](https://huggingface.co/mayocream/comic-text-detector), [anime-segmentation](https://github.com/SkyTNT/anime-segmentation), and [DINOv2](https://github.com/facebookresearch/dinov2) in `torch.float16`. Process all 20–200 pages of the chapter/volume in rapid batches, writing panel coordinates, RLE-compressed binary masks, and Qdrant character vectors to disk/Qdrant. Immediately call `del model; gc.collect(); torch.cuda.empty_cache()` before Phase II.
   * **Phase II (Generative Colorization Pass — ~6.6 GB VRAM):** Load the quantized diffusion backbone ([MangaNinja](https://github.com/ali-vilab/MangaNinjia) or [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) + [ControlNet-Union](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0)) compiled with [Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/shapes_precision/quantization.html) / [diffusers-torchao](https://github.com/sayakpaul/diffusers-torchao) FP8 (`torch.float8_e4m3fn` natively accelerated on Ada Lovelace RTX 4060 Tensor Cores).
2. **Resolution-Bucketed Panel Batching & Tiled VAE:**
   * Rather than feeding an entire $2480 \times 3508$ page into the U-Net, group extracted panels across the chapter into three standard resolution buckets: **Small** ($512 \times 512$, batch size $B=4$), **Medium** ($512 \times 768$ or $768 \times 512$, $B=2$), and **Large** ($768 \times 1024$ or $1024 \times 1024$, $B=1$).
   * Enable `pipe.vae.enable_tiling()` and `pipe.vae.enable_slicing()` so decoding a $1024 \times 1024$ latent never spikes VRAM by more than $350\text{ MB}$.

```python
# Phase II 8GB VRAM-Safe Quantized & Compiled Pipeline Initialization
import torch
from diffusers import StableDiffusionXLControlNetUnionPipeline, ControlNetUnionModel, AutoencoderKL
from torchao.quantization import quantize_, float8_weight_only

def build_8gb_colorizer_pipeline():
    controlnet = ControlNetUnionModel.from_pretrained(
        "xinsir/controlnet-union-sdxl-1.0",
        torch_dtype=torch.float16, variant="fp16"
    )
    vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16
    )
    pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet, vae=vae,
        torch_dtype=torch.float16, variant="fp16"
    )
    # Quantize UNet & ControlNet weights to Ada-native FP8 to save ~2.3 GB VRAM
    quantize_(pipe.unet, float8_weight_only())
    quantize_(pipe.controlnet, float8_weight_only())

    # Offload text encoders immediately after encoding chapter prompts; keep UNet/VAE tiled
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=False)
    return pipe
```

### 3.2 Maintaining Background & Lighting Continuity Across Panels in the Same Scene
A classic flaw of panel-by-panel colorization is "scene flickering"—where a classroom sunset background is warm orange in Panel 1, neon blue in Panel 2, and bright midday green in Panel 3. MangaIRO-Studio prevents this via a **3-tier Scene Continuity Mechanism**:

1. **Scene Boundary Segmentation via Background DINOv2 Embeddings:**
   * During Stage 2/3, mask out characters and speech bubbles to isolate $M_{\text{bg}}^{(m)}$ for each panel. Compute the [DINOv2](https://github.com/facebookresearch/dinov2) patch-token average over $M_{\text{bg}}^{(m)}$ and measure cosine similarity + histogram intersection of screentone density between consecutive panels $p_m$ and $p_{m+1}$. Panels with background similarity $\ge 0.72$ are grouped into a contiguous `SceneGroup` $S_r$.
2. **Cross-Panel Consistent Self-Attention ([StoryDiffusion](https://github.com/HVision-NKU/StoryDiffusion) & [LVCD](https://github.com/luckyhzt/LVCD)):**
   * When colorizing panels belonging to the same `SceneGroup` $S_r = \{p_1, p_2, \dots, p_L\}$, replace standard spatial self-attention in the U-Net's upsampling blocks with [StoryDiffusion](https://arxiv.org/abs/2405.01434)'s **Consistent Self-Attention** restricted to the background mask $M_{\text{bg}}$. Specifically, background query tokens $Q_m$ in panel $p_m$ attend to key/value tokens $[K_1, K_{\text{prev}}, K_m]$ sampled from the anchor establishing shot $p_1$ and the immediately preceding panel $p_{m-1}$:
     $$\text{Attn}_{\text{scene}}(Q_m, K_{1:m}, V_{1:m}) = \text{Softmax}\left(\frac{Q_m [K_1 \parallel K_{m-1} \parallel K_m]^T}{\sqrt{d}}\right)[V_1 \parallel V_{m-1} \parallel V_m]$$
3. **Histogram & Lab Illuminant Anchor Transfer:**
   * Store the Anchor Panel $p_1$'s background CIE $L^*a^*b^*$ mean and covariance $(\mu_{ab}^{(1)}, \Sigma_{ab}^{(1)})$ in Qdrant's `scene_palettes` collection. Apply a lightweight Reinhard chromaticity transfer on the background mask $M_{\text{bg}}^{(m)}$ of subsequent panels in $S_r$ (weight $\lambda = 0.35$) prior to Stage 5 line-art fusion to guarantee identical ambient lighting temperature.

### 3.3 Zero-Shot Character Palette Initialization
When processing a brand-new manga volume with no external wiki or user-provided character sheets:

1. **Automatic Official Color Page Harvesting (First Priority):**
   * Scan the first 5 pages of the PDF/CBZ volume (covers, color frontispieces / *kantō-karā*) by checking mean saturation in HSV space ($\bar{S} > 0.18$). If color pages exist, run [Magi v2](https://huggingface.co/ragavsachdeva/magiv2) + [anime-segmentation](https://github.com/SkyTNT/anime-segmentation) on them first and seed [Qdrant](https://github.com/qdrant/qdrant) with the true author-intended character palettes.
2. **Zero-Shot Canonical Character Sheet Synthesis (Fallback for Pure B&W Volumes):**
   * During the Phase I scan of the entire chapter, identify the highest-clarity crop $c_k^*$ for each discovered character cluster $\text{Cluster}_j$ by maximizing a quality heuristic:
     $$Q(c_k) = \text{Area}(M_{\text{char}}^{(k)}) \cdot \text{Sharpness}_{\text{Laplacian}}(c_k) \cdot (1 + 0.5 \cdot \mathbb{I}_{\text{frontal\_face}})$$
   * Before colorizing any panels, run a single high-step (30 steps) pass of [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) + [ControlNet-Union](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) (`lineart`) on the isolated best crop $c_k^*$ on a neutral white background with an anime character-design sheet prompt (conditioned on the character's grayscale hair-tone luminance: e.g., black-inked hair $\rightarrow$ dark/black/navy palette; uninked white hair $\rightarrow$ blonde/silver/pastel palette; mid-tone screentone hair $\rightarrow$ brown/auburn/crimson palette).
   * Extract the dominant K-Means ($K=5$) HSV cluster centers for hair, skin, eyes, and outfit from this synthesized reference sheet, store the rendered crop and its [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) / [MangaNinja](https://github.com/ali-vilab/MangaNinjia) reference tensors in [Qdrant](https://github.com/qdrant/qdrant), and lock the character cluster to `initialized=True` for the remainder of the volume.

---

## 4. What Success Looks Like vs. Failure Modes & Mitigations

### 4.1 Quantitative Success Metrics & Benchmark Targets

| Evaluation Dimension | Metric Definition | Target Threshold (Success) | Verification Methodology |
| :--- | :--- | :--- | :--- |
| **Cross-Page Character Color Consistency** | Mean CIE $\Delta E_{2000}$ and Cosine HSV Histogram Similarity across all instances of character $j$ across $N$ pages | **$\Delta E_{2000} < 4.5$** and **HSV Cosine Sim $\ge 0.94$** | Automated part-segmented evaluation using [anime-segmentation](https://github.com/SkyTNT/anime-segmentation) hair/clothing sub-masks across 20+ pages. |
| **Zero Text-Bubble Bleed** | Mean Chroma $\bar{C}_{ab} = \sqrt{(a^*)^2 + (b^*)^2}$ and OCR Character Error Rate (CER) delta inside $M_{\text{bubble}}$ | **$\bar{C}_{ab} = 0.00$** (100% pure grayscale/B&W inside bubbles) & **$0.0\%$ OCR degradation** | Exact pixel diff $\|I_{\text{final}} - I_{\text{orig}}\|_{L_1}$ restricted to eroded $M_{\text{bubble}}$ interior. |
| **Line-Art Sharpness Preservation** | Structural Similarity (SSIM) and Edge Gradient Preservation on ink pixels ($I_{\text{orig}} < 50$) | **Edge-SSIM $\ge 0.985$** | Sobel gradient correlation between original 600-DPI scan and final composited output. |
| **Throughput on 8GB RTX 4060** | End-to-end processing speed per standard 5-panel manga page (FP8 TensorRT + Panel Batching) | **$3.5 - 5.2\text{ pages/min}$** ($\sim 11 - 17\text{ sec/page}$; full 20-page chapter in $<5\text{ min}$) | Wall-clock timing across a 20-page B&W chapter with Peak VRAM $\le 7.2\text{ GB}$. |
| **Visual Fidelity & Human Preference** | Fréchet Inception Distance (FID) on Danbooru/Manga109 validation splits & 2AFC user study | **FID $< 14.8$** and **$\ge 85\%$ human preference** over unguided ControlNet | Benchmarked against official डिजिटल colored editions (e.g., Shueisha Digital Colored Comics). |

### 4.2 Failure Modes, Root Causes & Exact Engineering Mitigations

| Failure Mode | Visual Symptom & Root Cause | Exact Engineering Mitigation in MangaIRO-Studio |
| :--- | :--- | :--- |
| **1. Chibi / Super-Deformed (SD) Face Identity Mismatch** | When a character shifts into a comedic *chibi* or exaggerated shocked expression, [InsightFace](https://github.com/deepinsight/insightface) fails to detect a face and [DINOv2](https://github.com/facebookresearch/dinov2) cosine similarity drops below threshold ($<0.65$), causing a wrong palette or new cluster spawn. | **Speaker-Graph & Spatial Fallback:** Query [Magi v2/v3](https://github.com/ragavsachdeva/magi)'s intra-page character-cluster graph and speaker-to-text links first; if the chibi character's speech bubble continues dialogue from the previous panel's speaker, or if clothing HSV/screentone ratio + outfit token similarity matches an active character already present in the current `SceneGroup`, lower the Qdrant visual similarity threshold to $0.52$ and bypass face-ID weighting ($\mathbb{I}_{\text{face}} = 0$). Also supply [MangaNinja](https://github.com/ali-vilab/MangaNinjia) with 3–5 anatomical point-control coordinates (hair center, collar, sleeve) rather than relying on global shape alignment. |
| **2. Crowded Multi-Character Panels Bleeding Colors** | In action scenes or group shots where two characters overlap (e.g., Character A's blonde hair bleeds onto Character B's dark coat), global IP-Adapter conditioning mixes both characters' palettes across the entire panel. | **Strict Regional Cross-Attention Masking + Paint-Bucket Pre-Fill:** Partition the U-Net cross-attention layers using [Regional-Prompting-FLUX](https://github.com/instantX-research/Regional-Prompting-FLUX) / [Attention Couple](https://github.com/rei-koshka/ComfyUI-ComfyCouple) with mutually exclusive binary masks $M_{\text{char}}^{(A)}, M_{\text{char}}^{(B)}$ dilated by 0px and separated by a 2px boundary barrier. For tightly entangled limbs, run [DACoN](https://github.com/kzmngt/DACoN) first to assign discrete flat color fills to closed line-art segments, then run low-strength ($0.45$ denoise) ControlNet-Tile shading so colors cannot cross closed ink contours. |
| **3. Moiré Patterns & Checkerboard Artifacts on Heavy Screentones** | Downsampling high-frequency manga halftone dots (e.g., 60 LPI angled dot screens) to $512 \times 512$ or $1024 \times 1024$ for the diffusion U-Net creates severe aliasing interference waves and rainbow Moiré fringes in the colorized output. | **Pre-Diffusion Descreening + Post-Diffusion Luminance Re-Application:** Never feed raw downsampled halftone dots into the diffusion encoder. In Stage 1, pass the high-DPI crop through [ScreenVAE](https://github.com/msxie92/ScreenStyle) / [MangaRestoration](https://github.com/msxie92/MangaRestoration) or a 2D FFT spectral peak-suppression filter + bilateral filter to convert periodic dot grids into smooth grayscale shading before resizing for diffusion. In Stage 5, blend the smooth color $(a^*, b^*)$ chrominance back over either the descreened luminance or the original high-DPI halftone pattern at native 600 DPI where no downsampling aliasing occurs. |
| **4. Unclosed Contour Bleed & Floating SFX Halo Corruption** | Dramatic hand-drawn speedlines, broken ink contours, or large unboxed katakana sound effects (SFX) drawn directly over backgrounds get partially colored over or develop muddy halos around the strokes. | **Morphological Distance-Transform Matting & Contour Completion:** Extract floating SFX via [comic-text-detector](https://github.com/dmMaze/comic-text-detector)'s DBNet head + connected components on thick strokes. Generate an exact stroke mask $M_{\text{sfx}}$ and a 4px white-outline border mask $M_{\text{halo}}$ (common in manga SFX), inpainting the underlying panel via `cv2.inpaint` (Telea) *before* colorizing the background, and then alpha-compositing the crisp original SFX + white halo back on top in Stage 5. |

---

## 5. Complete Reference Index of Models, Papers & Libraries

* **Line-Art & Reference Colorization Models:**
  * [MangaNinja: Line Art Colorization with Precise Reference Following (CVPR 2025 Highlight — GitHub)](https://github.com/ali-vilab/MangaNinjia) | [arXiv:2501.08332](https://arxiv.org/abs/2501.08332)
  * [DACoN: DINO for Anime Paint Bucket Colorization with Any Number of Reference Images (ICCV 2025 — GitHub)](https://github.com/kzmngt/DACoN) | [arXiv:2509.14685](https://arxiv.org/abs/2509.14685)
  * [LVCD: Reference-based Lineart Video Colorization with Diffusion Models (SIGGRAPH Asia 2024 — GitHub)](https://github.com/luckyhzt/LVCD) | [arXiv:2409.12960](https://arxiv.org/abs/2409.12960)
  * [MangaDiT: Reference-Guided Line Art Colorization with Diffusion Transformers (arXiv:2508.09709)](https://arxiv.org/html/2508.09709v1)
* **Diffusion Backbones, ControlNets & Identity/Regional Conditioning:**
  * [Stability AI SDXL Base 1.0 (Hugging Face)](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
  * [Black Forest Labs FLUX.1-dev (Hugging Face)](https://huggingface.co/black-forest-labs/FLUX.1-dev)
  * [xinsir/controlnet-union-sdxl-1.0 Promax (Hugging Face)](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0)
  * [Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0 (Hugging Face)](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0)
  * [Tencent AI Lab IP-Adapter (GitHub)](https://github.com/tencent-ailab/IP-Adapter) | [h94/IP-Adapter-FaceID (Hugging Face)](https://huggingface.co/h94/IP-Adapter-FaceID)
  * [StoryDiffusion: Consistent Self-Attention for Long-Range Image and Video Generation (NeurIPS 2024 — GitHub)](https://github.com/HVision-NKU/StoryDiffusion) | [arXiv:2405.01434](https://arxiv.org/abs/2405.01434)
  * [Regional-Prompting-FLUX (InstantX Research — GitHub)](https://github.com/instantX-research/Regional-Prompting-FLUX) | [ComfyUI-ComfyCouple (GitHub)](https://github.com/rei-koshka/ComfyUI-ComfyCouple)
  * [MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation (GitHub)](https://github.com/omerbt/MultiDiffusion) | [ComfyUI-TiledDiffusion (GitHub)](https://github.com/shiimizu/ComfyUI-TiledDiffusion)
* **Manga Segmentation, OCR, Screentone & Re-Identification:**
  * [Magi: The Manga Whisperer (GitHub)](https://github.com/ragavsachdeva/magi) | [Magi v2 (Hugging Face)](https://huggingface.co/ragavsachdeva/magiv2) | [Magi v3 (Hugging Face)](https://huggingface.co/ragavsachdeva/magiv3) | [arXiv:2401.10224](https://arxiv.org/abs/2401.10224) | [arXiv:2408.00298](https://huggingface.co/papers/2408.00298)
  * [Ultralytics YOLO11 & RT-DETR (GitHub)](https://github.com/ultralytics/ultralytics) | [Official RT-DETR (GitHub)](https://github.com/lyuwenyu/RT-DETR) | [YOLO11 vs RT-DETR Docs](https://docs.ultralytics.com/compare/rtdetr-vs-yolo11)
  * [comic-text-detector (GitHub)](https://github.com/dmMaze/comic-text-detector) | [SafeTensors Weights (Hugging Face)](https://huggingface.co/mayocream/comic-text-detector)
  * [SkyTNT/anime-segmentation (GitHub)](https://github.com/SkyTNT/anime-segmentation) | [SAM2-UNet (GitHub)](https://github.com/WZH0120/SAM2-UNet)
  * [ScreenStyle / ScreenVAE (GitHub)](https://github.com/msxie92/ScreenStyle) | [MangaRestoration (GitHub)](https://github.com/msxie92/MangaRestoration)
  * [Facebook Research DINOv2 (GitHub)](https://github.com/facebookresearch/dinov2) | [DeepInsight InsightFace (GitHub)](https://github.com/deepinsight/insightface)
* **Vector Database, PDF Reconstruction & 8GB VRAM Optimization:**
  * [Qdrant Vector Search Engine (GitHub)](https://github.com/qdrant/qdrant) | [qdrant-client Python SDK (GitHub)](https://github.com/qdrant/qdrant-client)
  * [pypdfium2 (GitHub)](https://github.com/pypdfium2-team/pypdfium2) | [pypdfium2 (PyPI)](https://pypi.org/project/pypdfium2/)
  * [img2pdf Lossless Raster-to-PDF (PyPI)](https://pypi.org/project/img2pdf/)
  * [pikepdf Python/QPDF Library (GitHub)](https://github.com/pikepdf/pikepdf) | [WeasyPrint (PyPI)](https://pypi.org/project/weasyprint/)
  * [Torch-TensorRT Quantization Docs (FP8/INT8)](https://docs.pytorch.org/TensorRT/user_guide/shapes_precision/quantization.html) | [NVIDIA TensorRT Model-Optimizer for Diffusers (GitHub)](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/diffusers/README.md) | [diffusers-torchao (GitHub)](https://github.com/sayakpaul/diffusers-torchao)
