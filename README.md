# MangaIRO-Studio

**End-to-End Volume-Scale Manga PDF/CBZ Colorization & Lossless PDF Reconstruction Pipeline**

`MangaIRO-Studio` upgrades single-panel GAN colorizers into a 6-stage **PDF/CBZ-to-PDF** production studio designed for **8GB VRAM consumer GPUs** (RTX 4060 Laptop GPU via Ada FP8 quantization) and high-VRAM workstations:

1. **Stage 1 (`stage1_ingest.py`) — High-DPI Ingestion, Double-Page Spread Stitching & Descreening:** Extracts 300–600 DPI pages from `.cbz`/`.pdf`, detects & stitches split right-to-left double-page spreads $[P_{2k+1} \parallel P_{2k}]$ via inner-margin gutter continuity ($<8\%$ white pixels, $\rho > 0.65$), and suppresses periodic halftone screentone dots via 2D FFT spectral notch filtering (`descreen_halftone_fft`) and `ScreenVAE`.
2. **Stage 2 (`stage2_masks.py`) — Multi-Modal Segmentation & Binary Mask Algebra:** Topological R2L reading-order panel DAGs (`Magi v3`), pixel-exact flood-filled speech-bubble masks (`comic-text-detector`), character masks (`anime-segmentation`), and exact panel background mask algebra $M_{\text{bg}}^{(m)} = M_{\text{panel}}^{(m)} \setminus (M_{\text{bubble}} \cup \bigcup M_{\text{char}}^{(k)})$.
3. **Stage 3 (`stage3_reid.py`) — Cross-Page Character Clustering & Qdrant Palette Lookup:** Weighted multi-vector cosine similarity ($0.55\text{ Magi} + 0.30\text{ DINOv2} + 0.15\text{ Face}$) with Chibi/SD speaker-graph fallback (`0.52` threshold, face bypass), EMA cluster centroid updates ($\alpha = 0.1$), crop quality heuristic $Q(c_k)$, and *kantō-karā* official color page harvesting.
4. **Stage 4 (`stage4_colorize.py`) — Dual-Path FP8 Colorization & Scene Continuity:** Two-Phase sequential VRAM offloading ($\le 7.2\text{ GB}$ peak), resolution-bucketed panel batching (`512x512 B=4`, `512x768 B=2`, `1024x1024 B=1`), Reinhard CIE $L^*a^*b^*$ scene illuminant transfer ($\lambda = 0.35$), and `MangaNinja` / `DACoN` / `SDXL ControlNet-Union` FP8 pipeline skeleton.
5. **Stage 5 (`stage5_composite.py`) — CIE $L^*a^*b^*$ Luminance Line-Art Fusion & 0.0% Bleed Bubble Compositing:** Modulates luminance via $L_{\text{final}} = L_{\text{color}} \cdot (I_{\text{line}}/255)^{1.15}$ and performs hard binary restoration of speech bubbles and gutters ($I_{\text{final}} = M_{\text{preserve}} \cdot I_{\text{orig}} + (1 - M_{\text{preserve}}) \cdot I_{\text{fused}}$), guaranteeing **$\bar{C}_{ab} = 0.00$ chroma bleed** inside speech balloons.
6. **Stage 6 (`stage6_pdf.py`) — Lossless Print-Ready PDF Reconstruction:** Embeds lossless PNG streams at 300 DPI via `img2pdf` and injects `/ViewerPreferences {"/Direction": "/R2L"}`, `/PageLayout "/TwoPageRight"`, and chapter `/Outlines` bookmarks via `pikepdf`.

---

## Quickstart (with `uv`)

```bash
# Run the test suite
uv run pytest

# Run the end-to-end 6-stage synthetic manga chapter demo
uv run python -m mangairo_studio.cli --demo
```

## Documentation
* [`07_MangaIRO_Studio_Specification.md`](./07_MangaIRO_Studio_Specification.md) — Full architectural specification, literature references, failure modes, and benchmarks.
* [`DESIGN_SPEC.md`](./DESIGN_SPEC.md) — Mathematical invariants, Two-Phase 8GB VRAM offloading layout, and `TODO(agent)` continuation matrix.
