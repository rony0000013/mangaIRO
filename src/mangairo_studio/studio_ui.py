"""Interactive local web Studio UI for customizing MangaIRO-Studio color aesthetics and running jobs."""

from __future__ import annotations

import json
import mimetypes
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

STYLE_PRESETS: List[Dict[str, str]] = [
    {
        "name": "Vivid Anime Film",
        "prompt": "Full-color vivid anime film illustration with rich natural cinema lighting, crisp cel shading gradients, lush vibrant foliage, clear atmospheric skies, and warm realistic skin tones.",
    },
    {
        "name": "Edo Painterly Watercolor",
        "prompt": "Painterly historical Japanese anime film aesthetic inspired by traditional ukiyo-e and cinema gouache, rich organic mineral pigments, sunlit golden hour warmth, deep indigo and forest-green garments.",
    },
    {
        "name": "Vibrant Shonen Cel-Shaded",
        "prompt": "Modern high-budget TV anime cel-shaded style with saturated punchy colors, bright dramatic rim lighting, vivid skies, and clean high-contrast anime hair highlights.",
    },
    {
        "name": "Moody Dark Fantasy",
        "prompt": "Dark atmospheric cinema color palette with moody steel-blue shadows, muted crimson accents, cool twilight rim light, weathered textures, and dramatic chiaroscuro depth.",
    },
    {
        "name": "Soft Webtoon Daylight",
        "prompt": "Clean bright full-color Korean webtoon digital painting style with smooth pastel-to-rich gradients, luminous peach skin tones, soft diffused daylight, and crisp modern garment colors.",
    },
]


def render_studio_html(
    default_models_dir: str = r"D:\models",
    default_output_dir: str = r"output\studio_colorized",
    default_style: str = "",
) -> str:
    """Render the self-contained Studio HTML/CSS/JS frontend with customizable look & aesthetic text field."""
    presets_json = json.dumps(STYLE_PRESETS)
    initial_style = default_style or STYLE_PRESETS[0]["prompt"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MangaIRO Studio — Custom Colorization Workbench</title>
<style>
  :root {{
    --bg: #0f1219; --card: #171c26; --border: #2a3242; --fg: #edf1f7;
    --muted: #93a0b8; --accent: #58a6ff; --accent2: #3fb950; --warn: #f78166;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--fg); }}
  header {{ padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #131722; }}
  header h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.3px; }}
  header span {{ color: var(--muted); font-size: 13px; }}
  main {{ max-width: 1180px; margin: 24px auto; padding: 0 20px; display: grid; grid-template-columns: 440px 1fr; gap: 22px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
  label {{ display: block; font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; margin: 12px 0 6px; }}
  input, select, textarea {{ width: 100%; background: #0d1017; color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; font-family: inherit; }}
  textarea {{ min-height: 106px; resize: vertical; line-height: 1.45; }}
  .row {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{ background: #212836; color: #c7d2e4; border: 1px solid var(--border); border-radius: 16px; padding: 5px 11px; font-size: 11.5px; cursor: pointer; }}
  .chip:hover {{ border-color: var(--accent); color: #fff; }}
  button.primary {{ width: 100%; margin-top: 16px; padding: 12px; border: 0; border-radius: 8px; background: linear-gradient(135deg, #3b82f6, #2563eb); color: #fff; font-weight: 700; font-size: 14px; cursor: pointer; }}
  button.primary:disabled {{ opacity: 0.55; cursor: not-allowed; }}
  .status-pill {{ display: inline-block; padding: 4px 10px; border-radius: 14px; font-size: 12px; font-weight: 600; background: #212836; }}
  .progress-wrap {{ width: 100%; height: 8px; background: #0d1017; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; margin: 10px 0 6px; }}
  .progress-fill {{ height: 100%; width: 0%; background: linear-gradient(90deg, #3b82f6, #3fb950); transition: width 0.25s ease; }}
  .progress-meta {{ display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); margin-bottom: 10px; }}
  pre {{ background: #0d1017; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 12px; overflow: auto; max-height: 220px; color: #c9d1d9; }}
  .gallery {{ display: grid; grid-template-columns: 1fr; gap: 14px; margin-top: 14px; }}
  .gallery img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
  @media (max-width: 900px) {{ main {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>MangaIRO Studio — Generative Colorization Workbench</h1>
  <span>FLUX.3 Image Klein (Hybrid GGUF/INT8) + Qwen3-VL-4B + Magi v3 + DINOv3</span>
</header>
<main>
  <section class="panel">
    <label for="inputPath">Input Manga (PDF / CBZ / Page Folder)</label>
    <input id="inputPath" type="text" placeholder="D:\\Manga\\Vagabond Volume 1 (Eng).pdf" value="" />

    <label for="stylePrompt">Look, Colors &amp; Aesthetic Customization</label>
    <textarea id="stylePrompt" placeholder="Describe desired palette, lighting, cel-shading vs watercolor feel, hair/atmosphere mood...">{initial_style}</textarea>
    <div class="chips" id="presetChips"></div>

    <label for="outputDir">Output Directory</label>
    <input id="outputDir" type="text" value="{default_output_dir}" />

    <label for="modelsDir">Models Root Directory</label>
    <input id="modelsDir" type="text" value="{default_models_dir}" />

    <div class="row">
      <div>
        <label for="steps">Steps</label>
        <input id="steps" type="number" min="4" max="24" value="12" />
      </div>
      <div>
        <label for="maxSide">Max Side</label>
        <input id="maxSide" type="number" min="512" max="1024" step="64" value="768" />
      </div>
      <div>
        <label for="maxPages">Max Pages</label>
        <input id="maxPages" type="number" min="1" placeholder="All" />
      </div>
    </div>

    <div class="row2">
      <div>
        <label for="quantMode">Quantization Mode</label>
        <select id="quantMode">
          <option value="hybrid" selected>hybrid (Q4_K Enc + INT8 DiT)</option>
          <option value="gguf">gguf (Lowest VRAM Q4_K)</option>
          <option value="int8">int8 (Native INT8)</option>
        </select>
      </div>
      <div>
        <label for="chunkSize">Chunk Size</label>
        <input id="chunkSize" type="number" min="4" max="48" value="20" />
      </div>
    </div>

    <label for="colorBlendMode">Base Page Preservation (Stage 5 Blend)</label>
    <select id="colorBlendMode">
      <option value="hybrid" selected>hybrid (Lock ink/shading to scan + tint flat white)</option>
      <option value="chroma_lock">chroma_lock (Strict color-only blend)</option>
      <option value="multiply">multiply (Legacy smoothstep multiply)</option>
    </select>

    <button id="runBtn" class="primary">Start Colorization Job</button>
  </section>

  <section class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong style="font-size:15px;">Live Pipeline Status &amp; Results</strong>
      <span id="statusBadge" class="status-pill">Idle</span>
    </div>
    <div class="progress-wrap"><div id="progressBar" class="progress-fill"></div></div>
    <div class="progress-meta">
      <span id="stageLabel">Stage: idle</span>
      <span id="progressPct">0%</span>
    </div>
    <p id="statusDetail" style="color:var(--muted); font-size:13px; margin:4px 0 12px;">
      Enter a manga path and customize the look &amp; aesthetic prompt on the left to begin.
    </p>
    <pre id="metricsBox">Waiting for job telemetry...</pre>
    <div id="gallery" class="gallery"></div>
  </section>
</main>
<script>
const presets = {presets_json};
const chipsEl = document.getElementById('presetChips');
const styleEl = document.getElementById('stylePrompt');
presets.forEach(p => {{
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'chip';
  b.textContent = p.name;
  b.onclick = () => {{ styleEl.value = p.prompt; }};
  chipsEl.appendChild(b);
}});

let pollTimer = null;
async function pollStatus() {{
  const res = await fetch('/api/status');
  const st = await res.json();
  document.getElementById('statusBadge').textContent = st.state.toUpperCase();
  document.getElementById('statusDetail').textContent = st.message || '';
  const pct = Math.max(0, Math.min(100, Math.round((Number(st.progress || 0)) * 100)));
  document.getElementById('progressBar').style.width = pct + '%';
  document.getElementById('progressPct').textContent = pct + '%';
  document.getElementById('stageLabel').textContent = 'Stage: ' + (st.stage || st.state);
  document.getElementById('runBtn').disabled = (st.state === 'running');
  if (st.report) {{
    document.getElementById('metricsBox').textContent = JSON.stringify(st.report, null, 2);
    const gal = document.getElementById('gallery');
    gal.innerHTML = '';
    (st.previews || []).forEach(p => {{
      const img = document.createElement('img');
      img.src = '/api/image?path=' + encodeURIComponent(p);
      img.alt = p;
      gal.appendChild(img);
    }});
  }}
  if (st.state !== 'running' && pollTimer) {{
    clearInterval(pollTimer);
    pollTimer = null;
  }}
}}

document.getElementById('runBtn').onclick = async () => {{
  const payload = {{
    input_path: document.getElementById('inputPath').value.trim(),
    style_prompt: styleEl.value.trim(),
    output_dir: document.getElementById('outputDir').value.trim(),
    models_dir: document.getElementById('modelsDir').value.trim(),
    steps: Number(document.getElementById('steps').value || 12),
    max_side: Number(document.getElementById('maxSide').value || 768),
    max_pages: document.getElementById('maxPages').value ? Number(document.getElementById('maxPages').value) : null,
    quant_mode: document.getElementById('quantMode').value || 'hybrid',
    chunk_size: Number(document.getElementById('chunkSize').value || 20),
    color_blend_mode: document.getElementById('colorBlendMode').value || 'hybrid',
  }};
  if (!payload.input_path) {{
    alert('Please provide an input PDF, CBZ, or folder path.');
    return;
  }}
  const res = await fetch('/api/start', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload),
  }});
  if (!res.ok) {{
    const err = await res.json();
    alert(err.error || 'Failed to start job');
    return;
  }}
  if (!pollTimer) pollTimer = setInterval(pollStatus, 1500);
  pollStatus();
}};
pollStatus();
</script>
</body>
</html>
"""


_VALID_QUANT_MODES = {"hybrid", "gguf", "int8", "auto"}
_VALID_BLEND_MODES = {"hybrid", "chroma_lock", "multiply"}


class StudioJobManager:
    """Thread-safe background job controller for Studio UI requests."""

    def __init__(self, initial_output_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.state: str = "idle"
        self.stage: str = "idle"
        self.progress: float = 0.0
        self.message: str = "Ready."
        self.report: Optional[Dict[str, Any]] = None
        self.previews: List[str] = []
        self.active_output_dir: Optional[Path] = (
            Path(initial_output_dir).resolve() if initial_output_dir is not None else None
        )

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "stage": self.stage,
                "progress": self.progress,
                "message": self.message,
                "report": self.report,
                "previews": list(self.previews),
                "output_dir": str(self.active_output_dir) if self.active_output_dir else None,
            }

    def is_image_path_allowed(self, candidate: Path) -> bool:
        """Allow serving preview images only from inside the active job output directory."""
        with self._lock:
            base = self.active_output_dir
        if base is None:
            return False
        try:
            resolved_base = base.resolve()
            resolved_cand = candidate.resolve()
            return resolved_cand.is_relative_to(resolved_base)
        except (OSError, ValueError):
            return False

    def start_job(self, params: Dict[str, Any]) -> bool:
        raw_quant = str(params.get("quant_mode", "hybrid")).strip().lower()
        quant_mode = raw_quant if raw_quant in _VALID_QUANT_MODES else "hybrid"
        raw_blend = str(params.get("color_blend_mode", "hybrid")).strip().lower()
        color_blend_mode = raw_blend if raw_blend in _VALID_BLEND_MODES else "hybrid"
        out_dir = Path(params["output_dir"]).resolve()

        with self._lock:
            if self.state == "running":
                return False
            self.state = "running"
            self.stage = "starting"
            self.progress = 0.0
            self.message = f"Processing {params['input_path']}..."
            self.report = None
            self.previews = []
            self.active_output_dir = out_dir

        def _on_progress(event: Dict[str, Any]) -> None:
            with self._lock:
                if "stage" in event:
                    self.stage = str(event["stage"])
                if "progress" in event:
                    self.progress = float(max(0.0, min(1.0, event["progress"])))
                if event.get("message"):
                    self.message = str(event["message"])

        def _worker() -> None:
            from mangairo_studio.cli import run_chapter_pipeline

            try:
                rep = run_chapter_pipeline(
                    input_path=Path(params["input_path"]),
                    output_dir=out_dir,
                    models_dir=Path(params["models_dir"]) if params.get("models_dir") else None,
                    steps=int(params.get("steps", 12)),
                    max_side=int(params.get("max_side", 768)),
                    max_pages=params.get("max_pages"),
                    style_prompt=str(params.get("style_prompt", "")),
                    quant_mode=quant_mode,  # type: ignore[arg-type]
                    chunk_size=int(params.get("chunk_size", 20)),
                    color_blend_mode=color_blend_mode,  # type: ignore[arg-type]
                    progress_callback=_on_progress,
                )
                previews: List[str] = []
                cs = rep.get("cast_sheet_path")
                if cs and Path(cs).exists():
                    previews.append(str(Path(cs).resolve()))
                comp_dir = out_dir / "comparisons"
                if comp_dir.exists():
                    for p in sorted(comp_dir.glob("comparison_page_*.png"))[:8]:
                        previews.append(str(p.resolve()))
                with self._lock:
                    self.state = "completed"
                    self.stage = "complete"
                    self.progress = 1.0
                    self.message = f"Finished {rep.get('num_input_pages', 0)} pages in {rep.get('total_duration_sec', 0)}s."
                    self.report = rep
                    self.previews = previews
            except Exception as exc:
                traceback.print_exc()
                with self._lock:
                    self.state = "failed"
                    self.stage = "failed"
                    self.message = f"Error: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return True


def make_studio_handler(manager: StudioJobManager, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    """Create the HTTP handler bound to `manager` with strict `/api/image` path containment."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if parsed.path == "/api/status":
                self._send_json(200, manager.snapshot())
                return
            if parsed.path == "/api/image":
                qs = parse_qs(parsed.query)
                raw_path = (qs.get("path") or [""])[0]
                if not raw_path:
                    self._send_json(403, {"error": "Forbidden: missing image path"})
                    return
                img_path = Path(raw_path).resolve()
                if not manager.is_image_path_allowed(img_path):
                    self._send_json(403, {"error": "Forbidden: path outside active output directory"})
                    return
                if not img_path.exists() or img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    self._send_json(404, {"error": "Image not found"})
                    return
                mime, _ = mimetypes.guess_type(str(img_path))
                data = img_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime or "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/start":
                self._send_json(404, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(raw.decode("utf-8"))
            if not manager.start_job(params):
                self._send_json(409, {"error": "A job is already running."})
                return
            self._send_json(202, {"started": True})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def launch_studio_ui(
    port: int = 8765,
    default_models_dir: str = r"D:\models",
    default_output_dir: str = r"output\studio_colorized",
    default_style: str = "",
) -> None:
    """Start the local MangaIRO Studio HTTP workbench server."""
    manager = StudioJobManager(initial_output_dir=Path(default_output_dir))
    html_bytes = render_studio_html(
        default_models_dir=default_models_dir,
        default_output_dir=default_output_dir,
        default_style=default_style,
    ).encode("utf-8")
    handler_cls = make_studio_handler(manager, html_bytes)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
    print(f"MangaIRO Studio Web UI listening at http://127.0.0.1:{port} (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
