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
  input, textarea {{ width: 100%; background: #0d1017; color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 13px; font-family: inherit; }}
  textarea {{ min-height: 106px; resize: vertical; line-height: 1.45; }}
  .row {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{ background: #212836; color: #c7d2e4; border: 1px solid var(--border); border-radius: 16px; padding: 5px 11px; font-size: 11.5px; cursor: pointer; }}
  .chip:hover {{ border-color: var(--accent); color: #fff; }}
  button.primary {{ width: 100%; margin-top: 16px; padding: 12px; border: 0; border-radius: 8px; background: linear-gradient(135deg, #3b82f6, #2563eb); color: #fff; font-weight: 700; font-size: 14px; cursor: pointer; }}
  button.primary:disabled {{ opacity: 0.55; cursor: not-allowed; }}
  .status-pill {{ display: inline-block; padding: 4px 10px; border-radius: 14px; font-size: 12px; font-weight: 600; background: #212836; }}
  pre {{ background: #0d1017; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 12px; overflow: auto; max-height: 220px; color: #c9d1d9; }}
  .gallery {{ display: grid; grid-template-columns: 1fr; gap: 14px; margin-top: 14px; }}
  .gallery img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
  @media (max-width: 900px) {{ main {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>MangaIRO Studio — Generative Colorization Workbench</h1>
  <span>FLUX.3 Image Klein + Qwen3-VL-4B + Magi v3 + DINOv3</span>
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
        <input id="steps" type="number" min="4" max="24" value="8" />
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

    <button id="runBtn" class="primary">Start Colorization Job</button>
  </section>

  <section class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong style="font-size:15px;">Live Pipeline Status &amp; Results</strong>
      <span id="statusBadge" class="status-pill">Idle</span>
    </div>
    <p id="statusDetail" style="color:var(--muted); font-size:13px; margin:8px 0 12px;">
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
    steps: Number(document.getElementById('steps').value || 8),
    max_side: Number(document.getElementById('maxSide').value || 768),
    max_pages: document.getElementById('maxPages').value ? Number(document.getElementById('maxPages').value) : null,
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


class StudioJobManager:
    """Thread-safe background job controller for Studio UI requests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state: str = "idle"
        self.message: str = "Ready."
        self.report: Optional[Dict[str, Any]] = None
        self.previews: List[str] = []

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "message": self.message,
                "report": self.report,
                "previews": list(self.previews),
            }

    def start_job(self, params: Dict[str, Any]) -> bool:
        with self._lock:
            if self.state == "running":
                return False
            self.state = "running"
            self.message = f"Processing {params['input_path']}..."
            self.report = None
            self.previews = []

        def _worker() -> None:
            from mangairo_studio.cli import run_chapter_pipeline

            try:
                out_dir = Path(params["output_dir"])
                rep = run_chapter_pipeline(
                    input_path=Path(params["input_path"]),
                    output_dir=out_dir,
                    models_dir=Path(params["models_dir"]) if params.get("models_dir") else None,
                    steps=int(params.get("steps", 8)),
                    max_side=int(params.get("max_side", 768)),
                    max_pages=params.get("max_pages"),
                    style_prompt=str(params.get("style_prompt", "")),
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
                    self.message = f"Finished {rep.get('num_input_pages', 0)} pages in {rep.get('total_duration_sec', 0)}s."
                    self.report = rep
                    self.previews = previews
            except Exception as exc:
                traceback.print_exc()
                with self._lock:
                    self.state = "failed"
                    self.message = f"Error: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return True


def launch_studio_ui(
    port: int = 8765,
    default_models_dir: str = r"D:\models",
    default_output_dir: str = r"output\studio_colorized",
    default_style: str = "",
) -> None:
    """Start the local MangaIRO Studio HTTP workbench server."""
    manager = StudioJobManager()
    html_bytes = render_studio_html(
        default_models_dir=default_models_dir,
        default_output_dir=default_output_dir,
        default_style=default_style,
    ).encode("utf-8")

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
                img_path = Path(raw_path)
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

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"MangaIRO Studio Web UI listening at http://127.0.0.1:{port} (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
