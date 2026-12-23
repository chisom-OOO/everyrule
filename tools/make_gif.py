"""Film the demo page filling in its map. Needs playwright and ffmpeg."""
import functools, http.server, subprocess, tempfile, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p, tempfile.TemporaryDirectory() as d:
    pg = p.chromium.launch().new_page(viewport=dict(width=1230, height=900)); pg.goto(f"http://127.0.0.1:{srv.server_port}/"); pg.wait_for_timeout(500)
    pg.add_style_tag(content=".tools,#best,.said{display:none!important}header{display:none}.bench{padding:18px 22px}")
    pg.evaluate("w.reset(); at = LOOK - 1; playing = 1; draw()")
    box = pg.query_selector(".bench").bounding_box(); k = 0; step = 9.0
    for f in range(118):
        if f >= 46: step *= 1.075
        pg.evaluate("n => { const to = Math.min(N, at + n); w.run(s, p, cost, at, to); at = to; w.profit(p[to - 1], z); if (to === N) playing = 0; paint(); draw(); }", round(step))
        pg.screenshot(path=f"{d}/{k:03d}.jpg", type="jpeg", quality=92, clip=box); k += 1
    for _ in range(26):
        subprocess.run(["cp", f"{d}/{k-1:03d}.jpg", f"{d}/{k:03d}.jpg"]); k += 1
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "14", "-i", f"{d}/%03d.jpg", "-vf", "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=200:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", str(ROOT / "assets/demo.gif")], check=True)
