"""Run from the repository root: python -m frontend_gui.ui.serve_facekey"""
import json
from threading import Lock
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from .bridge import response

SITE = Path(__file__).parent / "facekey"

pipeline_lock = Lock()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def do_GET(self):
        if self.path == "/frame.js":
            data = (SITE.parents[1] / "camera/frame.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.end_headers()
            self.wfile.write(data)
        else:
            super().do_GET()

    def do_POST(self):
        action = self.path.removeprefix("/api/")
        if action not in ("verify", "enroll"):
            self.send_error(404)
            return
        if self.headers.get("X-FaceKey") != "1" or self.headers.get("Origin") != f"http://{self.headers.get('Host')}" or self.headers.get("Host") not in ("localhost:5190", "127.0.0.1:5190"):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 15_000_256:
                self.send_error(413)
                return
            args = json.loads(self.rfile.read(size))
            if not isinstance(args, list):
                raise ValueError
        except (TypeError, ValueError):
            self.send_error(400)
            return
        with pipeline_lock:
            payload = json.dumps(response(action, args), allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5190), Handler).serve_forever()

