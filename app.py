import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from predict import score_url

MODEL_PATH = Path("outputs/best_model.joblib")


class PhishingDashboardHandler(SimpleHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404, "Not Found")
            return

        if not MODEL_PATH.exists():
            self._send_json(400, {"error": "Model not trained yet. Run: python train.py --demo"})
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        url = str(body.get("url", "")).strip()
        if not url:
            self._send_json(400, {"error": "Please provide a non-empty URL."})
            return

        result = score_url(url, str(MODEL_PATH))
        result["source"] = "ml_model"
        self._send_json(200, result)

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), PhishingDashboardHandler)
    print("Dashboard running at http://127.0.0.1:8000 (Ctrl+C to stop)")
    server.serve_forever()
