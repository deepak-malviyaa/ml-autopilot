"""HTTP entry point for a Vertex AI custom prediction container."""

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from threadpoolctl import threadpool_limits

from ml_autopilot.artifacts import GcsStore, canonical_json, event
from ml_autopilot.model import MODEL_FILE, ModelBundle

MAX_BODY = 1_500_000


def handler(bundle: ModelBundle, health: str, predict: str) -> type[BaseHTTPRequestHandler]:
    class RequestHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(60)
            super().setup()

        def send_json(self, status: int, data: dict[str, Any]) -> None:
            body = canonical_json(data)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == health:
                self.send_json(200, {"status": "ready"})
            else:
                self.send_json(404, {"error": "Unknown route"})

        def do_POST(self) -> None:
            if self.path != predict:
                self.send_json(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Expected a non-empty request under the body limit")
                payload = json.loads(self.rfile.read(length))
                instances = payload.get("instances") if isinstance(payload, dict) else None
                if not isinstance(instances, list) or not 1 <= len(instances) <= 1000:
                    raise ValueError("Expected 1 to 1000 instances")
                predictions = bundle.predict(instances)
            except (ValueError, TypeError, OverflowError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            self.send_json(200, {"predictions": predictions})

        def log_message(self, format: str, *args: Any) -> None:
            event("prediction_http", status=args[1] if len(args) > 1 else None)

    return RequestHandler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uri = os.environ["AIP_STORAGE_URI"].rstrip("/")
    bundle = GcsStore().read_object(f"{uri}/{MODEL_FILE}")
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Invalid model artifact")
    if "n_jobs" in bundle.estimator.get_params():
        bundle.estimator.set_params(n_jobs=1)
    port = int(os.environ.get("AIP_HTTP_PORT", "8080"))
    health = os.environ.get("AIP_HEALTH_ROUTE", "/health")
    predict = os.environ.get("AIP_PREDICT_ROUTE", "/predict")
    with threadpool_limits(limits=1), ThreadingHTTPServer(("0.0.0.0", port), handler(bundle, health, predict)) as server:
        event("prediction_server_ready", port=port)
        server.serve_forever()


if __name__ == "__main__":
    main()
