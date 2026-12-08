"""Contract verification tests for SuperSRE Superlinked Inference Engine (SIE) client."""

from __future__ import annotations
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sre_sie_client import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_RERANK_MODEL,
    SRE_ENTITY_LABELS,
    SuperlinkedSieHttpBridge,
)


class _SieContractServerHandler(BaseHTTPRequestHandler):
    recorded_paths: list[str] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _SieContractServerHandler.recorded_paths.append(self.path)

        if self.path.startswith("/v1/encode/"):
            assert isinstance(body.get("text"), str) and len(body["text"]) > 0
            resp = {"dense": [0.12, -0.04, 0.99], "dimensions": 384}
        elif self.path.startswith("/v1/score/"):
            assert isinstance(body.get("query", {}).get("text"), str)
            assert isinstance(body.get("items"), list) and len(body["items"]) >= 1
            resp = {
                "scores": [
                    {"item_id": f"item-{idx}", "score": 0.92 - idx * 0.3, "rank": idx}
                    for idx, _ in enumerate(body["items"])
                ]
            }
        elif self.path.startswith("/v1/extract/"):
            assert isinstance(body.get("text"), str)
            assert body.get("labels") == SRE_ENTITY_LABELS
            resp = {
                "entities": [
                    {"text": "OOM crash", "label": "failure_mode", "score": 0.96, "start": 0, "end": 9}
                ]
            }
        else:
            self.send_response(404)
            self.end_headers()
            return

        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class TestSuperlinkedSieContract(unittest.TestCase):
    def test_encode_score_extract_endpoints(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _SieContractServerHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            bridge = SuperlinkedSieHttpBridge(f"http://127.0.0.1:{port}")

            enc = bridge.encode("WebSocket isolate OOM crash in workerd v1.2025")
            self.assertIn("dense", enc)

            rerank = bridge.score(
                "memory leak crash",
                ["OOM crash during WebSocket reconnect", "Docs spelling fix"],
            )
            self.assertEqual(rerank["scores"][0]["rank"], 0)

            ext = bridge.extract("OOM crash in IsolateHeap subsystem v1.2")
            self.assertEqual(ext["entities"][0]["label"], "failure_mode")

            self.assertIn(f"/v1/encode/{DEFAULT_EMBED_MODEL}", _SieContractServerHandler.recorded_paths)
            self.assertIn(f"/v1/score/{DEFAULT_RERANK_MODEL}", _SieContractServerHandler.recorded_paths)
            self.assertIn(f"/v1/extract/{DEFAULT_EXTRACT_MODEL}", _SieContractServerHandler.recorded_paths)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
