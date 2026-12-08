"""
SuperSRE — Official Superlinked Inference Engine (SIE) Agent Client
Uses sie-sdk (https://github.com/superlinked/sie) primitives:
  1. POST /v1/encode/:model   — Dense/multi-space embeddings
  2. POST /v1/score/:model    — Cross-encoder query-document reranking
  3. POST /v1/extract/:model  — GLiNER zero-shot SRE entity extraction
"""

from __future__ import annotations
import json
import os
import urllib.request
from typing import Any

try:
    from sie_sdk import SIEClient  # type: ignore
    from sie_sdk.types import Item  # type: ignore
except ImportError:  # Fallback thin HTTP client matching exact SIE REST schema
    SIEClient = None  # type: ignore
    Item = None  # type: ignore


DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_EXTRACT_MODEL = "urchade/gliner_multi-v2.1"
SRE_ENTITY_LABELS = ["error_code", "subsystem", "runtime_version", "failure_mode"]


class SuperlinkedSieHttpBridge:
    """Zero-dependency HTTP bridge strictly matching Superlinked SIE /v1/* endpoints."""

    def __init__(self, base_url: str | None = None, timeout_sec: float = 15.0) -> None:
        self.base_url = (base_url or os.environ.get("SIE_BASE_URL", "http://localhost:8080")).rstrip("/")
        self.timeout_sec = timeout_sec

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def encode(self, text: str, model: str = DEFAULT_EMBED_MODEL) -> dict[str, Any]:
        if SIEClient is not None and Item is not None:
            client = SIEClient(self.base_url)
            return client.encode(model, Item(text=text))
        return self._post(f"/v1/encode/{model}", {"text": text})

    def score(
        self,
        query_text: str,
        documents: list[str],
        model: str = DEFAULT_RERANK_MODEL,
    ) -> dict[str, Any]:
        if SIEClient is not None and Item is not None:
            client = SIEClient(self.base_url)
            return client.score(
                model=model,
                query=Item(text=query_text),
                items=[Item(text=d) for d in documents],
            )
        return self._post(
            f"/v1/score/{model}",
            {
                "query": {"text": query_text},
                "items": [{"text": d} for d in documents],
            },
        )

    def extract(
        self,
        text: str,
        labels: list[str] | None = None,
        model: str = DEFAULT_EXTRACT_MODEL,
    ) -> dict[str, Any]:
        target_labels = labels or SRE_ENTITY_LABELS
        if SIEClient is not None and Item is not None:
            client = SIEClient(self.base_url)
            return client.extract(model=model, item=Item(text=text), labels=target_labels)
        return self._post(
            f"/v1/extract/{model}",
            {"text": text, "labels": target_labels},
        )
