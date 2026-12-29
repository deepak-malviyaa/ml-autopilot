"""Access run artifacts in private Cloud Storage using ADC."""

import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

import joblib
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage

LOGGER = logging.getLogger("ml_autopilot")


def event(name: str, **fields: Any) -> None:
    LOGGER.info(json.dumps({"severity": "INFO", "event": name, **fields}, default=str))


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GcsStore:
    def __init__(self, project: str | None = None):
        self.client = storage.Client(project=project)

    def blob(self, uri: str) -> storage.Blob:
        parts = urlsplit(uri)
        if parts.scheme != "gs" or not parts.netloc or not parts.path.strip("/") or parts.query or parts.fragment:
            raise ValueError("Expected a Cloud Storage object URI")
        return self.client.bucket(parts.netloc).blob(parts.path.lstrip("/"))

    def read_bytes(self, uri: str) -> bytes:
        return self.blob(uri).download_as_bytes()

    def write_once(self, uri: str, data: bytes) -> None:
        blob = self.blob(uri)
        try:
            blob.upload_from_string(data, content_type="application/json", if_generation_match=0)
        except PreconditionFailed:
            if blob.download_as_bytes() != data:
                raise ValueError(f"Conflicting immutable artifact at {uri}. Choose a new run ID.")

    def write_json(self, uri: str, value: Any) -> None:
        self.blob(uri).upload_from_string(canonical_json(value), content_type="application/json")

    def read_json(self, uri: str) -> Any:
        return json.loads(self.read_bytes(uri))

    def write_object(self, uri: str, value: Any) -> None:
        with TemporaryDirectory(prefix="ml-autopilot-") as work:
            file = Path(work) / "artifact.joblib"
            joblib.dump(value, file, compress=3)
            self.blob(uri).upload_from_filename(file, content_type="application/octet-stream")

    def read_object(self, uri: str) -> Any:
        # Joblib deserialization assumes the run/model storage is writable only by trusted identities.
        with TemporaryDirectory(prefix="ml-autopilot-") as work:
            file = Path(work) / "artifact.joblib"
            self.blob(uri).download_to_filename(file)
            return joblib.load(file)
