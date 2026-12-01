"""Download pinned YOLOv8n ONNX model weights and verify SHA-256 checksum."""

import hashlib
import logging
import urllib.request
from pathlib import Path

from app.config import Settings, get_settings
from app.core.logging import configure_logging

LOGGER = logging.getLogger(__name__)
CHUNK_SIZE_BYTES = 65536


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE_BYTES):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_checksum(file_path: Path, expected_sha256: str) -> None:
    """Validate file SHA-256 digest and raise ValueError on mismatch."""
    actual = compute_sha256(file_path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        file_path.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch: expected {expected}, got {actual}")


def download_weights(settings: Settings | None = None, force: bool = False) -> Path:
    """Download pinned ONNX model weights if absent and verify SHA-256 checksum."""
    cfg = settings or get_settings()
    target_path = cfg.onnx_model_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file() and not force:
        verify_checksum(target_path, cfg.yolo_weights_sha256)
        LOGGER.info("Verified existing weights at %s", target_path)
        return target_path
    tmp_path = target_path.with_suffix(".onnx.part")
    LOGGER.info("Downloading ONNX weights from %s", cfg.yolo_weights_url)
    urllib.request.urlretrieve(cfg.yolo_weights_url, tmp_path)
    verify_checksum(tmp_path, cfg.yolo_weights_sha256)
    tmp_path.replace(target_path)
    LOGGER.info("Downloaded and verified weights at %s", target_path)
    return target_path


def main() -> None:
    """CLI entrypoint to download and verify YOLOv8n ONNX weights."""
    cfg = get_settings()
    configure_logging(cfg.log_level)
    download_weights(cfg)


if __name__ == "__main__":
    main()
