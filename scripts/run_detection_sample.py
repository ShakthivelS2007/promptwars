"""Run Stage 2 ONNX YOLOv8n + ByteTrack detection and artifact export on a sample clip."""

import argparse
import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from app.config import Settings, get_settings
from app.core.detection import (
    detect_and_track_video,
    load_detector_at_startup,
    resolve_effective_fps,
)
from app.core.export import export_all_artifacts
from app.core.logging import configure_logging

from scripts.download_weights import download_weights

LOGGER = logging.getLogger(__name__)
SAMPLE_IMAGE_URL = (
    "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"
)
SAMPLE_CLIP_DEFAULT = Path("data/samples/sample_clip.mp4")
SAMPLE_OUT_DEFAULT = Path("data/outputs/sample_run")
PAN_WIDTH = 640
PAN_HEIGHT = 480
PAN_FRAMES = 30
PAN_FPS = 10.0


def build_sample_clip(output_path: Path) -> Path:
    """Create a short panning MP4 clip from a public sample image if absent."""
    if output_path.is_file():
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_path = output_path.with_suffix(".jpg")
    if not img_path.is_file():
        LOGGER.info("Downloading sample image from %s", SAMPLE_IMAGE_URL)
        urllib.request.urlretrieve(SAMPLE_IMAGE_URL, img_path)
    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"Failed to read sample image at {img_path}")
    return _render_pan_video(image, output_path)


def _render_pan_video(image: np.ndarray, output_path: Path) -> Path:
    """Render a smooth horizontal pan clip so ByteTrack tracks moving objects."""
    base = cv2.resize(image, (PAN_WIDTH + 120, PAN_HEIGHT), interpolation=cv2.INTER_AREA)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, PAN_FPS, (PAN_WIDTH, PAN_HEIGHT))
    try:
        for idx in range(PAN_FRAMES):
            offset = int((idx / max(1, PAN_FRAMES - 1)) * 120)
            crop = base[:, offset : offset + PAN_WIDTH]
            writer.write(crop)
    finally:
        writer.release()
    return output_path


def run_sample(video_path: Path, output_dir: Path, settings: Settings) -> None:
    """Download weights if needed, run detection/tracking, and export artifacts."""
    download_weights(settings)
    detector = load_detector_at_startup(settings)
    if detector is None:
        raise RuntimeError("Detector failed to load after weights download")
    fps = max(1.0, resolve_effective_fps(video_path, settings) / settings.frame_stride)
    stream = detect_and_track_video(video_path, detector, settings)
    detections, result = export_all_artifacts(stream, output_dir, fps=fps)
    LOGGER.info(
        "Sample export complete: frames=%d detections=%d codec=%s video=%s csv=%s geojson=%s",
        result.frames_written,
        len(detections),
        result.video_codec,
        result.video_path,
        result.csv_path,
        result.geojson_path,
    )


def main() -> None:
    """CLI entrypoint for Stage 2 sample verification."""
    parser = argparse.ArgumentParser(description="Run Stage 2 detection and export sample.")
    parser.add_argument("--video", type=Path, default=None, help="Input MP4 path.")
    parser.add_argument("--out", type=Path, default=SAMPLE_OUT_DEFAULT, help="Output directory.")
    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)
    video_path = args.video if args.video is not None else build_sample_clip(SAMPLE_CLIP_DEFAULT)
    run_sample(video_path, args.out, settings)


if __name__ == "__main__":
    main()
