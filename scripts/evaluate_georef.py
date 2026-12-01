"""Evaluate georeferencing accuracy against ground control points (GCPs).

Run from the repo root:
    python -m scripts.evaluate_georef --gcp data/sample/gcp.json --out reports/georef_report.json

Input JSON:
    {
      "synthetic": false,                       # set true for made-up data; the report says so
      "intrinsics": {"fx": 1000, "fy": 1000, "cx": 960, "cy": 540, "k1": 0, "k2": 0},
      "pose": {"lat": .., "lon": .., "alt_agl_m": .., "yaw_deg": .., "pitch_deg": .., "roll_deg": 0},
      "telemetry": [{"t": .., "lat": .., "lon": .., "alt_agl_m": .., "yaw_deg": ..,
                     "pitch_deg": .., "roll_deg": ..}],        # optional
      "points": [{"id": "gcp1", "pixel": [u, v], "true_lat": .., "true_lon": ..,
                  "pose": {...},                # optional per-point pose
                  "t": 12.4}]                   # optional, interpolates "telemetry"
    }
Pose precedence per point: its own "pose", else "telemetry" at its "t", else the top-level "pose".
Exit code: 0 = PASS, 1 = FAIL, 2 = bad input.
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

from app.core import georef

TARGET_MEAN_ERROR_M = 10.0
DEFAULT_REPORT_PATH = Path("reports/georef_report.json")
TELEMETRY_KEYS = ("t", "lat", "lon", "alt_agl_m", "yaw_deg", "pitch_deg", "roll_deg")

LOGGER = logging.getLogger(__name__)


def _track_from_records(records: list[dict[str, float]]) -> georef.TelemetryTrack:
    return georef.build_track(*([row[key] for row in records] for key in TELEMETRY_KEYS))


def _pose_for_point(
    point: dict[str, Any],
    default_pose: dict[str, float] | None,
    track: georef.TelemetryTrack | None,
) -> georef.Pose:
    if "pose" in point:
        return georef.Pose(**point["pose"])
    if track is not None and "t" in point:
        return georef.interpolate_pose(track, point["t"])
    if default_pose is not None:
        return georef.Pose(**default_pose)
    raise ValueError(f"point {point.get('id')!r} has no pose, telemetry time or default pose")


def _evaluate_point(
    point: dict[str, Any],
    intrinsics: georef.Intrinsics,
    pose: georef.Pose,
) -> dict[str, Any]:
    result = georef.pixels_to_ground([point["pixel"]], intrinsics, pose)
    entry: dict[str, Any] = {"id": point.get("id"), "resolved": bool(result.valid[0])}
    if entry["resolved"]:
        est_lat, est_lon = float(result.lat[0]), float(result.lon[0])
        entry.update(
            est_lat=est_lat,
            est_lon=est_lon,
            error_m=float(
                georef.geodesic_distance_m(point["true_lat"], point["true_lon"], est_lat, est_lon)
            ),
        )
    return entry


def _summarise(errors: list[float]) -> dict[str, float | None]:
    if not errors:
        return {"mean_error_m": None, "median_error_m": None, "rmse_m": None, "max_error_m": None}
    return {
        "mean_error_m": statistics.fmean(errors),
        "median_error_m": statistics.median(errors),
        "rmse_m": (sum(e * e for e in errors) / len(errors)) ** 0.5,
        "max_error_m": max(errors),
    }


def evaluate_gcps(data: dict[str, Any], target_m: float = TARGET_MEAN_ERROR_M) -> dict[str, Any]:
    """Compute the positional-error report for a parsed GCP file."""
    intrinsics = georef.Intrinsics(**data["intrinsics"])
    track = _track_from_records(data["telemetry"]) if data.get("telemetry") else None
    rows = [
        _evaluate_point(p, intrinsics, _pose_for_point(p, data.get("pose"), track))
        for p in data["points"]
    ]
    errors = [r["error_m"] for r in rows if r["resolved"]]
    stats = _summarise(errors)
    passed = bool(errors) and stats["mean_error_m"] <= target_m
    return {
        "synthetic": bool(data.get("synthetic", False)),
        "target_mean_error_m": target_m,
        "n_points": len(rows),
        "n_resolved": len(errors),
        "unresolved_ids": [r["id"] for r in rows if not r["resolved"]],
        **stats,
        "verdict": "PASS" if passed else "FAIL",
        "per_point": rows,
    }


def format_report(report: dict[str, Any]) -> str:
    """Human-readable console report."""
    lines = ["id | error (m)", "---|----------"]
    for row in report["per_point"]:
        value = f"{row['error_m']:.2f}" if row["resolved"] else "UNRESOLVED"
        lines.append(f"{row['id']} | {value}")
    if report["synthetic"]:
        lines.append("WARNING: synthetic data, this is NOT a real accuracy measurement")
    if report["unresolved_ids"]:
        lines.append(
            f"WARNING: {len(report['unresolved_ids'])} point(s) could not be georeferenced"
        )
    mean = report["mean_error_m"]
    summary = "n/a" if mean is None else f"{mean:.2f} m"
    lines.append(
        f"Mean positional error: {summary} over {report['n_resolved']}/{report['n_points']} points "
        f"(target {report['target_mean_error_m']:.0f} m) -> {report['verdict']}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gcp", type=Path, required=True, help="GCP JSON file")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH, help="report JSON path")
    parser.add_argument("--target-m", type=float, default=TARGET_MEAN_ERROR_M)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        report = evaluate_gcps(json.loads(args.gcp.read_text()), args.target_m)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOGGER.error("invalid GCP input: %s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    sys.stdout.write(format_report(report) + "\n")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
