"""Pixel -> ground (WGS84) georeferencing for UAV imagery.

Pure, vectorised numpy; no I/O, no global mutable state. Thresholds are keyword
arguments whose defaults are named constants below, so the caller can pass the
values from ``config.py`` instead.

CONVENTIONS (read these before debugging a sign error)
------------------------------------------------------
Pixel frame   : origin top-left, u to the right, v down. The image centre is
                (cx, cy), so a W x H image normally has cx = W/2, cy = H/2.
Camera frame  : OpenCV style. x = image right, y = image down, z = optical axis
                (forward). Right-handed.
World frame   : ENU. x = East, y = North, z = Up. Origin at the UAV.
Yaw           : heading of the optical axis, degrees clockwise from true North
                (compass heading). 90 = looking East.
Pitch         : elevation of the optical axis above the horizon, degrees.
                0 = level, -90 = straight down (nadir). Same as the DJI gimbal
                convention. Looking down is NEGATIVE.
Roll          : rotation about the optical axis, degrees. Positive = clockwise
                as seen from behind the camera ("right side down").
Rotation      : R_cam_to_enu = Rz(-yaw) @ Rx(pitch) @ R0 @ Rz_cam(roll), where R0
                maps a level, North-facing camera into ENU.
Ground model  : FLAT plane ``alt_agl_m`` metres below the UAV. ``alt_agl_m``
                must be height above the ground (not MSL / above-takeoff).
Check         : nadir camera, yaw 0 -> image top = North, image right = East.

LIMITATIONS: flat ground, so tall objects (roofs) are displaced radially away
from the nadir point; use the bottom-centre of the bbox for ground contact.
Telemetry errors (GNSS, altitude, yaw) dominate the final error budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pyproj import Geod

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

MIN_DEPRESSION_DEG = 1.0  # rays flatter than this below the horizon are discarded
MAX_GROUND_RANGE_M = 5000.0  # rays landing further than this are discarded
MAX_EXTRAPOLATION_S = 1.0  # telemetry lookups this far outside the track are clamped
DISTORTION_ITERATIONS = 8  # fixed-point iterations for radial undistortion

_WGS84 = Geod(ellps="WGS84")  # immutable ellipsoid definition, safe to share
_R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_R0.setflags(write=False)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics in pixels, with optional radial distortion k1, k2."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx and fy must be positive")


@dataclass(frozen=True)
class Pose:
    """UAV position and camera orientation; each field is a scalar or an (N,) array."""

    lat: ArrayLike
    lon: ArrayLike
    alt_agl_m: ArrayLike
    yaw_deg: ArrayLike
    pitch_deg: ArrayLike
    roll_deg: ArrayLike = 0.0


@dataclass(frozen=True)
class GroundPoints:
    """Georeferencing result. Invalid entries are NaN with ``valid`` False."""

    lat: FloatArray
    lon: FloatArray
    valid: BoolArray
    ground_range_m: FloatArray


@dataclass(frozen=True)
class TelemetryTrack:
    """Time-sorted telemetry samples (t in seconds, any consistent epoch)."""

    t: FloatArray
    lat: FloatArray
    lon: FloatArray
    alt_agl_m: FloatArray
    yaw_deg: FloatArray
    pitch_deg: FloatArray
    roll_deg: FloatArray


def intrinsics_from_focal_length(
    focal_mm: float,
    sensor_width_mm: float,
    sensor_height_mm: float,
    image_width_px: int,
    image_height_px: int,
    k1: float = 0.0,
    k2: float = 0.0,
) -> Intrinsics:
    """Build intrinsics from a physical focal length and sensor size."""
    return Intrinsics(
        fx=focal_mm * image_width_px / sensor_width_mm,
        fy=focal_mm * image_height_px / sensor_height_mm,
        cx=image_width_px / 2.0,
        cy=image_height_px / 2.0,
        k1=k1,
        k2=k2,
    )


def undistort_normalised(
    xd: FloatArray,
    yd: FloatArray,
    k1: float,
    k2: float,
    iterations: int = DISTORTION_ITERATIONS,
) -> tuple[FloatArray, FloatArray]:
    """Invert radial distortion x_d = x_u * (1 + k1 r^2 + k2 r^4) by fixed point."""
    if k1 == 0.0 and k2 == 0.0:
        return xd, yd
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = xu * xu + yu * yu
        scale = 1.0 + k1 * r2 + k2 * r2 * r2
        xu, yu = xd / scale, yd / scale
    return xu, yu


def _rot_z(angle: FloatArray) -> FloatArray:
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(angle), np.ones_like(angle)
    return np.stack(
        [
            np.stack([c, -s, zero], axis=-1),
            np.stack([s, c, zero], axis=-1),
            np.stack([zero, zero, one], axis=-1),
        ],
        axis=-2,
    )


def _rot_x(angle: FloatArray) -> FloatArray:
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(angle), np.ones_like(angle)
    return np.stack(
        [
            np.stack([one, zero, zero], axis=-1),
            np.stack([zero, c, -s], axis=-1),
            np.stack([zero, s, c], axis=-1),
        ],
        axis=-2,
    )


def rotation_cam_to_enu(
    yaw_deg: ArrayLike, pitch_deg: ArrayLike, roll_deg: ArrayLike
) -> FloatArray:
    """Return (N, 3, 3) rotation matrices taking camera-frame vectors to ENU.

    Inputs are broadcast to a common length N (scalars give N = 1). See the
    module docstring for the angle conventions.
    """
    yaw, pitch, roll = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (yaw_deg, pitch_deg, roll_deg))
    )
    return _rot_z(-np.deg2rad(yaw)) @ _rot_x(np.deg2rad(pitch)) @ _R0 @ _rot_z(np.deg2rad(roll))


def _validate_pixels(pixels: ArrayLike) -> FloatArray:
    px = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    if px.ndim != 2 or px.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2) as (u, v)")
    return px


def _rays_in_enu(
    px: FloatArray,
    k: Intrinsics,
    yaw: FloatArray,
    pitch: FloatArray,
    roll: FloatArray,
) -> FloatArray:
    """Unit viewing rays in ENU for each pixel, shape (N, 3)."""
    xd = (px[:, 0] - k.cx) / k.fx
    yd = (px[:, 1] - k.cy) / k.fy
    xu, yu = undistort_normalised(xd, yd, k.k1, k.k2)
    cam = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
    enu = np.einsum("nij,nj->ni", rotation_cam_to_enu(yaw, pitch, roll), cam)
    return enu / np.linalg.norm(enu, axis=1, keepdims=True)


def _offsets_to_latlon(
    lat0: FloatArray,
    lon0: FloatArray,
    east: FloatArray,
    north: FloatArray,
    ok: BoolArray,
) -> tuple[FloatArray, FloatArray]:
    """Move each valid UAV position by (east, north) metres along the ellipsoid."""
    lat = np.full(lat0.shape, np.nan)
    lon = np.full(lat0.shape, np.nan)
    if ok.any():
        azimuth = np.degrees(np.arctan2(east[ok], north[ok]))
        distance = np.hypot(east[ok], north[ok])
        lon[ok], lat[ok], _ = _WGS84.fwd(lon0[ok], lat0[ok], azimuth, distance)
    return lat, lon


def pixels_to_ground(
    pixels: ArrayLike,
    intrinsics: Intrinsics,
    pose: Pose,
    *,
    min_depression_deg: float = MIN_DEPRESSION_DEG,
    max_range_m: float = MAX_GROUND_RANGE_M,
) -> GroundPoints:
    """Project pixels (N, 2) as (u, v) onto the flat ground plane.

    ``pose`` fields may be scalars (one pose for all pixels) or (N,) arrays (one
    pose per pixel, e.g. from ``interpolate_pose``). Pixels whose ray points at or
    above ``min_depression_deg`` below the horizon, lands beyond ``max_range_m``,
    or has non-finite pose data are returned as NaN with ``valid`` False.
    """
    px = _validate_pixels(pixels)
    shape = (px.shape[0],)
    lat0, lon0, alt, yaw, pitch, roll = (
        np.broadcast_to(np.asarray(v, dtype=np.float64), shape)
        for v in (pose.lat, pose.lon, pose.alt_agl_m, pose.yaw_deg, pose.pitch_deg, pose.roll_deg)
    )
    rays = _rays_in_enu(px, intrinsics, yaw, pitch, roll)
    down = -rays[:, 2]
    min_down = math.sin(math.radians(min_depression_deg))
    with np.errstate(divide="ignore", invalid="ignore"):
        slant = alt / np.where(down > min_down, down, np.nan)  # rays are unit length
        east, north = slant * rays[:, 0], slant * rays[:, 1]
        ground_range = np.hypot(east, north)
        ok = (
            np.isfinite(ground_range)
            & np.isfinite(lat0 + lon0)
            & (alt > 0.0)
            & (ground_range <= max_range_m)
        )
    lat, lon = _offsets_to_latlon(lat0, lon0, east, north, ok)
    return GroundPoints(
        lat=lat, lon=lon, valid=ok, ground_range_m=np.where(ok, ground_range, np.nan)
    )


def geodesic_distance_m(
    lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike
) -> FloatArray:
    """WGS84 geodesic distance in metres between point sets."""
    _, _, dist = _WGS84.inv(lon1, lat1, lon2, lat2)
    return np.asarray(dist, dtype=np.float64)


def build_track(
    t: ArrayLike,
    lat: ArrayLike,
    lon: ArrayLike,
    alt_agl_m: ArrayLike,
    yaw_deg: ArrayLike,
    pitch_deg: ArrayLike,
    roll_deg: ArrayLike,
) -> TelemetryTrack:
    """Validate and time-sort telemetry columns into a ``TelemetryTrack``."""
    cols = [
        np.asarray(c, dtype=np.float64)
        for c in (t, lat, lon, alt_agl_m, yaw_deg, pitch_deg, roll_deg)
    ]
    if cols[0].ndim != 1 or cols[0].size == 0 or any(c.shape != cols[0].shape for c in cols):
        raise ValueError("telemetry columns must be non-empty 1-D arrays of equal length")
    order = np.argsort(cols[0], kind="stable")
    cols = [c[order] for c in cols]
    if not np.all(np.isfinite(cols[0])) or np.any(np.diff(cols[0]) <= 0):
        raise ValueError("telemetry timestamps must be finite and strictly increasing")
    return TelemetryTrack(*cols)


def interpolate_pose(
    track: TelemetryTrack,
    t_query: ArrayLike,
    *,
    max_extrapolation_s: float = MAX_EXTRAPOLATION_S,
) -> Pose:
    """Interpolate telemetry at ``t_query`` (seconds, same epoch as the track).

    Position/altitude/pitch are linear; yaw and roll are interpolated on the
    circle (350 -> 10 passes through 0, not 180). Queries more than
    ``max_extrapolation_s`` outside the track give NaN, which
    ``pixels_to_ground`` reports as invalid rather than guessing.
    """
    tq = np.atleast_1d(np.asarray(t_query, dtype=np.float64))
    inside = (tq >= track.t[0] - max_extrapolation_s) & (tq <= track.t[-1] + max_extrapolation_s)

    def linear(values: FloatArray) -> FloatArray:
        return np.where(inside, np.interp(tq, track.t, values), np.nan)

    def circular(values: FloatArray) -> FloatArray:
        unwrapped = np.unwrap(np.deg2rad(values))
        return np.where(inside, np.degrees(np.interp(tq, track.t, unwrapped)) % 360.0, np.nan)

    return Pose(
        lat=linear(track.lat),
        lon=linear(track.lon),
        alt_agl_m=linear(track.alt_agl_m),
        yaw_deg=circular(track.yaw_deg),
        pitch_deg=linear(track.pitch_deg),
        roll_deg=circular(track.roll_deg),
    )
