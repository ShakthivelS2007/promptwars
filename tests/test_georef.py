"""Unit tests for app.core.georef and scripts.evaluate_georef."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from app.core import georef
from pyproj import Geod

LAT0, LON0 = 20.0, 78.0
ALT = 100.0
K = georef.Intrinsics(fx=1000.0, fy=1000.0, cx=960.0, cy=540.0)
GEOD = Geod(ellps="WGS84")
TOL_M = 0.05


def nadir(yaw: float = 0.0) -> georef.Pose:
    return georef.Pose(lat=LAT0, lon=LON0, alt_agl_m=ALT, yaw_deg=yaw, pitch_deg=-90.0)


def offset_m(lat: float, lon: float) -> tuple[float, float]:
    """(east, north) metres of a point relative to the UAV."""
    az, _, dist = GEOD.inv(LON0, LAT0, lon, lat)
    return dist * math.sin(math.radians(az)), dist * math.cos(math.radians(az))


def project(pixel, pose, intrinsics=K):
    result = georef.pixels_to_ground([pixel], intrinsics, pose)
    return result, (float(result.lat[0]), float(result.lon[0]))


def test_nadir_centre_maps_to_uav_position():
    result, (lat, lon) = project((K.cx, K.cy), nadir())
    assert result.valid[0]
    assert georef.geodesic_distance_m(LAT0, LON0, lat, lon) < 1e-3


def test_nadir_pixel_offset_east_and_south():
    # 100 px right at fx=1000, 100 m up -> 10 m East; 100 px down -> 10 m South
    _, (lat, lon) = project((K.cx + 100, K.cy + 100), nadir())
    east, north = offset_m(lat, lon)
    assert east == pytest.approx(10.0, abs=TOL_M)
    assert north == pytest.approx(-10.0, abs=TOL_M)


def test_yaw_90_rotates_image_axes():
    # Heading East: image up = East, image right = South
    _, (lat, lon) = project((K.cx + 100, K.cy - 100), nadir(yaw=90.0))
    east, north = offset_m(lat, lon)
    assert east == pytest.approx(10.0, abs=TOL_M)
    assert north == pytest.approx(-10.0, abs=TOL_M)


def test_oblique_45_degrees_lands_one_altitude_ahead():
    pose = georef.Pose(lat=LAT0, lon=LON0, alt_agl_m=ALT, yaw_deg=0.0, pitch_deg=-45.0)
    _, (lat, lon) = project((K.cx, K.cy), pose)
    east, north = offset_m(lat, lon)
    assert east == pytest.approx(0.0, abs=TOL_M)
    assert north == pytest.approx(ALT, abs=TOL_M)


def test_pixel_45_degrees_below_axis_looks_straight_down():
    pose = georef.Pose(lat=LAT0, lon=LON0, alt_agl_m=ALT, yaw_deg=0.0, pitch_deg=-45.0)
    _, (lat, lon) = project((K.cx, K.cy + K.fy), pose)  # tan(45 deg) * fy
    assert georef.geodesic_distance_m(LAT0, LON0, lat, lon) < TOL_M


def test_roll_about_optical_axis_keeps_centre_pixel_fixed():
    pose = georef.Pose(LAT0, LON0, ALT, yaw_deg=0.0, pitch_deg=-45.0, roll_deg=30.0)
    _, (lat, lon) = project((K.cx, K.cy), pose)
    east, north = offset_m(lat, lon)
    assert (east, north) == pytest.approx((0.0, ALT), abs=TOL_M)


def test_positive_roll_is_right_side_down():
    # Right wing down: pixels right of centre look steeper, so land closer
    pose = georef.Pose(LAT0, LON0, ALT, yaw_deg=0.0, pitch_deg=-45.0, roll_deg=90.0)
    _, (lat, lon) = project((K.cx + 500, K.cy), pose)
    east, north = offset_m(lat, lon)
    assert east == pytest.approx(0.0, abs=TOL_M)
    assert north == pytest.approx(ALT * 0.35355339 / 1.06066017, abs=TOL_M)


@pytest.mark.parametrize("pixel", [(960, 540), (960, 100), (960, 550)])
def test_level_camera_rejects_horizon_and_sky_rays(pixel):
    pose = georef.Pose(LAT0, LON0, ALT, yaw_deg=0.0, pitch_deg=0.0)
    result, (lat, lon) = project(pixel, pose)
    assert not result.valid[0]
    assert math.isnan(lat) and math.isnan(lon)


def test_level_camera_accepts_ray_well_below_horizon():
    pose = georef.Pose(LAT0, LON0, ALT, yaw_deg=0.0, pitch_deg=0.0)
    result, _ = project((K.cx, K.cy + 500), pose)  # ~26.6 deg depression
    assert result.valid[0]
    assert result.ground_range_m[0] == pytest.approx(ALT / 0.5, abs=TOL_M)


def test_non_positive_altitude_is_invalid():
    pose = georef.Pose(LAT0, LON0, 0.0, yaw_deg=0.0, pitch_deg=-90.0)
    result, _ = project((K.cx, K.cy), pose)
    assert not result.valid[0]


def test_vectorised_batch_matches_single_calls():
    pixels = np.array([[100.0, 100.0], [960.0, 540.0], [1800.0, 1000.0]])
    pose = georef.Pose(LAT0, LON0, ALT, yaw_deg=37.0, pitch_deg=-60.0, roll_deg=5.0)
    batch = georef.pixels_to_ground(pixels, K, pose)
    for i, pixel in enumerate(pixels):
        single = georef.pixels_to_ground([pixel], K, pose)
        assert batch.lat[i] == pytest.approx(single.lat[0])
        assert batch.lon[i] == pytest.approx(single.lon[0])


def test_per_pixel_pose_arrays_are_supported():
    pose = georef.Pose(
        lat=np.array([LAT0, LAT0]),
        lon=np.array([LON0, LON0 + 0.01]),
        alt_agl_m=ALT,
        yaw_deg=0.0,
        pitch_deg=-90.0,
    )
    result = georef.pixels_to_ground([[K.cx, K.cy]] * 2, K, pose)
    assert result.lon[1] - result.lon[0] == pytest.approx(0.01, abs=1e-9)


def test_pixels_shape_is_validated():
    with pytest.raises(ValueError):
        georef.pixels_to_ground([[1.0, 2.0, 3.0]], K, nadir())


def test_radial_undistortion_round_trip():
    k1, k2 = -0.2, 0.05
    xu = np.array([0.0, 0.3, -0.5, 0.6])
    yu = np.array([0.0, -0.2, 0.4, 0.3])
    scale = 1 + k1 * (xu**2 + yu**2) + k2 * (xu**2 + yu**2) ** 2
    rx, ry = georef.undistort_normalised(xu * scale, yu * scale, k1, k2)
    assert np.allclose(rx, xu, atol=1e-9) and np.allclose(ry, yu, atol=1e-9)


def test_intrinsics_from_focal_length():
    k = georef.intrinsics_from_focal_length(8.8, 13.2, 8.8, 1920, 1080)
    assert (k.fx, k.fy, k.cx, k.cy) == pytest.approx((1280.0, 1080.0, 960.0, 540.0))


def test_intrinsics_reject_non_positive_focal_length():
    with pytest.raises(ValueError):
        georef.Intrinsics(fx=0.0, fy=1.0, cx=0.0, cy=0.0)


def make_track() -> georef.TelemetryTrack:
    return georef.build_track(
        t=[10.0, 20.0],
        lat=[20.0, 20.1],
        lon=[78.0, 78.2],
        alt_agl_m=[100.0, 120.0],
        yaw_deg=[350.0, 10.0],
        pitch_deg=[-90.0, -60.0],
        roll_deg=[0.0, 0.0],
    )


def test_telemetry_linear_interpolation_at_midpoint():
    pose = georef.interpolate_pose(make_track(), 15.0)
    assert (float(pose.lat[0]), float(pose.lon[0])) == pytest.approx((20.05, 78.1))
    assert float(pose.alt_agl_m[0]) == pytest.approx(110.0)
    assert float(pose.pitch_deg[0]) == pytest.approx(-75.0)


def test_telemetry_yaw_interpolates_across_north():
    yaw = float(georef.interpolate_pose(make_track(), 15.0).yaw_deg[0])
    assert abs((yaw + 180.0) % 360.0 - 180.0) < 1e-6  # circular distance to 0 deg


def test_telemetry_clamps_within_tolerance_and_nans_beyond():
    track = make_track()
    near = georef.interpolate_pose(track, 20.5, max_extrapolation_s=1.0)
    far = georef.interpolate_pose(track, 25.0, max_extrapolation_s=1.0)
    assert float(near.lat[0]) == pytest.approx(20.1)
    assert math.isnan(float(far.lat[0]))
    assert not georef.pixels_to_ground([[K.cx, K.cy]], K, far).valid[0]


def test_build_track_sorts_and_rejects_duplicates():
    track = georef.build_track([2.0, 1.0], [2, 1], [2, 1], [2, 1], [0, 0], [0, 0], [0, 0])
    assert list(track.t) == [1.0, 2.0] and list(track.lat) == [1.0, 2.0]
    with pytest.raises(ValueError):
        georef.build_track([1.0, 1.0], [0, 0], [0, 0], [1, 1], [0, 0], [0, 0], [0, 0])


def load_evaluator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_georef.py"
    spec = importlib.util.spec_from_file_location("evaluate_georef", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_gcp_data(shift_north_m: float) -> dict:
    pixels = [[400.0, 300.0], [960.0, 540.0], [1500.0, 800.0]]
    truth = georef.pixels_to_ground(pixels, K, nadir())
    lon_t, lat_t, _ = GEOD.fwd(truth.lon, truth.lat, np.zeros(3), np.full(3, shift_north_m))
    return {
        "synthetic": True,
        "intrinsics": {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy},
        "pose": {"lat": LAT0, "lon": LON0, "alt_agl_m": ALT, "yaw_deg": 0.0, "pitch_deg": -90.0},
        "points": [
            {"id": f"g{i}", "pixel": p, "true_lat": float(la), "true_lon": float(lo)}
            for i, (p, la, lo) in enumerate(zip(pixels, lat_t, lon_t, strict=True))
        ],
    }


def test_evaluation_reports_known_offset_and_passes():
    report = load_evaluator().evaluate_gcps(synthetic_gcp_data(5.0), target_m=10.0)
    assert report["mean_error_m"] == pytest.approx(5.0, abs=0.01)
    assert report["verdict"] == "PASS" and report["synthetic"] is True


def test_evaluation_fails_when_error_exceeds_target():
    report = load_evaluator().evaluate_gcps(synthetic_gcp_data(15.0), target_m=10.0)
    assert report["verdict"] == "FAIL"


def test_evaluation_counts_unresolved_points():
    data = synthetic_gcp_data(2.0)
    data["pose"]["pitch_deg"] = 0.0  # level camera: centre pixel is on the horizon
    data["points"] = data["points"][1:2]
    report = load_evaluator().evaluate_gcps(data)
    assert report["n_resolved"] == 0 and report["verdict"] == "FAIL"
    assert report["unresolved_ids"] == ["g1"]
