"""Small shared geographic helpers (haversine distance, metre-sized buffers)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from shapely import affinity
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

EARTH_RADIUS_M = 6_371_008.8
M_PER_DEG_LAT = 111_320.0


def haversine_m(
    lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike
) -> NDArray[np.float64]:
    """Great-circle distance in metres; inputs broadcast like numpy arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def buffer_geometry_m(geom: BaseGeometry, radius_m: float, ref_lat: float) -> BaseGeometry:
    """Buffer a lon/lat geometry by ``radius_m`` metres (local, isotropic approximation)."""
    kx = math.cos(math.radians(ref_lat))
    squashed = affinity.scale(geom, xfact=kx, yfact=1.0, origin=(0.0, 0.0))
    buffered = squashed.buffer(radius_m / M_PER_DEG_LAT)
    return affinity.scale(buffered, xfact=1.0 / kx, yfact=1.0, origin=(0.0, 0.0))


def buffer_point_m(lon: float, lat: float, radius_m: float) -> BaseGeometry:
    """Metre-radius disc around a lon/lat point."""
    return buffer_geometry_m(Point(lon, lat), radius_m, lat)
