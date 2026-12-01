# Demo & Sample Data (Velachery, Chennai, India)

Study area center: **`12.9784° N, 80.2185° E`** (Velachery, Chennai, India), **`1500 m`** radius.

## Provenance Summary

| File | Provenance | Description |
|---|---|---|
| `roads_demo.graphml` | **Real (OpenStreetMap via OSMnx)** | Pre-downloaded `drive` road network (`1822` nodes, `4548` edges) around `(12.9784, 80.2185)`, `dist=1500`. Loaded from disk at runtime; no live OSM calls are made during requests. |
| `facilities.geojson` | **Real (OpenStreetMap via OSMnx)** | `38` named Point features (`17` `hospital`, `20` `shelter` mapped from `amenity=school`, `1` `fire_station`) queried within `dist=1500` of `(12.9784, 80.2185)` with unnamed entries removed. |
| `resources.json` | **Synthetic (`"is_synthetic": true`)** | `6` plausible emergency response assets (`RES-001`..`RES-006`) placed inside the Velachery study area. All `speed_kmh` values are strictly positive (`25.0`–`45.0` km/h). |
| `samples/sample_clip.mp4` | **Sample footage (synthetic pan)** | `10.0 s` (`100` frames at `10 fps`, `640x480` H.264) panning clip generated from Ultralytics' public `bus.jpg` sample image (`samples/sample_clip.jpg`) for pipeline demonstration. |
| `samples/telemetry.csv` | **Synthetic (generated)** | `11` rows at `1 Hz` (`frame_index` `0`..`100`, `2026-12-01T05:30:00.000Z` to `2026-12-01T05:30:10.000Z`) flying across `(12.9784, 80.2185)`. `altitude_m` (`120.0`) is height **above ground level (AGL)**, and `pitch_deg` is `-90.0` (nadir / straight down, matching `app/core/georef.py` where `0` is level and `-90` is straight down). |
| `samples/camera_intrinsics.json` | **Synthetic / estimated** | Pinhole intrinsics for `640x480` assuming `70°` horizontal FOV (`fx=fy=457.0`, `cx=320.0`, `cy=240.0`). |
| `samples/gcp.json` | **Synthetic** | `5` synthetic ground control points derived from `samples/telemetry.csv` and `samples/camera_intrinsics.json` with ~2 m simulated perturbation (`"synthetic": true`). Accuracy numbers from `scripts/evaluate_georef.py` on this file are **NOT** a real accuracy measurement. |

## Regenerating OSM Assets Offline

`osmnx` is intentionally excluded from `requirements.txt` so Render deployments remain lightweight (`<512 MB` RAM). To refresh `roads_demo.graphml` and `facilities.geojson` from a throwaway venv:

```bash
python3 -m venv /tmp/osmnx_venv
/tmp/osmnx_venv/bin/pip install osmnx
/tmp/osmnx_venv/bin/python -c '
import json, math, osmnx as ox
CENTER = (12.9784, 80.2185)
KIND = {"hospital": "hospital", "fire_station": "fire_station", "school": "shelter"}
g = ox.graph_from_point(CENTER, dist=1500, network_type="drive")
ox.save_graphml(g, "data/roads_demo.graphml")
gdf = ox.features_from_point(CENTER, tags={"amenity": list(KIND)}, dist=1500)
centroids = gdf.to_crs(epsg=32644).geometry.centroid.to_crs(epsg=4326)
features = []
for (_, row), pt in zip(gdf.iterrows(), centroids):
    name = row.get("name")
    if name is None or (isinstance(name, float) and math.isnan(name)) or not str(name).strip():
        continue
    features.append({
        "type": "Feature",
        "properties": {"name": str(name).strip(), "kind": KIND[row["amenity"]], "osm_amenity": str(row["amenity"])},
        "geometry": {"type": "Point", "coordinates": [round(float(pt.x), 6), round(float(pt.y), 6)]},
    })
with open("data/facilities.geojson", "w") as f:
    json.dump({"type": "FeatureCollection", "features": features}, f, indent=2)
'
```
