"""Annotation outlines (GeoJSON, level-0 pixel coordinates): reading, inward offset and rasterising."""
import json

import cv2
import numpy as np
from shapely.geometry import mapping, shape


def read_geometries(path):
    """Polygon and MultiPolygon geometries of a GeoJSON FeatureCollection, or of a plain list of features."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    features = data["features"] if isinstance(data, dict) else data
    geometries = [f["geometry"] for f in features]
    other = sorted({g["type"] for g in geometries} - {"Polygon", "MultiPolygon"})
    if other:
        raise ValueError(f"{path}: only Polygon and MultiPolygon annotations are supported, found {', '.join(other)}")
    return geometries


def offset_inwards(geometries, pixels):
    """Move every outline inwards by a number of pixels. An outline that would disappear is kept unchanged.
    Returns the new geometries and the number kept unchanged."""
    out, kept = [], 0
    for g in geometries:
        s = shape(g)
        e = s.buffer(-pixels)
        if e.is_empty:
            e, kept = s, kept + 1
        out.append(json.loads(json.dumps(mapping(e))))
    return out, kept


def rasterise(geometries, codes, bit):
    """Set `bit` in the array `codes` for the union of the filled polygons, holes left out.
    Coordinates are truncated to integers. Each polygon is drawn in its own window, so little memory is needed."""
    height, width = codes.shape
    for g in geometries:
        for polygon in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            if not polygon:
                continue
            rings = [np.array([[int(q[0]), int(q[1])] for q in r], np.int32) for r in polygon]
            lo = rings[0].min(0)
            w, h = (rings[0].max(0) - lo + 1).tolist()
            m = np.zeros((h, w), np.uint8)
            for i, r in enumerate(rings):
                cv2.drawContours(m, [r - lo], -1, 0 if i else 1, -1)
            x, y = map(int, lo)
            a, b = max(0, -x), max(0, -y)  # part of the window left of or above the slide
            m = m[b:max(b, height - y), a:max(a, width - x)]
            v = codes[y + b:y + b + m.shape[0], x + a:x + a + m.shape[1]]
            v |= m * np.uint8(bit)
