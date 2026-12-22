"""Creates a small, entirely artificial project for trying out the programs: python examples/make_synthetic_data.py <new folder>

The images are drawn from random shapes and the numbers come from a random generator. Nothing is taken from, or fitted to, patient data;
the results have no biological meaning."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

WIDTH, HEIGHT = 3000, 2400


def ellipse(cx, cy, a, b, angle=0):
    t = np.linspace(0, 2 * np.pi, 41)
    c, s = np.cos(angle), np.sin(angle)
    x, y = a * np.cos(t), b * np.sin(t)
    p = np.column_stack([cx + x * c - y * s, cy + x * s + y * c]).round(2)
    p[-1] = p[0]
    return p.tolist()


def save_outlines(path, polygons):
    path.parent.mkdir(parents=True, exist_ok=True)
    features = [dict(type="Feature", properties={}, geometry=dict(type="Polygon", coordinates=p)) for p in polygons]
    path.write_text(json.dumps(dict(type="FeatureCollection", features=features)))


def make_slide(root, name, seed, um_per_pixel):
    rng = np.random.default_rng(seed)
    image = np.full((HEIGHT, WIDTH, 3), 243, np.uint8)
    fill = lambda ring, colour: cv2.fillPoly(image, [np.array(ring).astype(np.int32)], colour)
    outer, vessel = ellipse(1500, 1200, 1300, 900, .1), ellipse(1900, 1500, 130, 90)
    fill(outer, (236, 218, 190))
    for _ in range(900):  # red strands
        x, y, a = rng.integers(200, WIDTH - 200), rng.integers(200, HEIGHT - 200), rng.uniform(0, np.pi)
        n = rng.integers(20, 110)
        cv2.line(image, (int(x), int(y)), (int(x + n * np.cos(a)), int(y + n * np.sin(a))), (196, 62, 84), int(rng.integers(2, 9)))
    tubules, glomeruli = [], [ellipse(900, 1000, 150, 140), ellipse(2100, 900, 140, 150)]
    for x in range(500, 2600, 130):
        for y in range(600, 1900, 130):
            if rng.random() < .6 and all(np.hypot(x - g[0], y - g[1]) > 240 for g in ((900, 1000), (2100, 900), (1900, 1500))):
                tubules.append(ellipse(x, y, rng.uniform(25, 50), rng.uniform(25, 50), rng.uniform(0, 3)))
    for t in tubules:
        fill(t, (225, 190, 170))
        cv2.polylines(image, [np.array(t).astype(np.int32)], True, (196, 62, 84), 5)  # red border
    for g in glomeruli:
        fill(g, (214, 130, 140))
    fill(vessel, (190, 50, 75))
    image = np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
    path = root / "Images" / f"{name}.tiff"
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, image, tile=(256, 256), compression="zlib", photometric="rgb", resolution=(1e4 / um_per_pixel,) * 2, resolutionunit="CENTIMETER", metadata=None)
    save_outlines(root / "Annotations" / "Cortex" / f"{name}.geojson", [[outer, vessel]])  # the large vessel is a hole
    save_outlines(root / "Annotations" / "Tubules" / f"{name}.geojson", [[t] for t in tubules])
    save_outlines(root / "Annotations" / "Glomeruli" / f"{name}.geojson", [[g] for g in glomeruli])


def make_tables(root, seed=1):
    """Random estimates and reference data for 16 imaginary biopsies, to try out FibrosisStatistics.py."""
    rng = np.random.default_rng(seed)
    names = [f"synthetic_{i:02d}" for i in range(1, 17)]
    grade = np.repeat(np.arange(4), 4)
    truth = 8 + 7 * grade + rng.normal(0, 3, 16)
    e = pd.DataFrame(dict(image=names, sd_before=truth + rng.normal(6, 3, 16), sd_after=truth + rng.normal(0, 3, 16), rg_before=truth + rng.normal(10, 3, 16), rg_after=truth + rng.normal(1, 3, 16)))
    e["sd_after_offset"], e["rg_after_offset"] = e.sd_after + rng.uniform(1, 3, 16), e.rg_after + rng.uniform(1, 3, 16)
    e["cortex_area_mm2"] = rng.uniform(1, 9, 16)
    r = pd.DataFrame(dict(image=names, grade=np.array(["Minimal", "Mild", "Moderate", "Severe"])[grade], points_fibrosis=(5 * truth).round().astype(int).clip(5), points_cortex=500,
                          creatinine_umol_l=(80 + 60 * grade + rng.uniform(0, 80, 16)).round(), age=[15] + rng.integers(20, 80, 15).tolist(), sex=rng.choice(["F", "M"], 16)))
    e.round(6).to_csv(root / "synthetic_estimates.csv", index=False)
    r.to_csv(root / "synthetic_reference.csv", index=False)


def main(folder):
    root = Path(folder)
    if root.exists():
        raise SystemExit(f"{root} already exists; give the name of a new folder")
    root.mkdir(parents=True)
    make_slide(root, "synthetic_A", 1, .25)  # two different pixel sizes, as from two scanners
    make_slide(root, "synthetic_B", 2, .5)
    make_tables(root)
    print(f"Synthetic project written to {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
