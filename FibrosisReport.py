"""Interstitial fibrosis (% of cortex) in Sirius Red whole-slide images, before and after exclusion of glomeruli and tubules.

Run `python FibrosisReport.py --help` for the options and see README.md for the input folders."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import mmap
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import yaml
from openslide.deepzoom import DeepZoomGenerator
from tqdm import tqdm

from Utils.calibration import pixel_size_um
from Utils.disk_cache import save_tile_images
from Utils.fibrosis_methods import exclude_structures, red_minus_green, stain_deconvolution
from Utils.geojson_mask import offset_inwards, rasterise, read_geometries
from Utils.mask_io import BLOCK, read_mask, write_mask
from Utils.paths import STRUCTURES, find_images, project_root_from_image, structure_source
from Utils.tile_selection import calculate_useful_tiles

METHODS = {"stain_decon": "sd", "red_green_filtering": "rg"}  # command-line name -> prefix in the reports
# Every slide pixel has a one-byte code with one bit for each of these properties.
BIT = {name: 1 << i for i, name in enumerate(("Cortex", "Tubules", "Glomeruli", "Tubules_offset", "sd", "rg"))}
STATE = {}  # shared with the worker processes, which are forked after it has been filled


def after(codes, method, tubules="Tubules"):
    return exclude_structures((codes & BIT[method]) > 0, codes & BIT["Glomeruli"], codes & BIT[tubules])


def analyse_tile(address):
    """Both methods on one tile. Returns its position, the codes to merge and a row for the tile report."""
    s = STATE
    if "deepzoom" not in s:
        s["deepzoom"] = DeepZoomGenerator(openslide.OpenSlide(s["image"]), s["cfg"]["tile_size"], s["cfg"]["tile_overlap"], False)
    dz, cfg = s["deepzoom"], s["cfg"]
    level = dz.level_count - 1
    rgb = np.array(dz.get_tile(level, address))
    (x, y), _, (w, h) = dz.get_tile_coordinates(level, address)
    structures = s["codes"][y:y + h, x:x + w] & np.uint8(BIT["Cortex"] | BIT["Tubules"] | BIT["Glomeruli"])
    cortex = (structures & BIT["Cortex"]) > 0
    if rgb.shape[:2] != cortex.shape:
        raise RuntimeError(f"Tile {address} has an unexpected size")
    out = np.zeros((h, w), np.uint8)
    row = dict(image=s["stem"], tile_col=address[0], tile_row=address[1], x0=x, y0=y, x1=x + w, y1=y + h, cortex_pct_of_tile=100 * cortex.mean())
    masks = {}
    for m in s["methods"]:
        before = stain_deconvolution(rgb, cortex, **cfg["stain_deconvolution"]) if m == "sd" else red_minus_green(rgb, cortex, **cfg["red_minus_green"])
        out |= before.astype(np.uint8) * np.uint8(BIT[m])
        masks[f"{m}_before"] = before
        masks[f"{m}_after"] = exclude_structures(before, structures & BIT["Glomeruli"], structures & BIT["Tubules"])
    row |= {f"{k}_pct_of_tile": 100 * v.mean() for k, v in masks.items()}
    if s["tile_folder"]:
        save_tile_images(s["tile_folder"], f"{s['stem']}__c{address[0]}_r{address[1]}_x{x}_y{y}_w{w}_h{h}", rgb, masks)
    return (x, y, w, h), out, row


def process_one_image(image, cfg, methods=("sd", "rg"), report="simple", save_masks=True, disk=False, mpp=None, offset_px=0, workers=1, output=None):
    """Analyse one slide. Returns one row of the summary report. Memory: about one byte per slide pixel (or a temporary file with disk=True)."""
    cv2.setNumThreads(1)
    image = Path(image)
    stem, root = image.stem, project_root_from_image(image)
    output = Path(output) if output else root
    sources = {k: structure_source(root, k, stem) for k in STRUCTURES}
    if offset_px and sources["Tubules"].suffix != ".geojson":
        raise ValueError("The tubule offset needs the tubule outlines as GeoJSON, not a mask.")
    reports = output / "Fibrosis Reports"
    reports.mkdir(parents=True, exist_ok=True)

    slide = openslide.OpenSlide(str(image))
    width, height = slide.dimensions
    mpp_x, mpp_y, mpp_source = pixel_size_um(slide, mpp)
    deepzoom = DeepZoomGenerator(slide, cfg["tile_size"], cfg["tile_overlap"], False)

    temporary = None
    if disk:
        temporary = reports / f"{stem}__tmp_codes.dat"
        codes = np.memmap(temporary, np.uint8, "w+", shape=(height, width))
    else:
        codes = np.frombuffer(mmap.mmap(-1, width * height), np.uint8).reshape(height, width)  # anonymous shared memory
    try:
        # 1. Annotations
        outlines = {}
        for k, path in sources.items():
            if path.suffix == ".geojson":
                geometries = read_geometries(path)
                outlines[k] = len(geometries)
                rasterise(geometries, codes, BIT[k])
                if k == "Tubules" and offset_px:
                    rasterise(offset_inwards(geometries, offset_px)[0], codes, BIT["Tubules_offset"])
            else:
                read_mask(path, codes, BIT[k])

        # 2. Tiles; a pixel is positive if it is positive in at least one of the overlapping tiles
        tiles = calculate_useful_tiles(deepzoom, codes, BIT["Cortex"], cfg["cortex_rule_threshold"])
        STATE.clear()
        STATE.update(image=str(image), stem=stem, cfg=cfg, methods=methods, codes=codes, tile_folder=output / "Fibrosis Tile Cache" / stem if disk else None)
        rows = []

        def merge(results):
            for (x, y, w, h), code, row in tqdm(results, total=len(tiles), desc=f"[{stem}] tiles"):
                codes[y:y + h, x:x + w] |= code
                rows.append(row)

        if workers > 1 and "fork" in mp.get_all_start_methods():
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
                merge(pool.map(analyse_tile, tiles))
        else:
            merge(map(analyse_tile, tiles))

        # 3. Pixel counts: number of pixels with each code
        n = np.zeros(256, np.int64)
        for y in range(0, height, BLOCK):
            n += np.bincount(codes[y:y + BLOCK].ravel(), minlength=256)
        code = np.arange(256, dtype=np.uint8)
        has = {k: (code & v) > 0 for k, v in BIT.items()}
        count = lambda select: int(n[select].sum())
        cortex_px = count(has["Cortex"])
        if cortex_px == 0:
            raise ValueError(f"{stem}: the cortex annotation is empty")
        area = lambda px: px * mpp_x * mpp_y / 1e6 if mpp_x else np.nan
        structures = has["Cortex"] & (has["Tubules"] | has["Glomeruli"])
        row = dict(image=stem, width_px=width, height_px=height, mpp_x_um=mpp_x, mpp_y_um=mpp_y, mpp_source=mpp_source,
                   tiles_analysed=len(tiles), tubule_outlines=outlines.get("Tubules"), glomerulus_outlines=outlines.get("Glomeruli"),
                   cortex_px=cortex_px, structures_px=count(structures), structures_pct_of_cortex=100 * count(structures) / cortex_px,
                   cortex_area_mm2=area(cortex_px), tubules_area_mm2=area(count(has["Cortex"] & has["Tubules"])),
                   glomeruli_area_mm2=area(count(has["Cortex"] & has["Glomeruli"])), interstitium_area_mm2=area(cortex_px - count(structures)))
        for m in methods:
            values = {"before": count(has[m]), "after": count(after(code, m))}
            if offset_px:
                values["after_offset"] = count(after(code, m, "Tubules_offset"))
            for k, px in values.items():
                row |= {f"{m}_{k}": 100 * px / cortex_px, f"{m}_{k}_px": px, f"{m}_{k}_area_mm2": area(px)}
        if offset_px:
            row["tubule_offset_px"] = offset_px

        # 4. Files
        if save_masks:
            folder = output / "Fibrosis Masks"
            names = {v: k for k, v in METHODS.items()}
            for m in methods:
                write_mask(folder / names[m] / "before_exclusion" / f"{stem}.tiff", codes, lambda c: (c & BIT[m]) > 0)
                write_mask(folder / names[m] / "after_exclusion" / f"{stem}.tiff", codes, lambda c: after(c, m))
                if offset_px:
                    write_mask(folder / names[m] / "after_exclusion_tubule_offset" / f"{stem}.tiff", codes, lambda c: after(c, m, "Tubules_offset"))
            for k in STRUCTURES + (("Tubules_offset",) if offset_px else ()):
                write_mask(folder / "structures" / k / f"{stem}.tiff", codes, lambda c: (c & BIT[k]) > 0)
        if report == "full":
            pd.DataFrame(rows).to_csv(reports / f"{stem}_tiles.csv", index=False)
        pd.DataFrame([row]).to_csv(reports / f"{stem}.csv", index=False)
        return row
    finally:
        STATE.clear()
        slide.close()
        if temporary:
            temporary.unlink(missing_ok=True)


def parse_args():
    p = argparse.ArgumentParser(prog="FibrosisReport", description="Interstitial fibrosis (%% of cortex) before and after exclusion of annotated glomeruli and tubules.")
    p.add_argument("--image_path", required=True, help="one slide (-f), or a project folder or folder of slides (-d)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("-f", action="store_true", help="image_path is a file")
    g.add_argument("-d", action="store_true", help="image_path is a folder")
    g = p.add_mutually_exclusive_group()
    g.add_argument("-RAM", action="store_true", help="keep the slide-sized array in memory, about 1 byte per pixel (default)")
    g.add_argument("-DISK", action="store_true", help="keep it in a temporary file, and also save images of every tile")
    p.add_argument("--method", default="both", choices=[*METHODS, "both"], help="default: both")
    p.add_argument("--report", default="simple", choices=["simple", "full"], help="full adds one table per slide with a row for every tile")
    p.add_argument("--no-mask", action="store_true", help="do not save whole-slide masks")
    p.add_argument("--mpp", type=float, help="pixel size in um for slides without calibration metadata; replaces the metadata of ALL slides in the run")
    p.add_argument("--tubule_offset_px", type=float, default=0, help="sensitivity analysis: repeat the exclusion with tubule outlines moved inwards by this many pixels (manuscript: 5)")
    p.add_argument("--workers", type=int, default=1, help="processes per slide (Linux and macOS; default 1)")
    p.add_argument("--output", help="output folder (default: the project folder)")
    p.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")), help="default: config.yaml next to this script")
    a = p.parse_args()
    if a.tubule_offset_px < 0 or a.workers < 1 or (a.mpp is not None and a.mpp <= 0):
        p.error("--tubule_offset_px must not be negative; --workers and --mpp must be positive")
    return a


def main():
    a = parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))["image_analysis"]
    images = find_images(Path(a.image_path), a.f)
    if not images:
        raise FileNotFoundError(f"No images found in {a.image_path}")
    stems = [i.stem for i in images]
    if len(set(stems)) != len(stems):
        raise ValueError("Two slides have the same name apart from the extension; their results would overwrite each other.")
    output = Path(a.output) if a.output else project_root_from_image(images[0])
    methods = tuple(METHODS.values()) if a.method == "both" else (METHODS[a.method],)
    rows = [process_one_image(i, cfg, methods, a.report, not a.no_mask, a.DISK, a.mpp, a.tubule_offset_px, a.workers, output) for i in images]
    f = output / "Fibrosis Reports" / "FibrosisReport.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"Saved combined report: {f}")
    if any(r["mpp_source"] == "missing" for r in rows):
        print("Note: some slides have no pixel size, so their areas are empty (see --mpp). Percentages are not affected.")


if __name__ == "__main__":
    main()
