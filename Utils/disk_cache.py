"""Optional per-tile images for visual checks (-DISK)."""
from pathlib import Path

import cv2
import numpy as np


def save_tile_images(folder: Path, name: str, rgb, masks: dict):
    """Save the tile, and for every mask the mask itself and the tile with everything else blacked out."""
    def save(kind, image):
        d = folder / kind
        d.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(d / f"{name}.png"), image):
            raise OSError(f"Could not write {d / name}.png")

    bgr = rgb[:, :, ::-1]
    save("tile_rgb", bgr)
    for kind, mask in masks.items():
        save(f"{kind}_mask", mask.astype(np.uint8) * 255)
        save(f"{kind}_component", bgr * mask[:, :, None].astype(np.uint8))
