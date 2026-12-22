"""Folder conventions."""
from pathlib import Path

IMAGE_EXTENSIONS = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs"}
STRUCTURES = ("Cortex", "Tubules", "Glomeruli")


def project_root_from_image(image: Path) -> Path:
    return image.parent.parent if image.parent.name.lower() == "images" else image.parent


def find_images(path: Path, is_file: bool):
    if is_file:
        return [path]
    folder = path / "Images" if (path / "Images").exists() else path
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def structure_source(root: Path, structure: str, stem: str) -> Path:
    """The outline (Annotations/<structure>/<stem>.geojson) or the ready-made mask (Masks/<structure>/<stem>.tiff) of one structure."""
    outline = root / "Annotations" / structure / f"{stem}.geojson"
    mask = root / "Masks" / structure / f"{stem}.tiff"
    if outline.exists() and mask.exists():
        raise FileExistsError(f"Both {outline} and {mask} exist. Keep only the one to be used.")
    if not outline.exists() and not mask.exists():
        raise FileNotFoundError(f"No {structure} annotation for {stem}: expected {outline} or {mask}. "
                                "If the biopsy has none, supply a GeoJSON file without features.")
    return outline if outline.exists() else mask
