"""Pixel size of a slide, needed for areas only. Fibrosis percentages are ratios of pixels and do not depend on it."""
import openslide


def pixel_size_um(slide, override=None):
    """(x, y, source) in micrometres per pixel, read from the metadata of each slide, so slides of different scanners can be mixed.
    Without metadata or a value given by the user, the size is unknown (None) and no areas are reported."""
    if override:
        return float(override), float(override), "user"
    try:
        x = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
        y = float(slide.properties[openslide.PROPERTY_NAME_MPP_Y])
    except (KeyError, ValueError):
        return None, None, "missing"
    return x, y, "slide metadata"
