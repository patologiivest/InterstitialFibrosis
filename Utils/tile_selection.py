"""Choice of the tiles to analyse."""


def calculate_useful_tiles(deepzoom, codes, cortex_bit, threshold):
    """Addresses (column, row) of the level-0 tiles that contain cortex.

    The rule is that of the original code: the sum of a three-channel 0/255 cortex mask, divided by the tile area,
    times 100, must exceed `threshold`. A threshold of 25 therefore means 25 / 765 %, about 0.03 % cortex, not 25 %."""
    level = deepzoom.level_count - 1
    columns, rows = deepzoom.level_tiles[level]
    out = []
    for col in range(columns):
        for row in range(rows):
            (x, y), _, (w, h) = deepzoom.get_tile_coordinates(level, (col, row))
            n = int(((codes[y:y + h, x:x + w] & cortex_bit) > 0).sum())
            if 3 * 255 * n / (w * h) * 100 > threshold:
                out.append((col, row))
    return out
