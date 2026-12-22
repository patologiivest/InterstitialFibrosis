"""Reading and writing of whole-slide binary masks (TIFF), block by block."""
import numpy as np
import tifffile

BLOCK = 1024


def read_mask(path, codes, bit):
    """Set `bit` in `codes` where the mask is 255. The mask must have the size of the slide and contain only 0 and 255."""
    with tifffile.TiffFile(path) as t:
        page = t.series[0].levels[0].pages[0]
        if tuple(page.shape[:2]) != codes.shape:
            raise ValueError(f"{path}: mask is {page.shape[1]} x {page.shape[0]} pixels, slide is {codes.shape[1]} x {codes.shape[0]}")
        for data, index, shape in page.segments(maxworkers=2):
            if data is None:
                continue
            y, x = index[-3], index[-2]
            v = codes[y:y + shape[-3], x:x + shape[-2]]
            m = np.asarray(data).reshape(shape[-3], shape[-2], -1)[:v.shape[0], :v.shape[1], 0]
            if ((m != 0) & (m != 255)).any():
                raise ValueError(f"{path}: masks must contain only 0 and 255 and be saved without lossy compression")
            v |= (m == 255).astype(np.uint8) * np.uint8(bit)


def write_mask(path, codes, select):
    """Save a lossless (Deflate) tiled BigTIFF with values 0 and 255. select: function from a block of codes to a boolean block."""
    height, width = codes.shape

    def blocks():
        for y in range(0, height, BLOCK):
            for x in range(0, width, BLOCK):
                b = np.zeros((BLOCK, BLOCK), np.uint8)
                u = select(codes[y:y + BLOCK, x:x + BLOCK])
                b[:u.shape[0], :u.shape[1]] = u * np.uint8(255)
                yield b

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, blocks(), shape=(height, width), dtype=np.uint8, tile=(BLOCK, BLOCK), compression="zlib",
                     photometric="minisblack", bigtiff=True, metadata=None)
