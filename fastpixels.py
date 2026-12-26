"""Per-pixel work in C, so that full-screen video keeps its pace on a Raspberry Pi.

fastpixels.c is compiled once, on the first run, and kept in ~/.cache/pixel-frame.
Without a C compiler everything still works in NumPy, about three times slower.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("fastpixels.c")
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")/"pixel-frame"


def _build(library: Path) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:  # renamed into place, never half-written
        built = Path(folder)/"fastpixels.so"
        subprocess.run([shutil.which("cc") or shutil.which("gcc") or "cc", "-O3", "-shared", "-fPIC", "-o", built, SOURCE],
                       check=True, capture_output=True, timeout=60)
        with open(built, "rb") as file:
            os.fsync(file.fileno())  # or a power cut soon after could leave it empty
        built.replace(library)


def compiled() -> ctypes.CDLL | None:
    try:
        code = SOURCE.read_bytes()
        library = CACHE/f"fastpixels-{hashlib.sha256(code + platform.machine().encode()).hexdigest()[:16]}.so"
        if not library.exists():
            _build(library)
        try:
            loaded = ctypes.CDLL(str(library))
        except OSError:  # damaged: make it again
            library.unlink()
            _build(library)
            loaded = ctypes.CDLL(str(library))
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Drawing without the C helper: {error}", file=sys.stderr, flush=True)
        return None
    pointer, number = ctypes.c_void_p, ctypes.c_long
    for name, kinds in (("light", [pointer]*3 + [number]*2),
                        ("stamp", [pointer, number, number, pointer, pointer, number, pointer, pointer, number, pointer]),
                        ("blend", [pointer]*3 + [number, ctypes.c_uint32]),
                        ("overlay", [pointer]*4 + [number]*3),
                        ("pack", [pointer]*3 + [number]*2),
                        ("pack_video", [pointer]*3 + [number]*2 + [pointer])):
        getattr(loaded, name).argtypes, getattr(loaded, name).restype = kinds, None
    return loaded


_C = compiled()
_HELPER = ThreadPoolExecutor(1)  # lights the lower half of a picture while the caller lights the upper


def bayer(size: int) -> np.ndarray:
    """Ordered-dither thresholds 0..size*size-1."""
    matrix = np.zeros((1, 1), np.uint16)
    while matrix.shape[0] < size:
        matrix = np.block([[4*matrix, 4*matrix+2], [4*matrix+3, 4*matrix+1]])
    return matrix


_PATTERN = ((bayer(8)*2 + 1)*255//128).astype(np.uint8)


def pack(rgb: np.ndarray) -> np.ndarray:
    """An 8-bit RGB picture as RGB565, dithered: a clear sky has too few 16-bit colours to be smooth without."""
    height, width = rgb.shape[:2]
    if _C and rgb.flags.c_contiguous and rgb.dtype == np.uint8:
        image = np.empty((height, width), np.uint16)
        _C.pack(rgb.ctypes.data, image.ctypes.data, _PATTERN.ctypes.data, width, height)
        return image
    pattern = np.tile(_PATTERN, (height//8 + 1, width//8 + 1))[:height, :width].astype(np.uint16)
    r, g, b = ((rgb[..., channel]*np.uint16(levels) + pattern)//255 for channel, levels in enumerate((31, 63, 31)))
    return r << 11 | g << 5 | b


def pack_video(planes: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """A video picture (planar 4:2:0, BT.709) as RGB565, dithered as by pack. None without the C helper."""
    if not _C or width % 2 or height % 2 or planes.size != width*height*3//2:
        return None
    image, row = np.empty((height, width), np.uint16), np.empty(width + 2, np.int32)
    _C.pack_video(planes.ctypes.data, image.ctypes.data, _PATTERN.ctypes.data, width, height, row.ctypes.data)
    return image


def light(source: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """A picture through four lookup tables, one per cell (row*2 + column) of a 2x2 pattern."""
    image = np.empty(source.shape, np.uint16)
    if _C and source.flags.c_contiguous and tables.flags.c_contiguous:
        height, width = source.shape

        def band(top: int, bottom: int) -> None:
            _C.light(source[top:].ctypes.data, image[top:].ctypes.data, tables.ctypes.data, width, bottom - top)
        middle = height//4*2  # even, so that the pattern carries on across the bands
        other = _HELPER.submit(band, middle, height)
        band(0, middle)
        other.result()
    else:
        for row in (0, 1):
            for column in (0, 1):
                image[row::2, column::2] = tables[row*2 + column][source[row::2, column::2]]
    return image


def stamp(image: np.ndarray, left: np.ndarray, top: np.ndarray, across, down, table: np.ndarray) -> None:
    """Pass the pixels under a small shape through a table, in the picture itself.

    The shape is a list of points (across, down) and is put at every place (left, top).
    What falls outside the picture is left out. Where shapes overlap, a pixel changes once or more."""
    left, top, across, down = (np.ascontiguousarray(values, np.int32) for values in (left, top, across, down))
    height, width = image.shape
    if _C and image.flags.c_contiguous:
        _C.stamp(image.ctypes.data, width, height, left.ctypes.data, top.ctypes.data, len(left),
                 across.ctypes.data, down.ctypes.data, len(across), table.ctypes.data)
        return
    x, y = left[:, None] + across, top[:, None] + down
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x[inside], y[inside]
    image[y, x] = table[image[y, x]]


def blend(first: np.ndarray, second: np.ndarray, amount: float) -> np.ndarray:
    """A mix of two pictures: 0 is the first, 1 the second, in 32 steps."""
    share = round(32*min(1, max(0, amount)))
    image = np.empty(first.shape, np.uint16)
    if _C and first.flags.c_contiguous and second.flags.c_contiguous:
        _C.blend(first.ctypes.data, second.ctypes.data, image.ctypes.data, first.size, share)
        return image
    a, b = (np.asarray(picture, np.uint32) for picture in (first, second))
    a, b = (a | a << 16) & 0x07E0F81F, (b | b << 16) & 0x07E0F81F
    mixed = (a*np.uint32(32 - share) + b*np.uint32(share)) >> 5 & 0x07E0F81F
    return (mixed | mixed >> 16).astype(np.uint16)


def overlay(image: np.ndarray, top: int, left: int, layer: np.ndarray, frame: np.ndarray | None = None,
            first: np.ndarray | None = None) -> None:
    """Lay a light over a part of a picture, in the picture itself: each colour level becomes level*keep + add.

    The layer is (height, width, 4) floats: keep, and what to add to red, green and blue, in RGB565 levels.
    Given the scene's frame and its first one, whatever passes in front of the light stays as it is."""
    height, width = layer.shape[:2]
    area = np.s_[top:top + height, left:left + width]
    pictures = [image] if frame is None else [image, frame, first]
    if _C and layer.dtype == np.float32 and all(picture.flags.c_contiguous for picture in (*pictures, layer)):
        places = [picture.ctypes.data + (top*image.shape[1] + left)*2 for picture in pictures] + [None, None]
        _C.overlay(*places[:3], layer.ctypes.data, image.shape[1], width, height)
        return
    levels = [(picture[area] >> shift & most).astype(np.int32) for picture in pictures
              for shift, most in ((11, 31), (5, 63), (0, 31))]
    covered = layer[..., 0] != 1
    for now, then, slack in zip(levels[3:6], levels[6:], (2, 4, 2)):
        covered &= np.abs(now - then) <= slack
    red, green, blue = (np.clip(level*layer[..., 0] + layer[..., i + 1], 0, most).astype(np.uint16)
                        for i, (level, most) in enumerate(zip(levels, (31, 63, 31))))
    image[area] = np.where(covered, red << 11 | green << 5 | blue, image[area])
