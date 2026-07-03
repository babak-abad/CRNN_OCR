"""Render synthetic license-plate crops from a text string.

The same renderer produces both the clean demo plates and the raw canvas that
``dataset.py`` then augments into hard, real-world-looking samples. Nothing is
downloaded: the label is simply the text we chose to draw.
"""
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config

_FONT_DIR = Path(r"C:\Windows\Fonts")
_FONT_FILES = [
    "arial.ttf", "arialbd.ttf", "cour.ttf", "courbd.ttf", "consola.ttf",
    "consolab.ttf", "calibri.ttf", "calibrib.ttf", "tahoma.ttf", "tahomabd.ttf",
    "verdana.ttf", "verdanab.ttf", "segoeui.ttf", "segoeuib.ttf", "framd.ttf",
    "trebuc.ttf", "georgia.ttf", "ariblk.ttf", "LSANS.TTF", "lucon.ttf",
]

# Realistic plate colour schemes as (background BGR, foreground BGR).
COLOR_SCHEMES = [
    ((245, 245, 245), (20, 20, 20)),     # white plate, black text  (EU / US)
    ((235, 235, 235), (30, 30, 30)),
    ((60, 200, 240), (20, 20, 20)),      # yellow plate, black text (UK rear)
    ((200, 120, 30), (245, 245, 245)),   # blue plate, white text
    ((40, 40, 40), (240, 240, 240)),     # black plate, white text
    ((235, 240, 240), (40, 40, 150)),    # white plate, dark-red text
]

DEFAULT_FONT = _FONT_DIR / "arialbd.ttf"
_DEFAULT_PLATES = ["7H5K829", "ABC1234", "BX09KLM", "TS18E9", "9920FU"]


def _load_fonts():
    fonts = [str(_FONT_DIR / name) for name in _FONT_FILES if (_FONT_DIR / name).exists()]
    return fonts or [None]            # PIL bitmap default if no TrueType font is found


FONTS = _load_fonts()


def random_text(min_len=config.MIN_PLATE_LEN, max_len=config.MAX_PLATE_LEN, rng=random):
    n = rng.randint(min_len, max_len)
    return "".join(rng.choice(config.CHARSET) for _ in range(n))


def render_plate(text, font_path=None, colors=None, spacing=None, border=True,
                 native_height=64, rng=random):
    """Draw ``text`` as a clean plate crop (BGR uint8). No augmentation here.

    ``spacing`` may be negative to make glyphs touch/overlap (the joined-character
    case that defeats contour segmentation but not the CRNN).
    """
    font_path = font_path if font_path is not None else rng.choice(FONTS)
    bg, fg = colors if colors is not None else rng.choice(COLOR_SCHEMES)
    if spacing is None:
        spacing = rng.randint(2, 10)

    font_size = int(native_height * 0.62)
    font = ImageFont.truetype(str(font_path), font_size) if font_path else ImageFont.load_default()

    boxes = [font.getbbox(ch) for ch in text]
    widths = [max(1, b[2] - b[0]) for b in boxes]
    text_w = sum(widths) + spacing * (len(text) - 1)
    pad_x = int(native_height * 0.35)
    width = max(text_w + 2 * pad_x, native_height)
    height = native_height

    img = Image.new("RGB", (width, height), color=tuple(bg[::-1]))
    draw = ImageDraw.Draw(img)
    x = (width - text_w) // 2
    for ch, w, (l, t, r, b) in zip(text, widths, boxes):
        y = (height - (b - t)) // 2 - t
        draw.text((x - l, y), ch, fill=tuple(fg[::-1]), font=font)
        x += w + spacing

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if border:
        edge = tuple(int(0.55 * c) for c in fg)
        cv2.rectangle(bgr, (1, 1), (width - 2, height - 2), edge, max(1, height // 32))
    return bgr


def write_default_plates(out_dir):
    """Write a handful of clean plates as guaranteed-readable demo inputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for text in _DEFAULT_PLATES:
        img = render_plate(text, font_path=DEFAULT_FONT, colors=COLOR_SCHEMES[0],
                           spacing=8, border=True)
        path = out_dir / f"plate_{text}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths
