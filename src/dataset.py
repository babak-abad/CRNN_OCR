"""Synthetic training data: augment rendered plates and serve them as tensors.

A CRNN needs many labelled plate images. Instead of downloading and hand-labelling
one, we render random strings (``plate_gen``) and degrade them with the same
distortions a real camera introduces - blur, low resolution, noise, skew, uneven
light and touching characters. The label is the string we drew, so no annotated
dataset is required for training.
"""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import charset, config, plate_gen


class _Rng:
    """Bundles a seeded ``random.Random`` and ``np.random.RandomState`` together."""
    __slots__ = ("r", "np")

    def __init__(self, seed):
        self.r = random.Random(seed)
        self.np = np.random.RandomState(seed % (2 ** 31 - 1))


# --- Individual degradations (operate on BGR uint8 images) -------------------

def _rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _perspective(img, mag, rng):
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.r.uniform(0, mag) * w, rng.r.uniform(0, mag) * h],
        [w - rng.r.uniform(0, mag) * w, rng.r.uniform(0, mag) * h],
        [w - rng.r.uniform(0, mag) * w, h - rng.r.uniform(0, mag) * h],
        [rng.r.uniform(0, mag) * w, h - rng.r.uniform(0, mag) * h],
    ])
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _gaussian_blur(img, ksize):
    k = int(ksize) | 1
    return cv2.GaussianBlur(img, (k, k), 0)


def _motion_blur(img, ksize, rng):
    k = max(3, int(ksize) | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    if rng.r.random() < 0.5:
        kernel = kernel.T
    return cv2.filter2D(img, -1, kernel)


def _downscale(img, factor):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(4, int(w / factor)), max(4, int(h / factor))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _noise(img, sigma, rng):
    out = img.astype(np.float32) + rng.np.randn(*img.shape) * sigma
    return np.clip(out, 0, 255).astype(np.uint8)


def _brightness_gradient(img, strength, rng):
    """A linear light gradient across a random direction => shadow / glare."""
    h, w = img.shape[:2]
    gx, gy = rng.r.uniform(-1, 1), rng.r.uniform(-1, 1)
    grad = gx * np.linspace(-1, 1, w)[None, :] + gy * np.linspace(-1, 1, h)[:, None]
    grad = grad / (np.abs(grad).max() + 1e-6)
    factor = (1.0 + strength * grad)[..., None]
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _jpeg(img, quality):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


def _screws(img, rng):
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(rng.r.randint(1, 3)):
        cv2.circle(out, (rng.r.randint(0, w), rng.r.randint(0, h)),
                   rng.r.randint(1, max(2, h // 12)), (90, 90, 90), -1)
    return out


# --- Tensor conversion -------------------------------------------------------

def to_tensor(img_bgr):
    """Grayscale, resize to (H, W) and normalise to roughly [-1, 1]."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    x = (gray.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x).unsqueeze(0)          # (1, H, W)


# --- Random training augmentation --------------------------------------------

def augment_train(img, rng):
    if rng.r.random() < 0.6:
        img = _rotate(img, rng.r.uniform(-8, 8))
    if rng.r.random() < 0.4:
        img = _perspective(img, 0.10, rng)
    if rng.r.random() < 0.4:
        img = _brightness_gradient(img, rng.r.uniform(0.2, 0.6), rng)
    if rng.r.random() < 0.5:
        if rng.r.random() < 0.5:
            img = _gaussian_blur(img, rng.r.randint(1, 3) * 2 + 1)
        else:
            img = _motion_blur(img, rng.r.randint(3, 9), rng)
    if rng.r.random() < 0.5:
        img = _downscale(img, rng.r.uniform(1.5, 4.0))
    if rng.r.random() < 0.5:
        img = _noise(img, rng.r.uniform(4, 20), rng)
    if rng.r.random() < 0.25:
        img = _screws(img, rng)
    if rng.r.random() < 0.5:
        img = _jpeg(img, rng.r.randint(25, 75))
    return img


def augment_eval(img, rng):
    """A milder, fixed-strength degradation used for the validation split."""
    img = _rotate(img, rng.r.uniform(-5, 5))
    if rng.r.random() < 0.7:
        img = _gaussian_blur(img, 3)
    if rng.r.random() < 0.7:
        img = _downscale(img, rng.r.uniform(1.5, 3.0))
    if rng.r.random() < 0.7:
        img = _noise(img, rng.r.uniform(5, 15), rng)
    return img


# --- Labelled easy->hard presets for the comparison gallery ------------------

DIFFICULTIES = ["clean", "blur", "low-res", "noise", "rotation", "shadow", "joined", "combo"]


def make_difficulty(text, kind, seed=0):
    """Render ``text`` at a named, reproducible difficulty level (BGR image)."""
    rng = _Rng(seed)
    spacing = -3 if kind == "joined" else 8
    img = plate_gen.render_plate(text, font_path=plate_gen.DEFAULT_FONT,
                                 colors=plate_gen.COLOR_SCHEMES[0], spacing=spacing,
                                 border=True, rng=rng.r)
    if kind == "clean":
        pass
    elif kind == "blur":
        img = _motion_blur(_gaussian_blur(img, 7), 9, rng)
    elif kind == "low-res":
        img = _downscale(img, 5.5)
    elif kind == "noise":
        img = _jpeg(_noise(img, 30, rng), 22)
    elif kind == "rotation":
        img = _perspective(_rotate(img, 11), 0.16, rng)
    elif kind == "shadow":
        img = _brightness_gradient(img, 0.8, rng)
    elif kind == "joined":
        img = _gaussian_blur(img, 3)
    elif kind == "combo":
        img = _rotate(img, 7)
        img = _perspective(img, 0.12, rng)
        img = _downscale(img, 3.4)
        img = _brightness_gradient(img, 0.5, rng)
        img = _jpeg(_noise(img, 14, rng), 32)
    else:
        raise ValueError(f"Unknown difficulty '{kind}'")
    return img


# --- Torch dataset -----------------------------------------------------------

class SyntheticPlates(Dataset):
    """Generates a fresh augmented plate per index (deterministic given a seed)."""

    def __init__(self, length, seed=0, train=True):
        self.length = length
        self.seed = seed
        self.train = train

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = _Rng(self.seed * 1_000_003 + idx)
        text = plate_gen.random_text(rng=rng.r)
        spacing = rng.r.randint(-6, 1) if (self.train and rng.r.random() < 0.15) else None
        img = plate_gen.render_plate(text, spacing=spacing, rng=rng.r)
        img = augment_train(img, rng) if self.train else augment_eval(img, rng)
        target = torch.tensor(charset.encode(text), dtype=torch.long)
        return to_tensor(img), target, text


def collate(batch):
    """Pack a batch for nn.CTCLoss: stacked images + concatenated targets."""
    imgs, targets, texts = zip(*batch)
    images = torch.stack(imgs, 0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_cat = torch.cat(targets) if len(targets) else torch.zeros(0, dtype=torch.long)
    return images, targets_cat, target_lengths, list(texts)
