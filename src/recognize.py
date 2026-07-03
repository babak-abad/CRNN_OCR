"""Load a trained CRNN and read plate crops (inference only)."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from . import charset, config, dataset
from .model import CRNN


@dataclass
class Recognition:
    text: str
    confidence: float
    gray: np.ndarray            # the 32x160 grayscale image actually fed to the net


def load_model(path=config.MODEL_PATH, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(str(path), map_location=device, weights_only=True)
    model = CRNN().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, device


def _path_confidence(probs, path):
    """Mean probability at the timesteps that actually emit a character."""
    total, count, prev = 0.0, 0, -1
    for t, idx in enumerate(path):
        if idx != prev and idx != config.BLANK:
            total += float(probs[t, idx])
            count += 1
        prev = idx
    return total / count if count else 0.0


@torch.no_grad()
def recognize(image_bgr, model, device):
    tensor = dataset.to_tensor(image_bgr).unsqueeze(0).to(device)   # (1, 1, H, W)
    probs = model(tensor).softmax(2)[:, 0, :]                       # (T, C)
    path = probs.argmax(1).tolist()
    gray = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY),
                      (config.IMG_WIDTH, config.IMG_HEIGHT))
    return Recognition(text=charset.decode_greedy(path),
                       confidence=_path_confidence(probs, path), gray=gray)


def annotate(image_bgr, rec, scale=3):
    """Upscaled plate with the predicted string printed underneath."""
    h, w = image_bgr.shape[:2]
    big = cv2.resize(image_bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    bar = np.full((44, big.shape[1], 3), 255, np.uint8)
    canvas = np.vstack([big, bar])
    label = f"{rec.text or '(none)'}   conf={rec.confidence:.2f}"
    cv2.putText(canvas, label, (8, big.shape[0] + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas
