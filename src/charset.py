"""Alphabet handling: text <-> class indices and CTC greedy decoding.

Class 0 is the CTC blank. Character ``CHARSET[i]`` maps to class ``i + 1``.
"""
from . import config

CHARSET = config.CHARSET
BLANK = config.BLANK

_char_to_idx = {ch: i + 1 for i, ch in enumerate(CHARSET)}
_idx_to_char = {i + 1: ch for i, ch in enumerate(CHARSET)}


def encode(text):
    """Text -> list of class indices (unknown characters are dropped)."""
    return [_char_to_idx[ch] for ch in text.upper() if ch in _char_to_idx]


def decode_greedy(indices):
    """Collapse a per-timestep argmax path into text (CTC best-path decoding).

    Repeated labels are merged and blanks removed, e.g. ``A A - A -`` -> ``A A``.
    """
    text = []
    prev = -1
    for idx in indices:
        idx = int(idx)
        if idx != prev and idx != BLANK:
            text.append(_idx_to_char.get(idx, ""))
        prev = idx
    return "".join(text)
