"""Central configuration for the CRNN license-plate OCR."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Directories ---
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"          # synthetic demo/eval plates
REAL_DIR = DATA_DIR / "real"                # optional real plate crops
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
STEPS_DIR = OUTPUTS_DIR / "steps"
MODEL_PATH = MODELS_DIR / "crnn_ocr.pt"

# --- Input image geometry (grayscale, fed to the CNN) ---
IMG_HEIGHT = 32
IMG_WIDTH = 160

# --- Alphabet. Class 0 is reserved as the CTC blank; real characters are 1..N. ---
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
NUM_CLASSES = len(CHARSET) + 1              # 36 characters + 1 blank = 37

# --- Model sizes ---
CNN_OUT = 512                              # channels leaving the CNN backbone
RNN_HIDDEN = 256                           # hidden units per LSTM direction
RNN_LAYERS = 2

# --- Synthetic plate strings ---
MIN_PLATE_LEN = 5
MAX_PLATE_LEN = 8

# --- Training ---
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
ITERATIONS = 5000
VAL_EVERY = 500
VAL_BATCHES = 24
NUM_WORKERS = 0                            # 0 avoids Windows spawn overhead; raise if CPU-bound
SEED = 1234


def ensure_dirs() -> None:
    for d in (DATA_DIR, SAMPLES_DIR, REAL_DIR, MODELS_DIR, OUTPUTS_DIR, STEPS_DIR):
        d.mkdir(parents=True, exist_ok=True)
