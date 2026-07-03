"""Read one license-plate crop with the trained CRNN - no training here.

    python run_pipeline.py --image data/samples/plate_7H5K829.png

Requires a trained model (run `python -m src.train` first).
"""
import argparse
from pathlib import Path

import cv2

from src import config, recognize


def main():
    parser = argparse.ArgumentParser(description="Recognize one license-plate crop")
    parser.add_argument("--image", required=True, help="path to a cropped plate image")
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    parser.add_argument("--out", default=None, help="where to save the annotated result")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    if not Path(args.model).exists():
        raise SystemExit(f"Model not found: {args.model}. Run `python -m src.train` first.")

    model, device = recognize.load_model(args.model)
    rec = recognize.recognize(image, model, device)
    print(f"Recognized text : {rec.text}")
    print(f"Confidence      : {rec.confidence:.2f}")

    config.ensure_dirs()
    out = args.out or str(config.OUTPUTS_DIR / f"recognized_{Path(args.image).stem}.png")
    cv2.imwrite(out, recognize.annotate(image, rec))
    print(f"Annotated result -> {out}")


if __name__ == "__main__":
    main()
