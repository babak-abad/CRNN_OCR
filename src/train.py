"""Train the CRNN with CTC loss on synthetic plates and save the best model.

    python -m src.train                      # full run (uses the GPU if present)
    python -m src.train --iterations 2000    # shorter run
    python -m src.train --cpu                # force CPU
"""
import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import charset, config, dataset
from .model import CRNN


def decode_batch(logits):
    """(T, B, C) logits -> list of strings via CTC greedy decoding."""
    paths = logits.argmax(2).permute(1, 0)                 # (B, T)
    return [charset.decode_greedy(p.tolist()) for p in paths]


def char_accuracy(pred, gt):
    hits = sum(p == g for p, g in zip(pred, gt))
    return hits / max(len(gt), len(pred), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    exact, chars, n = 0, 0.0, 0
    for images, _, _, texts in loader:
        preds = decode_batch(model(images.to(device)))
        for pred, gt in zip(preds, texts):
            exact += int(pred == gt)
            chars += char_accuracy(pred, gt)
            n += 1
    model.train()
    return exact / max(n, 1), chars / max(n, 1)


def save(model, seq_acc=0.0, char_acc=0.0):
    torch.save({
        "state_dict": model.state_dict(),
        "charset": config.CHARSET,
        "img_size": [config.IMG_HEIGHT, config.IMG_WIDTH],
        "seq_acc": seq_acc,
        "char_acc": char_acc,
    }, config.MODEL_PATH)


def train(iterations=config.ITERATIONS, batch_size=config.BATCH_SIZE,
          lr=config.LEARNING_RATE, num_workers=config.NUM_WORKERS, device=None):
    config.ensure_dirs()
    torch.manual_seed(config.SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = CRNN().to(device)
    seq_len = model.sequence_length()
    print(f"Device: {device}   CRNN time steps T = {seq_len} "
          f"(need >= 2*max_len+1 = {2 * config.MAX_PLATE_LEN + 1})")

    train_set = dataset.SyntheticPlates(iterations * batch_size, seed=1, train=True)
    val_set = dataset.SyntheticPlates(config.VAL_BATCHES * batch_size, seed=999, train=False)
    common = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=dataset.collate)
    train_loader = DataLoader(train_set, shuffle=False, drop_last=True,
                              pin_memory=(device == "cuda"), **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)

    criterion = nn.CTCLoss(blank=config.BLANK, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=iterations)

    best, running, t0 = 0.0, 0.0, time.time()
    for step, (images, targets, target_lengths, _texts) in enumerate(train_loader, 1):
        images, targets = images.to(device), targets.to(device)
        logits = model(images)                                 # (T, B, C)
        input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long)
        loss = criterion(logits.log_softmax(2), targets, input_lengths, target_lengths)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        running += loss.item()

        if step % 100 == 0:
            print(f"  step {step}/{iterations}  loss={running / 100:.3f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)")
            running = 0.0

        if step % config.VAL_EVERY == 0 or step == iterations:
            seq_acc, char_acc = evaluate(model, val_loader, device)
            flag = ""
            if seq_acc >= best:
                best = seq_acc
                save(model, seq_acc, char_acc)
                flag = "  <- saved (best)"
            print(f"  [val @ {step}] sequence_acc={seq_acc:.3f}  char_acc={char_acc:.3f}{flag}")

    print(f"Done in {time.time() - t0:.0f}s. Best sequence accuracy = {best:.3f}. "
          f"Model -> {config.MODEL_PATH}")
    return best


def main():
    parser = argparse.ArgumentParser(description="Train the CRNN OCR")
    parser.add_argument("--iterations", type=int, default=config.ITERATIONS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--cpu", action="store_true", help="force CPU training")
    args = parser.parse_args()
    train(iterations=args.iterations, batch_size=args.batch_size, lr=args.lr,
          num_workers=args.workers, device="cpu" if args.cpu else None)


if __name__ == "__main__":
    main()
