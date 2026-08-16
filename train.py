"""
Training loop for the CRNN + CTC baseline.

Usage:
    python train.py --config configs/config.yaml
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import (IAMDataset, ctc_collate_fn, parse_ascii_file,
                           writer_independent_split)
from models.crnn import build_model
from utils.metrics import corpus_cer, corpus_wer
from utils.tokenizer import CharTokenizer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def greedy_decode(log_probs: torch.Tensor, tokenizer: CharTokenizer) -> list:
    """log_probs: (T, B, vocab_size) -> list[str], one per batch item."""
    preds = log_probs.argmax(dim=2).permute(1, 0)  # (B, T)
    return [tokenizer.decode(p.tolist()) for p in preds]


def decode(log_probs: torch.Tensor, tokenizer: CharTokenizer, strategy: str = "greedy",
           beam_width: int = 10) -> list:
    """Dispatches to greedy or beam search decoding based on `strategy`
    (read from configs/config.yaml's `decode.strategy`). Beam search is
    slower (O(T * beam_width * vocab)) so it's normally used at eval/demo
    time, not inside the training loop."""
    if strategy == "beam_search":
        from utils.beam_search import batch_beam_search_decode
        return batch_beam_search_decode(log_probs, tokenizer, beam_width=beam_width)
    return greedy_decode(log_probs, tokenizer)


def run_epoch(model, loader, criterion, optimizer, device, tokenizer, train_mode: bool):
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    all_refs, all_hyps = [], []

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, targets, target_lengths, texts in tqdm(loader, leave=False):
            images = images.to(device)
            targets = targets.to(device)

            log_probs = model(images)  # (T, B, vocab_size)
            input_lengths = torch.full(
                size=(images.size(0),), fill_value=log_probs.size(0), dtype=torch.long
            )

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            hyps = greedy_decode(log_probs.detach().cpu(), tokenizer)
            all_hyps.extend(hyps)
            all_refs.extend(texts)

    avg_loss = total_loss / len(loader.dataset)
    epoch_cer = corpus_cer(all_refs, all_hyps)
    epoch_wer = corpus_wer(all_refs, all_hyps)
    return avg_loss, epoch_cer, epoch_wer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = config["data"]
    ascii_file = "words.txt" if data_cfg["level"] == "word" else "lines.txt"
    ascii_path = os.path.join(data_cfg["data_dir"], "ascii", ascii_file)
    samples = parse_ascii_file(ascii_path)

    train_samples, val_samples, test_samples = writer_independent_split(
        samples, data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"],
        seed=config["train"]["seed"],
    )
    print(f"train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")

    vocab_path = os.path.join(os.path.dirname(args.config), "vocab.json")
    if os.path.exists(vocab_path):
        tokenizer = CharTokenizer.load(vocab_path)
    else:
        tokenizer = CharTokenizer.build_from_texts([s["transcription"] for s in train_samples])
        tokenizer.save(vocab_path)
    print(f"Vocab size: {tokenizer.vocab_size}")

    train_ds = IAMDataset(
        train_samples, data_cfg["data_dir"], tokenizer, level=data_cfg["level"],
        img_height=data_cfg["img_height"], max_img_width=data_cfg["max_img_width"],
        train_mode=True, aug_config=config.get("augmentation", {}),
    )
    val_ds = IAMDataset(
        val_samples, data_cfg["data_dir"], tokenizer, level=data_cfg["level"],
        img_height=data_cfg["img_height"], max_img_width=data_cfg["max_img_width"],
        train_mode=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=config["train"]["batch_size"], shuffle=True,
        num_workers=data_cfg["num_workers"], collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["train"]["batch_size"], shuffle=False,
        num_workers=data_cfg["num_workers"], collate_fn=ctc_collate_fn,
    )

    model = build_model(tokenizer.vocab_size, config).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["train"]["lr"], weight_decay=config["train"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["train"]["epochs"])

    os.makedirs(config["train"]["checkpoint_dir"], exist_ok=True)
    best_val_cer = float("inf")
    patience_counter = 0

    for epoch in range(1, config["train"]["epochs"] + 1):
        train_loss, train_cer, train_wer = run_epoch(
            model, train_loader, criterion, optimizer, device, tokenizer, train_mode=True
        )
        val_loss, val_cer, val_wer = run_epoch(
            model, val_loader, criterion, optimizer, device, tokenizer, train_mode=False
        )
        scheduler.step()

        print(
            f"Epoch {epoch:3d} | train_loss {train_loss:.4f} CER {train_cer:.4f} WER {train_wer:.4f} "
            f"| val_loss {val_loss:.4f} CER {val_cer:.4f} WER {val_wer:.4f}"
        )

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            patience_counter = 0
            ckpt_path = os.path.join(config["train"]["checkpoint_dir"], "best.pt")
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "val_cer": val_cer,
                "val_wer": val_wer,
                "epoch": epoch,
            }, ckpt_path)
            print(f"  -> saved new best checkpoint (val CER {val_cer:.4f}) to {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["train"]["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch} (no val CER improvement for "
                      f"{config['train']['early_stopping_patience']} epochs)")
                break


if __name__ == "__main__":
    main()
