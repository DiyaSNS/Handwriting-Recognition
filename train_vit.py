"""
Training loop for the ViT encoder + Transformer decoder model (Phase 2).
Mirrors train.py's structure so the two are easy to diff/compare, but swaps
CTC for teacher-forced cross-entropy with label smoothing.

Usage:
    python train_vit.py --config configs/config_vit.yaml
"""

import argparse
import os

import torch
import torch.nn as nn
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import (image_path_for_id, parse_ascii_file,
                           writer_independent_split)
from models.vit_ocr import ViTOCR
from train import set_seed
from utils.metrics import corpus_cer, corpus_wer
from utils.tokenizer import Seq2SeqTokenizer


class IAMSeq2SeqDataset(torch.utils.data.Dataset):
    """Same underlying IAM data as data/dataset.py's IAMDataset, but targets
    are encoded with <sos>/<eos> for autoregressive training instead of
    being CTC-flattened."""

    def __init__(self, samples, data_dir, tokenizer, level, img_height, max_img_width, train_mode=False):
        import cv2

        from data.preprocessing import preprocess
        self._cv2 = cv2
        self._preprocess = preprocess

        self.samples = samples
        self.data_dir = data_dir
        self.subdir = "words" if level == "word" else "lines"
        self.tokenizer = tokenizer
        self.img_height = img_height
        self.max_img_width = max_img_width
        self.train_mode = train_mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        path = image_path_for_id(self.data_dir, self.subdir, sample["id"])
        img = self._cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)

        processed = self._preprocess(gray, self.img_height, self.max_img_width)
        tensor = torch.from_numpy(processed).unsqueeze(0).float()

        text = sample["transcription"]
        target_ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)  # <sos> ... <eos>
        return tensor, target_ids, text


def seq2seq_collate_fn(batch, pad_id: int):
    images, targets, texts = zip(*batch)
    images = torch.stack(images, dim=0)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=pad_id)
    return images, targets_padded, list(texts)


def run_epoch(model, loader, criterion, optimizer, device, tokenizer, train_mode: bool):
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    all_refs, all_hyps = [], []

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, targets, texts in tqdm(loader, leave=False):
            images, targets = images.to(device), targets.to(device)

            # teacher forcing: decoder input is targets[:-1], labels are targets[1:]
            tgt_input = targets[:, :-1]
            tgt_labels = targets[:, 1:]

            logits = model(images, tgt_input)  # (B, tgt_len-1, vocab_size)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_labels.reshape(-1))

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            if not train_mode:
                generated = model.generate_greedy(images)
                hyps = [tokenizer.decode(g.tolist()) for g in generated]
                all_hyps.extend(hyps)
                all_refs.extend(texts)

    avg_loss = total_loss / len(loader.dataset)
    if train_mode:
        return avg_loss, None, None
    return avg_loss, corpus_cer(all_refs, all_hyps), corpus_wer(all_refs, all_hyps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_vit.yaml")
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

    train_samples, val_samples, _ = writer_independent_split(
        samples, data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"],
        seed=config["train"]["seed"],
    )
    print(f"train={len(train_samples)} val={len(val_samples)}")

    vocab_path = os.path.join(os.path.dirname(args.config), "vocab_vit.json")
    if os.path.exists(vocab_path):
        tokenizer = Seq2SeqTokenizer.load(vocab_path)
    else:
        tokenizer = Seq2SeqTokenizer.build_from_texts([s["transcription"] for s in train_samples])
        tokenizer.save(vocab_path)
    print(f"Vocab size: {tokenizer.vocab_size}")

    train_ds = IAMSeq2SeqDataset(
        train_samples, data_cfg["data_dir"], tokenizer, data_cfg["level"],
        data_cfg["img_height"], data_cfg["max_img_width"], train_mode=True,
    )
    val_ds = IAMSeq2SeqDataset(
        val_samples, data_cfg["data_dir"], tokenizer, data_cfg["level"],
        data_cfg["img_height"], data_cfg["max_img_width"], train_mode=False,
    )

    collate = lambda b: seq2seq_collate_fn(b, tokenizer.pad_id)
    train_loader = DataLoader(train_ds, batch_size=config["train"]["batch_size"], shuffle=True,
                               num_workers=data_cfg["num_workers"], collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=config["train"]["batch_size"], shuffle=False,
                             num_workers=data_cfg["num_workers"], collate_fn=collate)

    model_cfg = config["model"]
    model = ViTOCR(
        vocab_size=tokenizer.vocab_size,
        img_height=data_cfg["img_height"],
        img_width=data_cfg["max_img_width"],
        patch_size=tuple(model_cfg.get("patch_size", [8, 8])),
        embed_dim=model_cfg.get("embed_dim", 256),
        encoder_layers=model_cfg.get("encoder_layers", 6),
        decoder_layers=model_cfg.get("decoder_layers", 6),
        num_heads=model_cfg.get("num_heads", 8),
        dropout=model_cfg.get("dropout", 0.1),
        pad_id=tokenizer.pad_id,
        sos_id=tokenizer.sos_id,
        eos_id=tokenizer.eos_id,
        max_gen_len=model_cfg.get("max_gen_len", 32),
    ).to(device)

    # label smoothing is one of the explicitly-requested Phase 2 experiments
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id,
                                     label_smoothing=model_cfg.get("label_smoothing", 0.1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["lr"],
                                   weight_decay=config["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["train"]["epochs"])

    os.makedirs(config["train"]["checkpoint_dir"], exist_ok=True)
    best_val_cer = float("inf")
    patience_counter = 0

    for epoch in range(1, config["train"]["epochs"] + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, tokenizer, True)
        val_loss, val_cer, val_wer = run_epoch(model, val_loader, criterion, optimizer, device, tokenizer, False)
        scheduler.step()

        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"CER {val_cer:.4f} WER {val_wer:.4f}")

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            patience_counter = 0
            ckpt_path = os.path.join(config["train"]["checkpoint_dir"], "best_vit.pt")
            torch.save({"model_state": model.state_dict(), "config": config,
                        "val_cer": val_cer, "val_wer": val_wer, "epoch": epoch}, ckpt_path)
            print(f"  -> saved new best checkpoint (val CER {val_cer:.4f}) to {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["train"]["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch}")
                break


if __name__ == "__main__":
    main()
