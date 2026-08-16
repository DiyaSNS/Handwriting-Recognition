"""
Head-to-head comparison of the CRNN+CTC baseline vs the ViT+Transformer
decoder model on the same writer-independent test set -- the Week 3
"compare against CRNN baseline" deliverable. Also times inference for a
speed/accuracy tradeoff discussion, which interviewers tend to like.

Usage:
    python compare_models.py \
        --crnn_checkpoint checkpoints/best.pt --crnn_config configs/config.yaml \
        --vit_checkpoint checkpoints/best_vit.pt --vit_config configs/config_vit.yaml
"""

import argparse
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import (IAMDataset, ctc_collate_fn, parse_ascii_file,
                           writer_independent_split)
from evaluate import load_model
from evaluate_vit import load_vit_model
from train import decode as crnn_decode
from train_vit import IAMSeq2SeqDataset, seq2seq_collate_fn
from utils.metrics import corpus_cer, corpus_wer


def time_inference(fn, n_batches=5):
    start = time.time()
    for _ in range(n_batches):
        fn()
    elapsed = time.time() - start
    return elapsed / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crnn_checkpoint", required=True)
    parser.add_argument("--crnn_config", default="configs/config.yaml")
    parser.add_argument("--vit_checkpoint", required=True)
    parser.add_argument("--vit_config", default="configs/config_vit.yaml")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- CRNN baseline ---
    crnn_model, crnn_config, crnn_tokenizer = load_model(args.crnn_checkpoint, device)
    data_cfg = crnn_config["data"]
    ascii_file = "words.txt" if data_cfg["level"] == "word" else "lines.txt"
    ascii_path = os.path.join(data_cfg["data_dir"], "ascii", ascii_file)
    samples = parse_ascii_file(ascii_path)
    _, _, test_samples = writer_independent_split(
        samples, data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"],
        seed=crnn_config["train"]["seed"],
    )
    crnn_test_ds = IAMDataset(test_samples, data_cfg["data_dir"], crnn_tokenizer, data_cfg["level"],
                               data_cfg["img_height"], data_cfg["max_img_width"], train_mode=False)
    crnn_loader = DataLoader(crnn_test_ds, batch_size=64, shuffle=False, collate_fn=ctc_collate_fn)

    crnn_refs, crnn_hyps = [], []
    with torch.no_grad():
        for images, targets, target_lengths, texts in crnn_loader:
            images = images.to(device)
            log_probs = crnn_model(images)
            hyps = crnn_decode(log_probs.cpu(), crnn_tokenizer, strategy="greedy")
            crnn_hyps.extend(hyps)
            crnn_refs.extend(texts)
    crnn_cer = corpus_cer(crnn_refs, crnn_hyps)
    crnn_wer = corpus_wer(crnn_refs, crnn_hyps)

    sample_batch = next(iter(crnn_loader))
    crnn_images = sample_batch[0].to(device)
    crnn_latency = time_inference(lambda: crnn_model(crnn_images))

    # --- ViT + Transformer decoder ---
    vit_model, vit_config, vit_tokenizer = load_vit_model(args.vit_checkpoint, device)
    vit_test_ds = IAMSeq2SeqDataset(test_samples, data_cfg["data_dir"], vit_tokenizer, data_cfg["level"],
                                     data_cfg["img_height"], data_cfg["max_img_width"], train_mode=False)
    vit_collate = lambda b: seq2seq_collate_fn(b, vit_tokenizer.pad_id)
    vit_loader = DataLoader(vit_test_ds, batch_size=64, shuffle=False, collate_fn=vit_collate)

    vit_refs, vit_hyps = [], []
    with torch.no_grad():
        for images, targets, texts in vit_loader:
            images = images.to(device)
            generated = vit_model.generate_greedy(images)
            hyps = [vit_tokenizer.decode(g.tolist()) for g in generated]
            vit_hyps.extend(hyps)
            vit_refs.extend(texts)
    vit_cer = corpus_cer(vit_refs, vit_hyps)
    vit_wer = corpus_wer(vit_refs, vit_hyps)

    sample_vit_batch = next(iter(vit_loader))
    vit_images = sample_vit_batch[0].to(device)
    vit_latency = time_inference(lambda: vit_model.generate_greedy(vit_images))

    # --- report ---
    print(f"\n{'Model':<20}{'CER':>8}{'WER':>8}{'Avg batch latency (s)':>24}")
    print(f"{'CRNN + CTC':<20}{crnn_cer:>8.4f}{crnn_wer:>8.4f}{crnn_latency:>24.4f}")
    print(f"{'ViT + Transformer':<20}{vit_cer:>8.4f}{vit_wer:>8.4f}{vit_latency:>24.4f}")

    print("\nNote: ViT+Transformer latency is per-image autoregressive decoding "
          "(generate_greedy loops token-by-token), while CRNN is a single forward "
          "pass -- expect CRNN to be meaningfully faster at inference even if ViT "
          "reaches lower CER, which is itself a good ablation/discussion point.")


if __name__ == "__main__":
    main()
