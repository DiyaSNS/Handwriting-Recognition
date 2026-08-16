"""
Evaluation for the ViT encoder + Transformer decoder model. Mirrors
evaluate.py's structure (standard CER/WER, degraded-condition robustness,
error analysis) so results are directly comparable to the CRNN baseline --
see compare_models.py for a side-by-side report.

Usage:
    python evaluate_vit.py --checkpoint checkpoints/best_vit.pt --config configs/config_vit.yaml
    python evaluate_vit.py --checkpoint checkpoints/best_vit.pt --config configs/config_vit.yaml --beam_search
"""

import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import parse_ascii_file, writer_independent_split
from evaluate import error_analysis
from models.vit_ocr import ViTOCR
from train_vit import IAMSeq2SeqDataset, seq2seq_collate_fn
from utils.metrics import corpus_cer, corpus_wer
from utils.tokenizer import Seq2SeqTokenizer


def load_vit_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    vocab_path = os.path.join(os.path.dirname(config.get("_config_path", "configs/config_vit.yaml")),
                               "vocab_vit.json")
    tokenizer = Seq2SeqTokenizer.load(vocab_path)

    model_cfg = config["model"]
    data_cfg = config["data"]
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
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config, tokenizer


def evaluate_standard(model, loader, device, tokenizer, beam_search=False, beam_width=5):
    all_refs, all_hyps = [], []
    with torch.no_grad():
        for images, targets, texts in loader:
            images = images.to(device)
            if beam_search:
                generated = model.generate_beam_search(images, beam_width=beam_width)
            else:
                generated = model.generate_greedy(images)
            hyps = [tokenizer.decode(g.tolist()) for g in generated]
            all_hyps.extend(hyps)
            all_refs.extend(texts)
    return all_refs, all_hyps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/config_vit.yaml")
    parser.add_argument("--beam_search", action="store_true")
    parser.add_argument("--beam_width", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, tokenizer = load_vit_model(args.checkpoint, device)
    data_cfg = config["data"]

    ascii_file = "words.txt" if data_cfg["level"] == "word" else "lines.txt"
    ascii_path = os.path.join(data_cfg["data_dir"], "ascii", ascii_file)
    samples = parse_ascii_file(ascii_path)
    _, _, test_samples = writer_independent_split(
        samples, data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"],
        seed=config["train"]["seed"],
    )

    test_ds = IAMSeq2SeqDataset(test_samples, data_cfg["data_dir"], tokenizer, data_cfg["level"],
                                 data_cfg["img_height"], data_cfg["max_img_width"], train_mode=False)
    collate = lambda b: seq2seq_collate_fn(b, tokenizer.pad_id)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate)

    strategy = "beam_search" if args.beam_search else "greedy"
    print(f"\n=== ViT+Transformer evaluation (writer-independent test set, n={len(test_samples)}, "
          f"decode={strategy}) ===")
    refs, hyps = evaluate_standard(model, test_loader, device, tokenizer,
                                    beam_search=args.beam_search, beam_width=args.beam_width)
    print(f"CER: {corpus_cer(refs, hyps):.4f}")
    print(f"WER: {corpus_wer(refs, hyps):.4f}")

    print("\n=== Error analysis ===")
    top_confusions, cer_by_length = error_analysis(refs, hyps)
    print("Top character confusions (ref -> predicted):")
    for (ref_char, hyp_char), count in top_confusions[:10]:
        print(f"  '{ref_char}' -> '{hyp_char}': {count} times")
    print("CER by word length bucket:")
    for bucket, avg in cer_by_length.items():
        print(f"  {bucket}: {avg:.4f}")


if __name__ == "__main__":
    main()
