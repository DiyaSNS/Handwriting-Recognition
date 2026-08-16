"""
Evaluation script covering the Phase 3 "make it genuinely impressive" items:

1. Standard CER/WER on the (writer-independent) test set.
2. Robustness table: CER under clean / rotated / blurred / low-contrast / noisy
   conditions.
3. Error analysis: which characters get confused most often (confusion pairs),
   and CER grouped by word length.

Usage:
    python evaluate.py --checkpoint checkpoints/best.pt --config configs/config.yaml
    python evaluate.py --checkpoint checkpoints/best.pt --config configs/config.yaml --degraded_eval
"""

import argparse
import os
from collections import Counter, defaultdict

import torch
import yaml
from torch.utils.data import DataLoader

from data.dataset import (IAMDataset, ctc_collate_fn, parse_ascii_file,
                           writer_independent_split)
from models.crnn import build_model
from train import decode
from utils.augmentations import CONDITIONS, apply_condition
from utils.metrics import cer, corpus_cer, corpus_wer, wer
from utils.tokenizer import CharTokenizer


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    vocab_path = os.path.join(os.path.dirname(config.get("_config_path", "configs/config.yaml")), "vocab.json")
    tokenizer = CharTokenizer.load(vocab_path) if os.path.exists(vocab_path) else None
    model = build_model(tokenizer.vocab_size if tokenizer else 80, config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config, tokenizer


def evaluate_standard(model, loader, device, tokenizer, strategy="greedy", beam_width=10):
    all_refs, all_hyps = [], []
    with torch.no_grad():
        for images, targets, target_lengths, texts in loader:
            images = images.to(device)
            log_probs = model(images)
            hyps = decode(log_probs.cpu(), tokenizer, strategy=strategy, beam_width=beam_width)
            all_hyps.extend(hyps)
            all_refs.extend(texts)
    return all_refs, all_hyps


def evaluate_degraded_conditions(model, test_samples, data_cfg, tokenizer, device, conditions):
    """Re-runs inference on the test set with each degradation applied
    deterministically, producing the robustness comparison table."""
    import cv2
    import numpy as np

    from data.dataset import image_path_for_id
    from data.preprocessing import preprocess

    results = {}
    subdir = "words" if data_cfg["level"] == "word" else "lines"

    for condition in conditions:
        refs, hyps = [], []
        with torch.no_grad():
            for sample in test_samples:
                path = image_path_for_id(data_cfg["data_dir"], subdir, sample["id"])
                img = cv2.imread(path)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                degraded = apply_condition(gray, condition)
                processed = preprocess(degraded, data_cfg["img_height"], data_cfg["max_img_width"],
                                        apply_deskew=False, apply_denoise=False)
                tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0).float().to(device)
                log_probs = model(tensor)
                hyp = decode(log_probs.cpu(), tokenizer, strategy="greedy")[0]
                refs.append(sample["transcription"])
                hyps.append(hyp)
        results[condition] = corpus_cer(refs, hyps)

    return results


def error_analysis(refs, hyps, top_n=20):
    """Character-level confusion pairs (substitutions only) and CER grouped
    by reference word length -- both directly usable for the "which
    characters get confused" section of the project."""
    confusions = Counter()
    cer_by_length_bucket = defaultdict(list)

    for ref, hyp in zip(refs, hyps):
        # simple aligned diff via DP backtrace would be more precise; for a
        # lightweight version we use character-position comparison on the
        # shorter length, which is adequate for single-word-level analysis
        min_len = min(len(ref), len(hyp))
        for i in range(min_len):
            if ref[i] != hyp[i]:
                confusions[(ref[i], hyp[i])] += 1

        length_bucket = "short (<=4)" if len(ref) <= 4 else "medium (5-8)" if len(ref) <= 8 else "long (9+)"
        cer_by_length_bucket[length_bucket].append(cer(ref, hyp))

    top_confusions = confusions.most_common(top_n)
    avg_cer_by_length = {
        bucket: sum(vals) / len(vals) for bucket, vals in cer_by_length_bucket.items() if vals
    }
    return top_confusions, avg_cer_by_length


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--degraded_eval", action="store_true",
                         help="Also run the clean/rotated/blurred/low-contrast/noisy robustness table")
    parser.add_argument("--beam_search", action="store_true",
                         help="Use CTC beam search instead of greedy decoding for the standard eval")
    parser.add_argument("--beam_width", type=int, default=10)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config["_config_path"] = args.config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_config, tokenizer = load_model(args.checkpoint, device)
    data_cfg = ckpt_config["data"]

    ascii_file = "words.txt" if data_cfg["level"] == "word" else "lines.txt"
    ascii_path = os.path.join(data_cfg["data_dir"], "ascii", ascii_file)
    samples = parse_ascii_file(ascii_path)
    _, _, test_samples = writer_independent_split(
        samples, data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"],
        seed=ckpt_config["train"]["seed"],
    )

    test_ds = IAMDataset(
        test_samples, data_cfg["data_dir"], tokenizer, level=data_cfg["level"],
        img_height=data_cfg["img_height"], max_img_width=data_cfg["max_img_width"], train_mode=False,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=ctc_collate_fn)

    strategy = "beam_search" if args.beam_search else "greedy"
    print(f"\n=== Standard evaluation (writer-independent test set, n={len(test_samples)}, "
          f"decode={strategy}) ===")
    refs, hyps = evaluate_standard(model, test_loader, device, tokenizer,
                                    strategy=strategy, beam_width=args.beam_width)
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

    if args.degraded_eval:
        print("\n=== Robustness under degraded conditions ===")
        conditions = list(CONDITIONS.keys())
        degraded_results = evaluate_degraded_conditions(
            model, test_samples, data_cfg, tokenizer, device, conditions
        )
        print(f"{'Condition':<15}{'CER':>8}")
        for cond, c in degraded_results.items():
            print(f"{cond:<15}{c:>8.4f}")


if __name__ == "__main__":
    main()
