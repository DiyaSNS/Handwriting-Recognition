# End-to-End Handwritten Text Recognition

Vision-based sequence recognition on the IAM Handwriting Database.
Phase 1 baseline: CRNN (CNN + BiLSTM) + CTC.
Phase 2 (planned): ViT encoder + Transformer decoder.

## Project layout

```
handwriting-recognition/
├── configs/
│   ├── config.yaml           # CRNN+CTC baseline hyperparameters
│   └── config_vit.yaml       # ViT+Transformer decoder hyperparameters
├── data/
│   ├── download_iam.py       # instructions + helper for setting up IAM locally
│   ├── preprocessing.py      # deskew, denoise, contrast, resize+pad
│   └── dataset.py            # PyTorch Dataset/DataLoader for IAM (CTC target format)
├── models/
│   ├── crnn.py                # CNN (ResNet-ish) + BiLSTM + CTC head -- Phase 1 baseline
│   └── vit_ocr.py             # ViT encoder + Transformer decoder -- Phase 2 model
├── utils/
│   ├── tokenizer.py           # CharTokenizer (CTC) and Seq2SeqTokenizer (autoregressive)
│   ├── metrics.py              # CER / WER, implemented from scratch
│   ├── beam_search.py           # CTC prefix beam search decoding
│   └── augmentations.py         # rotation, blur, noise, contrast, lighting
├── train.py                    # CRNN+CTC training loop
├── train_vit.py                # ViT+Transformer training loop (teacher forcing, label smoothing)
├── evaluate.py                  # CRNN: CER/WER, degraded-condition eval, error analysis
├── evaluate_vit.py               # same for the ViT model (greedy or beam search decoding)
├── compare_models.py              # head-to-head CRNN vs ViT: CER/WER + inference latency
├── demo/
│   └── infer.py                    # single-image -> text inference (CLI demo, CRNN)
└── requirements.txt
```

## Why this structure

- **`data/preprocessing.py`** and **`data/dataset.py`** are shared by both
  models so preprocessing never has to be maintained twice.
- **`models/crnn.py`** and **`models/vit_ocr.py`** are both self-contained
  and swappable -- `train.py`/`evaluate.py` drive the CRNN, `train_vit.py`/
  `evaluate_vit.py` drive the ViT model, and `compare_models.py` puts them
  head-to-head on the same test split, which is exactly the "baseline vs
  advanced model" comparison the project calls for.
- **`utils/metrics.py`** implements CER/WER from scratch (edit distance) and
  **`utils/beam_search.py`** implements CTC prefix beam search from scratch,
  so you can explain exactly how both work in an interview rather than
  importing a black-box library.
- The CRNN uses **`CharTokenizer`** (needs a CTC blank token) while the ViT
  model uses **`Seq2SeqTokenizer`** (needs `<sos>`/`<eos>`/`<pad>` for
  autoregressive generation) -- these are genuinely different requirements,
  not an arbitrary code split.

## Setup

This sandbox has no internet access or GPU, so nothing here has been run —
set it up on your own machine or Colab:

```bash
pip install -r requirements.txt
```

## Getting the IAM dataset

IAM requires free registration before download (no direct/anonymous URL
exists), so this can't be automated for you. See `data/download_iam.py` for
exact steps and the expected folder layout the code expects.

## Running

```bash
# 1. Preprocess + build vocabulary
python data/dataset.py --build_vocab --data_dir /path/to/iam --level word

# 2. Train the CRNN+CTC baseline
python train.py --config configs/config.yaml

# 3. Evaluate (CER/WER, degraded conditions, writer-independent split, error analysis)
python evaluate.py --checkpoint checkpoints/best.pt --config configs/config.yaml
python evaluate.py --checkpoint checkpoints/best.pt --config configs/config.yaml --degraded_eval
python evaluate.py --checkpoint checkpoints/best.pt --config configs/config.yaml --beam_search

# 4. Try it on one image
python demo/infer.py --checkpoint checkpoints/best.pt --image path/to/page.png

# 5. Train the ViT + Transformer decoder (Phase 2)
python train_vit.py --config configs/config_vit.yaml
python evaluate_vit.py --checkpoint checkpoints/best_vit.pt --config configs/config_vit.yaml

# 6. Compare both models head-to-head (CER/WER + inference latency)
python compare_models.py \
    --crnn_checkpoint checkpoints/best.pt --crnn_config configs/config.yaml \
    --vit_checkpoint checkpoints/best_vit.pt --vit_config configs/config_vit.yaml
```

## Roadmap (matches the 4-week plan)

- [x] **Week 1** — IAM loading, preprocessing pipeline, CRNN+CTC baseline, CER/WER
- [x] **Week 2** — CTC beam search decoding (`utils/beam_search.py`, from-scratch
      prefix beam search), augmentations (`utils/augmentations.py`),
      writer-independent split (built into `data/dataset.py`), error analysis
      / confusion counts (`evaluate.py`'s `error_analysis()`)
- [x] **Week 3** — ViT encoder + Transformer decoder (`models/vit_ocr.py`,
      `train_vit.py`), compared against the CRNN baseline via `compare_models.py`
- [ ] **Week 4** — wrap `demo/infer.py` in a small web UI (Flask/Gradio),
      Dockerize, write up final results

### Notes on the Phase 2 (ViT) implementation

- Trained with **teacher forcing** + **cross-entropy with label smoothing**
  (`train_vit.py`), not CTC -- this is a genuinely different training regime
  from the baseline, which is worth calling out explicitly in interviews.
- Inference supports both **greedy** and **beam search** autoregressive
  decoding (`ViTOCR.generate_greedy` / `generate_beam_search` in
  `models/vit_ocr.py`).
- `compare_models.py` also times inference: expect the ViT model's
  token-by-token autoregressive decoding to be slower per-image than the
  CRNN's single forward pass, even if its CER is lower -- that speed/accuracy
  tradeoff is itself a good discussion point for the "ablation experiments"
  item in the plan.
- Still open for a genuine ablation study: patch size, encoder/decoder depth,
  label smoothing on/off, word-level vs line-level. The config files
  (`configs/config.yaml` vs `configs/config_vit.yaml`) are set up so each of
  these is a one-line change.
