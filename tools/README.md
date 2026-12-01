# Utilities

- `eval_justask_official_features.py`: evaluate the pretrained JustAsk model
  with official S3D features.
- `extract_msvd_eva_features.py`: extract EVA-ViT features from MSVD frame
  directories.

These optional preparation and diagnostic utilities are separate from the
attack optimization code.

Data and checkpoint locations can be overridden with:

```text
MSRVTT_S3D_FEATURES
MSVD_FRAMES_ROOT
MSVD_EVA_FEATURE_OUTPUT_DIR
JUSTASK_MSRVTT_CHECKPOINT
JUSTASK_BERT_PATH
MA_LMM_EVA_VIT_CKPT
```
