# Task-driven representation-space attacks

- `malmm_representation.py`: MA-LMM feature-space attack.
- `justask_representation_msrvtt.py`: JustAsk attack on MSRVTT-QA.
- `justask_representation_msvd.py`: JustAsk attack on MSVD-QA.
- `FrozenBilm/main_feature_frozenbilm.py` and
  `FrozenBilm/main_feature_frozenbilm_msvd.py`: FrozenBiLM attacks.

These attacks optimize perturbations in model-specific visual or multimodal
feature spaces. Run them from the repository root with `PYTHONPATH=.` so the
shared `lavis` and `just-ask` model code remains importable.

Feature and checkpoint locations are configurable through:

```text
MSRVTT_S3D_FEATURES
MSVD_QA_ROOT
JUSTASK_MSRVTT_CHECKPOINT
JUSTASK_MSVD_CHECKPOINT
JUSTASK_BERT_PATH
JUSTASK_RESULTS_DIR
MA_LMM_CLEAN_FEATS_DIR
MA_LMM_VICUNA_PATH
MA_LMM_CHECKPOINT
MA_LMM_REPRESENTATION_OUTPUT_DIR
```

All other paths default to the repository-relative `data/`, `checkpoints/`,
and `outputs/` layout.
