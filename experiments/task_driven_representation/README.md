# Task-driven representation-space attacks

- `malmm_representation.py`: MA-LMM feature-space attack.
- `justask_representation_msrvtt.py`: JustAsk attack on MSRVTT-QA.
- `justask_representation_msvd.py`: JustAsk attack on MSVD-QA.
- `FrozenBilm/main_feature_frozenbilm.py` and
  `FrozenBilm/main_feature_frozenbilm_msvd.py`: FrozenBiLM attacks.

These attacks optimize perturbations in model-specific visual or multimodal
feature spaces. Run them from the repository root with `PYTHONPATH=.` so the
shared `lavis` and `just-ask` model code remains importable.
