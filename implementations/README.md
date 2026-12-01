# Implementation map

The root-level entry points are retained so that existing commands and links
continue to work. The map below identifies the implementation used for each
paper component.

| Paper component | Entry point | Update rule |
| --- | --- | --- |
| Task-driven pixel attack with keyframe-aware routing, MSRVTT-QA | `main_pixel_malmm_keyframe.py` | Sign-PGD; gradients propagate only through representative frames |
| Task-driven pixel attack with keyframe-aware routing, MSVD-QA | `main_pixel_malmm_keyframe_msvd.py` | Sign-PGD; gradients propagate only through representative frames |
| Generic MA-LMM pixel attack | `main_pixel_malmm.py` | Sign-PGD |
| Task-agnostic feature-disruption baseline with Momentum | `contributor_code/zfy_task_agnostic_momentum/` | Momentum-based sign-PGD (\(\mu=0.9\)) |
| MA-LMM representation-space attack | `main_feature_malmm.py` | PGD in the visual feature space |
| JustAsk representation-space and keyframe attacks | `main_feature_justask.py`, `main_feature_justask_msvd.py`, `just-ask/attack_extractor.py` | Task-driven feature/PGD attacks |
| FrozenBiLM representation-space attack | `FrozenBilm/main_feature_frozenbilm*.py` | Task-driven feature-space PGD |
| Qwen3-VL attacks and matched-iteration control | `modern_qwen/` | Pixel and representation-space attacks |

The task-agnostic and task-driven pixel attacks do not use the same update
rule. The task-agnostic baseline keeps a Momentum buffer, whereas the
task-driven keyframe-aware implementation directly updates each cluster
perturbation with the sign of its current gradient.

See `contributor_code/README.md` for code provenance and the original
filenames from the contributing authors.
