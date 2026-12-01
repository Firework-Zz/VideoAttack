# Experiment implementations

Attack code is grouped by experiment type. Model and dataset support code
remains at the repository root because several experiments import it directly.

| Paper component | Entry point | Update rule |
| --- | --- | --- |
| Task-driven pixel attack with keyframe-aware routing, MSRVTT-QA | `task_driven_pixel/malmm_pixel_keyframe_msrvtt.py` | Sign-PGD; gradients propagate only through representative frames |
| Task-driven pixel attack with keyframe-aware routing, MSVD-QA | `task_driven_pixel/malmm_pixel_keyframe_msvd.py` | Sign-PGD; gradients propagate only through representative frames |
| Generic MA-LMM pixel attack | `task_driven_pixel/malmm_pixel.py` | Sign-PGD |
| Task-agnostic feature-disruption baseline with Momentum | `task_agnostic/` | Momentum-based sign-PGD (\(\mu=0.9\)) |
| MA-LMM representation-space attack | `task_driven_representation/malmm_representation.py` | PGD in the visual feature space |
| JustAsk representation-space attack | `task_driven_representation/justask_representation_*.py` | Task-driven feature-space PGD |
| FrozenBiLM representation-space attack | `FrozenBilm/main_feature_frozenbilm*.py` | Task-driven feature-space PGD |
| Momentum-based transfer attack | `transfer/justask_transfer_momentum.py` | Cross-entropy ensemble with Momentum |
| Qwen3-VL attacks and matched-iteration control | `qwen3vl/` | Pixel and representation-space attacks |

The task-agnostic and task-driven pixel attacks do not use the same update
rule. The task-agnostic baseline keeps a Momentum buffer, whereas the
task-driven keyframe-aware implementation directly updates each cluster
perturbation with the sign of its current gradient.

See `CONTRIBUTOR_CODE.md` for code provenance and the original filenames from
the contributing authors.
