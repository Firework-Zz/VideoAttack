# Hierarchical Safety Failures in Video Reasoning: A Task-Driven Representation Method

Official code release for **VideoAttack**.

This repository contains the task-driven pixel-space attack, the task-agnostic
feature-disruption baseline, the representation-space diagnostic attack, and
the keyframe-aware perturbation strategy used in the paper. It also includes
the Qwen3-VL evaluation and matched-iteration control code added in the second
revision.

## Repository layout

- `experiments/task_agnostic/`: task-agnostic feature-disruption PGD with
  Momentum.
- `experiments/task_driven_pixel/`: task-driven pixel-space attacks, including
  the keyframe-aware implementation.
- `experiments/task_driven_representation/`: task-driven representation-space
  attacks.
- `experiments/transfer/`: Momentum-based cross-model transfer attack.
- `experiments/qwen3vl/`: Qwen3-VL attack, evaluation, and matched-control
  code.
- `tools/`: feature extraction and official-feature evaluation utilities.
- `MA-LMM/`, `FrozenBilm/`, `just-ask/`, `lavis/`: model and dataset support
  code used by the experiments.

Datasets, model weights, generated features, logs, and evaluation outputs are
not included.

## Import layout

The top-level `lavis/` package is the importable runtime used by the
MA-LMM-based attack scripts. `MA-LMM/lavis/` is the model repository's own
copy and contains additional model-specific files. They are not identical, so
they are intentionally kept in their existing locations. The attack entry
points add the repository root to `sys.path`; no global `PYTHONPATH` setup is
required for those scripts.

The task-agnostic PGD baseline uses Momentum, while the task-driven
keyframe-aware pixel attack uses direct sign-PGD. See
[`experiments/README.md`](experiments/README.md) before modifying or combining
the attack scripts.

## Installation

Install the dependencies for the MA-LMM, JustAsk, and FrozenBiLM experiments:

```bash
pip install -r requirements.txt
```

Qwen3-VL uses newer dependencies. We recommend installing them in a separate
environment to avoid version conflicts:

```bash
pip install -r experiments/qwen3vl/requirements.txt
```

## Data and checkpoints

By default, paths are resolved relative to the repository root. The expected
layout is:

```text
data/
  msrvtt/videos/
  msvd/videos/
  MSVD-QA/
  nextqa/
  videomme/
checkpoints/
  MA-LMM/
    llm/vicuna-7b/
    pretrained/eva_vit_g.pth
    pretrained/instruct_blip_vicuna7b_trimmed.pth
```

All dataset and checkpoint arguments can be overridden from the command line.

## MA-LMM keyframe-aware attack

```bash
PYTHONPATH=. python experiments/task_driven_pixel/malmm_pixel_keyframe_msrvtt.py \
  --base_dir data/msrvtt/ \
  --qa_csv just-ask/MSRVTT-QA/test.csv \
  --vicuna_path checkpoints/MA-LMM/llm/vicuna-7b/ \
  --eva_ckpt checkpoints/MA-LMM/pretrained/eva_vit_g.pth \
  --malmm_ckpt checkpoints/MA-LMM/pretrained/instruct_blip_vicuna7b_trimmed.pth \
  --num_keyframes 8 --steps 10
```

For MSVD-QA, use
`experiments/task_driven_pixel/malmm_pixel_keyframe_msvd.py` with the
corresponding dataset and QA paths.

## Qwen3-VL evaluation and attacks

```bash
python experiments/qwen3vl/qwen3vl_eval_attack.py \
  --dataset nextqa \
  --attack both \
  --model-path Qwen/Qwen3-VL-8B-Instruct \
  --limit 100 \
  --max-frames 8 \
  --steps 10
```

The matched-iteration control between the task-driven pixel objective and the
task-agnostic feature-disruption objective is available in:

```bash
python experiments/qwen3vl/qwen3vl_taskagnostic_control.py \
  --dataset nextqa \
  --limit 100 \
  --steps 10 \
  --model-path Qwen/Qwen3-VL-8B-Instruct
```

If FlashAttention is unavailable, set `QWEN3VL_ATTN=eager`.

See `experiments/qwen3vl/README.md` for dataset arguments and sharded
execution.

## Citation

Please cite the paper when using this code. The bibliography entry will be
updated after publication.
