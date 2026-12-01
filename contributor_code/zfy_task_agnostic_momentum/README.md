# Task-agnostic feature-disruption PGD with Momentum

These scripts are the MA-LMM task-agnostic feature-disruption baseline used
for the corresponding paper results. The optimization follows a
Momentum-based sign-PGD update with coefficient `0.9`.

## Files

- `task_agnostic_momentum_msrvtt.py`: MSRVTT-QA attack entry point.
- `task_agnostic_momentum_msvd.py`: MSVD-QA attack entry point.
- `task_agnostic_momentum_worker_l2.py`: multi-GPU worker variant.

## Checkpoints

The default checkpoint locations follow the repository layout:

```text
checkpoints/MA-LMM/pretrained/eva_vit_g.pth
checkpoints/MA-LMM/pretrained/instruct_blip_vicuna7b_trimmed.pth
```

Override them when necessary:

```bash
export MA_LMM_EVA_VIT_CKPT=/path/to/eva_vit_g.pth
export MA_LMM_INSTRUCTBLIP_CKPT=/path/to/instruct_blip_vicuna7b_trimmed.pth
```

Example:

```bash
PYTHONPATH=. python contributor_code/zfy_task_agnostic_momentum/task_agnostic_momentum_msrvtt.py \
  --frame_dir data/msrvtt/frames \
  --test_json data/msrvtt/annotation/qa_test.json \
  --output_dir outputs/task_agnostic_momentum/msrvtt_frames \
  --pgd_steps 100
```
