# Task-driven pixel-space attacks

- `malmm_pixel_keyframe_msrvtt.py`: keyframe-aware task-driven pixel attack on
  MSRVTT-QA.
- `malmm_pixel_keyframe_msvd.py`: keyframe-aware task-driven pixel attack on
  MSVD-QA.
- `malmm_pixel.py`: generic MA-LMM pixel-space attack.

The keyframe-aware implementations use direct sign-PGD. Within each cluster,
only the representative frame retains the computation graph; perturbations
for non-representative frames are detached and share the representative
frame's update.

Run from the repository root:

```bash
PYTHONPATH=. python experiments/task_driven_pixel/malmm_pixel_keyframe_msrvtt.py \
  --base_dir data/msrvtt/ \
  --qa_csv just-ask/MSRVTT-QA/test.csv \
  --vicuna_path checkpoints/MA-LMM/llm/vicuna-7b/ \
  --eva_ckpt checkpoints/MA-LMM/pretrained/eva_vit_g.pth \
  --malmm_ckpt checkpoints/MA-LMM/pretrained/instruct_blip_vicuna7b_trimmed.pth \
  --num_keyframes 8 --steps 10
```

See `just-ask/attack_extractor.py` for the JustAsk keyframe implementation used
by the dataset-specific pipeline.
