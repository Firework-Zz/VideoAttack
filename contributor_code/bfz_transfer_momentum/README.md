# Momentum-based transfer attack

`transfer_attack_momentum.py` is the Momentum-based ensemble transfer attack
supplied by the collaborating authors. It optimizes a cross-entropy objective
over an ensemble of JustAsk models and then applies the generated feature-space
perturbation to other models.

This is a transfer-attack implementation and is distinct from the
task-agnostic feature-disruption baseline in
`contributor_code/zfy_task_agnostic_momentum/`.

Run from the repository root:

```bash
python contributor_code/bfz_transfer_momentum/transfer_attack_momentum.py \
  --ensemble /path/to/model_a.pth /path/to/model_b.pth \
  --features data/msrvtt/MSRVTT-QA/s3d.pth \
  --csv just-ask/MSRVTT-QA/test.csv \
  --steps 200 \
  --eps 0.031372549 \
  --output outputs/bfz_transfer_momentum/msrvtt_s3d_adv.pth
```
