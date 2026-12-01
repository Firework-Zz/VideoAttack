# Momentum-based transfer attack

`justask_transfer_momentum.py` implements the Momentum-based ensemble transfer
attack. It optimizes a cross-entropy objective over an ensemble of JustAsk
models and then applies the generated feature-space perturbation to other
models.

This is a transfer-attack implementation and is distinct from the
task-agnostic feature-disruption baseline in `experiments/task_agnostic/`.
The local `data/`, `model/`, and `util.py` modules preserve the implementation's
original runtime dependencies without relying on the author's server layout.

Run from the repository root:

```bash
python experiments/transfer/justask_transfer_momentum.py \
  --ensemble /path/to/model_a.pth /path/to/model_b.pth \
  --features data/msrvtt/MSRVTT-QA/s3d.pth \
  --csv just-ask/MSRVTT-QA/test.csv \
  --steps 200 \
  --eps 0.031372549 \
  --output outputs/bfz_transfer_momentum/msrvtt_s3d_adv.pth
```
