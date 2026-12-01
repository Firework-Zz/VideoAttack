# Contributor code

This directory contains the attack implementations supplied by the
collaborating authors. The code is separated from the paper's primary
task-driven implementation to make the provenance of the reported baselines
explicit.

## Directory layout

| Directory | Method | Original file(s) |
| --- | --- | --- |
| `zfy_task_agnostic_momentum/` | Task-agnostic feature-disruption PGD with Momentum on MA-LMM | `attack_msrvtt_test.py`, `attack_msvd_whole.py`, `attack_with_worker_l2.py` |
| `bfz_transfer_momentum/` | Momentum-based ensemble transfer attack for JustAsk | `adv_transfer_attack_strong.py` |

The renamed files are:

| New filename | Original filename |
| --- | --- |
| `task_agnostic_momentum_msrvtt.py` | `attack_msrvtt_test.py` |
| `task_agnostic_momentum_msvd.py` | `attack_msvd_whole.py` |
| `task_agnostic_momentum_worker_l2.py` | `attack_with_worker_l2.py` |
| `transfer_attack_momentum.py` | `adv_transfer_attack_strong.py` |

The attack logic is unchanged. Only hard-coded server paths were replaced with
repository-relative defaults or configurable command-line options.

`bfz_transfer_momentum` is a cross-model transfer attack with a cross-entropy
ensemble objective. It is not the same method as the task-agnostic
feature-disruption baseline in `zfy_task_agnostic_momentum/`.

Do not merge the two Momentum implementations into a single "momentum PGD"
entry point: they use different objectives, model ensembles, and input
representations.
