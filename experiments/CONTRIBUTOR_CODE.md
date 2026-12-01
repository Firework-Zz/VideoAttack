# Contributor implementations

The attack implementations supplied by the collaborating authors are grouped
alongside the paper implementations by experiment type. This document records
their provenance.

## Directory layout

| Directory | Method | Original file(s) |
| --- | --- | --- |
| `task_agnostic/` | Task-agnostic feature-disruption PGD with Momentum on MA-LMM | `attack_msrvtt_test.py`, `attack_msvd_whole.py`, `attack_with_worker_l2.py` |
| `transfer/` | Momentum-based ensemble transfer attack for JustAsk | `adv_transfer_attack_strong.py` |

The renamed files are:

| New filename | Original filename |
| --- | --- |
| `task_agnostic_momentum_msrvtt.py` | `attack_msrvtt_test.py` |
| `task_agnostic_momentum_msvd.py` | `attack_msvd_whole.py` |
| `task_agnostic_momentum_worker_l2.py` | `attack_with_worker_l2.py` |
| `justask_transfer_momentum.py` | `adv_transfer_attack_strong.py` |

The attack logic is unchanged. Only hard-coded server paths were replaced with
repository-relative defaults or configurable command-line options.

The transfer implementation in `transfer/` uses a cross-model transfer attack
with a cross-entropy ensemble objective. It is not the same method as the
task-agnostic feature-disruption baseline in `task_agnostic/`.

Do not merge the two Momentum implementations into a single "momentum PGD"
entry point: they use different objectives, model ensembles, and input
representations.
