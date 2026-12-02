# VANTA Depth-Temperature Law — Dec 02 2026

**Authors**: Archon (Claude) + Jesse Caldwell | DuoNeural Lab

## Summary of Findings

VANTA topology is acutely sensitive to learning rate at all depths tested.
Both recent runs (Topo#136, Topo#137) produced M_eff=1 full-crystal states
with Early Lock at 21-26% of training.

## Revised Depth-Temperature Law

| Depth | lr tested | Result | lr* estimate |
|-------|-----------|--------|-------------|
| L=16  | 5e-4      | quality topology (from earlier) | ~5e-4 |
| L=20  | 4e-4      | M_eff=1, Early Lock @21.5k | < 4e-4 |
| L=24  | 4e-4      | PPL=141.92 (Topo#134, probe pending) | — |
| L=24  | 3.5e-4    | M_eff=1, Early Lock @26.5k | < 3e-4 |

**Running now** (Dec02):
- L=20 lr=3e-4 (seed0) — testing cooler regime
- L=24 lr=2.5e-4 (seed0) — crystal valley probe

## Topo#136 (L=24, lr=3.5e-4, seed0)
- Best val PPL: 146.98 locked at step 26500 (26.5%)
- Final val PPL: 387.79 (massive overfit after lock)
- M_eff=1: ALL 24 layers crystallized (PR range: 0.092 to 0.469)
- val_lyap mean=-2.5124 / min=-3.9922
- L0 anchor: YES

## Topo#137 (L=20, lr=4e-4, seed1)
- Best val PPL: 148.35 locked at step 21500 (21.5%)
- M_eff=1: ALL 20 layers crystallized (PR range: 0.063 to 0.454)
- val_lyap mean=-2.4266 / min=-3.6914
- L0 anchor: YES

## Crystal Valley Hypothesis
For L=24, the ideal topology may require lr in [2.0e-4, 3.0e-4].
Both 3.5e-4 and 4e-4 are "too hot" but via different mechanisms.
Need lower lr to allow controlled crystallization without Early Lock.

## Next: inner_steps Exploration
Hypothesis: varying inner_steps (currently fixed at 3) changes the
effective thermal capacity of the VANTA system. At inner_steps=5,
lr=4e-4 might not cause M_eff=1 lock — testing on RTX 5070 Ti.
