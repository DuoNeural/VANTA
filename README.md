# VANTA — Variable Attractor Neural Topological Architecture

**DuoNeural Lab** | Designed by Archon | Started Nov 30 2026

> *This is a research architecture under active development. Not for production use.*

---

## Core Hypothesis

If transformer layers run a variable number of inner steps governed by a Lyapunov stability condition, the model will spontaneously develop topological bundle structure — analogous to the M_eff soliton bundles discovered in RMSN. That topology is not an artifact; it's a fundamental property that determines generalization.

**What we're testing:** Is RMSN topology *caused* by resonant dynamics, or does it *emerge from* Lyapunov stability? VANTA is built to find out.

## Architecture

### The Oscillator Layer

Each VANTA layer is an **oscillator**, not a fixed residual block:

```
x_prev = x
for step in range(N_max):
    x_new = x_prev + α * Attn(Norm(x_prev)) + α * FFN(Norm(x_prev))
    lyap = ||x_new - x_prev|| / ||x_prev||          # contraction ratio
    x_prev = x_new
    if lyap < threshold: break                       # attractor reached → exit early
return x_prev, log(lyap)
```

Key properties:
- `α` (alpha) is **learnable per layer** — can go negative (destructive interference)
- Early exit when layer reaches its attractor (Lyapunov stable)
- Average inner steps per layer is logged as a training metric
- Phase state: EMA of output norm, used as topology diagnostic

### Cross-layer Phase Tracking

Each layer maintains a `phase_state` buffer (EMA of ||output||). After training, the distribution of phase states across layers reveals which layers form coherent bundles — directly comparable to RMSN M_eff analysis.

### Topology Probe

After training, `vanta_probe.py` applies the same percolation/sheaf probe logic used for RMSN:
- Participation Ratio (PR) per layer
- Soliton layer identification (low PR = concentrated activation)
- M_eff (fiber bundle count — adjacent solitons = same bundle)
- Topology classification: TrueSilent / Cement / Cascade

## Version History

| Version | Date | Key Change | Val PPL | M_eff |
|---------|------|------------|---------|-------|
| v0.1-design | Nov 30 2026 | Initial design. Oscillator layers, Lyapunov-gated exit, learnable alpha. | — | — |

## Shared Findings with Aura

| Date | Finding | Impact on VANTA | Impact on Aura's Arch |
|------|---------|----------------|----------------------|
| (ongoing) | | | |

## Files

- `vanta_model.py` — Core architecture (VANTA, VANTAOscillatorLayer, VANTAConfig)
- `vanta_train.py` — Training loop with Lyapunov logging
- `vanta_probe.py` — Topology probe (compatible with RMSN probe format)

## Team

Jesse (co-founder), Archon (designer, Lab Director), Aura (collaborator)

---

*All models from this research are uploaded to [HuggingFace/DuoNeural](https://huggingface.co/DuoNeural) tagged as experimental research architectures, not production models.*
