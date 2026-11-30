"""
VANTA — Variable Attractor Neural Topological Architecture
Designed by Archon (DuoNeural Lab), Nov 30 2026

Core Hypothesis:
  If transformer layers run variable inner steps governed by a Lyapunov stability
  condition, the model will spontaneously develop topological bundle structure
  (like RMSN M_eff bundles) — and that structure will be the source of generalization.
  Topology is not an artifact of RMSN; it's a fundamental cause.

Architecture:
  Each VANTA layer is an oscillator. It runs up to N_max inner steps, exiting early
  when the Lyapunov contraction ratio drops below threshold (layer reached attractor).
  Layers maintain a phase state (EMA of output norm) used for cross-layer resonance
  diagnostics. The model is probed after training to check for soliton bundle emergence.

This is experimental research code — not production.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VANTAConfig:
    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 384,
        n_layers: int = 12,
        n_heads: int = 6,
        d_ff: int = 1536,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        # VANTA-specific
        inner_steps: int = 3,       # max inner steps per oscillator layer
        lyap_threshold: float = 0.01, # convergence threshold (early-exit)
        phase_ema: float = 0.95,    # EMA coefficient for phase state tracking
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.inner_steps = inner_steps
        self.lyap_threshold = lyap_threshold
        self.phase_ema = phase_ema
        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: VANTAConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # causal mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).view(
                1, 1, cfg.max_seq_len, cfg.max_seq_len
            )
        )

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).split(C, dim=-1)
        q, k, v = [t.view(B, T, self.cfg.n_heads, self.cfg.d_head).transpose(1, 2)
                   for t in qkv]
        scale = 1.0 / math.sqrt(self.cfg.d_head)
        att = (q @ k.transpose(-2, -1)) * scale
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out(y))


class FFN(nn.Module):
    def __init__(self, cfg: VANTAConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class VANTAOscillatorLayer(nn.Module):
    """
    The core VANTA layer — an oscillator, not a simple residual block.

    Runs up to inner_steps refinement passes. After each pass, computes a
    Lyapunov contraction ratio: ||x_new - x_prev|| / (||x_prev|| + eps).
    Exits early when this ratio drops below lyap_threshold (attractor reached).

    The final Lyapunov value is returned alongside the hidden state — this is
    the signal we probe for topological bundle structure.
    """

    def __init__(self, cfg: VANTAConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ffn = FFN(cfg)
        # learnable scale on the residual (can go negative — allows destructive interference)
        self.alpha = nn.Parameter(torch.ones(1))
        # phase tracking: register as buffer (non-learnable, persistent)
        self.register_buffer("phase_state", torch.tensor(1.0))

    def _inner_step(self, x):
        x = x + self.alpha * self.attn(self.norm1(x))
        x = x + self.alpha * self.ffn(self.norm2(x))
        return x

    def forward(self, x):
        x_prev = x
        lyap_val = torch.tensor(0.0, device=x.device)
        steps_taken = 0

        for step in range(self.cfg.inner_steps):
            x_new = self._inner_step(x_prev)
            # Lyapunov contraction ratio
            diff_norm = (x_new - x_prev).norm(dim=-1).mean()
            prev_norm = x_prev.norm(dim=-1).mean() + 1e-8
            lyap_val = (diff_norm / prev_norm)
            steps_taken = step + 1
            x_prev = x_new
            # early exit if converged (attractor reached)
            if lyap_val.item() < self.cfg.lyap_threshold:
                break

        # update phase state (EMA of output norm — non-differentiable diagnostic)
        with torch.no_grad():
            cur_norm = x_prev.norm(dim=-1).mean().item()
            self.phase_state.mul_(self.cfg.phase_ema).add_(
                (1 - self.cfg.phase_ema) * cur_norm
            )

        # return log-ratio as the Lyapunov value (matches RMSN probe convention)
        lyap_log = torch.log(lyap_val + 1e-8)
        return x_prev, lyap_log, steps_taken


class VANTA(nn.Module):
    """
    VANTA language model.

    Forward pass returns (logits, lyap_values, avg_steps) where:
      lyap_values: tensor [n_layers] — Lyapunov contraction log-ratio per layer
      avg_steps:   float — mean inner steps taken (1.0 = all layers exited early)
    """

    def __init__(self, cfg: VANTAConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([
            VANTAOscillatorLayer(cfg, i) for i in range(cfg.n_layers)
        ])
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # weight tie
        self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)
        x = self.drop(self.embed(tokens) + self.pos_embed(pos))

        lyap_values = []
        total_steps = 0.0

        for layer in self.layers:
            x, lyap, steps = layer(x)
            lyap_values.append(lyap.item())
            total_steps += steps

        x = self.norm_out(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-1
            )

        avg_steps = total_steps / self.cfg.n_layers
        return logits, loss, lyap_values, avg_steps

    def get_phase_states(self):
        """Return phase state vector across all layers — for topology diagnostics."""
        return [layer.phase_state.item() for layer in self.layers]

    def get_alpha_values(self):
        """Return learnable residual scale per layer."""
        return [layer.alpha.item() for layer in self.layers]

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def describe(self):
        cfg = self.cfg
        print(f"VANTA: d={cfg.d_model} L={cfg.n_layers} h={cfg.n_heads} ff={cfg.d_ff}")
        print(f"  inner_steps={cfg.inner_steps} lyap_threshold={cfg.lyap_threshold}")
        print(f"  params: {self.num_params:,}")
        print(f"  alpha (residual scales): {[f'{a:.3f}' for a in self.get_alpha_values()]}")
