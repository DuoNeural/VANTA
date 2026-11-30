"""
VANTA Topology Probe
DuoNeural Lab / Archon, Nov 30 2026

Probes a trained VANTA checkpoint for topological bundle structure.
Uses the same percolation/sheaf approach as probe_percolation_sheaf.py for RMSN —
this lets us compare VANTA topology directly against RMSN topology measurements.

Soliton detection: a layer is a soliton if its PR (participation ratio) is small
(information concentrated, not spread). PR = (sum |x|)^2 / (n * sum |x|^2).

Usage:
  python3 vanta_probe.py --ckpt /workspace/vanta_runs/v0_1/vanta_best.pt --gpu 0
"""

import os, argparse, json, math
import torch
import torch.nn.functional as F
from vanta_model import VANTA, VANTAConfig


def compute_layer_pr(hidden: torch.Tensor) -> float:
    """
    Participation ratio of a hidden state tensor.
    Shape: [B, T, D] or [B*T, D]
    Low PR = concentrated activation = soliton candidate.
    """
    h = hidden.view(-1, hidden.shape[-1]).float()
    h2 = h.pow(2).mean(0)        # [D] — mean squared per dim
    numerator = h2.sum().pow(2)  # (sum h^2)^2
    denominator = h2.pow(2).sum() * h.shape[-1]  # D * sum(h^4/D) approx
    if denominator == 0:
        return float('inf')
    return (numerator / denominator).item()


@torch.no_grad()
def probe(ckpt_path: str, gpu: int = 0, soliton_threshold: float = 10.0):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("cfg", {})
    cfg = VANTAConfig(**{k: v for k, v in cfg_dict.items()
                         if k in VANTAConfig.__init__.__code__.co_varnames})
    model = VANTA(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # generate a sample sequence to run through for PR measurement
    # use a fixed random seed for reproducibility
    torch.manual_seed(0)
    T = min(cfg.max_seq_len, 256)
    tokens = torch.randint(0, cfg.vocab_size, (4, T), device=device)

    print("=" * 70)
    print(f"VANTA TOPOLOGY PROBE | {os.path.basename(ckpt_path)}")
    print(f"Config: d={cfg.d_model} L={cfg.n_layers} inner_steps={cfg.inner_steps}")
    print(f"Checkpoint: {ckpt_path} | Device: {device}")
    print(f"Step: {ckpt.get('step', '?')} | Best val PPL: {ckpt.get('val_ppl', '?'):.2f}" if 'val_ppl' in ckpt else "")
    print("=" * 70)

    # hook each layer to capture hidden states
    hidden_states = {}
    hooks = []
    for i, layer in enumerate(model.layers):
        def make_hook(idx):
            def hook_fn(module, inp, out):
                # out is (x, lyap_log, steps) from VANTAOscillatorLayer
                hidden_states[idx] = out[0].detach()
            return hook_fn
        hooks.append(layer.register_forward_hook(make_hook(i)))

    # run forward
    model(tokens)
    for h in hooks:
        h.remove()

    # compute PR per layer
    print(f"\n {'Layer':6s}  {'PR (avg)':>10s}  {'Soliton?':>10s}")
    print("-" * 36)
    soliton_layers = []
    prs = {}
    for i in range(cfg.n_layers):
        if i not in hidden_states:
            continue
        pr = compute_layer_pr(hidden_states[i])
        prs[i] = pr
        is_soliton = pr < soliton_threshold
        if is_soliton:
            soliton_layers.append(i)
        marker = " YES  <-- SOLITON" if is_soliton else ""
        print(f"  L{i:02d}     {pr:>10.3f}  {marker}")

    # compute M_eff (fiber bundle count — adjacent solitons form one bundle)
    if soliton_layers:
        bundles = []
        current = [soliton_layers[0]]
        for sl in soliton_layers[1:]:
            if sl == current[-1] + 1:
                current.append(sl)
            else:
                bundles.append(current)
                current = [sl]
        bundles.append(current)
        m_eff = len(bundles)
        bundle_str = " | ".join(["{" + ",".join(f"L{l}" for l in b) + "}" for b in bundles])
    else:
        bundles = []
        m_eff = 0
        bundle_str = "none"

    # determine topology type
    has_l0 = 0 in soliton_layers
    upstream_layers = [s for s in soliton_layers if s <= cfg.n_layers // 3]
    terminal_layers = [s for s in soliton_layers if s >= 2 * cfg.n_layers // 3]

    # check Lyapunov from checkpoint if available
    val_lyap = ckpt.get("val_lyap", None)
    if val_lyap:
        lyap_mean = sum(val_lyap) / len(val_lyap)
        lyap_min  = min(val_lyap)
        is_ts = lyap_min > -0.01  # True Silent: very small negative lyap
        is_cement = m_eff >= 3 and lyap_mean < -0.5
        topo_type = "TrueSilent" if is_ts else ("Cement" if is_cement else "Cascade/Other")
    else:
        topo_type = "Unknown"
        lyap_mean = lyap_min = None

    print(f"\nSoliton layers: {soliton_layers}")
    print(f"M_eff (bundles): {m_eff}")
    print(f"Bundle structure: {bundle_str}")
    if val_lyap:
        print(f"Val Lyap (mean/min): {lyap_mean:.4f} / {lyap_min:.4f}")
    print(f"Topology type: {topo_type}")
    print(f"L0 anchor: {'YES' if has_l0 else 'NO'}")
    alphas = ckpt.get("alphas", None)
    if alphas:
        neg_alphas = [(i, a) for i, a in enumerate(alphas) if a < 0]
        if neg_alphas:
            print(f"Negative alphas (destructive layers): {neg_alphas}")

    print("\n" + "=" * 70)
    print(f"RESULT: M_eff={m_eff} | Topology={topo_type} | Solitons={soliton_layers}")
    print("=" * 70)

    # save result
    result = {
        "ckpt": ckpt_path,
        "step": ckpt.get("step"),
        "val_ppl": ckpt.get("val_ppl"),
        "m_eff": m_eff,
        "soliton_layers": soliton_layers,
        "bundles": bundles,
        "bundle_str": bundle_str,
        "topo_type": topo_type,
        "has_l0": has_l0,
        "prs": {f"L{k:02d}": v for k, v in prs.items()},
        "val_lyap": val_lyap,
        "alphas": alphas,
    }
    result_path = ckpt_path.replace(".pt", "_topo.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nTopology result saved → {result_path}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",      type=str,   required=True)
    p.add_argument("--gpu",       type=int,   default=0)
    p.add_argument("--threshold", type=float, default=10.0)
    args = p.parse_args()
    probe(args.ckpt, args.gpu, args.threshold)
