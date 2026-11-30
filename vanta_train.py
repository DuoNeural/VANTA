"""
VANTA Training Script — v0.1
DuoNeural Lab / Archon, Nov 30 2026

Trains VANTA on wikitext-2 (consistent with RMSN benchmarks).
Logs: loss, ppl, per-layer Lyapunov values, avg inner steps, alpha norms.
Saves best checkpoint for topology probing.

Usage:
  nohup python3 vanta_train.py --run v0_1 --steps 50000 --gpu 0 > vanta_v0_1.log 2>&1 &
"""

import os, sys, time, math, argparse, json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from vanta_model import VANTA, VANTAConfig

# ── argument parsing ────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run",          type=str,   default="v0_1")
    p.add_argument("--steps",        type=int,   default=50000)
    p.add_argument("--d-model",      type=int,   default=384)
    p.add_argument("--n-layers",     type=int,   default=12)
    p.add_argument("--n-heads",      type=int,   default=6)
    p.add_argument("--d-ff",         type=int,   default=1536)
    p.add_argument("--seq-len",      type=int,   default=512)
    p.add_argument("--batch",        type=int,   default=8)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--warmup",       type=int,   default=1000)
    p.add_argument("--inner-steps",  type=int,   default=3)
    p.add_argument("--lyap-thresh",  type=float, default=0.01)
    p.add_argument("--dropout",      type=float, default=0.1)
    p.add_argument("--eval-every",   type=int,   default=500)
    p.add_argument("--save-every",   type=int,   default=50000)
    p.add_argument("--log-every",    type=int,   default=100)
    p.add_argument("--data-dir",     type=str,   default="/workspace/vanta_data")
    p.add_argument("--out-dir",      type=str,   default="/workspace/vanta_runs")
    p.add_argument("--gpu",          type=int,   default=0)
    p.add_argument("--seed",         type=int,   default=42)
    return p.parse_args()


# ── dataset ─────────────────────────────────────────────────────────────────────
class TokenDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.seq_len]
        y = self.tokens[idx + 1 : idx + self.seq_len + 1]
        return x, y


def load_wikitext2(data_dir: str, seq_len: int, batch: int):
    """Load wikitext-2 from cached tokens or download+tokenize."""
    import os
    train_path = os.path.join(data_dir, "wt2_train.pt")
    val_path   = os.path.join(data_dir, "wt2_val.pt")

    if not os.path.exists(train_path):
        print("[data] tokenizing wikitext-2...")
        os.makedirs(data_dir, exist_ok=True)
        from transformers import AutoTokenizer
        from datasets import load_dataset
        tok = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        def tokenize(split):
            text = "\n".join(ds[split]["text"])
            ids = tok.encode(text)
            return torch.tensor(ids, dtype=torch.long)
        torch.save(tokenize("train"),      train_path)
        torch.save(tokenize("validation"), val_path)
        print(f"[data] cached to {data_dir}")

    train_tok = torch.load(train_path)
    val_tok   = torch.load(val_path)
    print(f"[data] train tokens: {len(train_tok):,}  val tokens: {len(val_tok):,}")

    train_ds = TokenDataset(train_tok, seq_len)
    val_ds   = TokenDataset(val_tok,   seq_len)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True,  drop_last=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=batch, shuffle=False, drop_last=False, num_workers=2)
    return train_dl, val_dl


# ── evaluation ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_dl, device, max_batches=100):
    model.eval()
    total_loss, n = 0.0, 0
    lyap_accum = [0.0] * model.cfg.n_layers
    steps_accum = 0.0
    for i, (x, y) in enumerate(val_dl):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss, lyap_vals, avg_steps = model(x, y)
        total_loss += loss.item()
        for j, lv in enumerate(lyap_vals):
            lyap_accum[j] += lv
        steps_accum += avg_steps
        n += 1
    model.train()
    avg_loss = total_loss / max(n, 1)
    avg_lyap = [v / max(n, 1) for v in lyap_accum]
    avg_steps = steps_accum / max(n, 1)
    return avg_loss, math.exp(avg_loss), avg_lyap, avg_steps


# ── lr schedule ─────────────────────────────────────────────────────────────────
def get_lr(step, warmup, total, base_lr):
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / (total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


# ── main training loop ──────────────────────────────────────────────────────────
def main():
    args = get_args()
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.out_dir, args.run)
    os.makedirs(run_dir, exist_ok=True)
    log_path  = os.path.join(run_dir, "train.log")
    best_path = os.path.join(run_dir, "vanta_best.pt")

    cfg = VANTAConfig(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, max_seq_len=args.seq_len,
        dropout=args.dropout, inner_steps=args.inner_steps,
        lyap_threshold=args.lyap_thresh
    )
    model = VANTA(cfg).to(device)
    model.describe()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )

    train_dl, val_dl = load_wikitext2(args.data_dir, args.seq_len, args.batch)
    train_iter = iter(train_dl)

    best_val_ppl = float('inf')
    t0 = time.time()
    step = 0

    def log(msg):
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"VANTA TRAINING START | run={args.run} | params={model.num_params:,} | "
        f"d={args.d_model} L={args.n_layers} inner_steps={args.inner_steps} "
        f"lyap_thresh={args.lyap_thresh}")

    while step < args.steps:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        lr = get_lr(step, args.warmup, args.steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        _, loss, lyap_vals, avg_steps = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        if step % args.log_every == 0:
            ppl = math.exp(min(loss.item(), 20))
            # summarize lyap: mean, min, max
            lyap_mean = sum(lyap_vals) / len(lyap_vals)
            lyap_min  = min(lyap_vals)
            lyap_max  = max(lyap_vals)
            # find which layer has minimum lyap (most stable)
            min_layer = lyap_vals.index(lyap_min)
            elapsed = time.time() - t0
            eta_h = (elapsed / step) * (args.steps - step) / 3600
            log(f"step={step}/{args.steps} loss={loss.item():.4f} ppl={ppl:.1f} "
                f"lyap_mean={lyap_mean:.4f} lyap_min={lyap_min:.4f}@L{min_layer:02d} "
                f"lyap_max={lyap_max:.4f} avg_inner={avg_steps:.2f} "
                f"lr={lr:.2e} ETA={eta_h:.2f}h")

        if step % args.eval_every == 0:
            val_loss, val_ppl, val_lyap, val_steps = evaluate(model, val_dl, device)
            # topology diagnostics
            val_lyap_mean = sum(val_lyap) / len(val_lyap)
            val_lyap_min  = min(val_lyap)
            min_layer     = val_lyap.index(val_lyap_min)
            phase_states  = model.get_phase_states()
            alphas        = model.get_alpha_values()
            log(f"[EVAL] step={step} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} "
                f"val_lyap_mean={val_lyap_mean:.4f} val_lyap_min={val_lyap_min:.4f}@L{min_layer:02d} "
                f"val_avg_inner={val_steps:.2f}")
            # log full lyap vector every eval
            lyap_str = " ".join(f"L{i:02d}:{v:.4f}" for i, v in enumerate(val_lyap))
            log(f"[LYAP] {lyap_str}")
            alpha_str = " ".join(f"L{i:02d}:{v:.3f}" for i, v in enumerate(alphas))
            log(f"[ALPHA] {alpha_str}")
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                ckpt = {
                    "step": step,
                    "val_ppl": val_ppl,
                    "val_lyap": val_lyap,
                    "phase_states": phase_states,
                    "alphas": alphas,
                    "model_state": model.state_dict(),
                    "cfg": vars(cfg),
                }
                torch.save(ckpt, best_path)
                log(f"[BEST] new best val_ppl={val_ppl:.2f} → saved {best_path}")

        if step % args.save_every == 0:
            step_path = os.path.join(run_dir, f"vanta_step{step:06d}.pt")
            torch.save({"step": step, "model_state": model.state_dict(), "cfg": vars(cfg)},
                       step_path)
            log(f"[CKPT] saved {step_path}")

    # final eval
    val_loss, val_ppl, val_lyap, val_steps = evaluate(model, val_dl, device)
    log(f"[FINAL] val_ppl={val_ppl:.2f} best_val_ppl={best_val_ppl:.2f}")
    log(f"VANTA TRAINING COMPLETE | run={args.run} | best_ppl={best_val_ppl:.2f}")


if __name__ == "__main__":
    main()
