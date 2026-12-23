#!/usr/bin/env python3
"""Trimodal Leave-One-Out Contrastive Learning (LOO-CL) pretraining from scratch.

- Architecture: EEG encoder (conv+BiLSTM from `src/models/shared_space.py`, where
  BiLSTM captures slow respiratory-band dynamics) + ECG/Respiration (`ConvStack`)
  projected into a shared embedding space (`d=128` by default).
- Loss: Leave-one-out contrastive objective (following `zou-group/sleepfm-clinical`
  pretrain.py): each modality serves as anchor against the mean of the other L2-normalized
  modality embeddings; `logits = anchor @ other_mean.T * exp(tau)` with learnable
  `tau >= 0` and symmetric cross-entropy averaged across `2 * M`.
- Temporal masking: same-subject pairs with `|delta_epoch| <= k` are masked out as
  false negatives (default `k=5`); optional soft temporal ramp weighting.
- Perturbation controls: `--shuffle-resp` or `--shuffle-mod` with `--shuffle-mode`
  (`phase` or `permute`) to disrupt cross-modal phase or temporal alignment.
- Data: `data/processed/tri_epoch/{train,official}/<rec>.h5` loaded as float16 in
  memory + `splits.json`; atomic checkpoint/history writes; `--smoke` for quick tests.

Usage:
    python scripts/train_contrastive_pretrain.py --smoke
    python scripts/train_contrastive_pretrain.py --pipeline official --seed 0
    python scripts/train_contrastive_pretrain.py --shuffle-resp --name phaserand
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _p in ("src/analysis", "src"):
    sys.path.insert(0, str(ROOT / _p))

from models.shared_space import EEGEncoder                            # noqa: E402
from models.layers import ConvBlock                                   # noqa: E402
import resp_eeg_coupling as recoupling                                # noqa: E402
import representation_metrics as rmetrics                             # noqa: E402

EPOCH_N = 3840          # 30 s @128 Hz
EMBED = 128


# ---------------------------------------------------------------- Model

class ConvStack(nn.Module):
    """Shared convolutional stack encoder for ECG and respiration signals."""

    def __init__(self, widths=(32, 64, 128), kernels=(15, 11, 7),
                 strides=(4, 2, 2), dropout=0.1):
        super().__init__()
        blocks, ch_in = [], 1
        for w, k, s in zip(widths, kernels, strides):
            blocks.append(ConvBlock(ch_in, w, k, stride=s, pool_size=2, dropout=dropout))
            ch_in = w
        self.blocks = nn.ModuleList(blocks)
        self.out_dim = widths[-1]

    def forward(self, x):                       # x: [B, 1, T]
        for b in self.blocks:
            x = b(x)
        return x.mean(dim=-1)


class TriEncoder(nn.Module):
    def __init__(self, embed_dim=EMBED, dropout=0.1,
                 proj_hidden=None, proj_dropout=0.0):
        super().__init__()
        self.eeg = EEGEncoder(in_channels=1, dropout=dropout)
        self.ecg = ConvStack(dropout=dropout)
        self.resp = ConvStack(widths=(16, 32, 64), kernels=(15, 9, 7),
                              strides=(4, 2, 2), dropout=dropout)

        def head(in_dim, hidden):
            layers = [nn.Linear(in_dim, hidden), nn.ReLU(True)]
            if proj_dropout > 0:
                layers.append(nn.Dropout(proj_dropout))
            layers.append(nn.Linear(hidden, embed_dim))
            return nn.Sequential(*layers)

        # Default widths match the base projection head (256/256/128, no dropout);
        # setting proj_hidden/proj_dropout enables wider regularized projection heads.
        # Omitting Dropout when proj_dropout == 0 keeps state_dict keys compatible.
        self.proj = nn.ModuleDict({
            "eeg": head(self.eeg.out_dim, proj_hidden or 256),
            "ecg": head(self.ecg.out_dim, proj_hidden or 256),
            "resp": head(self.resp.out_dim, proj_hidden or 128),
        })

    def forward(self, batch: dict) -> list[torch.Tensor]:
        """Encode batch {'eeg'|'ecg'|'resp': [B, 1, T]} -> [z_eeg, z_ecg, z_resp] (unnormalized)."""
        return [self.proj[m](getattr(self, m)(batch[m])) for m in ("eeg", "ecg", "resp")]


def loo_loss(embs: list, valid_mask: torch.Tensor | None, tau: torch.Tensor,
             soft_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Leave-one-out contrastive loss over modality embeddings [eeg, ecg, resp].

    If soft_weight is provided, log(soft_weight) is added to logits to down-weight
    temporally nearby same-subject negative pairs (diagonal is 1 so positives are unchanged).
    """
    embs = [F.normalize(e, dim=1) for e in embs]
    M = len(embs)
    B = embs[0].shape[0]
    idx = torch.arange(B, device=embs[0].device)
    total = 0.0
    for i in range(M):
        other = torch.stack([embs[j] for j in range(M) if j != i]).sum(0) / (M - 1)
        logits = embs[i] @ other.t() * torch.exp(tau)
        if valid_mask is not None:
            ok = valid_mask.clone()
            ok[idx, idx] = True
            logits = logits.masked_fill(~ok, float("-inf"))
        if soft_weight is not None:
            logits = logits + torch.log(soft_weight)   # diagonal=1 -> log(1)=0, leaves positives intact
        total = total + F.cross_entropy(logits, idx) + F.cross_entropy(logits.t(), idx)
    return total / (M * 2)


def build_valid_mask(subj: np.ndarray, ep: np.ndarray, k: int,
                     device) -> torch.Tensor:
    """Mask out same-subject pairs with |delta_epoch| <= k from acting as negatives."""
    s = torch.as_tensor(subj, device=device)
    e = torch.as_tensor(ep, device=device)
    same = s[:, None] == s[None, :]
    near = (e[:, None] - e[None, :]).abs() <= k
    return ~(same & near)


def build_temporal_weights(subj: np.ndarray, ep: np.ndarray, k_core: int,
                           window: int, device) -> torch.Tensor:
    """Build symmetric temporal soft-weighting matrix (StatioCL style, arXiv:2410.10048).

    Same-subject pairs with dt in (k_core, k_core + window] are linearly ramped from
    1/window to 1 to soften nearby false negatives; pairs beyond the window or from
    different subjects have weight 1. Hard masking within k_core is handled separately
    by build_valid_mask. Diagonal entries (positives) are always 1.
    """
    s = torch.as_tensor(subj, device=device)
    e = torch.as_tensor(ep, device=device)
    dt = (e[:, None] - e[None, :]).abs().float()
    same = s[:, None] == s[None, :]
    ramp = ((dt - k_core) / max(window, 1)).clamp(min=1e-3, max=1.0)
    return torch.where(same & (dt > k_core), ramp, torch.ones_like(dt))


def vicreg_terms(zs: list) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg variance and covariance regularization (Bardes et al. 2022, arXiv:2105.04906).

    Computed on raw (pre-L2-normalized) projection outputs to prevent dimensional
    collapse and feature redundancy, added to loo_loss with weight --vicreg-weight.
    """
    var_loss, cov_loss = 0.0, 0.0
    for z in zs:
        z = z - z.mean(dim=0)
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = var_loss + torch.mean(torch.relu(1.0 - std))
        B, D = z.shape
        cov = (z.t() @ z) / (B - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = cov_loss + off.pow(2).sum() / D
    return var_loss / len(zs), cov_loss / len(zs)


# ---------------------------------------------------------------- Data

class EpochStore:
    """Load kept epochs across records into contiguous float16 tensors in memory."""

    def __init__(self, data_dir: Path, records: list[str], shuffle_resp: bool,
                 seed: int = 0, shuffle_mods: str = "", shuffle_mode: str = "phase"):
        """Load kept epochs with optional modality perturbation controls.

        shuffle_mods: comma-separated modalities to perturb (overrides shuffle_resp).
        shuffle_mode:
          phase   - per-epoch phase randomization (preserves power spectrum)
          permute - whole-night random epoch permutation per record (breaks temporal alignment)
        """
        assert shuffle_mode in ("phase", "permute")
        mods = [m.strip() for m in shuffle_mods.split(",") if m.strip()] or \
            (["resp"] if shuffle_resp else [])

        # Two-pass pre-allocation avoids doubling peak RAM during array concatenation.
        meta = []
        total = 0
        epoch_n = 3840
        for si, rec in enumerate(records):
            p = data_dir / f"{rec}.h5"
            if not p.exists():
                continue
            with h5py.File(p, "r") as f:
                idx = np.flatnonzero(f["keep"][:])
                if len(idx) > 0:
                    epoch_n = int(f["eeg"].shape[1])
            meta.append((si, p, idx))
            total += len(idx)

        eeg_arr = np.empty((total, epoch_n), dtype=np.float16)
        ecg_arr = np.empty((total, epoch_n), dtype=np.float16)
        resp_arr = np.empty((total, epoch_n), dtype=np.float16)
        subj_arr = np.empty(total, dtype=np.int16)
        ep_arr = np.empty(total, dtype=np.int32)

        pos = 0
        for si, p, idx in meta:
            ln = len(idx)
            if ln == 0:
                continue
            with h5py.File(p, "r") as f:
                e = f["eeg"][:][idx].astype(np.float16, copy=False)
                c = f["ecg"][:][idx].astype(np.float16, copy=False)
                r = f["resp"][:][idx].astype(np.float16, copy=False)
            if mods:
                rng = np.random.default_rng(seed + si)

                def _sh(x):
                    if shuffle_mode == "permute":
                        return x[rng.permutation(len(x))]
                    return np.stack([recoupling.phase_randomized(row.astype(np.float64), rng)
                                     for row in x]).astype(np.float16)

                if "eeg" in mods:
                    e = _sh(e)
                if "ecg" in mods:
                    c = _sh(c)
                if "resp" in mods:
                    r = _sh(r)
            eeg_arr[pos:pos + ln] = e
            ecg_arr[pos:pos + ln] = c
            resp_arr[pos:pos + ln] = r
            subj_arr[pos:pos + ln] = si
            ep_arr[pos:pos + ln] = idx.astype(np.int32)
            pos += ln

        self.eeg = torch.from_numpy(eeg_arr)
        self.ecg = torch.from_numpy(ecg_arr)
        self.resp = torch.from_numpy(resp_arr)
        self.subj = subj_arr
        self.ep = ep_arr
        self.n = total

    def batch(self, sel: np.ndarray, device) -> dict:
        return {m: getattr(self, m)[sel].float().unsqueeze(1).to(device)
                for m in ("eeg", "ecg", "resp")}


def balanced_sel(store: EpochStore, per_subject: int) -> np.ndarray:
    """Select a subject-balanced evaluation subset (<= per_subject evenly spaced epochs/subject).

    Prevents single-subject dominance that occurs when taking the first N epochs sequentially.
    """
    sel = []
    for s in np.unique(store.subj):
        idx = np.flatnonzero(store.subj == s)
        if len(idx) <= per_subject:
            sel.append(idx)
        else:
            pos = np.linspace(0, len(idx) - 1, per_subject).round().astype(int)
            sel.append(idx[pos])
    return np.concatenate(sel)


@torch.no_grad()
def embed_idx(model, store: EpochStore, sel: np.ndarray, device) -> dict:
    model.eval()
    embs = {m: [] for m in ("eeg", "ecg", "resp")}
    for s in range(0, len(sel), 512):
        b = store.batch(sel[s:s + 512], device)
        z = model(b)
        for m, zm in zip(("eeg", "ecg", "resp"), z):
            embs[m].append(F.normalize(zm, dim=1).cpu().numpy())
    return {m: np.concatenate(v) for m, v in embs.items()}


def retrieval_matrix(store: EpochStore, embs: dict, sel: np.ndarray) -> dict:
    """Subject-disjoint cross-modal retrieval across all 6 directed modality pairs.

    A large exclude_radius excludes all same-subject candidates from the retrieval gallery.
    """
    meta = list(zip(store.subj[sel].tolist(), store.ep[sel].tolist()))
    out = {}
    for a in embs:
        for b in embs:
            if a == b:
                continue
            out[f"{a}->{b}"] = rmetrics.retrieval(embs[a], embs[b], meta, meta,
                                                  exclude_radius=10**9, ks=(1, 5))
    out["mean_top1"] = float(np.mean([v["top1"] for k, v in out.items() if "->" in k]))
    out["mean_mrr"] = float(np.mean([v["mrr"] for k, v in out.items() if "->" in k]))
    return out


# ---------------------------------------------------------------- Training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["train", "official"], default="train")
    ap.add_argument("--k", type=int, default=5, help="Same-subject neighbor exclusion radius in epochs")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-per-subject", type=int, default=300,
                    help="Max evenly spaced epochs per subject for validation retrieval")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--shuffle-resp", action="store_true")
    ap.add_argument("--shuffle-mod", default="",
                    help="Comma-separated modalities to perturb (overrides --shuffle-resp; e.g. eeg,ecg,resp)")
    ap.add_argument("--shuffle-mode", choices=["phase", "permute"], default="phase",
                    help="phase: per-epoch phase randomization (preserves power spectrum); permute: whole-night epoch shuffle")
    ap.add_argument("--smoke", action="store_true", help="Run a small smoke test to verify the pipeline")
    ap.add_argument("--name", default=None)
    ap.add_argument("--embed-dim", type=int, default=EMBED,
                    help="Shared embedding dimension")
    ap.add_argument("--proj-hidden", type=int, default=None,
                    help="Projection head hidden width (default: 256/256/128 per modality)")
    ap.add_argument("--proj-dropout", type=float, default=0.0,
                    help="Projection head dropout rate (default: 0.0)")
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="Linear warmup epochs before cosine decay (0 = pure cosine)")
    ap.add_argument("--amp", action="store_true",
                    help="Enable bfloat16 autocast mixed precision on CUDA")
    ap.add_argument("--vicreg-weight", type=float, default=0.0,
                    help="VICReg variance + covariance regularization weight (0 = disabled)")
    ap.add_argument("--soft-mask-window", type=int, default=0,
                    help="Temporal soft-weighting window in epochs for same-subject negatives (0 = disabled)")
    args = ap.parse_args()

    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = ROOT / "data" / "processed" / "tri_epoch" / args.pipeline
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json")
                        .read_text(encoding="utf-8"))
    train_recs = [r for r in splits["train"] if (data_dir / f"{r}.h5").exists()]
    val_recs = [r for r in splits["val"] if (data_dir / f"{r}.h5").exists()]
    if args.smoke:
        train_recs, val_recs = train_recs[:4], val_recs[:2]
        args.epochs, args.batch_size, args.eval_per_subject = 2, 128, 100

    sh_mods = sorted({m.strip() for m in args.shuffle_mod.split(",") if m.strip()}
                     | ({"resp"} if args.shuffle_resp else set()))
    sh_tag = f"_shuf_{'-'.join(sh_mods)}_{args.shuffle_mode}" if sh_mods else ""
    name = args.name or f"{args.pipeline}_seed{args.seed}{sh_tag}"
    out_dir = ROOT / "results" / "loo_cl" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"== Loading data (train {len(train_recs)} / val {len(val_recs)} records)...", flush=True)
    t0 = time.time()
    tr = EpochStore(data_dir, train_recs, args.shuffle_resp, seed=args.seed,
                    shuffle_mods=args.shuffle_mod, shuffle_mode=args.shuffle_mode)
    va = EpochStore(data_dir, val_recs, args.shuffle_resp, seed=args.seed + 1000,
                    shuffle_mods=args.shuffle_mod, shuffle_mode=args.shuffle_mode)
    print(f"   train epochs {tr.n} / val epochs {va.n} ({time.time()-t0:.0f}s)", flush=True)

    model = TriEncoder(embed_dim=args.embed_dim, proj_hidden=args.proj_hidden,
                       proj_dropout=args.proj_dropout).to(device)
    tau = nn.Parameter(torch.zeros(1, device=device))
    # Register standalone temperature parameter tau explicitly with zero weight decay.
    opt = torch.optim.AdamW(
        [{"params": list(model.parameters())},
         {"params": [tau], "weight_decay": 0.0}],
        lr=args.lr, weight_decay=args.wd)
    if args.warmup_epochs > 0:               # linear warmup followed by cosine decay
        def lr_lambda(e):
            if e < args.warmup_epochs:
                return (e + 1) / args.warmup_epochs
            p = (e - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * p))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    rng = np.random.default_rng(args.seed)
    hist, best = [], {"mrr": -1, "epoch": -1}
    use_amp = args.amp and device == "cuda"
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr.n)
        run_loss, nb = 0.0, 0
        for s in range(0, tr.n - args.batch_size + 1, args.batch_size):
            sel = perm[s:s + args.batch_size]
            b = tr.batch(sel, device)
            mask = build_valid_mask(tr.subj[sel], tr.ep[sel], args.k, device)
            soft_w = (build_temporal_weights(tr.subj[sel], tr.ep[sel], args.k,
                                             args.soft_mask_window, device)
                      if args.soft_mask_window > 0 else None)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_amp):
                z = model(b)
                loss = loo_loss(z, mask, tau, soft_weight=soft_w)
                if args.vicreg_weight > 0:
                    v, c = vicreg_terms(z)
                    loss = loss + args.vicreg_weight * (v + c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [tau], 1.0)
            opt.step()
            with torch.no_grad():
                tau.clamp_(min=0.0, max=math.log(100.0))  # prevent exp(tau) overflow (CLIP upper bound)
            run_loss += float(loss.detach()); nb += 1
            if nb % 100 == 0:
                print(f"   ep{epoch} [{nb} batches] loss={run_loss/nb:.4f} "
                      f"tau={float(torch.exp(tau.detach())):.3f}", flush=True)
        sched.step()
        avg_loss = run_loss / max(nb, 1)

        entry = {"epoch": epoch, "train_loss": round(avg_loss, 5),
                 "temperature": round(float(torch.exp(tau.detach())), 4),
                 "minutes": round((time.time() - t_start) / 60, 1)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            sel = balanced_sel(va, args.eval_per_subject)
            embs = embed_idx(model, va, sel, device)
            ret = retrieval_matrix(va, embs, sel)
            entry["val_retrieval"] = ret
            if ret["mean_mrr"] > best["mrr"]:
                best = {"mrr": ret["mean_mrr"], "epoch": epoch}
                ckpt = {"model": model.state_dict(), "tau": float(tau),
                        "epoch": epoch, "val": ret, "args": vars(args)}
                tmp = out_dir / "best.pt.tmp"
                torch.save(ckpt, tmp)
                os.replace(tmp, out_dir / "best.pt")
            print(f"   ep{epoch} loss={avg_loss:.4f} val_top1={ret['mean_top1']:.4f} "
                  f"mrr={ret['mean_mrr']:.4f} best={best['mrr']:.4f}@{best['epoch']}", flush=True)
        hist.append(entry)
        tmp = out_dir / "history.json.tmp"
        tmp.write_text(json.dumps({"history": hist, "best": best}, indent=1), encoding="utf-8")
        os.replace(tmp, out_dir / "history.json")

        if epoch - best["epoch"] >= args.patience and best["epoch"] > 0:
            print(f"== Early stopping ({args.patience} epochs without improvement)", flush=True)
            break

    print(f"== Done: best val mrr={best['mrr']:.4f} @ep{best['epoch']}; "
          f"elapsed {(time.time()-t_start)/60:.1f} min; output {out_dir}", flush=True)


if __name__ == "__main__":
    main()
