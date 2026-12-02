"""Training utilities: on-device window gathering, one epoch, evaluation, early stopping."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

SYNC_EVERY = 50


def gather(Z: torch.Tensor, ends: torch.Tensor, W: int) -> torch.Tensor:
    """Windows Z[t-W+1 .. t] for each end t -> [B, W, F]."""
    off = torch.arange(-W + 1, 1, device=Z.device)
    return Z[ends[:, None] + off]


def make_optimizer(model: nn.Module, lr: float = 0.01, eps: float = 1.0):
    return torch.optim.Adam(model.parameters(), lr=lr, eps=eps)


def train_epoch(model, opt, Z, y, ends, W, batch_size, gen: torch.Generator, max_steps=None) -> dict:
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    perm = ends[torch.randperm(len(ends), generator=gen).to(ends.device)]
    n_steps = (len(perm) + batch_size - 1) // batch_size
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)
    tot, correct, n = 0.0, 0, 0
    for s in range(n_steps):
        b = perm[s * batch_size:(s + 1) * batch_size]
        xb, yb = gather(Z, b, W), y[b]
        opt.zero_grad(set_to_none=True)
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        tot += loss.detach() * len(b)
        correct += (out.argmax(1) == yb).sum()
        n += len(b)
        if Z.device.type == "mps" and s % SYNC_EVERY == SYNC_EVERY - 1:
            # without a periodic sync MPS driver memory grows ~9 MB/step until OOM
            torch.mps.synchronize()
    return dict(loss=float(tot) / n, accuracy=float(correct) / n, steps=n_steps)


@torch.no_grad()
def predict_proba(model, Z, ends, W, batch_size=1024) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(ends), batch_size):
        out.append(torch.softmax(model(gather(Z, ends[s:s + batch_size], W)), 1).float().cpu())
    return torch.cat(out).numpy()


def fit(model, Z, y, ends_tr, ends_va, W, *, batch_size=32, lr=0.01, eps=1.0, max_epochs=200,
        patience=20, seed=0, log=print, on_improve=None, on_epoch=None, val_batch_size=1024) -> dict:
    """Train with early stopping on val accuracy; returns history and the best state dict."""
    gen = torch.Generator().manual_seed(seed)
    opt = make_optimizer(model, lr, eps)
    y_va = y[ends_va].cpu().numpy()
    best, best_state, best_epoch, hist = -1.0, None, -1, []
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, opt, Z, y, ends_tr, W, batch_size, gen)
        t1 = time.time()
        p = predict_proba(model, Z, ends_va, W, val_batch_size)
        va_acc = float((p.argmax(1) == y_va).mean())
        t2 = time.time()
        hist.append(dict(epoch=ep, train_loss=tr["loss"], train_acc=tr["accuracy"], val_acc=va_acc,
                         train_s=t1 - t0, val_s=t2 - t1))
        log(f"epoch {ep} train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} val acc {va_acc:.4f} "
            f"[{t1 - t0:.0f}s + {t2 - t1:.0f}s]")
        if on_epoch is not None:
            on_epoch(hist)
        if va_acc > best:
            best, best_epoch, best_state = va_acc, ep, copy.deepcopy(model.state_dict())
            if on_improve is not None:
                on_improve(ep, best_state)
        elif ep - best_epoch >= patience:
            break
    return dict(history=hist, best_val_acc=best, best_epoch=best_epoch, best_state=best_state,
                stopped_epoch=hist[-1]["epoch"])
