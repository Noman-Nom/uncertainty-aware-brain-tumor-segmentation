"""The shared training loop (spec 0003, AC-2, AC-11).

Ported stripped from qarar-research 62caa5e, experiments/common/training.py (spec 0002,
decision 1). Kept and adapted: NonFiniteLoss, cycle, loss_window, failed_reason,
save_checkpoint, and the AMP step with its non finite check and skipped step count. Dropped:
missing modality patterns, strategies, validation, model selection and the resume path (Step 6
ports resume with its own test). Cosine lr with no warm up. No sibling number is carried over.
"""
import csv
import math
import os
from pathlib import Path

import torch
from monai.losses import DiceLoss

LOG_COLUMNS = ("iteration", "loss", "lr")


class NonFiniteLoss(RuntimeError):
    """A non finite loss: the run stops as failed (AC-11)."""


def failed_reason(e):
    """'<ExceptionType>: <first line of message>', or just the type when the message is empty."""
    first = (str(e).splitlines() or [""])[0]
    return f"{type(e).__name__}: {first}" if first else type(e).__name__


def cycle(loader):
    """Endless iterator; each pass reshuffles with the seeded generator. Never itertools.cycle,
    which caches the first epoch and freezes the random crops."""
    while True:
        yield from loader


def loss_window(losses, cap=25):
    """W = min(cap, iterations // 2); (W, mean of the first W losses, mean of the last W)."""
    w = min(cap, len(losses) // 2)
    if w == 0:
        return w, None, None
    return w, sum(losses[:w]) / w, sum(losses[-w:]) / w


def make_loss():
    """Dice + binary cross entropy on logits, equal weight, computed in float32."""
    dice, bce = DiceLoss(sigmoid=True), torch.nn.BCEWithLogitsLoss()

    def loss(logits, target):
        logits, target = logits.float(), target.float()
        return dice(logits, target) + bce(logits, target)

    return loss


def save_checkpoint(path, model, optimiser, scaler, iteration):
    """Write to a temp file, then rename, so Ctrl+C never leaves a half written checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                "scaler": scaler.state_dict(), "iteration": iteration}, tmp)
    os.replace(tmp, path)


def train_loop(model, batches, cfg, device, log_path, loss_fn=None):
    """Train for [train] iterations from an endless batch iterator; one train_log.csv row per
    iteration, flushed each row. Returns losses, skipped_steps, peak_reserved_mib (None on CPU),
    and the optimiser and scaler (for save_checkpoint). Raises NonFiniteLoss."""
    t = cfg["train"]
    n = t["iterations"]
    loss_fn = make_loss() if loss_fn is None else loss_fn
    cuda = device.type == "cuda"
    amp = bool(t["amp"]) and cuda
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    losses, skipped = [], 0
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        f.flush()
        for it in range(1, n + 1):
            b = next(batches)
            x, y = b["image"].to(device).float(), b["label"].to(device).float()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                cases = ", ".join(b.get("case_id", []))
                raise NonFiniteLoss(f"non finite loss at iteration {it} in {cases}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < scale:
                skipped += 1  # inf gradients, step skipped by GradScaler; normal, not a failure
            lr = opt.param_groups[0]["lr"]  # the lr applied at this step
            sched.step()
            v = float(loss.item())
            losses.append(v)
            w.writerow([it, repr(v), repr(lr)])
            f.flush()
    peak = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None
    assert all(math.isfinite(v) for v in losses)
    return {"losses": losses, "skipped_steps": skipped, "peak_reserved_mib": peak,
            "optimiser": opt, "scaler": scaler}
