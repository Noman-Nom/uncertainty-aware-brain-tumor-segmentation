"""The shared training loop (spec 0003, AC-2, AC-11).

Ported stripped from qarar-research 62caa5e, experiments/common/training.py (spec 0002,
decision 1). Kept and adapted: NonFiniteLoss, cycle, loss_window, failed_reason,
save_checkpoint, and the AMP step with its non finite check and skipped step count. Dropped:
missing modality patterns, strategies, validation, model selection and the resume path (Step 6
ports resume with its own test). No sibling number is carried over.

Spec 0004 (AC-2) adds Trainer: warm up, gradient norm and clipping, loss terms, state dict.
train_loop is rebuilt on it and must not drift (tests/test_training_drift.py).
"""
import csv
import math
import os
from pathlib import Path

import torch
from monai.losses import DiceLoss

LOG_COLUMNS = ("iteration", "loss", "lr")


class NonFiniteLoss(RuntimeError):
    """A non finite loss: the run stops as failed (spec 0003 AC-11). .failure holds what
    Trainer.step saw (spec 0004 AC-13), or None."""

    def __init__(self, message, failure=None):
        super().__init__(message)
        self.failure = failure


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


def make_loss(terms=False):
    """Dice + binary cross entropy on logits, equal weight, computed in float32.

    terms=True (spec 0004, AC-2) returns (loss, dice_loss, bce_loss); the sum is the same
    expression as with terms=False, so the value does not change.
    """
    dice, bce = DiceLoss(sigmoid=True), torch.nn.BCEWithLogitsLoss()

    def loss(logits, target):
        logits, target = logits.float(), target.float()
        d, b = dice(logits, target), bce(logits, target)
        return (d + b, d, b) if terms else d + b

    return loss


def _num(v):
    """A float for run.json: None stays None; nan and inf become the strings "nan", "inf",
    "-inf" (JSON has no such numbers; spec 0004, AC-13)."""
    if v is None:
        return None
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def _n_nonfinite(t):
    return int((~torch.isfinite(t)).sum().item())


def lr_factor(i, iterations, warmup):
    """The lr multiplier at iteration i (from 1), spec 0004 AC-2: linear warm up to 1 over
    `warmup` iterations, then cosine to exactly 0 at the last iteration."""
    if i <= warmup:
        return i / warmup
    return 0.5 * (1 + math.cos(math.pi * (i - warmup) / (iterations - warmup)))


class Trainer:
    """Owns the model, AdamW, the lr schedule, the GradScaler and the iteration count.

    Spec 0004, AC-2. [train] keys: iterations, lr, weight_decay, amp, and the new ones, all off
    by default: warmup (0), track_norm (false), grad_clip (absent, None or <= 0 = no clipping).
    With all of them off, step() does exactly what train_loop did before the Trainer.
    """

    def __init__(self, model, cfg, device, loss_fn=None):
        t = cfg["train"]
        self.model, self.device = model, device
        self.iterations = int(t["iterations"])
        self.warmup = int(t.get("warmup", 0) or 0)
        if self.warmup and self.warmup >= self.iterations:
            raise ValueError(f"warmup {self.warmup} must be below iterations {self.iterations}")
        clip = t.get("grad_clip")
        self.grad_clip = float(clip) if clip is not None and clip > 0 else None
        self.track_norm = bool(t.get("track_norm", False))
        self.amp = bool(t["amp"]) and device.type == "cuda"
        self.loss_fn = make_loss(terms=True) if loss_fn is None else loss_fn
        self.opt = torch.optim.AdamW(model.parameters(), lr=t["lr"],
                                     weight_decay=t["weight_decay"])
        if self.warmup == 0:  # exactly the tracer's schedule (drift test, AC-2)
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,
                                                                    T_max=self.iterations)
        else:  # LambdaLR's step count s starts at 0, so iteration i = s + 1
            n, w = self.iterations, self.warmup
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda s: lr_factor(s + 1, n, w))
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)
        self.iteration = 0
        self.skipped_steps = 0

    def _failure(self, it, b, x, logits, d, bce):
        return {
            "iteration": it,
            "case_ids": list(b.get("case_id", [])),
            "n_nonfinite_input": _n_nonfinite(x),
            "n_nonfinite_logits": _n_nonfinite(logits),
            "params_finite": all(bool(torch.isfinite(p).all()) for p in self.model.parameters()),
            "dice_loss": _num(None if d is None else d.detach()),
            "bce_loss": _num(None if bce is None else bce.detach()),
            "grad_scale": self.scaler.get_scale() if self.scaler.is_enabled() else None,
        }

    def step(self, b):
        """One optimiser step on batch b. Returns loss, dice_loss, bce_loss, grad_norm (None
        unless track_norm or grad_clip), lr (the one applied at this step) and skipped. Raises
        NonFiniteLoss, with a .failure dict, before backward on a non finite loss."""
        it = self.iteration + 1
        dev = self.device
        x, y = b["image"].to(dev).float(), b["label"].to(dev).float()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.amp):
            logits = self.model(x)
        out = self.loss_fn(logits.float(), y)
        loss, d, bce = out if isinstance(out, tuple) else (out, None, None)
        if not torch.isfinite(loss):
            cases = ", ".join(b.get("case_id", []))
            raise NonFiniteLoss(f"non finite loss at iteration {it} in {cases}",
                                failure=self._failure(it, b, x, logits, d, bce))
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        norm = None
        if self.track_norm or self.grad_clip is not None:
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.opt)  # so the norm and the clip are unscaled
            max_norm = self.grad_clip if self.grad_clip is not None else math.inf
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm))
        scale = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        skipped = self.scaler.is_enabled() and self.scaler.get_scale() < scale
        if skipped:
            self.skipped_steps += 1  # inf gradients, step skipped by GradScaler; not a failure
        lr = self.opt.param_groups[0]["lr"]  # the lr applied at this step
        self.sched.step()
        self.iteration = it
        return {"loss": float(loss.item()),
                "dice_loss": None if d is None else float(d.item()),
                "bce_loss": None if bce is None else float(bce.item()),
                "grad_norm": norm, "lr": lr, "skipped": bool(skipped)}

    def state_dict(self):
        return {"model": self.model.state_dict(), "optimiser": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "scaler": self.scaler.state_dict(),
                "iteration": self.iteration, "skipped_steps": self.skipped_steps}

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimiser"])
        self.sched.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.iteration = int(state["iteration"])
        self.skipped_steps = int(state["skipped_steps"])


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
    and the optimiser and scaler (for save_checkpoint). Raises NonFiniteLoss.

    Built on Trainer since spec 0004; the output and the 3 column log are unchanged (AC-2).
    """
    trainer = Trainer(model, cfg, device, loss_fn=make_loss() if loss_fn is None else loss_fn)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    losses = []
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        f.flush()
        for _ in range(trainer.iterations):
            r = trainer.step(next(batches))
            losses.append(r["loss"])
            w.writerow([trainer.iteration, repr(r["loss"]), repr(r["lr"])])
            f.flush()
    peak = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None
    assert all(math.isfinite(v) for v in losses)
    return {"losses": losses, "skipped_steps": trainer.skipped_steps, "peak_reserved_mib": peak,
            "optimiser": trainer.opt, "scaler": trainer.scaler}
