"""No drift for the tracer (spec 0004, AC-2, build plan task 1).

A frozen copy of train_loop and make_loss as they were before the Trainer (commit 26f4fda) runs
next to today's train_loop for 3 CPU steps with the tracer config. loss and lr must be equal
exactly (==), and train_log.csv keeps exactly the columns iteration, loss, lr.
"""
import csv

import torch
from common.model import build_model
from common.runlog import load_config
from common.training import train_loop
from conftest import REPO
from monai.losses import DiceLoss

TRACER_CFG = REPO / "experiments" / "0002-tracer-bullet" / "config.toml"
CPU = torch.device("cpu")


def frozen_make_loss():
    dice, bce = DiceLoss(sigmoid=True), torch.nn.BCEWithLogitsLoss()

    def loss(logits, target):
        logits, target = logits.float(), target.float()
        return dice(logits, target) + bce(logits, target)

    return loss


def frozen_train_loop(model, batches, cfg, device, log_path):
    """train_loop at commit 26f4fda. Left out, none of which changes a CPU value: the
    NonFiniteLoss raise (an assert here), the skipped step count, the CUDA peak memory reset
    and the per row flushes."""
    t = cfg["train"]
    n = t["iterations"]
    loss_fn = frozen_make_loss()
    cuda = device.type == "cuda"
    amp = bool(t["amp"]) and cuda
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    model.train()
    losses, lrs = [], []
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("iteration", "loss", "lr"))
        for it in range(1, n + 1):
            b = next(batches)
            x, y = b["image"].to(device).float(), b["label"].to(device).float()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lr = opt.param_groups[0]["lr"]
            sched.step()
            v = float(loss.item())
            losses.append(v)
            lrs.append(lr)
            w.writerow([it, repr(v), repr(lr)])
    return losses, lrs


def batches():
    g = torch.Generator().manual_seed(0)
    while True:
        yield {"case_id": ["BraTS-GLI-00001-000"],
               "image": torch.randn(1, 4, 16, 16, 16, generator=g),
               "label": (torch.rand(1, 3, 16, 16, 16, generator=g) > 0.7).float()}


def read_log(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def test_train_loop_matches_frozen_copy_exactly(tmp_path):
    cfg = load_config(TRACER_CFG)
    cfg["train"]["iterations"] = 3
    torch.manual_seed(0)
    old_losses, old_lrs = frozen_train_loop(build_model(cfg), batches(), cfg, CPU,
                                            tmp_path / "old.csv")
    torch.manual_seed(0)
    out = train_loop(build_model(cfg), batches(), cfg, CPU, tmp_path / "new.csv")
    header, rows = read_log(tmp_path / "new.csv")
    assert tuple(header) == ("iteration", "loss", "lr")
    assert out["losses"] == old_losses
    assert [float(r[2]) for r in rows] == old_lrs
    assert read_log(tmp_path / "old.csv") == (header, rows)  # byte equal values
