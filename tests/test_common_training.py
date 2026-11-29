"""The shared training loop (spec 0003, AC-2, AC-11). CPU only, tiny model, no data."""
import csv

import pytest
import torch
from common.model import build_model
from common.training import (
    NonFiniteLoss,
    cycle,
    failed_reason,
    loss_window,
    make_loss,
    save_checkpoint,
    train_loop,
)

CFG = {
    "model": {"channels": [4, 8], "strides": [2], "num_res_units": 1},
    "train": {"iterations": 3, "lr": 1e-3, "weight_decay": 1e-5, "amp": True},
}
CPU = torch.device("cpu")


def batches():
    g = torch.Generator().manual_seed(0)
    while True:
        yield {"case_id": ["BraTS-GLI-00001-000"],
               "image": torch.randn(1, 4, 16, 16, 16, generator=g),
               "label": (torch.rand(1, 3, 16, 16, 16, generator=g) > 0.7).float()}


def test_three_cpu_steps_log_every_iteration(tmp_path):
    torch.manual_seed(0)
    model = build_model(CFG)
    out = train_loop(model, batches(), CFG, CPU, tmp_path / "train_log.csv")
    rows = list(csv.DictReader(open(tmp_path / "train_log.csv")))
    assert [int(r["iteration"]) for r in rows] == [1, 2, 3]
    assert [float(r["loss"]) for r in rows] == out["losses"]
    assert float(rows[0]["lr"]) == pytest.approx(1e-3)  # the lr applied at step 1
    assert float(rows[2]["lr"]) < float(rows[1]["lr"]) < float(rows[0]["lr"])  # cosine
    assert out["skipped_steps"] == 0 and out["peak_reserved_mib"] is None  # CPU: amp off
    assert model.training


def test_same_seed_same_losses(tmp_path):
    runs = []
    for k in range(2):
        torch.manual_seed(0)
        runs.append(train_loop(build_model(CFG), batches(), CFG, CPU,
                               tmp_path / f"log{k}.csv")["losses"])
    assert runs[0] == runs[1]


def test_nan_loss_raises(tmp_path):
    def nan_loss(logits, target):
        return logits.sum() * float("nan")

    with pytest.raises(NonFiniteLoss, match="iteration 1 in BraTS-GLI-00001-000"):
        train_loop(build_model(CFG), batches(), CFG, CPU, tmp_path / "log.csv",
                   loss_fn=nan_loss)


def test_make_loss_is_float32_and_positive():
    logits = torch.zeros(1, 3, 4, 4, 4, dtype=torch.float16)
    loss = make_loss()(logits, torch.ones(1, 3, 4, 4, 4))
    assert loss.dtype == torch.float32 and loss.item() > 0


def test_cycle_goes_past_one_epoch():
    it = cycle([1, 2])
    assert [next(it) for _ in range(5)] == [1, 2, 1, 2, 1]


def test_loss_window():
    assert loss_window([4.0, 3.0, 2.0, 1.0]) == (2, 3.5, 1.5)
    assert loss_window([1.0]) == (0, None, None)
    assert loss_window([1.0] * 200)[0] == 25


def test_failed_reason():
    assert failed_reason(ValueError("bad\nmore")) == "ValueError: bad"
    assert failed_reason(KeyError()) == "KeyError"


def test_save_checkpoint_round_trips(tmp_path):
    model = build_model(CFG)
    opt = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    save_checkpoint(tmp_path / "last.pt", model, opt, scaler, 3)
    state = torch.load(tmp_path / "last.pt", weights_only=True)
    assert state["iteration"] == 3 and set(state) == {"model", "optimiser", "scaler",
                                                      "iteration"}
    assert not (tmp_path / "last.pt.tmp").exists()


class HalvingScaler:
    """A stand in GradScaler that is enabled and skips every second step, as a real scaler does
    on inf gradients: it halves its scale and does not step the optimiser."""

    def __init__(self, device, enabled=True):
        self.s, self.calls = 1024.0, 0

    def is_enabled(self):
        return True

    def scale(self, loss):
        return loss

    def get_scale(self):
        return self.s

    def step(self, opt):
        self.calls += 1
        if self.calls % 2:
            opt.step()

    def update(self):
        if not self.calls % 2:
            self.s /= 2

    def state_dict(self):
        return {"scale": self.s}


def test_skipped_steps_are_counted_when_the_scaler_skips(tmp_path, monkeypatch):
    """covers: AC-11 (review minor 5): the CUDA only branch, with a stand in scaler"""
    monkeypatch.setattr(torch.amp, "GradScaler", HalvingScaler)
    cfg = {**CFG, "train": {**CFG["train"], "iterations": 4}}
    out = train_loop(build_model(cfg), batches(), cfg, CPU, tmp_path / "log.csv")
    assert out["skipped_steps"] == 2
