"""Trainer (spec 0004, AC-2, AC-13). CPU only, tiny model, synthetic batches."""
import copy
import math

import pytest
import torch
from common.model import build_model
from common.training import NonFiniteLoss, Trainer, lr_factor, make_loss

CPU = torch.device("cpu")


def cfg(**train):
    t = {"iterations": 10, "lr": 1e-3, "weight_decay": 1e-5, "amp": True}
    t.update(train)
    return {"model": {"channels": [4, 8], "strides": [2], "num_res_units": 1}, "train": t}


def batches(seed=0):
    g = torch.Generator().manual_seed(seed)
    while True:
        yield {"case_id": ["BraTS-GLI-00001-000"],
               "image": torch.randn(1, 4, 16, 16, 16, generator=g),
               "label": (torch.rand(1, 3, 16, 16, 16, generator=g) > 0.7).float()}


def run(c, n, seed=0):
    torch.manual_seed(seed)
    tr = Trainer(build_model(c), c, CPU)
    b = batches()
    return tr, [tr.step(next(b)) for _ in range(n)]


def test_lr_factor_formula():
    assert lr_factor(1, 100, 4) == 0.25
    assert lr_factor(4, 100, 4) == 1.0
    assert lr_factor(100, 100, 4) == 0.0
    assert lr_factor(52, 100, 4) == pytest.approx(0.5)


def test_warmup_schedule_applied_lrs():
    _, out = run(cfg(warmup=4), 10)
    lrs = [r["lr"] for r in out]
    assert lrs[0] == pytest.approx(1e-3 / 4)  # iteration 1
    assert lrs[3] == pytest.approx(1e-3)  # iteration = warmup
    assert lrs[4] == pytest.approx(1e-3 * 0.5 * (1 + math.cos(math.pi / 6)))  # warmup + 1
    assert lrs[-1] == 0.0  # the last step runs at lr 0
    assert lrs[:4] == sorted(lrs[:4]) and lrs[3:] == sorted(lrs[3:], reverse=True)


def test_no_warmup_is_cosine_annealing():
    tr, _ = run(cfg(), 1)
    assert isinstance(tr.sched, torch.optim.lr_scheduler.CosineAnnealingLR)


def test_warmup_must_be_below_iterations():
    with pytest.raises(ValueError, match="warmup"):
        Trainer(build_model(cfg()), cfg(warmup=10), CPU)


@pytest.mark.parametrize("clip", [None, 0.0, -1.0, "absent"])
def test_clip_off_gives_no_norm_and_same_losses(clip):
    extra = {} if clip == "absent" else {"grad_clip": clip}
    _, base = run(cfg(), 3)
    _, out = run(cfg(**extra), 3)
    assert [r["grad_norm"] for r in out] == [None] * 3
    assert [r["loss"] for r in out] == [r["loss"] for r in base]


def test_track_norm_reports_norm_without_changing_the_step():
    _, base = run(cfg(), 3)
    _, out = run(cfg(track_norm=True), 3)
    assert [r["loss"] for r in out] == [r["loss"] for r in base]
    assert all(r["grad_norm"] > 0 and math.isfinite(r["grad_norm"]) for r in out)


def test_norm_is_the_unclipped_norm_and_clip_changes_the_update():
    _, free = run(cfg(track_norm=True), 2)
    _, clipped = run(cfg(grad_clip=1e-4), 2)
    # first step: same weights, so the same pre clip norm
    assert clipped[0]["grad_norm"] == pytest.approx(free[0]["grad_norm"])
    assert clipped[0]["grad_norm"] > 1e-4
    assert clipped[1]["loss"] != free[1]["loss"]  # the clipped update moved the weights less


def test_loss_terms_sum_to_loss():
    _, out = run(cfg(), 2)
    for r in out:
        assert r["dice_loss"] + r["bce_loss"] == pytest.approx(r["loss"], rel=1e-6)
        assert r["skipped"] is False


def test_make_loss_without_terms_unchanged():
    logits, target = torch.randn(1, 3, 8, 8, 8), (torch.rand(1, 3, 8, 8, 8) > 0.5).float()
    total, d, b = make_loss(terms=True)(logits, target)
    assert torch.equal(make_loss()(logits, target), total)
    assert torch.equal(d + b, total)


def test_scalar_loss_fn_gives_no_terms():
    c = cfg()
    tr = Trainer(build_model(c), c, CPU, loss_fn=make_loss())
    r = tr.step(next(batches()))
    assert r["dice_loss"] is None and r["bce_loss"] is None


def test_non_finite_loss_failure_dict():
    def nan_terms(logits, target):
        d = logits.mean() * float("nan")
        b = logits.mean() * 0 + float("inf")
        return d + b, d, b

    c = cfg()
    tr = Trainer(build_model(c), c, CPU, loss_fn=nan_terms)
    with pytest.raises(NonFiniteLoss, match="iteration 1 in BraTS-GLI-00001-000") as e:
        tr.step(next(batches()))
    f = e.value.failure
    assert f["iteration"] == 1 and f["case_ids"] == ["BraTS-GLI-00001-000"]
    assert f["n_nonfinite_input"] == 0 and f["n_nonfinite_logits"] == 0
    assert f["params_finite"] is True
    assert f["dice_loss"] == "nan" and f["bce_loss"] == "inf"
    assert f["grad_scale"] is None  # CPU: scaler off
    assert tr.iteration == 0


def test_state_dict_round_trip_continues_identically():
    c = cfg(warmup=2, track_norm=True)
    _, full = run(c, 5)
    torch.manual_seed(0)
    tr = Trainer(build_model(c), c, CPU)
    b = batches()
    for _ in range(3):
        tr.step(next(b))
    state = copy.deepcopy(tr.state_dict())
    tr2 = Trainer(build_model(c), c, CPU)
    tr2.load_state_dict(state)
    assert tr2.iteration == 3 and tr2.skipped_steps == 0
    rest = [tr2.step(next(b)) for _ in range(2)]
    assert [r["loss"] for r in rest] == [r["loss"] for r in full[3:]]
    assert [r["lr"] for r in rest] == [r["lr"] for r in full[3:]]


def scaled(c, scale=1024.0):
    """A Trainer with a stand in enabled GradScaler on CPU (autocast stays off)."""
    torch.manual_seed(0)
    tr = Trainer(build_model(c), c, CPU)
    tr.scaler = torch.amp.GradScaler("cpu", init_scale=scale, enabled=True)
    return tr


def test_norm_is_unscaled_with_a_scaler():
    _, plain = run(cfg(track_norm=True), 1)
    tr = scaled(cfg(track_norm=True))
    r = tr.step(next(batches()))
    assert r["grad_norm"] == pytest.approx(plain[0]["grad_norm"], rel=1e-5)
    assert r["loss"] == plain[0]["loss"] and r["skipped"] is False


def events_of_one_step(c, monkeypatch):
    """The order of unscale_ and clip_grad_norm_ calls in one step. GradScaler.step calls
    unscale_ itself when the Trainer did not, as train_loop always did."""
    from common import training

    tr = scaled(c)
    events = []
    real_unscale, real_clip = tr.scaler.unscale_, torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(tr.scaler, "unscale_",
                        lambda opt: (events.append("unscale"), real_unscale(opt))[1])
    monkeypatch.setattr(training.torch.nn.utils, "clip_grad_norm_",
                        lambda *a, **k: (events.append("clip"), real_clip(*a, **k))[1])
    tr.step(next(batches()))
    return events


def test_no_unscale_when_norm_and_clip_are_off(monkeypatch):
    assert events_of_one_step(cfg(), monkeypatch) == ["unscale"]  # only inside scaler.step
    assert events_of_one_step(cfg(grad_clip=1.0), monkeypatch) == ["unscale", "clip"]
    assert events_of_one_step(cfg(track_norm=True), monkeypatch) == ["unscale", "clip"]


def test_clip_placeholder_zero_still_updates_the_weights():
    c = cfg(grad_clip=0.0, track_norm=True)
    torch.manual_seed(0)
    tr = Trainer(build_model(c), c, CPU)
    before = [p.detach().clone() for p in tr.model.parameters()]
    r = tr.step(next(batches()))
    assert r["grad_norm"] > 0  # the norm is tracked, but nothing is clipped
    changed = [not torch.equal(a, p) for a, p in zip(before, tr.model.parameters(), strict=True)]
    assert sum(changed) > len(changed) // 2
