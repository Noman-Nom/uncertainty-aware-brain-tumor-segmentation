"""Environment smoke tests (ADR 0001, acceptance criteria AC-2 to AC-4).

Fast tests run everywhere, including CI (no GPU, no data).
Slow tests need the laptop GPU or the BraTS data; the human runs them with `-m slow`.
"""

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _env_value(key: str) -> str | None:
    """Read one key from the environment, else from the local .env (stdlib only, no dotenv)."""
    if os.environ.get(key):
        return os.environ[key]
    env_file = REPO / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            return value.strip().strip('"').strip("'") or None
    return None


def test_core_imports() -> None:
    import monai
    import nibabel
    import numpy
    import pandas
    import scipy
    import torch

    for module in (torch, monai, nibabel, numpy, scipy, pandas):
        assert module.__version__


def test_unet_cpu_forward_shape() -> None:
    """A tiny 4-channel 3D U-Net gives 3 output channels with the input's spatial shape."""
    import torch
    from monai.networks.nets import UNet

    torch.manual_seed(0)
    net = UNet(spatial_dims=3, in_channels=4, out_channels=3, channels=(4, 8), strides=(2,))
    out = net(torch.zeros(1, 4, 16, 16, 16))
    assert out.shape == (1, 3, 16, 16, 16)


@pytest.mark.slow
def test_cuda_available_with_sm75() -> None:
    """AC-2: the GPU is visible and the torch build has kernels for the T2000 (sm_75)."""
    import torch

    assert torch.cuda.is_available()
    assert "sm_75" in torch.cuda.get_arch_list()


@pytest.mark.slow
def test_unet_amp_forward_backward_on_gpu() -> None:
    """AC-3: forward and backward pass with mixed precision fits in 4 GB; prints peak memory."""
    import torch
    from monai.networks.nets import UNet

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(0)
    device = torch.device("cuda")
    net = UNet(
        spatial_dims=3, in_channels=4, out_channels=3, channels=(16, 32, 64, 128), strides=(2, 2, 2)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(1, 4, 96, 96, 96, device=device)
    y = torch.randint(0, 2, (1, 3, 96, 96, 96), device=device).float()

    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"peak GPU memory: {peak_gb:.2f} GB")
    assert torch.isfinite(loss)
    assert peak_gb < 4.0


@pytest.mark.slow
def test_nibabel_loads_one_brats_case() -> None:
    """AC-4: NiBabel opens one BraTS 2023 GLI volume (read only, header and shape only)."""
    import nibabel as nib

    data_dir = _env_value("BRATS_DATA_DIR")
    if not data_dir or not Path(data_dir).is_dir():
        pytest.skip("BRATS_DATA_DIR not set or missing")
    first = next(Path(data_dir).glob("BraTS-GLI-*/*-t1n.nii.gz"), None)
    assert first is not None, "no *-t1n.nii.gz file under BRATS_DATA_DIR"
    img = nib.load(first)
    assert len(img.shape) == 3
