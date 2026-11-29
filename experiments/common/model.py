"""The compact 3D U-Net and sliding window prediction (spec 0002; from qarar-research 62caa5e).

predict_probs returns sigmoid probabilities, so flip TTA (Step 5) can average probabilities
before any threshold. predict thresholds them for the single pass mode.
"""
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet

from common.data import MODALITIES, REGIONS


def build_model(cfg):
    """MONAI 3D UNet: 4 channels in (MODALITIES order), 3 sigmoid region channels out (REGIONS)."""
    m = cfg["model"]
    return UNet(spatial_dims=3, in_channels=len(MODALITIES), out_channels=len(REGIONS),
                channels=m["channels"], strides=m["strides"], num_res_units=m["num_res_units"])


def infer_amp(cfg, device):
    """fp16 autocast for inference? [infer] amp when the key exists, else [train] amp (spec
    0004, AC-3: training precision no longer silently sets inference precision). CUDA only."""
    amp = cfg["infer"].get("amp", cfg["train"]["amp"])
    return bool(amp) and device.type == "cuda"


@torch.no_grad()
def predict_probs(model, image, cfg, device):
    """Normalised image (4, X, Y, Z) NumPy -> region probabilities (3, X, Y, Z) NumPy float32.

    Buffers stay float32; only the model call runs under fp16 autocast (infer_amp).
    """
    inf = cfg["infer"]
    amp = infer_amp(cfg, device)

    def net(x):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            return model(x).float()

    x = torch.as_tensor(image, dtype=torch.float32)[None].to(device)
    logits = sliding_window_inference(
        x, roi_size=inf["roi"], sw_batch_size=inf["sw_batch_size"], predictor=net,
        overlap=inf["overlap"], mode="gaussian", padding_mode="constant", cval=0.0)
    return torch.sigmoid(logits.float())[0].cpu().numpy()


def predict(model, image, cfg, device):
    """Normalised image (4, X, Y, Z) -> binary region masks (3, X, Y, Z) NumPy bool."""
    return predict_probs(model, image, cfg, device) > cfg["infer"]["threshold"]
