"""Inference for the FPN + ConvNeXtV2-tiny surface defect model.

Mirrors the training notebook (DL-24f2005720-notebook-t32026):
  * input: 128 x 800 grayscale, scaled as (pixel / 255 - 0.449) / 0.226
  * test-time flips: none, left-right, up-down, both (probabilities averaged)
  * a defect class is kept only if enough "strict" pixels AND the image-level
    probability agrees; the drawn mask uses the looser "mask" threshold.
"""
import json
import os

import numpy as np
import torch
import segmentation_models_pytorch as smp

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
WEIGHTS = os.path.join(MODEL_DIR, "exp2_model3_fpn_convnextv2_tiny.pth")
CONFIG = os.path.join(HERE, "config.json")

CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800


# Weights live in a public Hugging Face model repo (too big for GitHub).
# Set HF_WEIGHTS_REPO as an environment variable or Streamlit secret, e.g. "username/surface-defect-fpn".
HF_WEIGHTS_REPO = os.environ.get("HF_WEIGHTS_REPO", "Ananya009/surface-defect-fpn")


def get_weights_path():
    if os.path.exists(WEIGHTS):
        return WEIGHTS
    if not HF_WEIGHTS_REPO:
        raise FileNotFoundError("No local weights and HF_WEIGHTS_REPO is not set.")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HF_WEIGHTS_REPO, "exp2_model3_fpn_convnextv2_tiny.pth")


def load_model():
    with open(CONFIG) as f:
        cfg = json.load(f)
    net = smp.FPN(
        cfg["encoder"],
        encoder_weights=None,  # real weights come from the .pth file
        in_channels=1,
        classes=4,
        aux_params=dict(classes=4, dropout=0.2, pooling="avg"),
    )
    state = torch.load(get_weights_path(), map_location="cpu")
    net.load_state_dict(state)
    net.eval()
    return net, cfg["setting"]


def prepare(gray):
    """gray: uint8 array of shape (128, 800). Returns a (1,1,128,800) tensor."""
    scaled = (gray.astype(np.float32) / 255.0 - 0.449) / 0.226
    return torch.from_numpy(scaled)[None, None]


@torch.no_grad()
def predict(net, setting, gray, use_flips=True):
    """Returns (final_masks [4,H,W] bool, seg_probs [4,H,W] float, img_probs [4], kept [4] bool)."""
    x = prepare(gray)
    flip_list = [[], [3], [2], [2, 3]] if use_flips else [[]]
    seg_sum = 0
    img_sum = 0
    for dims in flip_list:
        inp = x.flip(dims) if len(dims) > 0 else x
        seg_out, img_out = net(inp)
        seg_p = torch.sigmoid(seg_out)
        if len(dims) > 0:
            seg_p = seg_p.flip(dims)  # flip back to the original orientation
        seg_sum = seg_sum + seg_p
        img_sum = img_sum + torch.sigmoid(img_out)
    seg_probs = (seg_sum / len(flip_list))[0].numpy()
    img_probs = (img_sum / len(flip_list))[0].numpy()

    # same uint8 rounding as the notebook, so thresholds behave the same
    seg_u8 = (seg_probs * 255).round().astype(np.uint8)
    final = np.zeros_like(seg_probs, dtype=bool)
    kept = np.zeros(4, dtype=bool)
    for k in range(4):
        strict_count = (seg_u8[k] > int(setting["strict"][k] * 255)).sum()
        kept[k] = bool(strict_count >= setting["area"][k] and img_probs[k] >= setting["img"][k])
        if kept[k]:
            final[k] = seg_u8[k] > int(setting["mask"][k] * 255)
    return final, seg_probs, img_probs, kept
