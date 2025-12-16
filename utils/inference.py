import torch
import cv2
import numpy as np

from preprocessing.clahe import apply_clahe, prepare_for_swin
from xai.attention_rollout import swin_last_attention_heatmap
from xai.occlusion import occlusion_sensitivity

CLASSES = ["benign", "malign"]

def predict(model, pil_image, device="cpu"):
    clahe_img = apply_clahe(pil_image)
    x = prepare_for_swin(clahe_img).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    idx = probs.argmax().item()
    occlusion_map = occlusion_sensitivity(
    model=model,
    img_tensor=x,          # x is already (1,3,H,W)
    target_class=idx,      # explain the predicted class
    device=device,
    patch_size=32,
    stride=16
    )

    # ✅ Swin-safe attention heatmap
    heatmap = swin_last_attention_heatmap(model.attentions)

    return {
    "label": CLASSES[idx],
    "confidence": round(probs[idx].item() * 100, 2),
    "clahe_image": clahe_img,
    "heatmap": heatmap,
    "occlusion": occlusion_map
    }

