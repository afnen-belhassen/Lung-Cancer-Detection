import torch
import numpy as np
import cv2

def occlusion_sensitivity(
    model,
    img_tensor,
    target_class,
    device,
    patch_size=32,
    stride=16,
):
    """
    img_tensor: shape (1, 3, H, W)
    returns: heatmap (H, W)
    """
    model.eval()

    _, _, H, W = img_tensor.shape

    with torch.no_grad():
        base_output = model(img_tensor)
        base_prob = torch.softmax(base_output, dim=1)[0, target_class].item()

    heatmap = np.zeros((H, W), dtype=np.float32)

    for y in range(0, H - patch_size, stride):
        for x in range(0, W - patch_size, stride):

            occluded = img_tensor.clone()
            occluded[:, :, y:y+patch_size, x:x+patch_size] = 0.0

            with torch.no_grad():
                out = model(occluded)
                prob = torch.softmax(out, dim=1)[0, target_class].item()

            drop = base_prob - prob
            heatmap[y:y+patch_size, x:x+patch_size] += drop

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap
