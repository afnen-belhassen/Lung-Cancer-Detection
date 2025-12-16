import torch
import numpy as np
import cv2

def swin_last_attention_heatmap(attentions, img_size=224):
    """
    Swin-safe attention visualization:
    - Uses ONLY the last attention map
    - Avoids token-size mismatch
    """

    # attentions: list of tensors from hooks
    # each shape ≈ (B, num_windows, heads, N, N) or similar

    last_attn = attentions[-1]

    # Average over heads
    while last_attn.dim() > 3:
        last_attn = last_attn.mean(dim=1)

    # last_attn shape: (B, N, N)
    attn_map = last_attn[0].mean(dim=0)  # (N,)

    num_patches = attn_map.shape[0]
    grid_size = int(np.sqrt(num_patches))

    attn_map = attn_map.reshape(grid_size, grid_size).detach().cpu().numpy()
    attn_map = cv2.resize(attn_map, (img_size, img_size))
    attn_map = attn_map / attn_map.max()

    return attn_map
