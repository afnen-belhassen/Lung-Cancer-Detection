import cv2
import numpy as np
from PIL import Image
import torch

def apply_clahe(pil_image: Image.Image) -> Image.Image:
    """
    Apply CLAHE on a grayscale version of the image.
    Input  : PIL Image
    Output : PIL Image (CLAHE enhanced)
    """
    # Convert to grayscale
    gray = np.array(pil_image.convert("L"))

    # Create CLAHE object
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    return Image.fromarray(enhanced)

def prepare_for_swin(pil_img):
    """
    Output tensor shape: (1, 3, 224, 224)
    """
    img = pil_img.resize((224, 224)).convert("RGB")
    arr = (torch.tensor(list(img.getdata()))
           .view(224, 224, 3)
           .permute(2, 0, 1)
           .float() / 255.0)
    return arr.unsqueeze(0)