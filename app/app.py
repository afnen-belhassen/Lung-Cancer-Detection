import sys
from pathlib import Path
import uuid
import numpy as np
import cv2
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from flask import Flask, render_template, request
from PIL import Image
import torch

from preprocessing.clahe import apply_clahe
from model.swin_model import load_model
from utils.inference import predict

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULTS_FOLDER = BASE_DIR / "static" / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(device=device, weights_path="model/weights.pth")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def run_prediction():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return render_template("index.html", error="No image uploaded")

    uid = uuid.uuid4().hex

    original_path = UPLOAD_FOLDER / f"{uid}.png"
    file.save(original_path)

    pil_img = Image.open(original_path)

    result = predict(model, pil_img, device=device)

    clahe_path = RESULTS_FOLDER / f"{uid}_clahe.png"
    result["clahe_image"].save(clahe_path)
    img_np = np.array(result["clahe_image"].convert("RGB"))
    heatmap = result["heatmap"]

    h, w, _ = img_np.shape
    heatmap_resized = cv2.resize(heatmap, (w, h))

    heatmap_color = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
    xai_path = RESULTS_FOLDER / f"{uid}_xai.png"
    cv2.imwrite(str(xai_path), overlay)
    # Create occlusion overlay
    occ_map = result["occlusion"]
    occ_resized = cv2.resize(occ_map, (w, h))

    occ_color = cv2.applyColorMap(
        np.uint8(255 * occ_resized),
        cv2.COLORMAP_HOT
    )

    occ_overlay = cv2.addWeighted(img_np, 0.6, occ_color, 0.4, 0)
    occ_path = RESULTS_FOLDER / f"{uid}_occlusion.png"
    cv2.imwrite(str(occ_path), occ_overlay)

    return render_template(
        "index.html",
        original_url=f"static/uploads/{uid}.png",
        clahe_url=f"static/results/{uid}_clahe.png",
        xai_url=f"static/results/{uid}_xai.png",
        occlusion_url=f"static/results/{uid}_occlusion.png",
        label=result["label"],
        confidence=result["confidence"],
    )



if __name__ == "__main__":
    app.run(debug=True)
