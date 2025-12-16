import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from model.swin_model import SwinClassifier

# =============================
# Configuration
# =============================
DATA_DIR = ROOT_DIR / "data" / "val"
WEIGHTS_PATH = ROOT_DIR / "model" / "weights.pth"
BATCH_SIZE = 8
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =============================
# Transforms
# =============================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

# =============================
# Dataset & Loader
# =============================
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = dataset.classes  # ['benign', 'malign']

# =============================
# Load model
# =============================
model = SwinClassifier(num_classes=2).to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()

# =============================
# Evaluation
# =============================
y_true = []
y_pred = []
y_prob = []

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(imgs)
        probs = torch.softmax(outputs, dim=1)

        preds = torch.argmax(probs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs[:, 1].cpu().numpy())  # prob of "malign"

# =============================
# Metrics
# =============================
acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)
report = classification_report(
    y_true, y_pred, target_names=class_names
)

print("\n===== Quantitative Evaluation =====")
print(f"Accuracy: {acc:.4f}\n")

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# Optional ROC-AUC
try:
    auc = roc_auc_score(y_true, y_prob)
    print(f"ROC-AUC: {auc:.4f}")
except Exception:
    print("ROC-AUC could not be computed.")
