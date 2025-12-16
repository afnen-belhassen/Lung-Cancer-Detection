import torch
import torch.nn as nn
import timm

class SwinClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,
            features_only=False
        )

        self.classifier = nn.Linear(
            self.backbone.num_features,
            num_classes
        )

        self.attentions = []

        # Hook attention blocks
        for layer in self.backbone.layers:
            for block in layer.blocks:
                block.attn.attn_drop.register_forward_hook(self._hook)

    def _hook(self, module, input, output):
        self.attentions.append(output)

    def forward(self, x):
        self.attentions = []
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
        

def load_model(device="cpu", weights_path=None):
    model = SwinClassifier(num_classes=2).to(device)

    if weights_path:
        state = torch.load(weights_path, map_location=device)
        model.load_state_dict(state)

    model.eval()
    return model

