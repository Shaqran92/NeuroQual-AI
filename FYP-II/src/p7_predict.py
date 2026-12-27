"""CPU inference on normalized single slices, with optional experimental bias alerts."""

from pathlib import Path
import joblib
import json
import torch
from torch import nn
import numpy as np
from p7_train import residual
from p5_cnn import compact
from p7_io import OUT, OLD, sha
from p7_bias import flag_score, decision


class Predictor:
    def __init__(self, arch="compact", seed=42):
        name = f"{arch}_{seed}"
        root = OLD / f"utility_{seed}" if arch == "compact" else OUT / name
        done = json.loads((root / "complete.json").read_text())
        if sha(root / "best.pt") != done["checkpoint"]:
            raise ValueError("model checksum")
        state = torch.load(root / "best.pt", weights_only=True, map_location="cpu")
        self.mobile = arch in ("mobile", "focal", "biasweight")
        if self.mobile:
            from torchvision.models import mobilenet_v2

            weight = (
                Path.home() / ".cache/torch/hub/checkpoints/mobilenet_v2-7ebf99e0.pth"
            )
            if (
                sha(weight)
                != json.loads((OUT / "train_mobile.json").read_text())["weights"]
            ):
                raise ValueError("backbone")
            self.net = mobilenet_v2(weights=None)
            self.net.load_state_dict(
                torch.load(weight, map_location="cpu", weights_only=True)
            )
            self.net.classifier = nn.Linear(1280, 1)
            self.net.classifier.load_state_dict(state)
        else:
            self.net = {"residual": residual, "compact": compact}[arch]()
            self.net.load_state_dict(state)
        self.net.eval()
        self.expert = (
            joblib.load(OUT / "expert_full_spatial.joblib")
            if arch == "compact"
            else None
        )
        self.thresholds = json.loads((OUT / "bias_thresholds.json").read_text())

    @torch.inference_mode()
    def predict(self, image):
        a = np.asarray(image, dtype="float32")
        if (
            a.shape != (128, 128)
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
        ):
            raise ValueError("expected normalized 128x128")
        x = torch.tensor(a)[None, None]
        if self.mobile:
            x = (
                x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        p = float(self.net(x).sigmoid().item())
        result = dict(score=p, binary="REJECT" if p >= 0.5 else "GOOD")
        if self.expert is not None:
            b = flag_score(self.expert, a)
            result.update(
                bias_score=b, experimental_action=decision(p, b, self.thresholds)
            )
        return result
