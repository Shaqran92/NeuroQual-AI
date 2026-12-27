"""Cache frozen ImageNet MobileNetV2 features for matched head training."""

from p7_io import OUT, records, sha, save, check
import numpy as np
from pathlib import Path
from phase4_dataset import image
import torch
import time
from torchvision.models import mobilenet_v2


def run():
    check()
    torch.set_num_threads(3)
    path = Path.home() / ".cache/torch/hub/checkpoints/mobilenet_v2-7ebf99e0.pth"
    if sha(path) != "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f":
        raise ValueError("Mobile weights")
    net = mobilenet_v2(weights=None)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.classifier = torch.nn.Identity()
    net = net.eval().to(memory_format=torch.channels_last)
    mu = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.inference_mode():
        for split in ["train", "validation"]:
            data = records(split)
            p = OUT / (split + "_mobile.npy")
            temp = p.with_suffix(".part")
            a = np.lib.format.open_memmap(
                temp, mode="w+", shape=(len(data), 1280), dtype="float32"
            )
            t = time.perf_counter()
            for i in range(0, len(data), 32):
                x = torch.from_numpy(np.stack([image(r) for r in data[i : i + 32]]))[
                    :, None
                ]
                features = net(
                    ((x - mu) / sd).contiguous(memory_format=torch.channels_last)
                )
                if not torch.isfinite(features).all():
                    raise ValueError("invalid")
                a[i : i + len(x)] = features.numpy()
                if i % 3200 == 0:
                    print(split, i, round(time.perf_counter() - t, 1), flush=True)
            a.flush()
            del a
            temp.replace(p)
            save(
                p.with_suffix(".json"),
                dict(
                    rows=len(data),
                    seconds=time.perf_counter() - t,
                    weights=sha(path),
                    digest=sha(p),
                ),
            )


if __name__ == "__main__":
    run()

