"""CPU pipeline check. One complete pass, no tuning, validation only."""

import csv
import json
import time
import random
import hashlib
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from p5_features import writable, OUT
from pathlib import Path
from phase4_dataset import image

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "config/phase5.json").read_text()
)
C = CONFIG["cnn"]


def compact():
    layers = []
    for a, b in [(1, 12), (12, 24), (24, 48), (48, 64)]:
        layers.extend(
            [nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)
    )


def records(split):
    p = OUT / (split + ".csv")
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != json.loads((OUT / "coverage.json").read_text())[split]["sha256"]
    ):
        raise ValueError("input changed")
    with p.open() as f:
        return [
            {k: r[k] for k in ["index", "volume_id", "sha256", "target"]}
            for r in csv.DictReader(f)
        ]


def batches(data, shuffle):
    groups = defaultdict(list)
    for r in data:
        groups[r["volume_id"]].append(r)
    keys = list(groups)
    if shuffle:
        random.shuffle(keys)
    step = C["volumes_per_block"]
    for i in range(0, len(keys), step):
        block = [r for k in keys[i : i + step] for r in groups[k]]
        x = np.stack([image(r) for r in block])
        order = list(range(len(block)))
        if shuffle:
            random.shuffle(order)
        for j in range(0, len(order), C["batch"]):
            idx = order[j : j + C["batch"]]
            yield (
                [block[k] for k in idx],
                torch.from_numpy(x[idx, None]).contiguous(
                    memory_format=torch.channels_last
                ),
            )


def run():
    writable()
    torch.set_num_threads(C["threads"])
    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    train = records("train")
    model = compact().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=C["learning_rate"], weight_decay=C["decay"]
    )
    pos = sum(int(r["target"]) for r in train)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train) - pos) / pos))
    t = time.perf_counter()
    n = 0
    loss_sum = 0.0
    seen = set()
    for items, x in batches(train, True):
        y = torch.tensor([float(r["target"]) for r in items])
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(x).flatten(), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        opt.step()
        loss_sum += float(loss.detach()) * len(items)
        n += len(items)
        seen.update(r["sha256"] for r in items)
        if n % 10000 < len(items):
            print(n, round(time.perf_counter() - t, 1), flush=True)
    elapsed = time.perf_counter() - t
    assert len(seen) == n == len(train)
    torch.save(model.state_dict(), OUT / "compact.pt")
    restored = compact().to(memory_format=torch.channels_last)
    restored.load_state_dict(torch.load(OUT / "compact.pt", weights_only=True))
    model.eval()
    restored.eval()
    t = time.perf_counter()
    predictions = []
    with torch.no_grad():
        for items, x in batches(records("validation"), False):
            logits = restored(x)
            if not predictions:
                torch.testing.assert_close(model(x), logits)
            predictions.extend(
                zip([r["sha256"] for r in items], logits.sigmoid().flatten().tolist())
            )
    stats = dict(
        train_n=n,
        val_n=len(predictions),
        train_seconds=elapsed,
        inference_seconds=time.perf_counter() - t,
        train_loss=loss_sum / n,
        parameters=sum(v.numel() for v in model.parameters()),
        torch=torch.__version__,
        device="cpu",
    )
    with (OUT / "cnn_scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "score"])
        w.writerows(predictions)
    (OUT / "cnn.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    run()
