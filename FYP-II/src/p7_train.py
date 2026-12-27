"""Phase 7. Development only, checkpointed at epoch boundaries."""

import sys
import random
import copy
import time
import msvcrt
import torch
from torch import nn
from p7_io import OUT, records, save, table, sha, atomic, json
import numpy as np
from p5_cnn import batches
from p5_stats import clustered, balanced


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.body(x))


def residual():
    layers = []
    for a, b, k in [(1, 12, 4), (12, 24, 2), (24, 48, 2)]:
        layers.extend(
            [
                nn.Conv2d(a, b, k + 1, stride=k, padding=k // 2, bias=False),
                nn.BatchNorm2d(b),
                nn.SiLU(),
                Residual(b),
            ]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 1)
    )


def inputs(mode):
    arr = []
    for split in ["train", "validation"]:
        data = records(split)
        for i, r in enumerate(data):
            r["target"] = int(r["target"])
            r["pos"] = i
        features = None
        if mode in ("mobile", "focal", "biasweight"):
            p = OUT / (split + "_mobile.npy")
            if sha(p) != json.loads(p.with_suffix(".json").read_text())["digest"]:
                raise ValueError("cache changed")
            features = np.load(p, mmap_mode="r")
        arr.append((data, features))
    return arr


def feed(pair, shuffle):
    data, features = pair
    if features is None:
        yield from batches(data, shuffle)
        return
    # Same eight-volume block and row shuffling as the compact model.
    groups = {}
    for r in data:
        groups.setdefault(r["volume_id"], []).append(r)
    keys = list(groups)
    if shuffle:
        random.shuffle(keys)
    for k in range(0, len(keys), 8):
        block = [r for v in keys[k : k + 8] for r in groups[v]]
        if shuffle:
            random.shuffle(block)
        for j in range(0, len(block), 32):
            items = block[j : j + 32]
            yield items, torch.from_numpy(features[[r["pos"] for r in items]])


def evaluate(model, val):
    model.eval()
    scores = np.full(len(val[0]), np.nan)
    with torch.inference_mode():
        for items, x in feed(val, False):
            scores[[r["pos"] for r in items]] = model(x).flatten().sigmoid().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("incomplete scoring")
    y = np.array([r["target"] for r in val[0]])
    groups = np.array([r["patient_key"] for r in val[0]])
    p = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = np.bincount(y * 2 + p, minlength=4).tolist()
    return dict(
        pba=float(balanced(clustered(y, p, groups).sum(0))), tn=tn, fp=fp, fn=fn, tp=tp
    ), scores


def fit(mode, seed, train, val):
    root = OUT / f"{mode}_{seed}"
    root.mkdir(exist_ok=True)
    if (root / "complete.json").exists():
        return
    torch.manual_seed(seed)
    model = (
        nn.Linear(1280, 1)
        if mode in ("mobile", "focal", "biasweight")
        else residual().to(memory_format=torch.channels_last)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(35051 / 18053))
    last = root / "last.pt"
    history = []
    selected = 0
    best = -1
    weights = None
    if last.exists():
        state = torch.load(last, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history, selected, best, weights = (
            state["history"],
            state["selected"],
            state["best"],
            state["weights"],
        )

    def status(stage, epoch, n):
        try:
            save(
                OUT / f"{mode}_status.json",
                dict(
                    stage=stage,
                    run=root.name,
                    epoch=epoch,
                    seen=n,
                    time=time.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
        except PermissionError:
            pass

    while len(history) < 30 and len(history) - selected < 5:
        epoch = len(history) + 1
        random.seed(seed * 1000 + epoch)
        torch.manual_seed(seed * 1000 + epoch)
        t = time.perf_counter()
        model.train()
        total = 0.0
        n = 0
        status("training", epoch, n)
        for items, x in feed(train, True):
            y = torch.tensor([r["target"] for r in items], dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            logits = model(x).flatten()
            if mode in ("focal", "biasweight"):
                per_image = nn.functional.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=lossfn.pos_weight, reduction="none"
                )
                if mode == "focal":
                    factor = (logits.sigmoid() - y).square()
                else:
                    factor = torch.tensor(
                        [
                            8.0 if r["family"] == "bias" and r["target"] == 1 else 1.0
                            for r in items
                        ]
                    )
                loss = (factor * per_image).mean()
            else:
                loss = lossfn(logits, y)
            if not torch.isfinite(loss):
                raise ValueError("loss")
            loss.backward()
            opt.step()
            n += len(items)
            total += loss.item() * len(items)
            if n % 5000 < len(items):
                status("training", epoch, n)
        if n != 53104:
            raise ValueError("coverage")
        training = time.perf_counter() - t
        status("validation", epoch, n)
        stats, prob = evaluate(model, val)
        if stats["pba"] > best + 0.001:
            best = stats["pba"]
            weights = copy.deepcopy(model.state_dict())
            selected = epoch
            atomic(root / "best.pt", lambda p: torch.save(weights, p))
            table(
                root / "scores.csv",
                [dict(sha256=r["sha256"], score=s) for r, s in zip(val[0], prob)],
            )
        history.append(
            dict(
                epoch=epoch,
                selected=selected,
                loss=total / n,
                train_sec=training,
                val_sec=time.perf_counter() - t - training,
                **stats,
            )
        )
        atomic(
            last,
            lambda p: torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    history=history,
                    selected=selected,
                    best=best,
                    weights=weights,
                ),
                p,
            ),
        )
        table(root / "history.csv", history)
        print(root.name, history[-1], flush=True)
        if (OUT / "pause.flag").exists():
            status("paused", epoch, n)
            sys.exit(0)
    atomic(root / "best.pt", lambda p: torch.save(weights, p))
    model.load_state_dict(torch.load(root / "best.pt", weights_only=True))
    stats, prob = evaluate(model, val)
    if abs(stats["pba"] - best) > 1e-9:
        raise ValueError("replay")
    table(
        root / "scores.csv",
        [dict(sha256=r["sha256"], score=s) for r, s in zip(val[0], prob)],
    )
    save(
        root / "complete.json",
        dict(
            epochs=len(history),
            selected=selected,
            params=sum(p.numel() for p in model.parameters()),
            checkpoint=sha(root / "best.pt"),
            predictions=sha(root / "scores.csv"),
            **stats,
        ),
    )
    status("verified", len(history), n)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in ["mobile", "residual", "focal", "biasweight"]:
        raise ValueError(mode)
    with (OUT / f"{mode}.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        torch.set_num_threads(1 if mode in ("mobile", "focal", "biasweight") else 3)
        torch.use_deterministic_algorithms(True)
        train, val = inputs(mode)
        for seed in [42] if mode in ("focal", "biasweight") else [42, 17, 73]:
            fit(mode, seed, train, val)
        save(
            OUT / f"{mode}_status.json",
            dict(stage="complete", runs=1 if mode in ("focal", "biasweight") else 3),
        )
