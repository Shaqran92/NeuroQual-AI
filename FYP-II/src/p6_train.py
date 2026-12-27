"""Phase 6 development training. No evaluation on locked cohorts."""

import os
import sys
import json
import random
import hashlib
import csv
import time
import copy
import platform
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from p5_cnn import compact, batches, CONFIG, C
from p5_design import training_families
from p5_stats import balanced, clustered
from phase4_dataset import rows

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "runs/phase6"
P = CONFIG["confirmatory"]
QUEUE = [(arm, seed) for seed in P["seeds"] for arm in ("simple", "diverse")] + [
    ("utility", s) for s in (42, 17, 73)
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, write):
    tmp = path.with_suffix(".partial")
    write(tmp)
    tmp.replace(path)


def publish(path, info):
    atomic(path, lambda p: p.write_text(json.dumps(info, indent=2, allow_nan=False)))


def csvsave(path, records):
    def write(p):
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)

    atomic(path, write)


def status(**fields):
    publish(
        ROOT / "status.json",
        dict(local_time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(), **fields),
    )


def setup():
    torch.set_num_threads(C["threads"])
    torch.use_deterministic_algorithms(True)
    lock = BASE / "runs/phase5/checksums.json"
    for path, expected in json.loads(lock.read_text()).items():
        if digest(BASE / path) != expected:
            raise ValueError(path)
    index = digest(BASE / "runs/phase4/index.csv")
    if index != json.loads((BASE / "runs/phase5/coverage.json").read_text())["index"]:
        raise ValueError("Index changed")
    info = dict(
        queue=QUEUE,
        recipe=CONFIG,
        phase5=digest(lock),
        index=index,
        code=digest(Path(__file__)),
        python=platform.python_version(),
        torch=torch.__version__,
        device="cpu",
    )
    stamp = ROOT / "plan.json"
    if stamp.exists() and json.loads(stamp.read_text()) != json.loads(json.dumps(info)):
        raise ValueError("Run provenance changed")
    publish(stamp, info)


def cohort(arm, split):
    if arm not in ("simple", "diverse", "utility") or split not in (
        "train",
        "validation",
    ):
        raise ValueError("Development only")
    utility = arm == "utility"
    choices = {}
    records = []
    for r in rows(split, binary=utility):
        if not utility:
            if split == "train":
                s = r["source"]
                if s not in choices:
                    choices[s] = training_families(s, arm)
                if r["family"] != "clean" and r["family"] not in choices[s]:
                    continue
            r["target"] = int(int(r["severity"]) >= 2)
        records.append(
            {
                k: r[k]
                for k in (
                    "patient_key",
                    "volume_id",
                    "source",
                    "index",
                    "sha256",
                    "family",
                    "severity",
                    "target",
                )
            }
        )
    expected = {
        (True, "train"): (53104, 18053),
        (True, "validation"): (12364, 4154),
        (False, "train"): (25050, 15030),
        (False, "validation"): (14550, 9312),
    }
    if (len(records), sum(r["target"] for r in records)) != expected[utility, split]:
        raise ValueError("Invalid coverage")
    if len({r["sha256"] for r in records}) != len(records):
        raise ValueError("Repeated image")
    if not utility and set(Counter(r["source"] for r in records).values()) != {
        10 if split == "train" else 25
    }:
        raise ValueError("Unmatched exposure")
    return records


def evaluate(model, val):
    model.eval()
    result = []
    with torch.inference_mode():
        for items, x in batches(val, False):
            probs = model(x).sigmoid().flatten().tolist()
            result.extend(
                dict(**r, score=p, decision=int(p >= 0.5)) for r, p in zip(items, probs)
            )
    if len(result) != len(val) or not all(np.isfinite(r["score"]) for r in result):
        raise ValueError("Validation failed")
    y, p, g = [
        np.array([r[k] for r in result]) for k in ("target", "decision", "patient_key")
    ]
    m = clustered(y, p, g)
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).tolist()
    return dict(
        pba=float(balanced(m.sum(0))),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        recall=tp / (tp + fn),
        specificity=tn / (tn + fp),
    ), result


def train(arm, seed):
    path = ROOT / f"{arm}_{seed}"
    path.mkdir(exist_ok=True)
    if (path / "complete.json").exists():
        return
    status(stage="preparing", run=path.name)
    trainset = cohort(arm, "train")
    val = cohort(arm, "validation")
    if {r["patient_key"] for r in trainset} & {r["patient_key"] for r in val}:
        raise ValueError("Patient overlap")
    torch.manual_seed(seed)
    model = compact().to(memory_format=torch.channels_last)
    init = hashlib.sha256(
        b"".join(v.numpy().tobytes() for v in model.state_dict().values())
    ).hexdigest()
    if arm == "diverse":
        partner = ROOT / f"simple_{seed}" / "run.json"
        if partner.exists() and json.loads(partner.read_text())["init"] != init:
            raise ValueError("Initial weights mismatch")
    opt = torch.optim.AdamW(
        model.parameters(), lr=C["learning_rate"], weight_decay=C["decay"]
    )
    pos = sum(r["target"] for r in trainset)
    lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(trainset) - pos) / pos))
    publish(
        path / "run.json",
        dict(
            arm=arm,
            seed=seed,
            init=init,
            n=len(trainset),
            positives=pos,
            validation=len(val),
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    csvsave(path / "training_ids.csv", trainset)
    last = path / "last.pt"
    history = []
    best = -1
    best_epoch = 0
    best_state = None
    if last.exists():
        state = torch.load(last, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        best = state["best"]
        best_epoch = state["best_epoch"]
        best_state = state["best_state"]
    while len(history) < P["max_epochs"] and len(history) - best_epoch < P["patience"]:
        epoch = len(history) + 1
        random.seed(seed * 1000 + epoch)
        torch.manual_seed(seed * 1000 + epoch)
        n = 0
        total = 0.0
        start = time.perf_counter()
        model.train()
        status(
            stage="training", run=path.name, epoch=epoch, seen=0, total=len(trainset)
        )
        for items, x in batches(trainset, True):
            y = torch.tensor([float(r["target"]) for r in items])
            opt.zero_grad(set_to_none=True)
            loss = lossfn(model(x).flatten(), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
            n += len(items)
            total += loss.item() * len(items)
            if n % 5000 < len(items):
                status(
                    stage="training",
                    run=path.name,
                    epoch=epoch,
                    seen=n,
                    total=len(trainset),
                )
        if n != len(trainset):
            raise ValueError("Training incomplete")
        training = time.perf_counter() - start
        status(stage="validating", run=path.name, epoch=epoch, train_seconds=training)
        metrics, preds = evaluate(model, val)
        if metrics["pba"] > best + P["min_delta"]:
            best = metrics["pba"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            atomic(path / "best.pt", lambda p: torch.save(best_state, p))
            csvsave(path / "validation.csv", preds)
        history.append(
            dict(
                epoch=epoch,
                loss=total / n,
                train_seconds=training,
                validation_seconds=time.perf_counter() - start - training,
                best_epoch=best_epoch,
                **metrics,
            )
        )
        atomic(
            last,
            lambda p: torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    history=history,
                    best=best,
                    best_epoch=best_epoch,
                    best_state=best_state,
                ),
                p,
            ),
        )
        csvsave(path / "history.csv", history)
        print(path.name, history[-1], flush=True)
        if (ROOT / "pause.flag").exists():
            status(stage="paused", run=path.name, epoch=epoch)
            sys.exit(0)
    atomic(path / "best.pt", lambda p: torch.save(best_state, p))
    model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
    metrics, preds = evaluate(model, val)
    if abs(metrics["pba"] - best) > 1e-10:
        raise ValueError("Checkpoint replay failed")
    csvsave(path / "validation.csv", preds)
    csvsave(path / "history.csv", history)
    publish(
        path / "complete.json",
        dict(
            run=path.name,
            epochs=len(history),
            selected=best_epoch,
            checkpoint=digest(path / "best.pt"),
            predictions=digest(path / "validation.csv"),
            **metrics,
        ),
    )


def main():
    import msvcrt

    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "worker.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            status(stage="verifying")
            setup()
            for arm, seed in QUEUE:
                train(arm, seed)
                csvsave(
                    ROOT / "results.csv",
                    [
                        json.loads(p.read_text())
                        for p in sorted(ROOT.glob("*/complete.json"))
                    ],
                )
            status(stage="complete", runs=len(QUEUE))
        except Exception as e:
            status(stage="error", error=repr(e))
            raise


if __name__ == "__main__":
    main()
