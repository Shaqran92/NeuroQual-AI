"""Counterfactual validation check: swap corners, preserve central pixels."""

from p7_io import OUT, OLD, records, table, save, sha
import numpy as np
from p5_cnn import compact
from phase4_dataset import image
import torch
import json
from p7_ablation import align, summarize


def main():
    torch.set_num_threads(2)
    data = records("validation")
    root = OLD / "utility_42"
    if (
        sha(root / "best.pt")
        != json.loads((root / "complete.json").read_text())["checkpoint"]
    ):
        raise ValueError("weights")
    model = compact().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(root / "best.pt", weights_only=True))
    model.eval()
    original = align(root / "validation.csv", data)
    y, x = np.mgrid[-1:1:128j, -1:1:128j]
    mask = x * x + y * y > 1.18
    rng = np.random.default_rng(42)
    groups = np.array([r["patient_key"] for r in data])
    # Shuffle recipients in patient blocks via a circular shift, preserving the exact donor distribution.
    perm = np.concatenate(
        [
            rng.permutation(np.flatnonzero(groups == k))
            for k in rng.permutation(np.unique(groups))
        ]
    )
    idx = np.empty_like(perm)
    idx[perm] = np.roll(perm, len(groups) // 2)
    if not np.all(groups != groups[idx]):
        raise ValueError("pairing")
    bg = np.empty((len(data), mask.sum()), dtype="uint16")
    for i, r in enumerate(data):
        bg[i] = np.rint(image(r)[mask] * 65535).astype("uint16")
    outputs = []
    with torch.inference_mode():
        for i in range(0, len(data), 32):
            a = np.stack([image(r) for r in data[i : i + 32]])
            a[:, mask] = bg[idx[i : i + len(a)]].astype("float32") / 65535
            out = (
                model(
                    torch.from_numpy(a[:, None]).contiguous(
                        memory_format=torch.channels_last
                    )
                )
                .flatten()
                .sigmoid()
                .numpy()
            )
            outputs.extend(out.tolist())
    out = np.array(outputs)
    save(
        OUT / "swap.json",
        dict(
            n=len(out),
            fraction=float(mask.mean()),
            flips=int(((original >= 0.5) != (out >= 0.5)).sum()),
            mean_absolute_change=float(abs(original - out).mean()),
            seed=42,
        ),
    )
    table(
        OUT / "swap_pairs.csv",
        [
            dict(recipient=r["sha256"], donor=data[idx[i]]["sha256"])
            for i, r in enumerate(data)
        ],
    )
    summarize(dict(unchanged=original, swapped=out), data, "swap")


if __name__ == "__main__":
    main()
