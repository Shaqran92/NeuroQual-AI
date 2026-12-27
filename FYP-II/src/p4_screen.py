"""Cross-group clean-reference screen with the Phase 2 thresholds."""

from p4_common import OUT, BASE, plan, dest, csv, np
import json


def screen():
    cfg = json.loads((BASE / "config/protocol.json").read_text())
    names = []
    thumbs = []
    for r in plan():
        with np.load(dest(r)) as z:
            for i, x in enumerate(z["images"]):
                a = x.reshape(16, 8, 16, 8).mean((1, 3)).ravel()
                a -= a.mean()
                thumbs.append(a / np.linalg.norm(a))
                names.append((r, i))
    m = np.stack(thumbs)
    pairs = []
    for start in range(0, len(names), 256):
        for i, j in zip(
            *np.where(m[start : start + 256] @ m.T >= cfg["thumbnail_correlation"])
        ):
            if i + start >= j:
                continue
            a, u = names[i + start]
            b, v = names[j]
            if a["patient_key"] == b["patient_key"]:
                continue
            with np.load(dest(a)) as x, np.load(dest(b)) as y:
                corr = np.corrcoef(x["images"][u].ravel(), y["images"][v].ravel())[0, 1]
            if corr >= cfg["full_correlation"]:
                pairs.append(
                    [
                        a["volume_id"],
                        u,
                        a["partition"],
                        b["volume_id"],
                        v,
                        b["partition"],
                        corr,
                    ]
                )
    with (OUT / "near_duplicates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "volume_a",
                "plane_index_a",
                "split_a",
                "volume_b",
                "plane_index_b",
                "split_b",
                "correlation",
            ]
        )
        w.writerows(pairs)
    print(len(names), "references", len(pairs), "flagged")


if __name__ == "__main__":
    screen()
