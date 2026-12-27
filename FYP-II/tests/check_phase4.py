"""Independent spot replay across each partition and each BraTS reserve cohort."""

import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_common import dest, plan, np, sha, OUT
from quality_v2 import score_v2
from simulator import simulate
from phase4_dataset import rows, image


def check():
    sample = {}
    for r in plan():
        sample.setdefault(
            (
                r["partition"],
                r["volume_id"].split("-")[1] if r["partition"] == "reserve" else "",
            ),
            r,
        )
    n = 0
    maxerror = 0.0
    for r in sample.values():
        with np.load(dest(r)) as ref, np.load(dest(r, "shards")) as shard:
            a, mask, roi = [ref[k][0] for k in ["images", "masks", "roi"]]
            batch = shard["images"]
            for stored in json.loads(shard["records"].item())[:25]:
                x, params = simulate(
                    a, stored["source"], stored["family"], stored["severity"]
                )
                assert params == stored["parameters"]
                assert (
                    sha(np.rint(x.astype(float) * 65535).astype("<u2").tobytes())
                    == stored["sha256"]
                )
                result = score_v2(
                    a, x, mask, roi if r["partition"] != "external_oasis" else None
                )
                assert (
                    result["proxy_label"] == stored["proxy_label"]
                    and abs(result["utility"] - stored["utility"]) < 1e-10
                )
                maxerror = max(
                    maxerror, float(np.max(abs(batch[stored["index"]] / 65535.0 - x)))
                )
                n += 1
    assert n == 175 and maxerror <= 0.50001 / 65535
    details = json.loads((OUT / "summary.json").read_text())
    for p, s in details["partitions"].items():
        if p == "reserve":
            continue
        count = 0
        for row in rows(p):
            if count == 0:
                assert image(row).shape == (128, 128)
            assert row["target"] in (0, 1)
            count += 1
        assert count == s["binary_available"]
    print("PASS", n, "replayed. Max pixel error:", maxerror)


if __name__ == "__main__":
    check()
