import json
from p4_common import BASE, OUT, sha, dest, plan, np
from simulator import FAMILIES, CONFIG, simulate
from quality_v2 import RULE, score_v2
from concurrent.futures import ProcessPoolExecutor
import sys
import time
import shutil


def generate(r):
    target = dest(r, "shards")
    if target.exists():
        return
    with np.load(dest(r)) as p:
        refs, brains, lesions, indices, limits = [
            p[k] for k in ["images", "masks", "roi", "indices", "limits"]
        ]
    images = []
    records = []
    for requested, idx, ref, brain, roi in zip(
        r["requested"], indices, refs, brains, lesions
    ):
        key = r["volume_id"] + "/RAS_z" + str(idx)
        for family, level in [("clean", 0)] + [
            (f, k) for f in FAMILIES for k in (1, 2, 3)
        ]:
            img, params = simulate(ref, key, family, level)
            metrics = score_v2(ref, img, brain, None if key.startswith("OAS") else roi)
            data = np.rint(img.astype(float) * 65535).astype("<u2")
            if (
                not np.isfinite(img).all()
                or not np.ptp(data)
                or np.array_equal(data, np.rint(ref.astype(float) * 65535))
            ):
                raise ValueError(key)
            records.append(
                dict(
                    partition=r["partition"],
                    patient_key=r["patient_key"],
                    volume_id=r["volume_id"],
                    source=key,
                    requested_z=requested,
                    actual_z=int(idx),
                    family=family,
                    severity=level,
                    index=len(images),
                    sha256=sha(data.tobytes()),
                    reference_sha=sha(ref.tobytes()),
                    foreground=float(brain.mean()),
                    background_std=float(img[~brain].std()) if (~brain).any() else None,
                    **metrics,
                    parameters=params,
                )
            )
            images.append(data)
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(
            f,
            images=np.stack(images),
            records=json.dumps(records, allow_nan=False, separators=(",", ":")),
            limits=limits,
        )
    tmp.replace(target)


if __name__ == "__main__":
    (OUT / "shards").mkdir(exist_ok=True)
    config = dict(
        simulator=CONFIG,
        quality=RULE,
        hashes={
            p.name: sha(p.read_bytes())
            for p in [
                BASE / "manifests/volumes.csv",
                BASE / "manifests/slices.csv",
                BASE / "src/quality_v2.py",
                BASE / "src/simulator.py",
            ]
        },
    )
    p = OUT / "settings.json"
    if p.exists() and json.loads(p.read_text()) != config:
        raise ValueError("Configuration mismatch")
    p.write_text(json.dumps(config, indent=2))
    rows = plan()
    last = time.time()
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        while True:
            pending = [r for r in rows if not dest(r, "shards").exists()]
            if not pending:
                break
            ready = [r for r in pending if dest(r).exists()]
            if not ready:
                if time.time() - last > 180:
                    break
                time.sleep(4)
                continue
            if shutil.disk_usage(OUT).free < 450000000:
                raise OSError("Low space")
            for _ in pool.map(generate, ready[:32]):
                pass
            print(
                len(rows) - len(pending) + min(len(ready), 32),
                "/",
                len(rows),
                flush=True,
            )
            last = time.time()
