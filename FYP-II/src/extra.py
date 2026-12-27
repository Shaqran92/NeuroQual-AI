from build import data, read, save, root
import zipfile
import gzip
import hashlib

subjects = {x["subject_id"] for x in read(data / "extra/extra_slices_manifest.csv")}
rows = []
for p in sorted((root / "BraTS 2023 Dataset").rglob("*TrainingData.zip")):
    if "-GLI-" in p.name:
        continue
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.endswith("-t1n.nii.gz") and n.split("/")[-2] in subjects:
                rows.append(
                    dict(
                        member=n,
                        sha256=hashlib.sha256(
                            gzip.decompress(z.read(n))[352:]
                        ).hexdigest(),
                    )
                )
save("cache/extra_hashes.csv", rows)
print(len(rows))
