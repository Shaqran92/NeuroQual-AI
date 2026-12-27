from p4_common import BASE, OUT, plan, sha, store, dest, np
import tarfile
import sys
import gzip
import zipfile
import nibabel as nib


def oasis(rows):
    for archive in sorted({r["archive"] for r in rows}):
        subset = [r for r in rows if r["archive"] == archive and not dest(r).exists()]
        if not subset:
            continue
        paths = {}
        for r in subset:
            stem = r["member"][:-4]
            for ext, path in [
                ("raw", stem + ".img"),
                ("hdr", stem[:-3] + "masked_gfc.hdr"),
                ("img", stem[:-3] + "masked_gfc.img"),
            ]:
                paths[path] = (r, ext)
        pending = {}
        with tarfile.open(
            BASE.parent / "OASIS Cross Sectional Dataset" / archive,
            "r|gz",
            bufsize=1024**2,
        ) as z:
            for m in z:
                key = m.name.lstrip("./")
                if key not in paths:
                    continue
                r, ext = paths[key]
                raw = z.extractfile(m).read()
                item = pending.setdefault(r["volume_id"], {})
                item[ext] = sha(raw) if ext == "raw" else raw
                if len(item) == 3:
                    if item["raw"] != r["volume_hash"]:
                        raise ValueError(key)
                    h = nib.AnalyzeHeader(item["hdr"])
                    x = (
                        np.frombuffer(item["img"], dtype=h.get_data_dtype())
                        .reshape(h.get_data_shape(), order="F")
                        .squeeze()
                    )
                    if x.shape != (176, 208, 176):
                        raise ValueError(x.shape)
                    store(r, x[::-1].astype("f"))
                    del pending[r["volume_id"]]
        print(
            archive,
            len(subset),
            [r["volume_id"] for r in subset if not dest(r).exists()],
            flush=True,
        )


def brats(rows):
    for archive in sorted({r["archive"] for r in rows}):
        (p,) = (BASE.parent / "BraTS 2023 Dataset").rglob(archive)
        with zipfile.ZipFile(p) as z:
            for r in rows:
                if r["archive"] != archive or dest(r).exists():
                    continue
                data = gzip.decompress(z.read(r["member"]))
                if sha(data[352:]) != r["volume_hash"]:
                    raise ValueError(r["volume_id"])

                def load(raw):
                    return nib.as_closest_canonical(nib.Nifti1Image.from_bytes(raw))

                scan = load(data)
                del data
                seg = load(
                    gzip.decompress(
                        z.read(r["member"].replace("-t1n.nii.gz", "-seg.nii.gz"))
                    )
                )
                if scan.shape != seg.shape or not np.allclose(scan.affine, seg.affine):
                    raise ValueError("alignment " + r["volume_id"])
                store(
                    r,
                    scan.get_fdata(dtype=np.float32),
                    seg.get_fdata(dtype=np.float32) > 0,
                )
                del scan, seg
        print(archive, flush=True)


if __name__ == "__main__":
    (OUT / "refs").mkdir(exist_ok=True)
    mode = sys.argv[1]
    (oasis if mode == "oasis" else brats)(
        [r for r in plan() if r["volume_id"].startswith("OAS") == (mode == "oasis")]
    )
