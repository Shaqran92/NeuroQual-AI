"""Lossless repacking of Phase 4 outputs only, after atomic publication."""

import zipfile
import time
import sys
from p4_common import plan, dest, sha


def pack(path):
    tmp = path.with_suffix(".repack")
    with zipfile.ZipFile(path) as src:
        if all(x.compress_type == 8 for x in src.infolist()):
            return
        checks = {}
        with zipfile.ZipFile(tmp, "w", compression=8, compresslevel=1) as dst:
            for name in src.namelist():
                data = src.read(name)
                checks[name] = sha(data)
                dst.writestr(name, data)
    with zipfile.ZipFile(tmp) as z:
        if checks != {n: sha(z.read(n)) for n in z.namelist()}:
            raise ValueError(path)
    tmp.replace(path)


if __name__ == "__main__":
    todo = {dest(r, kind) for r in plan() for kind in ("refs", "shards")}
    while todo:
        for path in list(todo):
            if path.exists():
                try:
                    pack(path)
                except PermissionError:
                    continue
                todo.remove(path)
        if "--watch" not in sys.argv:
            break
        if todo:
            time.sleep(20)
    print("Remaining", len(todo))
