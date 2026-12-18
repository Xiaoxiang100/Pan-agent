"""Stage owner-provided GF2/WV3 inputs and install read-only links in existing rooms."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import tempfile

BASE = Path(__file__).resolve().parents[1]
COUNTS = {"wv2": (760, 80), "gf2": (2712, 200), "wv3": (2150, 200)}
# Extra groups are assigned by enter.py only for the corresponding stage.
GROUPS = {"gf2": 41762, "wv3": 41763}


def publish(dest, populate):
    if dest.is_symlink():
        raise ValueError(f"Unexpected symlink: {dest}")
    if dest.is_dir():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".staging-") as tmp:
        tree = Path(tmp) / dest.name
        tree.mkdir()
        populate(tree)
        tree.rename(dest)


def layout(root, dataset, *, original=False):
    files = []
    for split, count in zip(("train128", "test128"), COUNTS[dataset]):
        order = root / (split + "_order.txt")
        ms = [p.name for p in (root / split / "ms").iterdir()]
        names = ms if original and not order.exists() else order.read_text().splitlines()
        if len(names) != count or set(names) != set(ms) or len(set(names)) != count:
            raise ValueError(f"Invalid {split} order or count at {root}")
        if any(Path(n).suffix.lower() not in (".tif", ".tiff") for n in names):
            raise ValueError(f"Unexpected non-TIFF at {root / split}")
        for band in ("ms", "pan"):
            folder = root / split / band
            if {p.name for p in folder.iterdir()} != set(names):
                raise ValueError(f"Unmatched image pairs in {folder}")
            files.extend(Path(split) / band / name for name in names)
        yield split, names, files
        files = []


def prepare(dataset):
    source = BASE.parent / "A_pan" / "data" / (dataset.upper() + "_data")
    dest = BASE / "inputs" / source.name
    def populate(tree):
        for split, names, files in layout(source, dataset, original=True):
            order = tree / (split + "_order.txt")
            order.write_text("\n".join(names) + "\n")
            order.chmod(0o444)
            for band in ("ms", "pan"):
                (tree / split / band).mkdir(parents=True)
            def copy(path):
                src, dst = source / path, tree / path
                if src.is_symlink() or not src.is_file() or not src.stat().st_size:
                    raise ValueError(f"Invalid image {src}")
                dst.write_bytes(src.read_bytes())
                dst.chmod(0o444)
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(copy, files))
    publish(dest, populate)
    for split, names, files in layout(dest, dataset):
        def check(path):
            p = dest / path
            if p.is_symlink() or p.stat().st_mode & 0o222 or p.read_bytes() != (source / path).read_bytes():
                raise ValueError(f"Input differs or writable: {p}")
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(check, files))
        print(f"{dataset} {split}: verified {len(names)} pairs", flush=True)


def install_room(room, dataset):
    source = BASE / "inputs" / (dataset.upper() + "_data")
    target = room / "data" / dataset
    def populate(tree):
        for split, names, files in layout(source, dataset):
            for band in ("ms", "pan"):
                (tree / split / band).mkdir(parents=True)
            def link(path):
                src = source / path
                if src.is_symlink() or src.stat().st_uid or src.stat().st_mode & 0o022:
                    raise ValueError(f"Unsafe shared input: {src}")
                os.link(src, tree / path)
            link(Path(split + "_order.txt"))
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(link, files))
        if dataset in GROUPS:
            os.chown(tree, 0, GROUPS[dataset])
            tree.chmod(0o750)
    publish(target, populate)
    for split, names, files in layout(target, dataset):
        files.append(Path(split + "_order.txt"))
        def check(path):
            p = target / path
            if p.is_symlink() or not p.samefile(source / path) or p.stat().st_mode & 0o022:
                raise ValueError(f"Broken or writable room input: {p}")
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(check, files))
    print(f"{room.name}: {dataset} read-only files verified", flush=True)


if __name__ == "__main__":
    os.umask(0o022)  # Room UIDs must be able to traverse the published split directories.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=("gemini", "astra"), help="Link already prepared inputs")
    args = parser.parse_args()
    if args.room:
        for ds in COUNTS:
            install_room(BASE / "rooms" / args.room, ds)
    else:
        for ds in GROUPS:
            prepare(ds)
