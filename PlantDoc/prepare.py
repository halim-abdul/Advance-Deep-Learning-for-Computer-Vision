"""Convert the official archive directly, including filenames illegal on Windows."""
import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REV = "4730a233a555b30ee98e0879c63ad25d82407455"
URL = "https://codeload.github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/zip/" + REV


def annotations(stream):
    grouped = defaultdict(list)
    for row in csv.DictReader(stream):
        grouped[row["filename"]].append(row)
    return grouped


def convert(row, classes):
    w, h = int(row["width"]), int(row["height"])
    x, y, X, Y = (int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
    x, y, X, Y = max(0, x-1), max(0, y-1), min(w, X), min(h, Y)
    if X <= x or Y <= y:
        raise ValueError(f"Invalid annotation {row}")
    return (classes.index(row["class"]), (x+X)/(2*w), (y+Y)/(2*h), (X-x)/w, (Y-y)/h)


def partition(items, seed=42):
    """Hold out images while preserving at least one train image per class."""
    keys = sorted(items)
    random.Random(seed).shuffle(keys)
    counts = Counter(c for key in keys for c in items[key])
    val = set()
    for key in keys:
        if len(val) >= round(len(keys)*0.15):
            break
        if all(counts[c] > 1 for c in items[key]):
            val.add(key)
            counts.subtract(items[key])
    return val


def prepare(archive, dest):
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Choose a new --out directory.")
    stats = {"revision": REV, "excluded": [], "counts": {}, "rescaled": []}
    with zipfile.ZipFile(archive) as z:
        prefix = next(n for n in z.namelist() if n.endswith("/train_labels.csv")).rsplit("/", 1)[0]
        def read(split):
            with z.open(f"{prefix}/{split}_labels.csv") as f:
                return annotations(io.TextIOWrapper(f, encoding="utf-8-sig"))
        train, test = read("train"), read("test")
        classes = sorted({r["class"] for rows in train.values() for r in rows})
        stats["classes"] = classes
        stage = dest.with_name(dest.name + ".partial")
        stage.mkdir(parents=True)
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (stage/kind/split).mkdir(parents=True)
        seen = {}
        ids = {}
        manifest = []
        # Process test first so overlapping training images cannot enter optimization.
        for source, groups in [("test", test), ("train", train)]:
            for name, rows in sorted(groups.items()):
                try:
                    with z.open(f"{prefix}/{source.upper()}/{name}") as f:
                        im = Image.open(io.BytesIO(f.read())).convert("RGB")
                except (KeyError, OSError, Image.DecompressionBombError) as err:
                    stats["excluded"].append([source, name, str(err)])
                    continue
                key = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                if key in seen:
                    stats["excluded"].append([source, name, "duplicate of " + seen[key]])
                    continue
                seen[key] = source + "/" + name
                if im.size != (int(rows[0]["width"]), int(rows[0]["height"])):
                    stats["rescaled"].append([source, name, im.size])
                for row in rows:
                    if min(int(row["width"]), int(row["height"])) <= 0:
                        row.update(width=im.width, height=im.height)
                boxes = sorted(set(convert(r, classes) for r in rows))
                if source == "train":
                    ids[key] = {b[0] for b in boxes}
                im.save(stage/"images"/source/(key+".jpg"), quality=95)
                lines = [" ".join(map(str, b)) for b in boxes]
                (stage/"labels"/source/(key+".txt")).write_text("\n".join(lines)+"\n")
                manifest.append([source, name, key, len(boxes)])
        val = partition(ids)
        if not val or len(set().union(*ids.values())) != len(classes):
            raise ValueError("Incomplete training data. Inspect archive and exclusions.")
        for row in manifest:
            if row[2] in val:
                row[0] = "val"
                for kind, ext in [("images", ".jpg"), ("labels", ".txt")]:
                    file = stage/kind/"train"/(row[2]+ext)
                    file.rename(stage/kind/"val"/file.name)
        for split in ("train", "val", "test"):
            rows = [r for r in manifest if r[0] == split]
            if not rows:
                raise ValueError("Empty split: " + split)
            stats["counts"][split] = {"images": len(rows), "boxes": sum(r[3] for r in rows)}
        with (stage/"manifest.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "filename", "pixel_sha256", "boxes"])
            writer.writerows(manifest)
        (stage/"audit.json").write_text(json.dumps(stats, indent=2))
        config = dict(path=dest.resolve().as_posix(), train="images/train",
                      val="images/val", test="images/test", names=classes)
        (stage/"dataset.yaml").write_text(json.dumps(config, indent=2))
        stage.rename(dest)
        print(stats["counts"], "excluded:", len(stats["excluded"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("plantdoc.zip"))
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    if not args.archive.exists():
        temp = args.archive.with_suffix(".download")
        urllib.request.urlretrieve(URL, temp)
        temp.rename(args.archive)
    prepare(args.archive, args.out)
