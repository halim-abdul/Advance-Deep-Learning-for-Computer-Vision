"""Audit raw annotation counts without training or extracting images."""
import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path
from statistics import median
from prepare import annotations, convert

# Width and height from PNG headers in the pinned TRAIN directory.
DIMENSIONS = {
    "2f73110f80014a25a53f9551c94bf164.png.jpg": [
        525,
        395
    ],
    "SouthernRustLeaf.png.jpg": [
        666,
        443
    ],
    "ppth-friskop-1-corn-rust.png.jpg": [
        578,
        224
    ],
    "southernrust1.png.jpg": [
        471,
        628
    ]
}


def audit(root):
    groups = []
    counts = []
    for split in ("train", "test"):
        with (root/f"{split}_labels.csv").open(encoding="utf-8-sig") as file:
            table = annotations(file)
        groups.append(table)
        labels = Counter(row["class"] for rows in table.values() for row in rows)
        counts.append(labels)
        areas = []
        repaired = 0
        for name, rows in table.items():
            for row in rows:
                if int(row["width"]) <= 0 or int(row["height"]) <= 0:
                    row["width"], row["height"] = DIMENSIONS[name]
                    repaired += 1
                _, x, y, w, h = convert(row, sorted(labels))
                assert 0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1
                areas.append(w*h)
        print(split, len(table), "images,", len(areas), "boxes,", len(labels),
              "classes,", repaired, "repaired, median relative area", round(median(areas), 4))
    shared = sorted(groups[0].keys() & groups[1].keys())
    print(len(shared), "shared names")
    if (root/"plantdoc.zip").exists():
        import hashlib
        with zipfile.ZipFile(root/"plantdoc.zip") as archive:
            prefix = next(n.split("/")[0] for n in archive.namelist() if n.endswith("/train_labels.csv"))
            def digest(split, name):
                return hashlib.sha256(archive.read(f"{prefix}/{split}/{name}")).digest()
            print(sum(digest("TRAIN", n) == digest("TEST", n) for n in shared),
                  "byte-identical same-name files")
    with Path("class_counts.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["class", "train_boxes", "test_boxes"])
        for label in sorted(counts[0].keys() | counts[1].keys()):
            writer.writerow([label, counts[0][label], counts[1][label]])


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path("."))
