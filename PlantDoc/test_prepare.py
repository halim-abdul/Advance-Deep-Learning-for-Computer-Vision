import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from PIL import Image
from prepare import partition, convert, prepare


class Tests(unittest.TestCase):
    def test_full_frame(self):
        row = dict(width=30, height=10, xmin=1, ymin=1, xmax=30, ymax=10)
        row["class"] = "leaf"
        self.assertEqual(convert(row, ["leaf"]), (0, .5, .5, 1, 1))
        row["xmin"] = 31
        with self.assertRaises(ValueError):
            convert(row, ["leaf"])

    def test_split(self):
        items = {str(i): {0} for i in range(20)}
        items["rare"] = {1}
        self.assertEqual(len(partition(items)), 3)
        self.assertNotIn("rare", partition(items))
        self.assertEqual(partition(items), partition(dict(reversed(list(items.items())))))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root/"data"
            with zipfile.ZipFile(root/"input.zip", "w") as z:
                for split, total in [("train", 11), ("test", 1)]:
                    csv = "filename,width,height,class,xmin,ymin,xmax,ymax\n"
                    for i in range(total):
                        buf = io.BytesIO()
                        Image.new("RGB", (10, 10), (i*20, 0, 0)).save(buf, "PNG")
                        name = f"leaf,?{i}.png"
                        z.writestr(f"repo/{split.upper()}/{name}", buf.getvalue())
                        size = 0 if i == 1 else 10
                        csv += f'"{name}",{size},{size},leaf,1,1,10,10\n'
                    z.writestr(f"repo/{split}_labels.csv", csv)
            prepare(root/"input.zip", out)
            audit = json.loads((out/"audit.json").read_text())
            self.assertEqual(len(audit["rescaled"]), 1)
            self.assertEqual(len(audit["excluded"]), 1)
            self.assertEqual(audit["counts"]["train"]["images"], 8)
            self.assertEqual(len(list(out.glob("labels/*/*.txt"))), 11)
