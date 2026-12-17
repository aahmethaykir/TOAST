"""VOC-FOG (TogetherNet release) -> YOLO-format dataset for RF-DETR, 5 RTTS classes, difficult boxes skipped
(TogetherNet / bubbliiiing voc_annotation rule). Train = foggy train images (VOC2007-FOG, 9,578), valid = foggy test
(VOCtest-FOG, 2,129; monitoring only). Images are symlinked. Run in WSL."""
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

R = Path.home() / "datasets/VOC_FOG"
OUT = R / "rfdetr"
CLS = ["person", "bicycle", "car", "motorbike", "bus"]
stats = {}
for split, sub, img_dir in (("train", "train", "VOC2007-FOG"), ("valid", "test", "VOCtest-FOG")):
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    n_img = n_box = n_empty = 0
    for xf in sorted((R / sub / "Annotations").glob("*.xml")):
        img = R / sub / img_dir / (xf.stem + ".jpg")
        assert img.exists(), img
        w, h = Image.open(img).size  # real size, not the XML size
        lines = []
        for o in ET.parse(xf).getroot().iter("object"):
            name = o.findtext("name").strip()
            if name not in CLS or int(o.findtext("difficult") or 0):
                continue
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, y1, x2, y2 = max(x1 - 1, 0), max(y1 - 1, 0), min(x2, w), min(y2, h)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{CLS.index(name)} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        link = OUT / split / "images" / img.name
        if not link.exists():
            link.symlink_to(img)
        (OUT / split / "labels" / (xf.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1; n_box += len(lines); n_empty += not lines
    stats[split] = (n_img, n_box, n_empty)
(OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: valid/images\nnc: 5\nnames: [{', '.join(CLS)}]\n")
print(stats)
