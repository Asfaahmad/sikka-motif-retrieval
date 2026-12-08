"""Gambar statis untuk tampilan interaktif: thumbnail galeri, kueri besar, dan thumbnail kueri."""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

W = core.ROOT / "web" / "img"
man = core.load_manifest()
train = man[man.subset == "train"].reset_index(drop=True)
test = man[man.subset == "test"].reset_index(drop=True)


def save(rgb, path, size, q):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


for i, p in enumerate(train.path):
    save(core.read_rgb(p), W / "g" / f"{i}.jpg", 220, 78)
for i, p in enumerate(test.path):
    rgb = core.read_rgb(p)
    save(rgb, W / "q" / f"{i}.jpg", 512, 88)
    save(rgb, W / "qt" / f"{i}.jpg", 120, 75)
print("selesai")

# satu foto penuh (512 px) per motif untuk panel sorotan di bagian atas
motifs = sorted(train.motif.unique())
for mi, m in enumerate(motifs):
    i = train.index[train.motif == m][0]
    save(core.read_rgb(train.path[i]), W / "m" / f"{mi}.jpg", 512, 86)
