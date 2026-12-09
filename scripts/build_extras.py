"""Data tambahan untuk fitur interaktif (dihitung sekali, disimpan di web/).

- Peta t-SNE 258 foto galeri menurut fitur M1 (histogram HSV) dan M3 (ResNet-18 fine-tuned), tanpa Gray-World.
- Graf tetangga terdekat M3 (k=8) untuk fitur "jalur antar motif".
- Grad-CAM M3 untuk 86 kueri uji (cahaya asli): bagian foto yang paling menaikkan kemiripan
  cosine dengan hasil peringkat pertama M3. Disimpan sebagai gambar overlay.
Tidak memakai bobot ImageNet, jadi bisa dijalankan tanpa internet.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

W = core.ROOT / "web"
man = core.load_manifest()
train = man[man.subset == "train"].reset_index(drop=True)
test = man[man.subset == "test"].reset_index(drop=True)
pre = np.load(core.ROOT / "meta" / "gallery_M1_M3.npz")
assert list(pre["paths"]) == list(train.relative_path)
G = {"M1": pre["M1_0"], "M3": pre["M3_0"]}


def tsne(X, seed=0):
    Y = TSNE(n_components=2, perplexity=20, metric="cosine", init="pca", random_state=seed).fit_transform(X)
    Y = (Y - Y.min(0)) / (Y.max(0) - Y.min(0))
    return np.round(Y, 4).tolist()


def spread(P, aspect=2.2, d=0.034, iters=300):
    """Geser titik yang bertumpuk sedikit demi sedikit (tanpa mengubah tetangga) agar tiap foto terlihat."""
    P = np.array(P, float) * [aspect, 1]
    for _ in range(iters):
        diff = P[:, None] - P[None]
        dist = np.sqrt((diff ** 2).sum(-1)) + np.eye(len(P))
        push = np.clip(d - dist, 0, None) / dist
        np.fill_diagonal(push, 0)
        P += (diff * push[..., None]).sum(1) * .5
    P /= [aspect, 1]
    P = (P - P.min(0)) / (P.max(0) - P.min(0))
    return np.round(P, 4).tolist()


maps = {m: spread(tsne(G[m])) for m in ("M1", "M3")}

S = G["M3"] @ G["M3"].T
np.fill_diagonal(S, -1)
knn = np.argsort(-S, axis=1)[:, :8]
knn_sim = np.take_along_axis(S, knn, axis=1)

# ---- Grad-CAM M3 (kemiripan dengan hasil #1)
ck = torch.load(core.CKPT, map_location="cpu", weights_only=False)
m3 = __import__("torchvision").models.resnet18(weights=None)
m3.fc = torch.nn.Linear(512, len(ck["labels"]))
m3.load_state_dict(ck["state_dict"])
m3.eval()
body = torch.nn.Sequential(*list(m3.children())[:-2])
pool = torch.nn.AdaptiveAvgPool2d(1)
Gt = torch.from_numpy(G["M3"])
(W / "img" / "cam").mkdir(parents=True, exist_ok=True)
for qi, p in enumerate(test.path):
    img = core.prepare(core.read_rgb(p), "asli", False)
    x = ((cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
          - core.IMAGENET_MEAN) / core.IMAGENET_STD).transpose(2, 0, 1)
    x = torch.from_numpy(x)[None]
    A = body(x)
    A.retain_grad()
    e = pool(A).flatten(1)
    e = e / e.norm(dim=1, keepdim=True)
    sims = (e @ Gt.T)[0]
    top = int(sims.argmax())
    sims[top].backward()
    w = A.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * A).sum(1))[0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    disp = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
    heat = np.clip(cv2.resize(cam, (320, 320), interpolation=cv2.INTER_CUBIC), 0, 1)
    col = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    a = (0.25 + 0.5 * heat)[..., None]
    out = (disp * (1 - a) + col * a).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(W / "img" / "cam" / f"{qi}.jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])

# ---- jalur antar motif: lintasan terpendek pada graf lengkap M3 dengan bobot (1 - cos)^2,
# sehingga jalur lebih memilih banyak langkah kecil yang mirip daripada satu lompatan jauh
from scipy.sparse.csgraph import dijkstra
motifs = sorted(train.motif.unique())
rep = [int(train.index[train.motif == m][0]) for m in motifs]
S3 = G["M3"] @ G["M3"].T
Wt = np.clip(1 - S3, 1e-6, None) ** 2
np.fill_diagonal(Wt, 0)
_, Pred = dijkstra(Wt, indices=rep, return_predecessors=True)
paths = {}
for a in range(len(motifs)):
    for b in range(len(motifs)):
        if a == b:
            continue
        n, path = rep[b], [rep[b]]
        while n != rep[a]:
            n = int(Pred[a, n]); path.append(n)
        path = path[::-1]
        paths[f"{a}-{b}"] = [path, [round(float(S3[path[i], path[i + 1]]), 3) for i in range(len(path) - 1)]]

extras = {"rep": rep, "paths": paths, "map": maps, "knn": knn.tolist(), "knn_sim": np.round(knn_sim, 4).tolist(),
          "cam_note": "Grad-CAM M3 terhadap kemiripan dengan hasil peringkat pertama, cahaya asli"}
(W / "data" / "extras.json").write_text(json.dumps(extras, separators=(",", ":")))
print("selesai", (W / "data" / "extras.json").stat().st_size)
