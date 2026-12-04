"""Pipeline temu kembali citra motif Sikka.

Semua fungsi di sini sama persis dengan notebook Project_Final_Sikka_3Model.ipynb,
sehingga hasil web demo identik dengan hasil penelitian (S1–S4, M1–M3).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT = ROOT / "models" / "resnet18_motif_best.pt"
MANIFEST = ROOT / "meta" / "split_manifest.csv"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

MODELS = {
    "M1": "Histogram HSV 16×4×4",
    "M2": "ResNet-18 pralatih (tanpa fine-tuning)",
    "M3": "ResNet-18 fine-tuned",
}
VARIANTS = {
    "asli": "Asli (tanpa perubahan)",
    "gelap_065": "Gelap (intensitas ×0,65)",
    "terang_135": "Terang (intensitas ×1,35)",
    "gamma_20": "Gamma 2,0",
    "lampu_kuning": "Lampu kuning",
    "lampu_biru": "Lampu biru",
}
CONDITIONS = {
    "indoor_morning": "dalam ruangan, pagi", "indoor_noon": "dalam ruangan, siang",
    "indoor_night": "dalam ruangan, malam", "outdoor_morning": "luar ruangan, pagi",
    "outdoor_noon": "luar ruangan, siang", "outdoor_night": "luar ruangan, malam",
}


def scenario_of(variant: str, gray_world_on: bool) -> str:
    if variant == "asli":
        return "S4" if gray_world_on else "S1"
    return "S3" if gray_world_on else "S2"


SCENARIO_TEXT = {
    "S1": "S1 — citra asli, tanpa Gray-World",
    "S2": "S2 — pencahayaan diubah, tanpa Gray-World",
    "S3": "S3 — pencahayaan diubah, dengan Gray-World",
    "S4": "S4 — citra asli, dengan Gray-World",
}


# ----------------------------------------------------------------- pre-processing (sama dengan notebook)
def read_rgb(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes) -> np.ndarray:
    """Foto unggahan: dibaca sebagai RGB lalu diseragamkan ke 512×512 seperti dataset."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("File bukan gambar yang bisa dibaca.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)


def trim_border(rgb):
    h, w = rgb.shape[:2]
    return rgb[int(.04 * h):int(.96 * h), int(.04 * w):int(.96 * w)].copy()


def lighting(rgb, variant):
    if variant == "asli":
        return rgb.copy()
    a = rgb.astype(np.float32)
    if variant == "gelap_065":
        a *= .65
    elif variant == "terang_135":
        a *= 1.35
    elif variant == "gamma_20":
        a = 255.0 * (a / 255.0) ** 2.0
    elif variant == "lampu_kuning":
        a *= np.array([1.15, 1., .75], dtype=np.float32)
    elif variant == "lampu_biru":
        a *= np.array([.8, 1., 1.2], dtype=np.float32)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return np.clip(a, 0, 255).astype(np.uint8)


def gray_world(rgb):
    a = rgb.astype(np.float32)
    avg = a.reshape(-1, 3).mean(axis=0)
    return np.clip(a * (float(avg.mean()) / np.maximum(avg, 1e-6)), 0, 255).astype(np.uint8)


def prepare(rgb, variant="asli", gw=False):
    """Urutan sama dengan notebook: variasi cahaya → Gray-World → potong tepi 4%."""
    im = lighting(rgb, variant)
    if gw:
        im = gray_world(im)
    return trim_border(im)


# ----------------------------------------------------------------- fitur
def hsv_hist_features(images):
    feats = []
    for img in images:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        feats.append(h.astype(np.float32))
    out = np.stack(feats)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _trunk(model):
    return nn.Sequential(*list(model.children())[:-1]).eval()


def embed_images(trunk, images, batch=24):
    feats = []
    with torch.inference_mode():
        for s in range(0, len(images), batch):
            arr = np.stack([((cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                              - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1) for img in images[s:s + batch]])
            feats.append(trunk(torch.from_numpy(arr)).flatten(1).numpy())
    out = np.concatenate(feats).astype(np.float32)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def load_models(pretrained_weights=True):
    """M2 = ResNet-18 ImageNet tanpa fine-tuning; M3 = checkpoint fine-tuned (epoch 14)."""
    import os
    if os.environ.get("SIKKA_OFFLINE_TEST"):  # hanya untuk uji tanpa internet; M2 jadi tidak valid
        pretrained_weights = False
    torch.set_num_threads(max(1, torch.get_num_threads()))
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_weights else None
    m2 = torchvision.models.resnet18(weights=w).eval()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m3 = torchvision.models.resnet18(weights=None)
    m3.fc = nn.Linear(512, len(ck["labels"]))
    m3.load_state_dict(ck["state_dict"])
    m3.eval()
    info = {k: v for k, v in ck.items() if k != "state_dict"}
    return {"M2": _trunk(m2), "M3": _trunk(m3)}, info


def features(model_name, images, trunks):
    if model_name == "M1":
        return hsv_hist_features(images)
    return embed_images(trunks[model_name], images)


# ----------------------------------------------------------------- data dan evaluasi
def load_manifest():
    m = pd.read_csv(MANIFEST)
    m["path"] = [str(DATA_DIR / p) for p in m.relative_path]
    return m


def average_precision(scores, gallery_motifs, query_motif):
    order = np.argsort(-scores, kind="stable")
    rel = (np.asarray(gallery_motifs)[order] == query_motif).astype(int)
    if rel.sum() == 0:
        return 0.0, order, rel
    prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float((prec * rel).sum() / rel.sum()), order, rel
