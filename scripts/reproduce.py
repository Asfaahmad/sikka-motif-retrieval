"""Reproduksi tabel utama penelitian: mAP dan P@5 tiga model pada empat skenario.

Galeri = 258 foto train, kueri = 86 foto test (meta/split_manifest.csv).
Skenario: S1 cahaya asli; S2 lima variasi cahaya; S3 variasi cahaya + Gray-World; S4 cahaya asli + Gray-World.
Hasil dibandingkan dengan meta/hasil/summary.csv (angka di laporan dan artikel); skrip keluar dengan
kode 1 bila ada selisih lebih dari 0,0002.

Pemakaian:  python scripts/reproduce.py [--out results]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results", help="folder keluaran")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()

man = core.load_manifest()
train = man[man.subset == "train"].reset_index(drop=True)
test = man[man.subset == "test"].reset_index(drop=True)
print(f"Galeri {len(train)} foto, kueri {len(test)} foto, {train.motif.nunique()} motif")
trunks, ck = core.load_models(pretrained_weights=True)
print(f"M3: checkpoint epoch {ck.get('epoch')}, mAP validasi {ck.get('val_mAP'):.4f}")
grgb = [core.read_rgb(p) for p in train.path]
qrgb = [core.read_rgb(p) for p in test.path]
gmot = train.motif.values

rows = []
for gw in (False, True):
    gal = {m: core.features(m, [core.prepare(x, "asli", gw) for x in grgb], trunks) for m in ("M1", "M2", "M3")}
    for v in core.VARIANTS:
        proc = [core.prepare(x, v, gw) for x in qrgb]
        for m in ("M1", "M2", "M3"):
            S = core.features(m, proc, trunks) @ gal[m].T
            for qi in range(len(test)):
                a, order, rel = core.average_precision(S[qi], gmot, test.motif[qi])
                rows.append({"model": m, "variant": v, "gray_world": gw, "scenario": core.scenario_of(v, gw),
                             "query": test.relative_path[qi], "AP": a, "P_at_5": float(np.mean(rel[:5]))})
        print(f"  selesai: {v:<13} Gray-World={'ya' if gw else 'tidak'}")

per_query = pd.DataFrame(rows)
per_query.to_csv(out / "ap_per_kueri.csv", index=False)
tab = (per_query.groupby(["model", "scenario"])[["AP", "P_at_5"]].mean().reset_index()
       .rename(columns={"AP": "mAP"}))
ref = pd.read_csv(core.ROOT / "meta" / "hasil" / "summary.csv")[["model", "scenario", "mAP", "P_at_5"]]
cmp = tab.merge(ref, on=["model", "scenario"], suffixes=("", "_laporan"))
cmp["selisih_mAP"] = (cmp.mAP - cmp.mAP_laporan).abs()
cmp["cocok"] = (cmp.selisih_mAP <= 2e-4) & ((cmp.P_at_5 - cmp.P_at_5_laporan).abs() <= 2e-4)
cmp.to_csv(out / "tabel_mAP.csv", index=False)

piv = tab.pivot(index="model", columns="scenario", values="mAP")
lines = ["# Hasil reproduksi: mAP 3 model x 4 skenario", "",
         f"Galeri {len(train)} foto, kueri {len(test)} foto. Waktu proses {time.time() - t0:.0f} detik.", "",
         "| Model | S1 | S2 | S3 | S4 |", "|---|---|---|---|---|"]
names = {"M1": "M1 Histogram HSV", "M2": "M2 ResNet-18 pralatih", "M3": "M3 ResNet-18 fine-tuned"}
for m in ("M1", "M2", "M3"):
    lines.append(f"| {names[m]} | " + " | ".join(f"{piv.loc[m, s]:.4f}" for s in ("S1", "S2", "S3", "S4")) + " |")
ok = bool(cmp.cocok.all())
lines += ["", "S1 cahaya asli; S2 rata-rata lima variasi cahaya; S3 variasi cahaya + Gray-World; S4 cahaya asli + Gray-World.", "",
          ("**Semua 12 nilai mAP dan P@5 sama dengan laporan** (selisih maksimum "
           f"{cmp.selisih_mAP.max():.6f})." if ok else
           "**Ada nilai yang berbeda dari laporan:** lihat kolom `cocok` di tabel_mAP.csv.")]
(out / "ringkasan.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if ok else 1)
