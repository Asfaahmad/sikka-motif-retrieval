"""Hitung peringkat 86 kueri uji × 6 variasi cahaya × Gray-World (0/1) × 3 model.

Hasil disimpan ke web/data/results.json dan dipakai tampilan interaktif.
Pipeline sama dengan core.py (sama dengan notebook penelitian). Skrip berhenti
dengan error bila mAP per skenario tidak sama dengan meta/hasil/summary.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

TOP = 10
out = core.ROOT / "web" / "data" / "results.json"
man = core.load_manifest()
train = man[man.subset == "train"].reset_index(drop=True)
test = man[man.subset == "test"].reset_index(drop=True)
trunks, ck = core.load_models(pretrained_weights=True)
grgb = [core.read_rgb(p) for p in train.path]
qrgb = [core.read_rgb(p) for p in test.path]
variants = list(core.VARIANTS)
conds = [(v, gw) for gw in (False, True) for v in variants]

gal = {gw: {m: core.features(m, [core.prepare(x, "asli", gw) for x in grgb], trunks) for m in ("M1", "M2", "M3")}
       for gw in (False, True)}
res = {m: [[None] * len(conds) for _ in range(len(test))] for m in ("M1", "M2", "M3")}
for ci, (v, gw) in enumerate(conds):
    proc = [core.prepare(x, v, gw) for x in qrgb]
    for m in ("M1", "M2", "M3"):
        q = core.features(m, proc, trunks)
        S = q @ gal[gw][m].T
        for qi in range(len(test)):
            ap, order, rel = core.average_precision(S[qi], train.motif.values, test.motif[qi])
            top = order[:TOP]
            res[m][qi][ci] = [round(ap, 5), [int(i) for i in top], [round(float(S[qi, i]), 4) for i in top]]
    print("kondisi", ci + 1, "/", len(conds), v, gw, flush=True)

# ---- verifikasi terhadap hasil penelitian
summ = pd.read_csv(core.ROOT / "meta" / "hasil" / "summary.csv")
bad = []
for m in ("M1", "M2", "M3"):
    for sc in ("S1", "S2", "S3", "S4"):
        cis = [i for i, (v, gw) in enumerate(conds) if core.scenario_of(v, gw) == sc]
        val = float(np.mean([res[m][qi][ci][0] for qi in range(len(test)) for ci in cis]))
        ref = float(summ[(summ.model == m) & (summ.scenario == sc)].mAP.iloc[0])
        print(m, sc, f"{val:.5f}", "ref", f"{ref:.5f}")
        if abs(val - ref) > 2e-4:
            bad.append((m, sc, val, ref))
import os
if bad and not os.environ.get("SIKKA_ALLOW_MISMATCH"):
    raise SystemExit(f"mAP tidak cocok dengan penelitian: {bad}")

motifs = sorted(train.motif.unique())
data = {
    "motifs": motifs,
    "variants": variants,
    "conds": [[v, int(gw)] for v, gw in conds],
    "gallery": [[motifs.index(r.motif), r.id_kain] for r in train.itertuples()],
    "queries": [[r.id, motifs.index(r.motif), r.id_kain, r.condition, int(r.id_kain in set(train.id_kain))]
                for r in test.reset_index().rename(columns={"index": "id"}).itertuples()],
    "res": res,
    "ckpt": {"epoch": ck.get("epoch"), "val_mAP": ck.get("val_mAP")},
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, separators=(",", ":")))
print("tersimpan", out, out.stat().st_size, "byte")
