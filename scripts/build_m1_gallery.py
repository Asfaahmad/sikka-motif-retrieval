"""Fitur M1 (histogram HSV 16x4x4) untuk 258 foto galeri, dipakai fitur unggah foto di web.

Jalankan: python scripts/build_m1_gallery.py  ->  web/data/m1_gallery.json
"""
import sys, json, base64, numpy as np
sys.path.insert(0, '.'); import core
man = core.load_manifest()
train = man[man.subset == "train"].reset_index(drop=True); test = man[man.subset == "test"].reset_index(drop=True)
D = json.load(open('web/data/results.json'))
grgb = [core.read_rgb(p) for p in train.path]; qrgb = [core.read_rgb(p) for p in test.path]
out = {"bins": [16, 4, 4]}
ci = {tuple(c): i for i, c in enumerate(D['conds'])}
for gw in (0, 1):
    G = core.hsv_hist_features([core.prepare(x, "asli", bool(gw)) for x in grgb])
    Q = core.hsv_hist_features([core.prepare(x, "asli", bool(gw)) for x in qrgb])
    # cek: urutan top-10 sama dengan results.json
    S = Q @ G.T; bad = 0
    for qi in range(len(test)):
        top = list(np.argsort(-S[qi], kind="stable")[:10]); ref = D['res']['M1'][qi][ci[('asli', gw)]][1]
        bad += top != ref
    q16 = np.round(G * 65535).astype("<u2"); f32 = G.astype("<f4")
    out[f"gw{gw}"] = base64.b64encode(f32.tobytes()).decode()
    # dampak kuantisasi uint16 pada peringkat
    S16 = Q @ (q16.astype(np.float32) / 65535).T; bad16 = sum(list(np.argsort(-S16[qi], kind="stable")[:10]) != D['res']['M1'][qi][ci[('asli', gw)]][1] for qi in range(len(test)))
    print(f"gw={gw}: kueri dengan top-10 beda dari results.json: {bad} (float32), {bad16} (uint16)")
json.dump(out, open('web/data/m1_gallery.json', 'w'), separators=(',', ':'))
import os; print('ukuran', os.path.getsize('web/data/m1_gallery.json')//1024, 'KB')
