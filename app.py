"""Web demo Final Project Temu Kembali Citra — motif tenun ikat Sikka.

Halaman utama adalah tampilan interaktif (web/index.html) yang memakai peringkat
86 kueri uji × 12 kondisi cahaya × 3 model hasil scripts/precompute.py. Angka itu
dihitung dengan pipeline penelitian dan dicek sama dengan meta/hasil/summary.csv.
Di bawahnya ada bagian untuk mencoba foto sendiri, yang menjalankan model langsung.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import core

st.set_page_config(page_title="Temu Kembali Motif Sikka", page_icon="🧵", layout="wide")

st.markdown("""
<style>
header[data-testid="stHeader"] {display:none;}
[data-testid="stMainBlockContainer"], .block-container {padding:0 0 2rem; max-width:100%;}
[data-testid="stMainBlockContainer"] > div {gap:0;}
iframe {display:block;}
[data-testid="stExpander"] {max-width:1184px; margin:1rem auto 0;}
</style>
""", unsafe_allow_html=True)

SHOWCASE = [
    "oko_kirek/okokirek_indoor_night_041_png.rf.6ec05dc209c1cb0ceb7f4e34ec471e42.jpg",
    "wenda_kapa_wuan/wendakapawuan_indoor_noon_100_png.rf.f023e60fcac6b11048c177afa2ad5bd8.jpg",
    "tulada/tulada_outdoor_night_049_png.rf.834060750ee12fc3cf91c2c8f64f9c1a.jpg",
    "mawar/mawar_outdoor_noon_072_png.rf.bd52d7fd9fdae6e6c0a236389d87b772.jpg",
    "merak/merak_indoor_morning_014_png.rf.e91a219be39969af4c010a0005d2b708.jpg",
]

sikka = components.declare_component("sikka_demo", path=str(Path(__file__).parent / "web"))
manifest = core.load_manifest()
test = manifest[manifest.subset == "test"].reset_index(drop=True)
showcase_ids = [int(test.index[test.relative_path == p][0]) for p in SHOWCASE]
VIDEO = st.query_params.get("video") in ("1", "true", "ya")
if VIDEO:  # mode video: satu layar penuh, tanpa bagian unggah, tanpa scroll di halaman Streamlit
    st.markdown("""<style>
    [data-testid="stMainBlockContainer"], .block-container {padding:0 !important;}
    [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {overflow:hidden !important;}
    iframe[src*="sikka_demo"] {position:fixed !important; inset:0; width:100vw !important; height:100vh !important; z-index:999990;}
    </style>""", unsafe_allow_html=True)
sikka(showcase=showcase_ids, video=VIDEO, key="demo", default=None)
if VIDEO:
    st.stop()


# ------------------------------------------------------------------ coba foto sendiri (model berjalan langsung)
@st.cache_resource(show_spinner="Menyiapkan tiga model dan fitur 258 foto galeri (sekali saja, ±1 menit) ...")
def load_engine():
    train = manifest[manifest.subset == "train"].reset_index(drop=True)
    trunks, _ = core.load_models(pretrained_weights=True)
    gallery_rgb = [core.read_rgb(p) for p in train.path]
    pre = np.load(core.ROOT / "meta" / "gallery_M1_M3.npz")
    assert list(pre["paths"]) == list(train.relative_path), "Urutan galeri tidak cocok dengan fitur tersimpan"
    gal = {}
    for gw in (False, True):
        gal[gw] = {"M1": pre[f"M1_{int(gw)}"], "M3": pre[f"M3_{int(gw)}"]}
        gal[gw]["M2"] = core.features("M2", [core.prepare(x, "asli", gw) for x in gallery_rgb], trunks)
    return train, trunks, gal


with st.expander("Coba dengan foto kain sendiri"):
    a, b, c = st.columns([2, 1, 1])
    up = a.file_uploader("Foto kain (JPG atau PNG)", type=["jpg", "jpeg", "png"])
    gw_on = b.toggle("Gray-World", value=False)
    known = c.selectbox("Motif sebenarnya, jika tahu", ["(tidak tahu)"] + sorted(manifest.motif.unique()))
    if up is not None:
        try:
            rgb = core.decode_upload(up.getvalue())
        except ValueError as e:
            st.error(str(e))
            rgb = None
        if rgb is not None:
            train, trunks, gal = load_engine()
            proc = core.prepare(rgb, "asli", gw_on)
            st.image(cv2.resize(rgb, (220, 220)), caption="Foto unggahan")
            for m in ("M1", "M2", "M3"):
                t0 = time.perf_counter()
                q = core.features(m, [proc], trunks)[0]
                scores = gal[gw_on][m] @ q
                order = np.argsort(-scores, kind="stable")[:5]
                ms = (time.perf_counter() - t0) * 1000
                head = f"**{m} {core.MODELS[m]}**, {ms:.0f} ms"
                if known != "(tidak tahu)":
                    ap, _, rel = core.average_precision(scores, train.motif.values, known)
                    head += f", AP {ap:.3f}".replace(".", ",") + f", {int(rel[:5].sum())} dari 5 benar"
                st.markdown(head)
                cols = st.columns(5)
                for j, gi in enumerate(order):
                    g = train.iloc[gi]
                    mark = "" if known == "(tidak tahu)" else ("benar: " if g.motif == known else "salah: ")
                    cols[j].image(cv2.resize(core.read_rgb(g.path), (220, 220)),
                                  caption=f"{mark}{g.motif}, skor {scores[gi]:.3f}".replace(".", ","))
