"""Web demo Final Project Temu Kembali Citra — motif tenun ikat Sikka.

Tiga model (M1 Histogram HSV, M2 ResNet-18 pralatih, M3 ResNet-18 fine-tuned) dan
empat skenario (S1–S4: variasi pencahayaan × Gray-World), sama dengan penelitian.
Tampilan: satu halaman yang bisa direkam dari atas ke bawah.
"""
import base64
import time

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Temu Kembali Motif Sikka", page_icon="🧵", layout="wide")

# Warna diambil dari pewarna alami tenun Sikka: indigo tarum, merah mengkudu, cokelat soga.
INDIGO, MENGKUDU, SOGA, BENANG = "#1F2B47", "#8A2B23", "#A9772F", "#FAFAF8"
COLOR = {"M1": SOGA, "M2": "#5C6A84", "M3": MENGKUDU}
SHORT = {"M1": "Histogram HSV", "M2": "ResNet-18 pralatih", "M3": "ResNet-18 fine-tuned"}
VSHORT = {"asli": "Asli", "gelap_065": "Gelap", "terang_135": "Terang", "gamma_20": "Gamma 2,0",
          "lampu_kuning": "Lampu kuning", "lampu_biru": "Lampu biru"}
SHOWCASE = {
    "oko_kirek, malam di dalam ruangan":
        "oko_kirek/okokirek_indoor_night_041_png.rf.6ec05dc209c1cb0ceb7f4e34ec471e42.jpg",
    "tulada, kueri tersulit untuk M3":
        "tulada/tulada_outdoor_night_049_png.rf.834060750ee12fc3cf91c2c8f64f9c1a.jpg",
    "wenda_kapa_wuan, kain berwarna lain":
        "wenda_kapa_wuan/wendakapawuan_indoor_noon_100_png.rf.f023e60fcac6b11048c177afa2ad5bd8.jpg",
    "mawar, siang di luar ruangan":
        "mawar/mawar_outdoor_noon_072_png.rf.bd52d7fd9fdae6e6c0a236389d87b772.jpg",
    "merak, pagi di dalam ruangan":
        "merak/merak_indoor_morning_014_png.rf.e91a219be39969af4c010a0005d2b708.jpg",
}
OTHER_TEST, UPLOAD = "Pilih dari 86 foto uji…", "Unggah foto sendiri…"
K = 5

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-baseweb="select"] div, .stApp summary, .stApp .stMarkdown div, .stApp .stMarkdown span,
.stApp [data-testid="stCaptionContainer"], .stApp figcaption {{font-family:'Schibsted Grotesk', system-ui, sans-serif;}}
header[data-testid="stHeader"] {{display:none;}}
[data-testid="stMainBlockContainer"], .block-container {{padding-top:0; padding-bottom:3rem; max-width:1240px;}}

.hero {{background:{INDIGO}; color:#EDEBE6; margin:-1rem -100vw 0; padding:2.6rem 100vw 2.1rem; position:relative;}}
.hero h1 {{color:#fff; font-size:2.55rem; line-height:1.08; font-weight:800; letter-spacing:-.02em;
          margin:0 0 .7rem; max-width:17ch; padding:0;}}
.hero p {{color:#C9CEDA; font-size:1.06rem; line-height:1.5; max-width:60ch; margin:0;}}
.hero .who {{color:#8E97AD; font-size:.86rem; margin-top:1.1rem;}}
.ikat {{height:14px; margin:0 -100vw 1.6rem; background-color:{INDIGO};
       background-image:
         linear-gradient(135deg, {MENGKUDU} 25%, transparent 25%),
         linear-gradient(225deg, {MENGKUDU} 25%, transparent 25%),
         linear-gradient(315deg, {SOGA} 25%, transparent 25%),
         linear-gradient(45deg, {SOGA} 25%, transparent 25%);
       background-size:28px 28px; background-position:-14px 0, -14px 0, 0 0, 0 0;}}

h2.sec {{font-size:1.5rem; font-weight:800; letter-spacing:-.01em; margin:2.4rem 0 .3rem; padding:0; color:{INDIGO};}}
p.lead {{font-size:1.02rem; color:#3A4152; max-width:68ch; margin:0 0 1rem;}}

.qfig {{margin:0;}}
.qfig img {{width:100%; aspect-ratio:1; object-fit:cover; display:block; border-radius:3px;}}
.qfig .pal {{display:flex; height:12px; margin-top:6px; border-radius:2px; overflow:hidden;}}
.qfig figcaption {{font-size:.84rem; color:#4A5163; margin-top:.4rem; line-height:1.35;}}

.scen {{display:grid; grid-template-columns:auto 1fr 1fr; gap:4px; font-size:.84rem; margin:.2rem 0 1rem;}}
.scen .h {{color:#5B6274; padding:.25rem .3rem; align-self:end;}}
.scen .c {{border:1px solid #D9D6CF; border-radius:3px; padding:.55rem .5rem; color:#7A8090; background:#fff;}}
.scen .c b {{display:block; font-size:1.05rem; color:#9AA0AD;}}
.scen .c.on {{background:{INDIGO}; border-color:{INDIGO}; color:#D5DAE6;}}
.scen .c.on b {{color:#fff;}}
.qinfo {{font-size:.9rem; color:#3A4152; line-height:1.5;}}
.qinfo b {{color:{INDIGO};}}

.lane {{border-top:3px solid var(--mc); padding:.75rem 0 1.1rem; margin-top:.4rem;}}
.lane header {{display:flex; align-items:baseline; gap:1.1rem; flex-wrap:wrap; margin-bottom:.6rem;}}
.lane .nm {{font-weight:700; font-size:1.08rem; color:var(--mc);}}
.lane .nm span {{color:#1C2233; font-weight:600;}}
.lane .ap {{font-size:1.6rem; font-weight:800; color:#1C2233; font-variant-numeric:tabular-nums; margin-left:auto;}}
.lane .ap small {{font-size:.8rem; font-weight:500; color:#6A7080; margin-left:.3rem;}}
.lane .pk {{font-size:.9rem; color:#4A5163;}}
.hits {{display:grid; grid-template-columns:repeat({K}, 1fr); gap:10px;}}
.hit {{margin:0;}}
.hit img {{width:100%; aspect-ratio:1; object-fit:cover; display:block; border-radius:3px;
          outline:3px solid transparent; outline-offset:-3px;}}
.hit.yes img {{outline-color:#2F7A4D;}}
.hit.no img {{opacity:.38; filter:grayscale(.6);}}
.hit figcaption {{font-size:.8rem; line-height:1.3; margin-top:.35rem; color:#3A4152;}}
.hit.no figcaption {{color:#9097A5;}}
.hit figcaption em {{font-style:normal; color:#6A7080; font-variant-numeric:tabular-nums;}}
.hit .same {{color:{INDIGO}; font-weight:600;}}

.finding {{border-left:3px solid var(--mc); padding:.1rem 0 .1rem .9rem; font-size:.95rem; color:#2E3445; line-height:1.5;}}
.finding b {{color:var(--mc);}}
[data-testid="stExpander"] {{margin-top:1.6rem;}}
.foot {{border-top:1px solid #DDD9D1; margin-top:2.6rem; padding-top:1.1rem; font-size:.86rem; color:#5B6274; line-height:1.6;}}
@media (max-width: 760px) {{
  .hero h1 {{font-size:1.9rem;}}
  .hits {{grid-template-columns:repeat(3, 1fr);}}
}}
</style>
""", unsafe_allow_html=True)


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def to_jpg(rgb, size=300):
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def b64(jpg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode()


def palette(rgb, n=5):
    """Warna dominan (k-means) untuk strip palet di bawah foto kueri."""
    px = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    _, lab, cen = cv2.kmeans(px, n, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                             3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.ravel(), minlength=n)
    order = np.argsort(-cnt)
    return [("#%02x%02x%02x" % tuple(int(v) for v in cen[i]), cnt[i] / cnt.sum()) for i in order]


def qfig(rgb, caption):
    pal = "".join(f'<span style="background:{c};flex:{f:.3f}"></span>' for c, f in palette(rgb))
    return (f'<figure class="qfig"><img src="{b64(to_jpg(rgb, 420))}" alt="{caption}">'
            f'<div class="pal">{pal}</div><figcaption>{caption}</figcaption></figure>')


@st.cache_resource(show_spinner="Menyiapkan tiga model dan fitur 258 foto galeri (sekali saja, ±1 menit) ...")
def load_engine():
    manifest = core.load_manifest()
    train = manifest[manifest.subset == "train"].reset_index(drop=True)
    test = manifest[manifest.subset == "test"].reset_index(drop=True)
    trunks, ckpt_info = core.load_models(pretrained_weights=True)
    gallery_rgb = [core.read_rgb(p) for p in train.path]
    thumbs = [b64(to_jpg(x, 240)) for x in gallery_rgb]
    pre = np.load(core.ROOT / "meta" / "gallery_M1_M3.npz")
    assert list(pre["paths"]) == list(train.relative_path), "Urutan galeri tidak cocok dengan fitur tersimpan"
    gal = {}
    for gw in (False, True):
        gal[gw] = {"M1": pre[f"M1_{int(gw)}"], "M3": pre[f"M3_{int(gw)}"]}
        gal[gw]["M2"] = core.features("M2", [core.prepare(x, "asli", gw) for x in gallery_rgb], trunks)
    return {"train": train, "test": test, "trunks": trunks, "ckpt": ckpt_info, "thumbs": thumbs, "gal": gal}


@st.cache_data
def load_results():
    d = core.ROOT / "meta" / "hasil"
    return {n: pd.read_csv(d / f"{n}.csv") for n in ("summary", "variant", "paired", "model", "kain", "motif")}


# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <h1>Mencari motif tenun ikat Sikka dari satu foto</h1>
  <p>Tiga model mencari motif yang sama di antara 258 foto kain, lalu diuji saat cahaya foto berubah,
  dengan dan tanpa koreksi warna Gray-World.</p>
  <div class="who">Final Project Temu Kembali Citra, Informatika UMM. Ahmad Hamdan Hamidiy dan Asfa Ahmad.</div>
</div>
<div class="ikat"></div>
""", unsafe_allow_html=True)

eng = load_engine()
train, test = eng["train"], eng["test"]
gallery_kain = set(train.id_kain)

# ------------------------------------------------------------------ kontrol
c_q, c_v, c_g = st.columns([2.1, 3.6, 1.2], vertical_alignment="bottom")
with c_q:
    pick = st.selectbox("Foto kueri", list(SHOWCASE) + [OTHER_TEST, UPLOAD])
with c_v:
    variant = st.segmented_control("Cahaya foto kueri", list(VSHORT), format_func=VSHORT.get,
                                   default="asli", key="variant") or "asli"
with c_g:
    gw_on = st.toggle("Gray-World", value=False, help="Koreksi warna Gray-World pada kueri dan galeri")

query_rgb, query_motif, query_kain, row = None, None, None, None
if pick in SHOWCASE:
    row = test[test.relative_path == SHOWCASE[pick]].iloc[0]
elif pick == OTHER_TEST:
    a, b = st.columns([1, 2])
    motif = a.selectbox("Motif", sorted(test.motif.unique()))
    rows = test[test.motif == motif].reset_index(drop=True)
    labels = [f"{core.CONDITIONS[r.condition]}, kain {r.id_kain.split('_')[-1]}"
              f"{'' if r.id_kain in gallery_kain else ' (kain baru)'}" for _, r in rows.iterrows()]
    row = rows.iloc[b.selectbox("Foto", range(len(rows)), format_func=lambda i: labels[i])]
else:
    a, b = st.columns([2, 1])
    up = a.file_uploader("Foto kain (JPG atau PNG)", type=["jpg", "jpeg", "png"])
    known = b.selectbox("Motif sebenarnya, jika tahu", ["(tidak tahu)"] + sorted(train.motif.unique()))
    if up is not None:
        try:
            query_rgb = core.decode_upload(up.getvalue())
        except ValueError as e:
            st.error(str(e))
        query_motif = None if known == "(tidak tahu)" else known

if row is not None:
    query_rgb = core.read_rgb(row.path)
    query_motif, query_kain = row.motif, row.id_kain

# ------------------------------------------------------------------ kueri
if query_rgb is None:
    st.info("Unggah satu foto kain untuk mulai mencari.")
else:
    scen = core.scenario_of(variant, gw_on)
    processed = core.prepare(query_rgb, variant, gw_on)
    f1, f2, f3 = st.columns([0.8, 0.8, 1.5], gap="medium")
    f1.markdown(qfig(query_rgb, "Foto kueri asli"), unsafe_allow_html=True)
    f2.markdown(qfig(processed, f"Yang dilihat model: {VSHORT[variant].lower()}"
                                f"{', lalu Gray-World' if gw_on else ''}"), unsafe_allow_html=True)
    cell = lambda s, t: f'<div class="c{" on" if s == scen else ""}"><b>{s}</b>{t}</div>'
    if row is not None:
        status = "kain ini juga ada di galeri" if row.id_kain in gallery_kain else "kain baru, tidak ada di galeri"
        info = f"Motif <b>{row.motif}</b>, foto {core.CONDITIONS[row.condition]}, {status}."
    else:
        info = f"Foto unggahan{f', motif <b>{query_motif}</b>' if query_motif else ''}."
    f3.markdown(f"""
<div class="scen">
  <div></div><div class="h">Tanpa Gray-World</div><div class="h">Dengan Gray-World</div>
  <div class="h">Cahaya asli</div>{cell("S1", "kondisi awal")}{cell("S4", "koreksi saja")}
  <div class="h">Cahaya diubah</div>{cell("S2", "cahaya berubah")}{cell("S3", "cahaya + koreksi")}
</div>
<div class="qinfo">{info}<br>Strip warna di bawah foto adalah lima warna dominannya. Histogram HSV (M1)
hanya melihat warna, jadi ikut berubah saat strip ini berubah.</div>
""", unsafe_allow_html=True)

    # -------------------------------------------------------------- tiga jalur model
    for m in ("M1", "M2", "M3"):
        t0 = time.perf_counter()
        q = core.features(m, [processed], eng["trunks"])[0]
        scores = eng["gal"][gw_on][m] @ q
        ms = (time.perf_counter() - t0) * 1000
        ap, order, rel = core.average_precision(scores, train.motif.values, query_motif or "__none__")
        figs = []
        for gi in order[:K]:
            g = train.iloc[gi]
            cls = "" if not query_motif else ("yes" if g.motif == query_motif else "no")
            same = ' <span class="same">kain yang sama</span>' if query_kain and g.id_kain == query_kain else ""
            figs.append(f'<figure class="hit {cls}"><img src="{eng["thumbs"][gi]}" alt="{g.motif}">'
                        f'<figcaption>{g.motif}{same}<br><em>skor {fmt(scores[gi])}</em></figcaption></figure>')
        if query_motif:
            n_ok = int(rel[:K].sum())
            right = f'<div class="pk">{n_ok} dari {K} teratas benar, {ms:.0f} ms</div>' \
                    f'<div class="ap">{fmt(ap)}<small>AP</small></div>'
        else:
            right = f'<div class="pk">{ms:.0f} ms, motif kueri tidak diketahui</div>'
        st.markdown(f"""
<section class="lane" style="--mc:{COLOR[m]}">
  <header><div class="nm">{m} <span>{SHORT[m]}</span></div>{right}</header>
  <div class="hits">{''.join(figs)}</div>
</section>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ hasil penelitian
R = load_results()
s = R["summary"].copy()
st.markdown('<h2 class="sec">Hasil pada seluruh 86 foto uji</h2>'
            '<p class="lead">Fine-tuning menaikkan mAP dari 0,35 menjadi 0,90. Gray-World hanya menolong '
            'histogram warna; pada model fine-tuned, koreksi ini justru sedikit menurunkan hasil.</p>',
            unsafe_allow_html=True)

s["Model"] = s.model.map(lambda x: f"{x} {SHORT[x]}")
s["label"] = s.mAP.map(lambda x: fmt(x, 2))
base = alt.Chart(s).encode(
    x=alt.X("scenario:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor="#3A4152",
                                                    domain=False, ticks=False, labelPadding=8)),
    y=alt.Y("mAP:Q", scale=alt.Scale(domain=[0, 1]), title="mAP",
            axis=alt.Axis(values=[0, .25, .5, .75, 1], format=".2f", labelColor="#6A7080", titleColor="#6A7080",
                          domain=False, ticks=False, gridColor="#E6E3DC")),
    color=alt.Color("Model:N", scale=alt.Scale(domain=[f"{m} {SHORT[m]}" for m in COLOR],
                                               range=list(COLOR.values())),
                    legend=alt.Legend(orient="top", title=None, labelFontSize=13, symbolType="circle")),
    tooltip=["Model", "scenario", alt.Tooltip("mAP:Q", format=".3f"), alt.Tooltip("P_at_5:Q", format=".3f")])
chart = (base.mark_line(strokeWidth=2.5) + base.mark_circle(size=110, opacity=1)
         + base.mark_text(dy=-14, fontSize=12, fontWeight=600).encode(text="label:N")) \
    .properties(height=320).configure_view(stroke=None) \
    .configure(font="Schibsted Grotesk, Helvetica, Arial, sans-serif")
st.altair_chart(chart, width="stretch")
st.caption("S1: cahaya asli. S2: cahaya diubah. S3: cahaya diubah lalu Gray-World. S4: cahaya asli lalu Gray-World. "
           "Nilai S2 dan S3 adalah rata-rata lima variasi cahaya.")

g1, g2, g3 = st.columns(3, gap="large")
g1.markdown(f'<div class="finding" style="--mc:{COLOR["M3"]}"><b>Fine-tuning paling menentukan.</b> '
            'M3 unggul di semua skenario dan hanya turun sekitar 0,02 saat cahaya berubah.</div>',
            unsafe_allow_html=True)
g2.markdown(f'<div class="finding" style="--mc:{COLOR["M1"]}"><b>Gray-World menolong M1.</b> '
            'mAP histogram HSV naik 0,03 sampai 0,04 karena warna dinetralkan.</div>', unsafe_allow_html=True)
g3.markdown(f'<div class="finding" style="--mc:{COLOR["M2"]}"><b>Tidak perlu untuk model dalam.</b> '
            'Efeknya tidak bermakna pada M2 dan menurunkan M3, karena kain Sikka didominasi warna merah.</div>',
            unsafe_allow_html=True)

with st.expander("Angka lengkap dan uji statistik"):
    piv = s.pivot(index="Model", columns="scenario", values="mAP").round(3)
    st.markdown("**mAP tiga model pada empat skenario** (86 kueri, 258 galeri)")
    st.dataframe(piv, width="stretch")
    st.markdown("**mAP per variasi cahaya, tanpa (S2) dan dengan Gray-World (S3)**")
    v = R["variant"][R["variant"].scenario.isin(["S2", "S3"])].copy()
    v["varian"] = v.variant.map(VSHORT)
    st.altair_chart(alt.Chart(v).mark_line(point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("varian:N", title=None, sort=[VSHORT[x] for x in VSHORT if x != "asli"],
                axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("mAP:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("scenario:N", title="Skenario", scale=alt.Scale(range=["#9AA0AD", MENGKUDU])),
        column=alt.Column("model:N", title=None),
        tooltip=["model", "scenario", "varian", alt.Tooltip("mAP:Q", format=".3f")]
    ).properties(width=200, height=200).resolve_scale(y="independent"))
    st.markdown("**Uji statistik antarskenario** (ΔmAP per motif, Wilcoxon + koreksi Holm)")
    p = R["paired"][["model", "comparison", "meaning", "delta_mAP", "CI95_low_motif", "CI95_high_motif",
                     "p_holm", "bermakna"]].copy()
    p["CI 95%"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(p.CI95_low_motif, p.CI95_high_motif)]
    p["delta_mAP"] = p.delta_mAP.round(3)
    p["p_holm"] = p.p_holm.map(lambda x: "<0,001" if x < 0.001 else f"{x:.3f}")
    p["bermakna"] = p.bermakna.map({True: "ya", False: "tidak"})
    st.dataframe(p[["model", "comparison", "meaning", "delta_mAP", "CI 95%", "p_holm", "bermakna"]]
                 .rename(columns={"comparison": "kontras", "meaning": "arti", "delta_mAP": "ΔmAP"}),
                 hide_index=True, width="stretch")
    st.markdown("**mAP berdasarkan status kain kueri (S1)**")
    st.dataframe(R["kain"][R["kain"].scenario == "S1"][["model", "kelompok", "n_kueri", "mAP", "CI95_low",
                                                        "CI95_high"]].round(3), hide_index=True, width="stretch")

# ------------------------------------------------------------------ tentang
st.markdown(f"""
<div class="foot">
<b>Dataset.</b> I. D. Reja, <i>Motif-Sikka: A Curated Image Dataset of Traditional Sikka Ikat Weaving Motifs for
Textile Pattern Analysis</i>, Mendeley Data V3, 2025, doi:10.17632/b2k52v9mkc.3 (CC BY 4.0). 432 foto, 24 motif:
258 galeri, 88 validasi, 86 kueri uji.<br>
<b>Model.</b> M1 histogram HSV 16×4×4. M2 ResNet-18 bobot ImageNet. M3 ResNet-18 fine-tuned pada 24 motif,
checkpoint epoch {eng['ckpt'].get('epoch')} (mAP validasi {fmt(eng['ckpt'].get('val_mAP', 0))}).
Semua fitur dinormalisasi L2 dan diurutkan dengan cosine similarity; pipeline sama dengan penelitian.<br>
<b>Tim.</b> Ahmad Hamdan Hamidiy (202310370311194) dan Asfa Ahmad (202310370311203).
Dosen: Dr. Ir. Agus Eko Minarno. Program Studi Informatika, Universitas Muhammadiyah Malang.
</div>
""", unsafe_allow_html=True)
