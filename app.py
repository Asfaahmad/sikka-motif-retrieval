"""Web demo Final Project Temu Kembali Citra — motif tenun ikat Sikka.

Tiga model (M1 Histogram HSV, M2 ResNet-18 pralatih, M3 ResNet-18 fine-tuned) dan
empat skenario (S1–S4: variasi pencahayaan × Gray-World), sama dengan penelitian.
"""
import time

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Temu Kembali Motif Sikka", page_icon="🧵", layout="wide")

COLOR = {"M1": "#B8822E", "M2": "#2F3B52", "M3": "#8B2F27"}
SHOWCASE = {
    "oko_kirek — contoh di artikel (M1 gagal, M3 sempurna)":
        "oko_kirek/okokirek_indoor_night_041_png.rf.6ec05dc209c1cb0ceb7f4e34ec471e42.jpg",
    "tulada — kueri tersulit M3 (tertukar dengan sese_weor)":
        "tulada/tulada_outdoor_night_049_png.rf.834060750ee12fc3cf91c2c8f64f9c1a.jpg",
    "wenda_kapa_wuan — kain berwarna berbeda tetap ditemukan":
        "wenda_kapa_wuan/wendakapawuan_indoor_noon_100_png.rf.f023e60fcac6b11048c177afa2ad5bd8.jpg",
    "mawar — luar ruangan, siang":
        "mawar/mawar_outdoor_noon_072_png.rf.bd52d7fd9fdae6e6c0a236389d87b772.jpg",
    "merak — dalam ruangan, pagi":
        "merak/merak_indoor_morning_014_png.rf.e91a219be39969af4c010a0005d2b708.jpg",
}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
.badge {display:inline-block; padding:.25rem .7rem; border-radius:999px; font-weight:600; font-size:.9rem;
        background:#f3eee3; border:1px solid #d9cdb4; color:#5a4321;}
.mhead {font-weight:700; font-size:1.02rem; margin:.2rem 0 0 0;}
.msub {color:#666; font-size:.85rem; margin-bottom:.35rem;}
.ok {color:#1a7f37; font-weight:700;}
.no {color:#cf222e; font-weight:700;}
.cap {font-size:.78rem; line-height:1.25; margin-top:-.35rem;}
.stat {font-size:.85rem; color:#333;}
</style>
""", unsafe_allow_html=True)


def to_jpg(rgb, size=300):
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@st.cache_resource(show_spinner="Menyiapkan tiga model dan fitur 258 foto galeri (sekali saja, ±1 menit) ...")
def load_engine():
    manifest = core.load_manifest()
    train = manifest[manifest.subset == "train"].reset_index(drop=True)
    test = manifest[manifest.subset == "test"].reset_index(drop=True)
    trunks, ckpt_info = core.load_models(pretrained_weights=True)
    gallery_rgb = [core.read_rgb(p) for p in train.path]
    thumbs = [to_jpg(x, 220) for x in gallery_rgb]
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


eng = load_engine()
train, test = eng["train"], eng["test"]
gallery_kain = set(train.id_kain)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Kueri")
    source = st.radio("Sumber foto kueri", ["Contoh pilihan", "Foto uji dataset (86 foto)", "Unggah foto sendiri"])
    query_rgb, query_motif, query_kain, query_note = None, None, None, ""
    if source == "Contoh pilihan":
        pick = st.selectbox("Pilih contoh", list(SHOWCASE))
        row = test[test.relative_path == SHOWCASE[pick]].iloc[0]
    elif source == "Foto uji dataset (86 foto)":
        motif = st.selectbox("Motif", sorted(test.motif.unique()))
        rows = test[test.motif == motif].reset_index(drop=True)
        labels = [f"{i + 1}. {core.CONDITIONS[r.condition]} · kain {r.id_kain.split('_')[-1]}"
                  f"{'' if r.id_kain in gallery_kain else ' · kain baru'}" for i, r in rows.iterrows()]
        row = rows.iloc[st.selectbox("Foto", range(len(rows)), format_func=lambda i: labels[i])]
    else:
        row = None
        up = st.file_uploader("Foto kain (JPG/PNG)", type=["jpg", "jpeg", "png"])
        known = st.selectbox("Motif sebenarnya (opsional, untuk menilai ✓/✗)",
                             ["(tidak tahu)"] + sorted(train.motif.unique()))
        if up is not None:
            try:
                query_rgb = core.decode_upload(up.getvalue())
            except ValueError as e:
                st.error(str(e))
            query_motif = None if known == "(tidak tahu)" else known
            query_note = "foto unggahan (diseragamkan ke 512×512)"
    if row is not None:
        query_rgb = core.read_rgb(row.path)
        query_motif, query_kain = row.motif, row.id_kain
        query_note = (f"{row.motif} · {core.CONDITIONS[row.condition]} · id kain {row.id_kain} · "
                      f"{'kain ini juga ada di galeri' if row.id_kain in gallery_kain else 'kain baru (tidak ada di galeri)'}")

    st.header("Kondisi cahaya")
    variant = st.radio("Variasi pencahayaan kueri", list(core.VARIANTS), format_func=core.VARIANTS.get)
    gw_on = st.toggle("Koreksi Gray-World (kueri + galeri)", value=False)
    k = st.slider("Jumlah hasil (top-k)", 5, 10, 5)
    st.caption(f"Galeri: 258 foto train · Model M3: checkpoint epoch {eng['ckpt'].get('epoch')}, "
               f"mAP validasi {eng['ckpt'].get('val_mAP', 0):.3f}")

# ------------------------------------------------------------------ header
st.title("Temu Kembali Citra Motif Tenun Ikat Sikka")
st.markdown("Pengaruh **Gray-World** pada temu kembali citra motif Sikka dengan **Histogram HSV**, "
            "**ResNet-18 pralatih**, dan **ResNet-18 fine-tuned** pada variasi pencahayaan.")

tab_demo, tab_hasil, tab_tentang = st.tabs(["🔎 Demo pencarian", "📊 Hasil penelitian", "ℹ️ Tentang"])

with tab_demo:
    if query_rgb is None:
        st.info("Unggah foto kain di panel kiri, atau pilih contoh/foto uji dataset.")
    else:
        scen = core.scenario_of(variant, gw_on)
        st.markdown(f'<span class="badge">{core.SCENARIO_TEXT[scen]}</span>', unsafe_allow_html=True)
        processed = core.prepare(query_rgb, variant, gw_on)
        c1, c2, c3 = st.columns([1, 1, 2.2])
        c1.image(to_jpg(query_rgb), caption="Foto kueri asli", use_container_width=True)
        c2.image(to_jpg(processed), caption=f"Masuk ke model: {core.VARIANTS[variant]}"
                 f"{' + Gray-World' if gw_on else ''}, tepi dipotong 4%", use_container_width=True)
        with c3:
            st.markdown(f"**Kueri:** {query_note}")
            st.markdown(
                "- **AP** dihitung dari seluruh peringkat 258 foto galeri (relevan = motif sama).\n"
                "- **Kain sama** = foto lain dari kain fisik yang sama dengan kueri.\n"
                "- Ubah variasi cahaya dan Gray-World untuk melihat skenario S1–S4.")
        st.divider()
        for m in ("M1", "M2", "M3"):
            t0 = time.perf_counter()
            q = core.features(m, [processed], eng["trunks"])[0]
            scores = eng["gal"][gw_on][m] @ q
            ms = (time.perf_counter() - t0) * 1000
            ap, order, rel = core.average_precision(scores, train.motif.values, query_motif or "__none__")
            top = order[:k]
            head = f'<div class="mhead" style="color:{COLOR[m]}">{m} — {core.MODELS[m]}</div>'
            if query_motif:
                pk = rel[:k].mean()
                stat = f"AP = <b>{ap:.3f}</b> · P@{k} = <b>{pk:.2f}</b> · waktu {ms:.0f} ms"
            else:
                stat = f"waktu {ms:.0f} ms (motif kueri tidak diketahui, AP tidak dihitung)"
            st.markdown(head + f'<div class="msub">{stat}</div>', unsafe_allow_html=True)
            cols = st.columns(k)
            for j, gi in enumerate(top):
                g = train.iloc[gi]
                cols[j].image(eng["thumbs"][gi], use_container_width=True)
                mark = ""
                if query_motif:
                    mark = '<span class="ok">✓</span> ' if g.motif == query_motif else '<span class="no">✗</span> '
                same = " · <b>kain sama</b>" if query_kain and g.id_kain == query_kain else ""
                cols[j].markdown(f'<div class="cap">#{j + 1} {mark}{g.motif}<br>skor {scores[gi]:.3f}{same}</div>',
                                 unsafe_allow_html=True)

with tab_hasil:
    R = load_results()
    s = R["summary"].copy()
    s["Model"] = s.model.map(lambda x: f"{x} {core.MODELS[x]}")
    st.subheader("mAP tiga model pada empat skenario (86 kueri uji → 258 galeri)")
    piv = s.pivot(index="Model", columns="scenario", values="mAP").round(3)
    st.dataframe(piv, use_container_width=True)
    st.caption(" · ".join(core.SCENARIO_TEXT.values()))
    chart = alt.Chart(s).mark_bar().encode(
        x=alt.X("scenario:N", title="Skenario"), xOffset="model:N",
        y=alt.Y("mAP:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values())), title="Model"),
        tooltip=["Model", "scenario", alt.Tooltip("mAP:Q", format=".3f"), alt.Tooltip("P_at_5:Q", format=".3f"),
                 alt.Tooltip("Recall_at_5:Q", format=".3f")]).properties(height=300)
    st.altair_chart(chart, use_container_width=True)

    st.subheader("mAP per variasi cahaya: tanpa (S2) dan dengan Gray-World (S3)")
    v = R["variant"][R["variant"].scenario.isin(["S2", "S3"])].copy()
    v["varian"] = v.variant.map(core.VARIANTS).str.replace(r" \(.*\)", "", regex=True)
    st.altair_chart(alt.Chart(v).mark_line(point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("varian:N", title=None, sort=[core.VARIANTS[x].split(" (")[0] for x in core.VARIANTS if x != "asli"],
                axis=alt.Axis(labelAngle=-40, labelOverlap=False)),
        y=alt.Y("mAP:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("scenario:N", title="Skenario", scale=alt.Scale(range=["#9aa0a6", "#8B2F27"])),
        column=alt.Column("model:N", title=None),
        tooltip=["model", "scenario", "varian", alt.Tooltip("mAP:Q", format=".3f")]
    ).properties(width=190, height=220).resolve_scale(y="independent"))
    st.caption("Garis abu-abu = S2 (tanpa Gray-World), merah = S3 (dengan Gray-World). Skala sumbu-y tiap model berbeda.")

    st.subheader("Uji statistik antarskenario (ΔmAP per motif, Wilcoxon + koreksi Holm)")
    p = R["paired"][["model", "comparison", "meaning", "delta_mAP", "CI95_low_motif", "CI95_high_motif",
                     "p_holm", "bermakna"]].copy()
    p["CI 95%"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(p.CI95_low_motif, p.CI95_high_motif)]
    p["delta_mAP"] = p.delta_mAP.round(3)
    p["p_holm"] = p.p_holm.map(lambda x: "<0,001" if x < 0.001 else f"{x:.3f}")
    p["bermakna"] = p.bermakna.map({True: "ya", False: "tidak"})
    st.dataframe(p[["model", "comparison", "meaning", "delta_mAP", "CI 95%", "p_holm", "bermakna"]]
                 .rename(columns={"comparison": "kontras", "meaning": "arti", "delta_mAP": "ΔmAP"}),
                 hide_index=True, use_container_width=True)

    st.subheader("Kesimpulan utama")
    st.markdown(
        "1. **M3 (ResNet-18 fine-tuned) terbaik** di semua skenario: mAP 0,903 dan P@5 0,916 pada citra asli, "
        "jauh di atas M2 (0,349) dan M1 (0,113). Fine-tuning menambah +0,553 mAP (p Holm < 0,001).\n"
        "2. **Perubahan cahaya menurunkan mAP semua model** (S2 − S1: −0,028 M1, −0,016 M2, −0,021 M3); "
        "gamma 2,0 paling sulit.\n"
        "3. **Efek Gray-World bergantung pada jenis fitur**: membantu M1 (+0,034 s.d. +0,036), tidak bermakna "
        "untuk M2, dan **menurunkan** M3 (−0,017 s.d. −0,027). Foto kain Sikka didominasi warna merah sehingga "
        "asumsi gray-world tidak terpenuhi.\n"
        "4. Untuk kueri dari **kain baru** (tidak ada di galeri), M3 tetap mencapai mAP 0,772.")
    kk = R["kain"][R["kain"].scenario == "S1"][["model", "kelompok", "n_kueri", "mAP", "CI95_low", "CI95_high"]].round(3)
    with st.expander("mAP berdasarkan status kain kueri (S1)"):
        st.dataframe(kk, hide_index=True, use_container_width=True)
    with st.expander("AP rata-rata per motif (S1)"):
        st.dataframe(R["motif"].sort_values("M3", ascending=False).round(3), hide_index=True,
                     use_container_width=True)

with tab_tentang:
    st.markdown("""
**Final Project Temu Kembali Citra** — Program Studi Informatika, Universitas Muhammadiyah Malang

**Kelompok:** Ahmad Hamdan Hamidiy (202310370311194) · Asfa Ahmad (202310370311203)
**Dosen:** Dr. Ir. Agus Eko Minarno

**Dataset:** I. D. Reja, *Motif-Sikka: A Curated Image Dataset of Traditional Sikka Ikat Weaving Motifs for Textile
Pattern Analysis*, Mendeley Data, V3, 2025, doi: 10.17632/b2k52v9mkc.3 (lisensi CC BY 4.0). 432 foto, 24 motif,
512×512 piksel. Pembagian data: 258 train (galeri), 88 validasi, 86 test (kueri).

**Model**
- **M1** — Histogram HSV 3-D 16×4×4 (256 dimensi).
- **M2** — ResNet-18 bobot ImageNet tanpa fine-tuning (embedding 512 dimensi).
- **M3** — ResNet-18 fine-tuned pada 24 motif (conv1–layer2 dibekukan, AdamW, label smoothing 0,05),
  checkpoint epoch 14 (mAP validasi 0,795).

**Skenario**
- **S1** citra asli · **S2** lima variasi cahaya sintetis (gelap, terang, gamma, lampu kuning, lampu biru)
- **S3** variasi cahaya + Gray-World · **S4** citra asli + Gray-World

Semua fitur dinormalisasi L2 dan diurutkan dengan *cosine similarity*. Pipeline di web ini sama dengan notebook
penelitian, sehingga hasil untuk foto uji dataset sama dengan angka di laporan dan artikel.
""")
