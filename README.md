# Temu Kembali Citra Motif Tenun Ikat Sikka

Final Project mata kuliah **Temu Kembali Citra**, Program Studi Informatika, Universitas Muhammadiyah Malang.

**Judul:** Evaluasi Pengaruh Gray-World pada Temu Kembali Citra Motif Tenun Sikka: Perbandingan Histogram HSV,
ResNet-18 Pralatih, dan ResNet-18 Fine-Tuned pada Variasi Pencahayaan

| | |
|---|---|
| Kelompok | Ahmad Hamdan Hamidiy (202310370311194), Asfa Ahmad (202310370311203) |
| Dosen | Dr. Ir. Agus Eko Minarno |
| Web demo | https://sikka-motif.streamlit.app/ |
| Mode video (tur otomatis ±85 detik) | https://sikka-motif.streamlit.app/?video=1 |

## Ringkasan penelitian

Satu foto kain dipakai sebagai kueri untuk mencari foto bermotif sama di antara 258 foto galeri. Tiga model
dibandingkan pada empat skenario pencahayaan:

- **M1** Histogram HSV 16×4×4 (fitur warna)
- **M2** ResNet-18 pralatih ImageNet, tanpa pelatihan ulang
- **M3** ResNet-18 yang di-fine-tune pada 24 motif Sikka (checkpoint epoch 14, `models/resnet18_motif_best.pt`)

| Skenario | Kueri | Gray-World |
|---|---|---|
| S1 | cahaya asli | tidak |
| S2 | lima variasi cahaya (gelap ×0,65, terang ×1,35, gamma 2,0, lampu kuning, lampu biru) | tidak |
| S3 | lima variasi cahaya | ya, pada kueri dan galeri |
| S4 | cahaya asli | ya, pada kueri dan galeri |

**Hasil (mAP, 86 kueri uji):**

| Model | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| M1 Histogram HSV | 0,1129 | 0,0846 | 0,1205 | 0,1465 |
| M2 ResNet-18 pralatih | 0,3493 | 0,3331 | 0,3338 | 0,3455 |
| M3 ResNet-18 fine-tuned | 0,9025 | 0,8812 | 0,8640 | 0,8752 |

Fine-tuning adalah faktor paling menentukan. Gray-World menaikkan mAP histogram warna (M1), tidak berpengaruh
bermakna pada M2, dan sedikit menurunkan M3. Uji statistik lengkap ada di `meta/hasil/paired.csv`.

## Fitur web

- **Pencarian interaktif:** pilih salah satu dari 86 foto uji, ubah cahayanya, nyalakan Gray-World, lalu lihat
  5 hasil teratas ketiga model beserta AP-nya. Pembanding geser memperlihatkan foto asli dan foto yang dilihat model.
- **Putar otomatis:** web berganti sendiri melewati 12 kondisi cahaya.
- **Apa yang dilihat model:** sebaran warna (hue) kueri dibandingkan dengan hasil #1 M1, dan peta perhatian
  Grad-CAM M3.
- **Peta 258 foto galeri (t-SNE):** animasi perpindahan dari cara M1 menata galeri ke cara M3.
- **Satu kueri di 12 kondisi:** AP ketiga model per kondisi cahaya, untuk satu kueri atau rata-rata 86 kueri.
- **Tebak motif:** pengguna menebak motif foto bercahaya acak, lalu dibandingkan dengan jawaban ketiga model.
- **Jalur antar motif:** rantai foto galeri paling mirip (menurut M3) yang menghubungkan dua motif.
- **Ketepatan dan motif yang tertukar:** kurva Precision@k (k = 1–10) per skenario, dan lima pasangan motif yang
  paling sering tertukar di lima hasil teratas tiap model (S1).
- **Coba foto sendiri (M1, di browser):** histogram HSV 16×4×4 dihitung di browser dengan rumus yang sama persis
  dengan OpenCV, lalu dicari 10 foto galeri termirip. Foto tidak dikirim ke server.
- **Coba foto sendiri (tiga model, di server):** bagian unggah di bawah halaman menjalankan M1, M2, dan M3.
- **Link yang bisa dibagikan:** tombol "Salin link" menyimpan foto kueri dan kondisi cahaya di URL
  (`?q=10&v=gamma_20&gw=1`).
- **Mode video** (`?video=1`): tur otomatis dengan keterangan dan kursor, untuk merekam video demo. Tekan
  Enter untuk mulai, R untuk mengulang.

Catatan: 258 foto galeri juga dipakai untuk melatih M3, sehingga pengelompokan M3 pada peta t-SNE sangat rapi.
Kemampuan M3 pada foto baru diukur dengan 86 kueri uji.

## Struktur repositori

```
app.py                  aplikasi Streamlit (memuat tampilan interaktif dan bagian unggah foto)
core.py                 pipeline penelitian: baca citra, variasi cahaya, Gray-World, fitur M1/M2/M3, AP
web/index.html          tampilan interaktif (HTML + JavaScript, tanpa library tambahan)
web/data/results.json   peringkat 86 kueri × 12 kondisi × 3 model (dari scripts/precompute.py)
web/data/extras.json    peta t-SNE, graf kemiripan, jalur antar motif (dari scripts/build_extras.py)
web/data/m1_gallery.json fitur M1 258 foto galeri untuk unggah foto di browser (dari scripts/build_m1_gallery.py)
web/img/                thumbnail galeri dan kueri, foto motif, overlay Grad-CAM
scripts/reproduce.py    reproduksi tabel mAP dan P@5, dibandingkan dengan angka laporan
scripts/precompute.py   menghitung web/data/results.json (dicek terhadap angka laporan)
scripts/build_extras.py menghitung peta t-SNE, Grad-CAM, dan jalur antar motif
scripts/build_images.py membuat gambar untuk tampilan web
scripts/build_m1_gallery.py menghitung web/data/m1_gallery.json (dicek terhadap peringkat M1 penelitian)
meta/split_manifest.csv pembagian data: 258 train (galeri), 88 validasi, 86 test (kueri)
meta/hasil/             hasil penelitian: ringkasan, per variasi, uji statistik, per kain, per motif
meta/gallery_M1_M3.npz  fitur galeri M1 dan M3 yang sudah dihitung
models/                 bobot M3 (ResNet-18 fine-tuned)
data/                   dataset Motif-Sikka v3 (432 foto)
.github/workflows/      GitHub Actions untuk menghitung ulang results.json
```

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py                 # web demo
python scripts/reproduce.py          # tabel mAP 3 model × 4 skenario, hasil di folder results/
```

`reproduce.py` mengunduh bobot ImageNet untuk M2 (butuh internet sekali), lalu menghitung ulang semua skenario
(±1 menit di CPU). Skrip menulis `results/ringkasan.md`, `results/tabel_mAP.csv`, dan
`results/ap_per_kueri.csv`, dan keluar dengan kode 1 bila ada nilai yang berbeda dari `meta/hasil/summary.csv`.

Untuk membangun ulang aset web: `scripts/precompute.py` (butuh bobot ImageNet), `scripts/build_extras.py`
(butuh `scikit-learn` dan `scipy`), dan `scripts/build_images.py`.

## Code Ocean

File `run` dipakai oleh tombol Reproducible Run di Code Ocean (menjalankan `scripts/reproduce.py` dan menulis
hasil ke `/results`). Isi `environment/postInstall` disalin ke pengaturan environment capsule: skrip ini memasang
library dengan versi dikunci dan mengunduh bobot ImageNet untuk M2.

## Dataset

Folder `data/` berisi dataset **Motif-Sikka v3**: I. D. Reja, "Motif-Sikka: A curated image dataset of
traditional Sikka ikat weaving motifs for textile pattern analysis," Mendeley Data, V3, 2025,
doi: [10.17632/b2k52v9mkc.3](https://doi.org/10.17632/b2k52v9mkc.3). Lisensi **CC BY 4.0**.
