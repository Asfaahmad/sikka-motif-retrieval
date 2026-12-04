# Temu Kembali Citra Motif Tenun Ikat Sikka

Web demo Final Project mata kuliah Temu Kembali Citra, Program Studi Informatika,
Universitas Muhammadiyah Malang.

**Judul:** Evaluasi Pengaruh Gray-World pada Temu Kembali Citra Motif Tenun Sikka: Perbandingan Histogram HSV,
ResNet-18 Pralatih, dan ResNet-18 Fine-Tuned pada Variasi Pencahayaan

**Kelompok:** Ahmad Hamdan Hamidiy (202310370311194) · Asfa Ahmad (202310370311203)
**Dosen:** Dr. Ir. Agus Eko Minarno

## Fitur
- Kueri dari contoh pilihan, 86 foto uji (test) dataset, atau unggahan sendiri.
- Variasi pencahayaan kueri (gelap, terang, gamma 2,0, lampu kuning, lampu biru) dan tombol Gray-World,
  sehingga keempat skenario penelitian (S1–S4) bisa dicoba langsung.
- Perbandingan tiga model berdampingan dengan tanda ✓/✗, AP, P@k, waktu, dan penanda "kain sama":
  - **M1** Histogram HSV 16×4×4
  - **M2** ResNet-18 pralatih ImageNet (tanpa fine-tuning)
  - **M3** ResNet-18 fine-tuned (checkpoint epoch 14, `models/resnet18_motif_best.pt`)
- Tab hasil penelitian: mAP 3 model × 4 skenario, mAP per variasi cahaya, uji statistik, dan kesimpulan.

Galeri = 258 foto train, kueri = 86 foto test, sesuai `meta/split_manifest.csv`. Pipeline di `core.py` sama dengan
notebook penelitian; untuk foto uji, hasil M1 dan M3 identik dengan angka di laporan.

## Menjalankan secara lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Saat pertama dibuka, aplikasi mengunduh bobot ImageNet untuk M2 dan menghitung fitur galeri (±1 menit),
lalu menyimpannya di cache.

## Dataset
Folder `data/` berisi dataset **Motif-Sikka v3**:
I. D. Reja, "Motif-Sikka: A curated image dataset of traditional Sikka ikat weaving motifs for textile
pattern analysis," Mendeley Data, V3, 2025, doi: 10.17632/b2k52v9mkc.3. Lisensi **CC BY 4.0**.
