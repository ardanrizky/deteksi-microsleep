# DontBlink — Deteksi Kantuk (Microsleep) Pengemudi

Proyek akhir mata kuliah **Praktikum Neuro Computing** - **Kelompok 7**.

## Jalankan di Google Colab

1. Salin checkout proyek ke `MyDrive/microsleep-detection` (atau sesuaikan `PROJECT` di notebook). Taruh dataset di `data/raw/kaggle/dataset_new/{train,test}/{Closed,Open,yawn,no_yawn}`. Data mentah tidak ikut Git.
2. Buka `notebooks/microsleep_colab.ipynb` di Colab. Jalankan sel berurutan. Pilih GPU untuk training jika tersedia. Tentukan `EYE_KIND` dan `MOUTH_KIND` setelah memastikan apakah citra merupakan wajah atau ROI yang sudah dipotong. Pipeline tidak memakai wajah penuh sebagai pengganti ROI ketika landmark gagal.
3. Mode `DEMO=True` menggunakan split asal, mengelompokkan nama file untuk train/val dan membersihkan tabrakan kelompok/hash dengan set tertahan. Ini **bukan** bukti split bebas kebocoran subjek. Aktifkan `RUN_HOLDOUT` hanya setelah pilihan model selesai.
4. Opsional: isi `VIDEO` untuk demo berbasis rekaman, atau pasangan `TUNING_VIDEO`/`TUNING_ANNOTATIONS` untuk tuning. Simpan artefak yang diperlukan dari path `RUN` ke Drive sebelum runtime berakhir. Jangan membagikan folder data atau rekaman tanpa persetujuan.

### Manifest evaluasi resmi

Set `DEMO=False` dan isi `data/interim/manifest.csv` dengan `path,task,label,kind,source,domain,group,role`:

- `path` relatif terhadap `data/raw/kaggle`; `task` adalah `eye` atau `mouth`.
- Label `0/1`: `open/closed` untuk mata, `no_yawn/yawn` untuk mulut. `kind`: `face` atau `roi`.
- `source` nama dataset, `domain` misalnya `rgb` atau `infrared`, `group` ID subjek anonim terverifikasi. Pakai ID sama untuk subjek yang sama. Jika asal identitas tidak dapat diverifikasi, jangan mengklaim hasilnya sebagai uji per subjek.
- `role`: `train` untuk pool internal yang akan dibagi, `test` untuk holdout internal opsional, `external` untuk holdout eksternal. Kelas yang tidak tersedia di suatu sumber tidak perlu dibuat-buat.

### Batas prototipe

Implementasi ini mencakup pipeline Colab dan pemrosesan video, belum kamera langsung, alarm kabin, buffer jaringan, API, atau dashboard admin. Penamaan folder dan lima sampel tidak memverifikasi lisensi, ID subjek, atau gaya crop. Pembersihan menggunakan kecocokan pHash identik; audit duplikat dekat dan verifikasi landmark/pose masih diperlukan. Hasil demo mengindikasikan kondisi visual, bukan diagnosis atau alat keselamatan. Uji hanya saat kendaraan diam atau di depan meja.

Sistem deteksi tanda-tanda kantuk (*microsleep*) pada pengemudi menggunakan pendekatan Computer Vision dan Deep Learning berbasis citra mata dan mulut.

---

## Tujuan Proyek
- Mendeteksi kondisi mata (terbuka / tertutup).
- Mendeteksi kondisi mulut (menguap / tidak menguap).
- Memberikan peringatan dini (*early warning*) jika pengemudi terindikasi mengantuk atau mengalami microsleep demi mencegah kecelakaan.

---

## Dataset
Dataset terbagi menjadi 4 kelas:
1. `Closed_Eyes` (Mata Tertutup)
2. `Open_Eyes` (Mata Terbuka)
3. `Yawn` (Menguap)
4. `No_yawn` (Tidak Menguap)

Struktur data:
```text
Dataset/
├── Train/
├── Val/
└── Test/
```
---

## Alur Kerja Sistem
1. **Pre-processing & Model Training:** Pelatihan model Neuro Computing (CNN) menggunakan dataset citra mata dan mulut.
2. **Evaluasi Model:** Pengujian performa model dengan metrik akurasi, loss, dan confusion matrix.
3. **Demo Colab:** Jalankan inferensi pada rekaman video serta tampilkan log event dan benchmark. Kamera langsung dan aplikasi web merupakan tahap lanjutan.

---

## Anggota Kelompok 7
- [@ardanrizky](https://github.com/ardanrizky)
- [@naufalhilmidh](https://github.com/naufalhilmidh)
- [@alkayyiss-ds](https://github.com/alkayyiss-ds)
- [@LeandroJovan](https://github.com/LeandroJovan)
