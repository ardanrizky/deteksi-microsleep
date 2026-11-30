# Instruksi Agent — Microsleep Detection

## Acuan dan batas pekerjaan

- Baca `modelling-guide.md` sebelum mengubah kode atau menjalankan eksperimen. Ikuti urutan gate, kontrak artefak, dan aturan konflik dengan `microsleep-detection.md` yang dijelaskan di sana. Baca juga `reports/decisions.md` dan `reports/modelling_report.md`.
- Lanjutkan modelling di environment lokal Windows/Python 3.12. Gunakan `requirements.txt` sebagai lock versi; verifikasi instalasi dan catat environment aktual. Notebook Colab lama adalah prototipe, bukan jalur resmi modelling.
- Hanya gunakan `yawn_eye_dataset_new` di `data/raw/kaggle/dataset_new/`. Tidak ada uji eksternal lintas dataset. Split memakai pseudo-grup; jangan klaim data independen per orang atau sesi. Lisensi belum diverifikasi dan tidak menjadi syarat G1 pada sesi lokal; ini bukan izin untuk mendistribusikan data.
- Fokus pada modelling. Jangan memperluas pekerjaan ke aplikasi real-time, server, atau dashboard kecuali diminta. Jangan commit data mentah, gambar review, cache crop, rekaman, atau rahasia.

## Status handoff

### Update aplikasi kamera (2026-12-01)

- Atas permintaan pengguna, pekerjaan diperluas sementara dari modelling ke prototipe browser kamera.
- `camera/app.js` memulai kamera lebih dulu dengan `getUserMedia` (640×480), memasang stream ke video, lalu memuat MediaPipe secara dinamis. Jika CDN/model landmark gagal, preview kamera tetap berjalan dan UI memberi pesan bahwa analisis EAR tidak tersedia.
- Listener start/stop terhubung ke ID HTML yang sesuai; kegagalan izin, kamera tidak ditemukan, perangkat sibuk, dan konteks non-localhost/HTTPS ditampilkan di UI. Stop menghentikan semua track dan mengembalikan status.
- `camera/index.html` memisahkan heading/status dari grid kamera-panel; desktop memakai dua kolom sejajar dan layar kecil menumpuk panel di bawah kamera. Teks privasi dan navigasi dashboard tetap dipertahankan.
- `camera/style.css` mengatur visibilitas video lewat class `camera-active`, bukan selector atribut `srcObject` yang tidak valid.
- Verifikasi yang dilakukan: `node --check camera/app.js`, validasi ID dan atribut video, `git diff --check`, serta HTTP 200 untuk halaman, script, dan CSS pada `localhost:8000`. Kamera fisik dan izin browser belum diuji otomatis.
- Batasan: EAR dan durasi peringatan masih heuristik prototipe, bukan CNN terlatih, diagnosis, atau alat keselamatan. Jangan melaporkan evaluasi kinerja tanpa pengujian berizin dan data yang sesuai.

### Pesan untuk tim aplikasi

- Perubahan prototipe browser berada di `camera/`; periksa `camera/app.js`, `camera/index.html`, dan `camera/style.css` sebelum mengembangkan fitur kamera lanjutan.
- Jalankan dari root proyek dengan `python -m http.server 8000`, buka `http://localhost:8000/camera/`, lalu izinkan kamera. Internet dibutuhkan untuk memuat library/WASM/model MediaPipe dari CDN.
- Jika kamera tidak aktif, periksa pesan UI dan Console browser; penyebab izin, kamera sedang dipakai aplikasi lain, atau kegagalan CDN sekarang dibedakan.
- Setelah mengubah UI, pertahankan pengecekan start/stop, pembersihan seluruh track kamera, status saat model gagal, privasi pemrosesan lokal, dan layout responsif.
- Threshold EAR/durasi belum dikalibrasi. Jangan menganggap peringatan sebagai hasil model atau klaim microsleep.


| Gate | Status | Bukti |
|---|---|---|
| G1 · Audit | Lulus dengan catatan | `notebooks/01_audit_dataset.ipynb`, `reports/metrics/eda_summary.json`. Input mata adalah crop satu mata; input mulut adalah wajah utuh. |
| G2 · Split | Lulus dengan catatan | `notebooks/02_preprocessing_split.ipynb`, `reports/metrics/leakage_audit.json`. Ambang Bab 3 disetujui di `reports/metrics/thresholds_v1.json`. Fold 0 dari pool train adalah holdout internal; test bawaan tidak dipakai. |
| G3 · Baseline | Lulus dengan catatan | `notebooks/03_baseline_geometri.ipynb`, `reports/metrics/baseline_val.json`. MAR, regresi logistik, Random Forest, dan MLP dijalankan pada train/validasi mulut. Baseline landmark mata tidak berlaku. |
| G4–G7 | Belum dijalankan | Mulai dari sanity check G4, bukan dari evaluasi holdout. |

**Risiko utama:** Pada analisis sensitivitas G2, 61/143 gambar validasi mulut punya tetangga train dengan jarak pHash ≤4, walaupun tidak ada pada ambang resmi ≤3. AP validasi MAR sekitar 0,997; tiga baseline lain sekitar 1,000. Ini bukan bukti kebocoran maupun generalisasi. Tinjau pasangan jarak 4 pada train/val secara lokal. Jika ada bukti sesi melintasi split, dokumentasikan dan buat versi split baru sebelum melanjutkan; jangan mengubah aturan hanya karena skor tinggi.

## Lanjutkan pekerjaan

1. Dapatkan salinan dataset dan aset Face Landmarker secara lokal. Manifest, cache, dan `data/processed/splits/split_v1.json` dikecualikan dari Git. Dapatkan referensi hash split secara privat dan cocokkan setelah regenerasi notebook 01–02. Jika referensi atau input tidak tersedia, laporkan; jangan mengklaim split identik tanpa verifikasi.
2. **G4:** Jalankan sanity check mata dan mulut terlebih dahulu: kontrak input/label, overfit subset kecil, kontrol label teracak, pembanding metadata, dan cek selisih train/validasi. Jika lolos, ikuti tangga eksperimen dan seed 42, 43, 44 sesuai panduan. Gunakan train/val saja, augmentasi hanya train, dan pilih bobot serta threshold dengan validasi. Jangan menimpa run lama.
3. **G5:** Bekukan konfigurasi terlebih dahulu. Notebook 06 adalah satu-satunya jalur yang boleh membuka holdout internal. Laporkan metrik, cakupan, dan CI berbasis grup; bandingkan CNN dengan baseline pada irisan landmark yang sama. Tidak boleh tuning setelah melihat test.
4. **G6–G7:** G6 memerlukan rekaman berizin dan beranotasi yang dipisah sesuai protokol dev/test. Jika tidak tersedia, laporkan, jangan mengarang hasil. G7 mengukur latensi dan FPS pada CPU target; cantumkan spesifikasi dan keterbatasan.

## Cara kerja yang wajib dipertahankan

- Jalankan pekerjaan nyata secara lokal. Gunakan modul bersama, terutama `shared/preprocessing.py` dan `shared/data_utils.py`; jangan menyalin implementasi preprocessing ke notebook atau memakai loader prototipe yang tidak menjaga holdout.
- Susun notebook agar bisa dijalankan dari atas ke bawah. Sebelum setiap tahap, gunakan Markdown untuk menjelaskan tujuan, input, metode, dan keluaran yang diharapkan, lalu sel kode yang benar-benar menjalankan proses. Boleh memanggil modul `shared/`, tetapi jelaskan apa yang dikerjakan modul dan file yang dihasilkan.
- Jika artefak berupa JSON, tambahkan sel kode yang membacanya dan menampilkan tabel/angka, lalu sel Markdown yang menginterpretasikan hasil, risikonya, dan keputusan gate. Jangan hanya mencetak path atau mengisi angka tanpa rujukan. Bedakan hasil train/val/test, diagnostik, dan klaim yang belum didukung.
- Validasi notebook, jalankan pengecekan terfokus, dan laporkan mana yang benar-benar dieksekusi. Setelah setiap tahap, rangkum artefak, angka dari hasil kode, status gate, dan langkah berikutnya. Perbarui `reports/modelling_report.md`; catat penyimpangan di `reports/decisions.md`.
- Jika gate gagal, berhenti sebelum tahap berikutnya. Perbaiki akar masalah jika memungkinkan tanpa melonggarkan kriteria; jika perlu keputusan manusia atau data yang belum ada, jelaskan pemblokir dan opsi yang tersedia.
