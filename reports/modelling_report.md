# Sesi Modelling Lokal — Hasil CNN Awal

**G1 lulus dengan catatan.** Sesi menggunakan `yawn_eye_dataset_new` saja. Sumber bukti: [inventaris EDA](metrics/eda_summary.json) dan [environment](metrics/environment.json).

Audit membaca citra train dan mencatat dimensi, kanal, berkas tak terbaca, duplikat persis, dan pasangan kandidat near-duplicate. Regresi logistik metadata menggunakan stem sebagai proxy grup; ini diagnostik awal, bukan uji yang independen per subjek atau uji per domain. Manifest interim mencatat pHash, klaster, dan kandidat grup tanpa menetapkan split. Hasil pasangan pHash perlu ditinjau visual. Citra holdout tidak dibuka.

Tidak ada hasil frame, robustness, event, atau benchmark. Belum ada jumlah subjek atau durasi video negatif yang dapat dipakai untuk evaluasi. Sistem adalah prototipe riset, bukan alat keselamatan bersertifikat; kantuk yang diperagakan berbeda dari kantuk asli.

## Hasil Baseline G3 pada Split Lokal

Notebook 03 dijalankan ulang pada split lokal karena referensi hash split dari handoff tidak tersedia. Artefak hasil ada di [baseline_val.json](metrics/baseline_val.json); artefak sebelumnya disimpan sebagai [baseline sebelum split lokal](metrics/previous/baseline_val_pre_local_split.json). Cakupan FaceMesh adalah 713/713 train dan 143/143 validasi; tidak ada gambar yang dilewati. Holdout tidak dibaca.

| Baseline mulut | AP validasi | Precision | Recall |
|---|---:|---:|---:|
| MAR | 0.997 | 0.959 | 1.000 |
| Regresi logistik | 1.000 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 |
| MLP | 1.000 | 1.000 | 1.000 |

Angka sangat tinggi ini hanya hasil validasi pada pseudo-grup dan split lokal baru; bukan bukti generalisasi atau independensi subjek. G3 `passed_with_notes`; baseline landmark mata tidak berlaku untuk crop mata tunggal.

## Training CNN Awal — G4 belum lulus

TensorFlow diperbaiki di `.venv` ke versi 2.20.0. Skrip `train_cnn.py` melatih model terpisah untuk mata dan mulut dengan cache train/validasi saja; artefak metrik ada di [cnn_trainval_seed42.json](metrics/cnn_trainval_seed42.json), bobot eksperimen berada di `models/experiments/`. Holdout tidak dibuka.

| Task | AP validasi | Precision | Recall | Catatan |
|---|---:|---:|---:|---|
| Mata tertutup | 0.673 | 1.000 | 0.136 | Recall rendah; ambang precision≥0.90 menghasilkan sedikit positif |
| Menguap | 0.565 | 1.000 | 0.028 | Recall sangat rendah; belum layak untuk deteksi |

Hasil CNN jauh di bawah baseline mulut yang sebelumnya sangat tinggi. Ini sinyal kuat untuk tidak mempromosikan model dan menyelidiki kontras train/validasi, augmentasi, dan split yang rapuh. Ini satu run seed, bukan evaluasi final.

| Gate | Status | Bukti atau prasyarat |
|---|---|---|
| G1 · Audit | Lulus dengan catatan | Inventaris train, grid label, diagnostik metadata, pseudo-grup, dan cakupan FaceMesh tercatat. Pseudo-grup tidak membuktikan independensi subjek. |
| G2 · Split | Lulus dengan catatan | [Audit teknis](metrics/leakage_audit.json) lulus dan [ambang Bab 3](metrics/thresholds_v1.json) disetujui. Tidak ada pseudo-grup atau klaster pHash yang melintasi split. Holdout internal berasal dari pool train; test bawaan tidak dipakai. |
| G3 · Baseline | Lulus dengan catatan | MAR, regresi logistik, Random Forest, dan MLP tercatat di [baseline_val.json](metrics/baseline_val.json). Cakupan ROI landmark dihitung pada irisan G2 yang sudah difilter. Baseline landmark mata tidak berlaku. Holdout tidak dibuka. |
| G4 · Training | Belum lulus | Satu run CNN per task selesai di remote, tetapi recall rendah, kontrol label teracak/overfit 64 sampel belum dieksekusi, dan multi-seed belum dilakukan. Jangan lanjut membuka holdout. Kode G4 yang lebih lengkap (notebook 04/05, `shared/cnn.py`) sudah ada, tetapi baru diuji pada data sintetis. |
| G5 · Evaluasi | Belum dijalankan | Memerlukan model terkunci, test internal sah, dan CI berbasis grup. Tidak ada test eksternal lintas dataset. |
| G6 · Event | Belum dijalankan | Tidak ada rekaman dev/test beranotasi dengan persetujuan terdokumentasi di workspace. |
| G7 · Benchmark | Belum dijalankan | Memerlukan model final dan benchmark pipeline di CPU target. |

## Penilaian kualitas G1–G3

- **G1 — Layak untuk eksplorasi, tidak untuk klaim generalisasi.** Keterbacaan dan cakupan ROI baik. Namun, klaster mirip berlabel campuran menunjukkan perlunya memeriksa pasangan secara visual. Kegagalan ROI lebih sering pada `yawn` (11/617) daripada `no_yawn` (4/616); skor pada ROI yang berhasil tidak mengukur kegagalan pipeline tersebut. ROC-AUC metadata di atas 0,5 juga menunjukkan ada sinyal non-geometri, walau tidak mendominasi diagnostik yang dijalankan.
- **G2 — Lulus aturan teknis, tetapi split mulut rapuh.** Analisis sensitivitas di notebook 02 menemukan bahwa 61/143 gambar validasi mulut punya tetangga train dalam jarak pHash ≤4, dibanding 0/176 gambar mata. Tidak ada yang berjarak ≤3. Validasi mulut memiliki 50 pseudo-grup; grup terbesar berisi 28 gambar. Temuan hash tidak membuktikan kebocoran, tetapi menurunkan keyakinan bahwa validasi mewakili sesi berbeda. Skor diagnostik metadata mulut rata-rata 0,611, dengan satu fold 0,728; jangan menganggap nilai rata-rata di bawah 0,70 sebagai bukti tidak ada jalan pintas.
- **G3 — Baseline kuat pada validasi yang sama, generalisasi belum teruji.** MAR memperoleh AP 0,997 dengan 3 false positive dan 0 false negative pada ambang yang dipilih di validasi. Tiga model lain memperoleh AP 1,000. Tidak ada bukti langsung underfitting pada irisan ini, dan overfitting belum bisa dipastikan tanpa pembanding train dan validasi independen. Interval bootstrap yang hampir nol pada skor sempurna tidak mengoreksi ketergantungan antarkelompok atau perbedaan domain.

Sebelum training CNN utama, tinjau sampel pasangan pHash jarak 4 secara visual (train/val saja), jalankan kontrol label teracak, dan laporkan pembanding train–validasi. Jika ditemukan sesi yang melintasi split, revisi grouping dalam versi split baru dan ulangi baseline. Jangan memilih aturan dari holdout.

**Status implementasi CNN (2026-12-01):** Kode G4 lengkap tersedia di `notebooks/04_training_cnn_mata.ipynb`, `05_training_cnn_mulut.ipynb`, dan `shared/cnn.py`. Yang diuji: 12 unit test di `tests/test_cnn.py` dan eksekusi penuh kedua notebook pada data sintetis (`MSD_SMOKE=1`). Tidak ada angka CNN dari kode ini yang dilaporkan. Run remote di `reports/metrics/cnn_trainval_seed42.json` berasal dari skrip lain (`train_cnn.py`) dan belum diverifikasi terhadap kontrak G4.

**Langkah berikutnya:** Verifikasi preprocessing dan label, jalankan overfit-subset serta kontrol label teracak, lalu diagnosis kegagalan validasi dan ulangi eksperimen tanpa mengubah split diam-diam. Jaga kedua holdout tetap terkunci. Lisensi belum diverifikasi dan tidak menjadi penghalang sesi lokal atas keputusan pengguna.
