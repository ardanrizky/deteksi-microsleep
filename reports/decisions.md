# Keputusan Modelling

## 2026-12-01: Implementasi CNN G4 (kode siap, belum dijalankan pada data asli)
- Konteks: Pengguna meminta CNN mata dan mulut. Workspace belum berisi dataset, `face_landmarker.task`, manifest, cache crop, maupun `split_v1.json`, dan Python 3.12 belum terpasang. Kode diuji dengan data sintetis di proyek tiruan, di luar repositori.
- Keputusan: Tambah `shared/cnn.py`, `shared/augment.py`, `notebooks/04_training_cnn_mata.ipynb`, `notebooks/05_training_cnn_mulut.ipynb`, dan `tests/test_cnn.py`. `load_split(..., raw=True)` mengembalikan crop uint8 agar augmentasi fotometrik terjadi sebelum `normalize()`; penjaga holdout tidak berubah. `load_groups` mengambil pseudo-grup dari manifest untuk bootstrap CI.
- Dampak: Tidak ada angka CNN. G4 belum dijalankan. Holdout tidak dibuka.
- Dibuat oleh: agent.

## 2026-12-01: Desain kontrol label teracak (ditetapkan sebelum data asli)
- Konteks: Uji sintetis menunjukkan bahwa kriteria "AP validasi mendekati prevalensi" tidak bisa dipakai. Dengan label acak pada data yang mudah dipisahkan, AP per seed berkisar antara 0,32 dan 1,00 tanpa kebocoran, karena AP berbasis peringkat memperbesar offset acak per kelas. Permutasi biasa juga menyisakan korelasi kebetulan dengan label asli.
- Keputusan: Label diacak seimbang 50/50 di dalam setiap kelas asli (korelasi tepat nol). Statistik uji adalah selisih rata-rata probabilitas validasi antara kelas positif dan negatif. Lulus jika |selisih| < 0,25 di seed 42, 43, dan 44, dan kontrol positif berlabel asli dengan anggaran sama mencapai ≥ 0,50. AP hanya dilaporkan. Uji z dengan SE berbasis grup ditolak karena satu kelas bisa berbagi satu offset acak (null sintetis mencapai |selisih| 0,10 dengan z 6).
- Alternatif yang dipertimbangkan: Margin AP 0,10. Margin selisih 0,10 tanpa kontrol positif. Uji z dengan SE pseudo-grup.
- Dampak: Cek ini hanya mendeteksi bug jalur label. Kebocoran near-duplicate tidak terdeteksi karena label tetangganya juga acak, begitu pula jalan pintas metadata. Keduanya tetap ditangani audit pHash dan pembanding metadata.
- Dibuat oleh: agent.

## 2026-12-01: Overfit subset diukur dalam mode inferensi; BatchNorm momentum 0,9
- Konteks: Pada uji sintetis, akurasi latih per batch mencapai 1,0, sedangkan akurasi mode inferensi pada sampel yang sama masih 0,5. Kontrol positif berlabel asli juga hanya memberi selisih probabilitas 0,004. Penyebabnya, statistik bergerak BatchNorm dengan momentum default Keras 0,99 belum konvergen, sedangkan data ini hanya memberi sekitar 11–14 langkah per epoch.
- Keputusan: Momentum BatchNorm 0,9 (setara default PyTorch). Kriteria overfit 64 sampel memakai akurasi mode inferensi ≥ 0,99 dalam ≤ 200 langkah, yang lebih ketat daripada metrik per batch.
- Dampak: Kontrol positif sintetis naik ke sekitar 0,99, dan overfit lulus di langkah 50 pada mode inferensi. Arsitektur lain tetap sesuai Lampiran A.
- Dibuat oleh: agent.

## 2026-12-01: Tangga eksperimen, seleksi, dan promosi
- Keputusan: Tangga greedy satu faktor dengan seed 42: E1, lalu E2 (standardisasi per gambar), E4 (augmentasi off/light/default/strong), E5 (filter), E6 (dropout), E7 (lr). Jika seri, konfigurasi saat ini dipertahankan, atau dipilih yang parameternya paling sedikit. Dua konfigurasi teratas diulang dengan seed 43 dan 44, lalu dipilih dengan aturan bab 8 (margin 0,01 jika SE nol). Anggaran sekitar 17 run per task, termasuk kurva pembelajaran 25/50/75%.
- E1 mulut memakai filter (8,16,32), dropout 0,5, dan augmentasi `strong`, sesuai bab 6.5 (model lebih kecil, regularisasi dan variasi skala/translasi lebih kuat).
- Tidak dijalankan: E3 (input 48/96) karena butuh cache crop ukuran lain, dan resize dari cache 64 akan berbeda dari `preprocess_roi` saat runtime. E8 (bobot sel domain-label) karena tiap task hanya punya satu domain. E9 MobileNetV2 (opsional). Grad-CAM belum dibuat.
- Kalibrasi: temperature scaling di validasi hanya dipakai jika ECE turun. Threshold dipilih pada probabilitas terkalibrasi (`threshold_applies_to` di metadata). `per_image_norm` disimpan di metadata karena E2 bisa memilih nilai `false`, dan pembungkus runtime harus mengikutinya.
- Promosi menolak menimpa `models/<task>_cnn_v1/model.keras`. Untuk menjalankan ulang notebook dari awal, versi lama harus dipindahkan dulu secara sadar. Run eksperimen tidak pernah ditimpa (ID berakhiran `-2`, `-3`).
- Dibuat oleh: agent.

## 2026-12-01: Aset Face Landmarker lokal
- Konteks: `data/interim/face_landmarker.task` dipasang manual oleh pengguna dari sumber resmi MediaPipe (tidak dilacak Git).
- Keputusan: Catat ukuran 3.758.596 byte dan SHA-256 `64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF` sebagai acuan. Lisensi model belum diverifikasi dan bukan izin distribusi.
- Dampak: Notebook 01 (cakupan FaceMesh), 03, dan ekstraksi crop mulut di notebook 02 kini bisa dijalankan begitu Python 3.12 tersedia.
- Dibuat oleh: manusia (unduhan), agent (pencatatan hash).

## 2026-12-01: Tinjauan pHash jarak 4 menjadi syarat training mulut
- Keputusan: Notebook 05 menghitung ulang tetangga train terdekat untuk setiap gambar validasi mulut dari kolom `phash`. Lembar perbandingan disimpan di `data/interim/phash4_review/` (tidak dilacak Git, tidak ditampilkan di notebook). Notebook berhenti sebelum tangga eksperimen sampai `human_verdict` di `reports/metrics/phash4_review_mouth.json` berisi `no_session_crossing`. Jika berisi `session_crossing`, buat `split_v2` dan ulangi G3.
- Dampak: G4 mulut tidak bisa lulus tanpa keputusan manusia atas risiko utama di AGENTS.md.
- Dibuat oleh: agent.

## Persetujuan ambang kandidat Bab 3
- Keputusan pengguna: Ambang kandidat Bab 3 disetujui tanpa perubahan untuk sesi satu dataset. Ambang uji eksternal tidak berlaku.
- Dampak: G2 lulus dengan catatan. Ambang dikunci di `reports/metrics/thresholds_v1.json`; jangan menyetelnya setelah melihat holdout.

## 2026-11-30: Sumber split dan cache G2
- Keputusan: Terapkan fold D8 pada pool train yang sudah diaudit. Fold 0 menjadi holdout internal eksploratif; test bawaan tidak ikut split dan tidak dibuka. Cache dipisah per task dan split; notebook 02 tidak menulis cache holdout.
- Dampak: Tidak ada klaim bahwa fold pseudo-grup independen per subjek. Ekstraksi holdout ditunda ke notebook 06. Klaster dengan label berbeda tidak direlabel; pemangkasan klaster menjaga minimal satu representasi per label yang ada.

## 2026-11-30: Persetujuan G1 eksploratif
- Keputusan pengguna: Setujui pseudo-grup untuk evaluasi eksploratif tanpa klaim independensi subjek, dan baseline landmark mata tidak berlaku. Baseline landmark mulut tetap wajib.
- Dampak: G1 dapat lulus dengan catatan setelah pemeriksaan bukti di notebook 01; G2 dan seterusnya tidak otomatis lulus.

## 2026-11-30: Verifikasi visual dan keterbatasan baseline mata
- Konteks: Grid train membedakan crop mata tunggal dari frame wajah utuh untuk tugas mulut. Stem `141` muncul pada contoh `yawn` dan `no_yawn` dengan penampakan berbeda, sehingga stem tidak dipakai sebagai bukti identitas.
- Keputusan: Catat pemetaan dan jenis input dari grid; ukur ROI mulut dengan Face Landmarker lokal. Pertahankan G1 terbuka selama strategi grup belum tervalidasi dan jangan memberi label mata dari label mulut.
- Dampak: Baseline landmark mata yang diwajibkan G3 tidak dapat diperoleh dari crop mata tunggal. Tidak ada split, training, atau pembukaan holdout.
- Dibuat oleh: agent.

## 2026-11-30: Lisensi bukan syarat lanjut untuk sesi lokal
- Keputusan pengguna: Lanjutkan audit lokal tanpa menjadikan verifikasi lisensi sebagai syarat G1.
- Dampak: Status lisensi tetap belum diverifikasi; keputusan ini tidak menyatakan izin distribusi. Syarat label visual, pengelompokan, cakupan landmark, dan penguncian test tetap berlaku.

## 2026-11-30: Kandidat pseudo-grup untuk audit train
- Konteks: Tidak ada metadata ID subjek dalam salinan lokal.
- Keputusan: Audit piksel train memakai pHash 64-bit, jarak Hamming maksimal 3. Gabungkan klaster transitif dengan stem yang sama di task yang sama sebagai kandidat pseudo-grup. Simpan sampel visual hanya di folder interim yang tidak dilacak Git.
- Alternatif yang dipertimbangkan: Stem saja atau masing-masing foto sebagai grup. Keduanya tidak menangkap kemiripan visual antar nama berkas.
- Dampak: Kandidat belum membuktikan independensi subjek. Tidak ada split atau training; G1 tetap menunggu verifikasi manusia dan cakupan landmark.
- Dibuat oleh: agent.

## 2026-11-30: Modelling satu dataset
- Konteks: Pengguna menetapkan `yawn_eye_dataset_new` sebagai satu-satunya dataset.
- Keputusan: Keluarkan MRL dan hoangtung719 dari cakupan G1. Audit train lokal; pertahankan penguncian holdout dan syarat lainnya.
- Alternatif yang dipertimbangkan: Tetap menunggu dua dataset. Ditolak karena di luar cakupan yang disetujui.
- Dampak: Tidak ada uji eksternal lintas dataset. Nama file hanya proxy untuk diagnostik metadata, bukan bukti split per subjek. Keputusan ini menggantikan blocker dataset pada preflight sebelumnya.
- Dibuat oleh: manusia (cakupan), agent (eksekusi).

## 2026-11-30: Berhenti di preflight G1
- Konteks: Sesi dipindahkan dari Colab ke Windows lokal. Folder Kaggle yang terlihat hanya `dataset_new`; MRL dan hoangtung719 belum tersedia untuk diaudit.
- Keputusan: Jalankan inventaris nama folder dan jumlah berkas saja di `notebooks/01_audit_dataset.ipynb`. Jangan membuka piksel holdout, membuat split, atau memulai training. Lisensi, label visual, grup, uji konfounding, dan peran dataset belum diverifikasi.
- Alternatif yang dipertimbangkan: Training demo dengan satu dataset dan split bawaan. Ditolak karena tidak memenuhi G1 dan D8.
- Dampak: Notebook Colab lama dipertahankan sebagai prototipe, bukan jalur modelling resmi. Audit duplikat lintas dataset yang membutuhkan piksel holdout belum dilakukan; batas akses holdout di panduan harus dipertahankan saat audit dilanjutkan.
- Dibuat oleh: agent.

## 2026-11-30: Baseline G3 pada split lokal
- Konteks: Referensi hash split dari handoff GitHub tidak tersedia. Notebook 02 membuat split baru lokal dan semua cek teknis G2 lulus.
- Keputusan: Jalankan baseline geometri mulut hanya pada train/val split lokal; simpan baseline lama sebagai `reports/metrics/previous/baseline_val_pre_local_split.json` sebelum mengganti artefak aktif.
- Dampak: G3 `passed_with_notes`; hasil validasi tidak diklaim sama dengan run sebelumnya atau independen per subjek. Holdout tidak dibaca. Hash split referensi tetap belum terverifikasi.
- Dibuat oleh: manusia (persetujuan melanjutkan), agent (eksekusi).
