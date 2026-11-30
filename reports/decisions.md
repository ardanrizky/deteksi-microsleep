# Keputusan Modelling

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
