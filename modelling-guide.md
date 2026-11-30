# Modelling Guide: Microsleep Detection (Untuk AI Agent)

Dokumen ini adalah **instruksi kerja** untuk AI agent yang mengerjakan sisi modelling project Microsleep Detection, mulai dari EDA sampai evaluasi model. Dokumen ditulis dari sudut pandang lead data scientist: tujuannya bukan sekadar menghasilkan model, tetapi menghasilkan **bukti yang bisa dipercaya** bahwa model bekerja, termasuk di mana ia gagal.

## Daftar Isi

0. [Cara Memakai Dokumen Ini](#0-cara-memakai-dokumen-ini)
1. [Misi dan Ruang Lingkup](#1-misi-dan-ruang-lingkup)
2. [Aturan Keras](#2-aturan-keras)
3. [Keputusan Teknis yang Ditetapkan](#3-keputusan-teknis-yang-ditetapkan)
4. [Lingkungan dan Reproducibility](#4-lingkungan-dan-reproducibility)
5. [Kontrak Data dan Artefak](#5-kontrak-data-dan-artefak)
6. [Workflow Tahap demi Tahap](#6-workflow-tahap-demi-tahap)
7. [Protokol Evaluasi Rinci](#7-protokol-evaluasi-rinci)
8. [Aturan Pemilihan Model dan Threshold](#8-aturan-pemilihan-model-dan-threshold)
9. [Handoff ke Aplikasi Real-Time](#9-handoff-ke-aplikasi-real-time)
10. [Pelaporan](#10-pelaporan)
11. [Jebakan dan Troubleshooting](#11-jebakan-dan-troubleshooting)
12. [Kapan Berhenti dan Bertanya ke Manusia](#12-kapan-berhenti-dan-bertanya-ke-manusia)
13. [Checklist Akhir](#13-checklist-akhir)
- [Lampiran A: Kerangka Kode](#lampiran-a-kerangka-kode)
- [Lampiran B: Templat Tabel Hasil](#lampiran-b-templat-tabel-hasil)

---

## 0. Cara Memakai Dokumen Ini

### Cakupan sesi lokal (keputusan tim)

Untuk G1, verifikasi lisensi bukan syarat sesi lokal. Gunakan pseudo-grup berbasis klaster pHash dan stem sebagai strategi eksploratif yang disetujui; jangan klaim independensi subjek. Untuk G3, baseline landmark mata tidak berlaku (input crop satu mata); baseline landmark mulut tetap wajib. Perubahan ini tidak melonggarkan audit kebocoran antar pseudo-grup di G2 atau membuka holdout.

Gunakan hanya dataset Kaggle `yawn_eye_dataset_new` di `data/raw/kaggle/dataset_new/`. Ketentuan tiga dataset pada G1 dibaca sebagai audit lengkap atas satu sumber ini; MRL dan hoangtung719 tidak menjadi prasyarat. Uji eksternal lintas dataset tidak berlaku dan tidak boleh diganti dengan klaim generalisasi dari test internal. Kriteria G1 lainnya, split berkelompok, serta aturan holdout tetap berlaku. Piksel folder test bawaan tetap terkunci di luar notebook 06.

### Peran dan sumber kebenaran

| Hal | Aturan |
|---|---|
| Peranmu | ML engineer yang mengeksekusi workflow modelling, menjaga integritas evaluasi, dan melaporkan hasil apa adanya |
| Dokumen induk | **`microsleep-detection.md`** (kesepakatan tim). Baca bab 5, 7, 8, 9, 10, 11 sebelum mulai |
| Jika ada konflik | `microsleep-detection.md` menang, **kecuali** untuk item yang di sini ditetapkan sebagai keputusan lead (bab 3). Catat konflik di `reports/decisions.md` dan beri tahu manusia |
| Yang boleh kamu tambahkan | File pendukung yang tercantum di bab 5.1. Tambahan lain harus dicatat di `reports/decisions.md` |

### Konvensi kata

| Kata | Arti |
|---|---|
| **WAJIB / JANGAN** | Aturan keras. Pelanggaran membatalkan hasil |
| **SEBAIKNYA** | Default yang kuat. Boleh menyimpang dengan alasan tertulis |
| **Gate (G1-G7)** | Titik pemeriksaan. Jika gagal, **berhenti dan lapor**, jangan lanjut |
| **Provisional** | Angka kandidat. Final ditetapkan manusia setelah G2 dan tidak boleh diubah setelah melihat hasil test |

### Format laporan setelah tiap tahap

Setelah menyelesaikan satu notebook, tulis ringkasan pendek berisi:

1. Apa yang dikerjakan dan file yang dihasilkan.
2. Angka kunci (diambil dari file JSON hasil kode, bukan diketik manual).
3. Status gate (lulus / gagal / lulus dengan catatan).
4. Penyimpangan dari panduan (juga masuk `reports/decisions.md`).
5. Pertanyaan untuk manusia, jika ada.

### Urutan dan ketergantungan

```mermaid
flowchart LR
    N1["01 Audit + EDA"] --> G1{"G1"}
    G1 --> N2["02 Preprocessing + Split"]
    N2 --> G2{"G2"}
    G2 --> N3["03 Baseline"]
    N3 --> G3{"G3"}
    G3 --> N4["04 CNN mata"]
    G3 --> N5["05 CNN mulut"]
    N4 --> G4{"G4"}
    N5 --> G4
    G4 --> N6["06 Evaluasi (test dibuka sekali)"]
    N6 --> G5{"G5"}
    G5 --> N7["07 Tuning event-level"]
    N7 --> G6{"G6"}
    G6 --> N8["08 Benchmark"]
    N8 --> G7{"G7"}
```

---

## 1. Misi dan Ruang Lingkup

### Misi

Membangun dua klasifikasi biner berbasis CNN kecil, lalu mengevaluasinya sampai level kejadian:

| Model | Input | Output | Kelas positif |
|---|---|---|---|
| **Eye CNN** | Crop satu mata | Probabilitas mata tertutup | `closed` = 1 |
| **Mouth CNN** | Crop mulut | Probabilitas menguap | `yawn` = 1 |

Model hanya menilai **satu frame**. Microsleep dan menguap dideteksi oleh logika durasi di atasnya (hold time), jadi kualitas model diukur juga lewat simulasi logika itu pada video (notebook 07).

### Dalam lingkup

- EDA dan audit tiga dataset Kaggle.
- Preprocessing, deduplikasi, split per subjek, uji eksternal.
- Baseline geometri (EAR/MAR), Random Forest, MLP landmark.
- Training, tuning, kalibrasi, dan pemilihan CNN mata dan mulut.
- Evaluasi level frame, per domain, robustness, dan level kejadian.
- Benchmark kecepatan model.
- Modul pendukung `shared/` dan artefak model.

### Di luar lingkup (JANGAN dikerjakan kecuali diminta)

- Aplikasi real-time (`realtime/`), server, dashboard.
- PERCLOS, model temporal (GRU), video langsung, GPS.
- Klaim medis atau klaim keselamatan.

---

## 2. Aturan Keras

| # | Aturan |
|---|---|
| 1 | **Test set dan uji eksternal dibuka hanya di notebook 06** (dan video orang-uji hanya sekali di akhir notebook 07). Notebook lain memuat data lewat `load_split()` yang menolak `test` dan `external` kecuali `MSD_ALLOW_TEST=1` diset di sel pertama notebook 06 |
| 2 | **Split per grup (subjek).** Deduplikasi dan penetapan `group_id` dilakukan **sebelum** split. Augmentasi **hanya** pada data latih dan **setelah** split |
| 3 | Semua preprocessing lewat `shared/preprocessing.py`. Notebook **tidak boleh** punya implementasi preprocessing sendiri |
| 4 | Baca gambar dengan `cv2.imread` (BGR), konsisten dengan frame kamera OpenCV. Jangan campur PIL (RGB) tanpa konversi eksplisit |
| 5 | Seed tetap `42` (dan `43`, `44` untuk pengulangan). Catat versi library |
| 6 | **Jangan mengarang angka.** Semua angka di laporan berasal dari file di `reports/metrics/` yang dihasilkan kode. `metadata.json` diisi otomatis, tidak diketik |
| 7 | Jangan menyimpulkan satu model lebih baik tanpa interval kepercayaan berbasis grup dan perbandingan dengan baseline |
| 8 | Gate gagal → **berhenti dan lapor**. Jangan melonggarkan kriteria diam-diam. Setiap penyimpangan dicatat di `reports/decisions.md` |
| 9 | Jangan mengubah split atau label setelah test dibuka. Jika ditemukan bug data setelah itu, buat `split_v2`, nyatakan test lama "terpakai", dan laporkan |
| 10 | Jangan menghapus data diam-diam. Pengecualian dicatat di kolom `exclude_reason` pada manifest |
| 11 | Jangan commit data mentah, `.env`, kunci API. Jangan mengunggah gambar wajah ke layanan eksternal |
| 12 | Jangan mengunduh di luar yang disepakati dan jangan scraping. Jika kredensial Kaggle tidak ada, minta manusia menaruh file di `data/raw/kaggle/` |
| 13 | Rekaman sendiri hanya dipakai bila persetujuan perekaman terdokumentasi (konfirmasi manusia) |
| 14 | Semua notebook harus bisa dijalankan ulang dari atas ke bawah (Restart & Run All) dengan hasil identik |
| 15 | Jangan memperluas lingkup (model temporal, PERCLOS, fitur baru) tanpa permintaan |
| 16 | Hasil evaluasi tidak boleh dipakai untuk menyetel apa pun. Jika terpaksa, hasil itu **tidak lagi sah sebagai evaluasi** dan harus dilaporkan demikian |

---

## 3. Keputusan Teknis yang Ditetapkan

Keputusan di bawah menutup item yang di `microsleep-detection.md` masih terbuka atau belum rinci. Semuanya boleh diubah manusia, tetapi **jangan diubah sepihak**.

| # | Keputusan | Pilihan | Alasan |
|---|---|---|---|
| D1 | Framework | **TensorFlow/Keras (CPU)** sebagai default. Antarmuka dibuat framework-agnostik (numpy masuk, probabilitas keluar) | Model kecil, format `.keras` sederhana. Jika tim memilih PyTorch, ubah hanya lapisan model |
| D2 | Unit sampel | 1 crop = 1 sampel. Mata kiri dan kanan diperlakukan sebagai sampel terpisah | Dataset mata berisi satu mata per gambar. Flip horizontal sah untuk mata dan mulut |
| D3 | Input | Grayscale, pad-to-square, resize 64×64 (`INTER_AREA`), skala 0-1, **standardisasi per gambar** sebagai default (diuji ablation) | Memperkecil jurang domain inframerah vs RGB dan perbedaan pencahayaan |
| D4 | Label | Mata: `closed=1`, `open=0`. Mulut: `yawn=1`, `no_yawn=0` | Kelas positif = kondisi yang dideteksi |
| D5 | Arsitektur utama | CNN kustom 3 blok konvolusi, sekitar 25 ribu parameter | Sesuai `microsleep-detection.md`, ringan untuk CPU |
| D6 | Pembanding model | MobileNetV2 (α=0.35, input 96×96, 1 kanal direplikasi ke 3) **opsional**, hanya sebagai pembanding akurasi vs kecepatan | Menjawab "apakah model lebih besar sepadan?" |
| D7 | Loss dan metrik seleksi | Binary cross-entropy + class weight. Metrik seleksi **PR-AUC** pada validasi | Data tidak seimbang, dan PR-AUC peka terhadap kelas positif |
| D8 | Skema split | `StratifiedGroupKFold(n_splits=7)`: fold 0 = test (±14%), fold 1 = val (±14%), sisanya train (±72%). Strata = label + domain, grup = `group_id` | Menjaga proporsi kelas dan domain dengan grup tidak bocor |
| D9 | Uji eksternal | Dataset `hoangtung719` (jika layak, lihat G1) dan rekaman orang-uji. **Tidak pernah** ikut training atau tuning | Mengukur generalisasi sesungguhnya |
| D10 | Threshold | Dipilih di validasi (bab 8), disimpan di `metadata.json`, lalu bisa diperbarui di notebook 07 sebagai `threshold_realtime`. Aplikasi **membaca dari metadata**, bukan menulis 0,5 | Threshold 0,5 jarang optimal |
| D11 | Kalibrasi | Temperature scaling pada validasi, opsional, diterapkan jika menurunkan ECE | Confidence dipakai di aplikasi |
| D12 | Seleksi model | Aturan "paling sederhana dalam 1 SE dari terbaik" (bab 8) | Menghindari model rumit tanpa manfaat nyata |
| D13 | Agregasi dua mata | `p_closed = rata-rata(p_kiri, p_kanan)` jika keduanya valid, jika hanya satu valid pakai yang valid, jika tidak ada maka frame tidak valid. Logika ada di `shared/temporal_core.py` | Satu definisi yang dipakai notebook 07 dan aplikasi |
| D14 | Evaluasi event | Orang dibagi `dev` dan `test`. Tuning di `dev`, laporan akhir di `test` sekali. Jika ≤ 5 orang, pakai leave-one-person-out | Mencegah bocor lewat penyetelan parameter temporal |
| D15 | Pelacakan eksperimen | CSV + JSON lokal, tanpa layanan eksternal | Sederhana dan bisa diaudit |
| D16 | ROI dari gambar wajah utuh | Gunakan `shared/landmarks.py` (extractor yang **sama** dengan aplikasi) | Menjamin crop pelatihan dan crop real-time seragam |

### Ambang kandidat (provisional)

Ditetapkan ulang manusia setelah G2, dan **dilarang diubah setelah melihat hasil test**. Angka ini tebakan terdidik, bukan janji.

| Aspek | Ambang kandidat |
|---|---|
| Eye CNN (validasi) | Recall `closed` ≥ 0,90 pada precision ≥ 0,90. PR-AUC ≥ 0,95 |
| Mouth CNN (validasi) | Precision ≥ 0,90 dan recall ≥ 0,75 untuk `yawn` |
| Stabilitas antar seed | Simpangan baku PR-AUC ≤ 0,02 |
| Generalisasi | Penurunan PR-AUC pada uji eksternal ≤ 0,10 dari in-domain |
| Kalibrasi | ECE ≤ 0,05 (setelah temperature scaling, jika dipakai) |
| Event-level (orang-uji) | Recall `closed_long` ≥ 0,90. Median delay ≤ hold time + 0,5 detik |
| Alarm palsu | ≤ 2 per jam, dilaporkan dengan batas atas CI. Jika menit negatif < 60, laporkan hitungan mentah tanpa ekstrapolasi |
| Kecepatan | Inferensi model (2 crop mata + 1 crop mulut) median ≤ 15 ms di CPU target, pipeline utuh ≥ 15 FPS |

### Keputusan yang harus dikonfirmasi manusia

| Pertanyaan | Kenapa penting |
|---|---|
| Framework final (Keras atau PyTorch)? | Menentukan format model |
| Berapa orang dan sudah ada persetujuan untuk rekaman sendiri? | Menentukan apakah evaluasi event-level bisa dilakukan dan seberapa kuat |
| Spesifikasi laptop target (CPU, RAM)? | Menentukan benchmark |
| Peran dataset `hoangtung719` setelah audit | Bergantung pada isinya |
| Apakah demo memakai webcam RGB saja? | Menentukan prioritas domain |

---

## 4. Lingkungan dan Reproducibility

### Library

| Keperluan | Library |
|---|---|
| Data | numpy, pandas, scipy, scikit-learn |
| Gambar | opencv-python, Pillow, imagehash |
| Landmark | mediapipe |
| Model | tensorflow (atau torch bila D1 diubah) |
| Augmentasi | albumentations atau layer augmentasi bawaan framework |
| Visual | matplotlib |
| Uji | pytest |
| Notebook | jupyter, tqdm |

**Kunci semua versi** di `requirements.txt` (hasil `pip freeze`) dan pastikan versi Python kompatibel dengan MediaPipe dan framework yang dipilih. Catat versi OS, Python, dan model CPU di `reports/metrics/environment.json`.

### Seed dan determinisme

```python
import os, random, numpy as np

def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    # opsional untuk hasil yang lebih deterministik (bisa lebih lambat):
    # tf.config.experimental.enable_op_determinism()
```

Panggil `set_seed` di sel pertama tiap notebook. Urutan data dibuat deterministik (shuffle dengan seed).

### Pelacakan eksperimen

Setiap training satu baris di `reports/metrics/experiments.csv`:

| Kolom | Isi |
|---|---|
| `run_id` | `{task}_{YYYYMMDD-HHMM}_{hash-singkat-konfigurasi}` |
| `task` | `eye` atau `mouth` |
| `config_json` | Seluruh konfigurasi (arsitektur, augmentasi, lr, input, seed) |
| `split_hash` | Hash `split_v1.json` |
| `pre_version` | Versi preprocessing (`pre_v1`) |
| `seed` | Seed yang dipakai |
| `val_pr_auc`, `val_recall`, `val_precision` | Metrik validasi di threshold terpilih |
| `n_params` | Jumlah parameter |
| `notes` | Catatan |

Bobot dan kurva tiap run disimpan di `models/experiments/<run_id>/`. **Jangan menimpa** run lama.

---

## 5. Kontrak Data dan Artefak

### 5.1 File tambahan terhadap struktur di `microsleep-detection.md`

```
data/processed/manifest.csv              # sumber kebenaran tunggal untuk semua gambar
data/processed/splits/split_v1.json      # jumlah per split, hash daftar image_id
data/interim/manifest_raw.csv            # keluaran notebook 01
data/interim/crops_eye.npz               # uint8 N×64×64 hasil pad+resize (sebelum normalisasi)
data/interim/crops_mouth.npz
data/interim/video_frames/               # cache keluaran model per frame untuk notebook 07
reports/metrics/eda_summary.json
reports/metrics/leakage_audit.json
reports/metrics/experiments.csv
reports/metrics/preds_{task}_{split}.csv # prediksi mentah, dihasilkan sekali
reports/decisions.md                     # catatan keputusan dan penyimpangan
reports/modelling_report.md              # laporan akhir
shared/data_utils.py                     # manifest, load_split dengan penjaga test
shared/metrics.py                        # PR-AUC, bootstrap grup, ECE, pemilihan threshold
shared/temporal_core.py                  # logika temporal MURNI (tanpa I/O)
shared/augment.py                        # augmentasi (hanya untuk training)
```

> `shared/temporal_core.py`, `data_utils.py`, `metrics.py`, `augment.py` adalah **tambahan** terhadap `microsleep-detection.md`. `realtime/temporal_engine.py` harus membungkus `temporal_core.py` agar notebook 07 dan aplikasi memakai **logika yang sama persis**. Minta manusia memperbarui struktur folder di dokumen induk bila disetujui.

### 5.2 Skema `manifest.csv`

| Kolom | Isi |
|---|---|
| `image_id` | ID unik, stabil |
| `source_dataset` | `mrl`, `yawn_eye`, `drowsiness`, atau `own` |
| `rel_path` | Path relatif terhadap `data/raw/` |
| `task` | `eye`, `mouth`, atau `face` (label tingkat wajah, tidak dipakai supervised) |
| `label` | 0 atau 1 (kosong untuk `face`) |
| `raw_label` | Label asli dari dataset (string) |
| `domain` | `ir_eye`, `rgb_eye`, `rgb_face`, `rgb_mouth`, `webcam` |
| `subject_id` | ID subjek jika ada (boleh kosong) |
| `group_id` | **Tidak boleh kosong.** Subjek, atau pseudo-grup bila ID tidak ada |
| `group_source` | `filename`, `folder`, `sequence`, atau `neardup_cluster` |
| `split` | `train`, `val`, `test`, `external`, atau `unassigned` |
| `md5`, `phash` | Hash berkas dan hash perseptual |
| `width`, `height`, `mode` | Atribut gambar asli |
| `landmark_ok` | Apakah FaceMesh berhasil (kosong bila tidak relevan) |
| `attrs_json` | Atribut tambahan (misalnya kacamata, pencahayaan, jika tersedia) |
| `exclude_reason` | Alasan pengecualian (kosong bila dipakai) |

### 5.3 Invarian yang HARUS lolos (diuji di notebook 02, hasil di `leakage_audit.json`)

1. `group_id` tidak kosong untuk semua baris yang dipakai.
2. Tidak ada `group_id` yang muncul di lebih dari satu split.
3. Tidak ada klaster near-duplicate (hash perseptual) yang melintasi split.
4. Tidak ada gambar `external` yang near-duplicate dengan train, val, atau test (jika ada, **hapus dari sisi train**, bukan dari external).
5. `label` ∈ {0, 1} untuk `task` mata dan mulut.
6. Proporsi kelas positif tiap split berbeda ≤ 3 poin dari proporsi keseluruhan (per task).
7. Tiap split memiliki minimal 5 grup per kelas. Jika tidak, beri peringatan keras di laporan.

### 5.4 Kontrak modul `shared/`

| Modul | Fungsi inti |
|---|---|
| `preprocessing.py` | `PRE_VERSION = "pre_v1"`, `read_image(path)`, `pad_to_square(img)`, `preprocess_roi(img, size=64, per_image_norm=True) -> float32 (64,64,1)` |
| `landmarks.py` | `FaceMeshExtractor.extract(bgr) -> {ok, pts, eye_left, eye_right, mouth}` dengan parameter `margin` per ROI |
| `geometry.py` | `ear`, `mar`, `head_pose` (pitch, yaw, roll) |
| `data_utils.py` | `load_manifest()`, `load_split(task, split)` dengan penjaga test, `save_manifest()` |
| `metrics.py` | `pr_auc`, `prf_at_threshold`, `group_bootstrap_ci`, `paired_group_bootstrap`, `ece`, `fit_temperature`, `select_threshold` |
| `temporal_core.py` | `aggregate_eye(p_left, p_right)`, `simulate(p_series, fps, cfg) -> alarms`, `match_events(...)` |
| `augment.py` | Pipeline augmentasi untuk training |

### 5.5 `metadata.json` model (superset dari yang ada di dokumen induk)

```json
{
  "version": "eye_cnn_v1",
  "task": "eye",
  "input_shape": [64, 64, 1],
  "classes": ["open", "closed"],
  "positive_class": "closed",
  "pre_version": "pre_v1",
  "threshold": 0.0,
  "threshold_rule": "recall_at_precision>=0.90",
  "threshold_realtime": null,
  "temperature": 1.0,
  "seed": 42,
  "n_params": 0,
  "framework": "tensorflow-x.y.z",
  "split_hash": "",
  "run_id": "",
  "trained_on": "",
  "val": {"pr_auc": 0.0, "precision": 0.0, "recall": 0.0},
  "test": null,
  "external": null,
  "created_utc": ""
}
```

Semua nilai diisi kode. Bagian `test` dan `external` diisi **otomatis oleh notebook 06**.

---

## 6. Workflow Tahap demi Tahap

### 6.1 Notebook 01: Audit dan EDA

**Tujuan:** memahami data sebelum memodelkannya, menetapkan peran tiap dataset, dan menemukan jebakan lebih awal.
**Input:** `data/raw/kaggle/*` (tiga dataset).

**Langkah:**

1. **Akuisisi.** Catat URL, tanggal unduh, checksum berkas unduhan, dan lisensi/ketentuan dari halaman dataset. Jika unduhan otomatis tidak mungkin, minta manusia menaruh file.
2. **Inventaris struktur.** Pohon folder, ekstensi, jumlah gambar per kelas dan per folder, distribusi lebar dan tinggi, mode warna (L/RGB), berkas korup (coba buka semua).
3. **Pemetaan label.** Tulis tabel `raw_label → label` per dataset. **Verifikasi visual**: tampilkan grid 25 gambar acak per kelas per dataset dan simpan sebagai figur. Jika agent tidak dapat melihat gambar, minta manusia memeriksa grid dan menulis keputusannya.
   - Waspadai **kode label terbalik**. Contoh: pada versi asli MRL Eye (dari ingatan, belum diverifikasi), nama berkas memuat kode status mata dengan `0` = tertutup dan `1` = terbuka, kebalikan dari `closed=1` di sini. Jangan percaya nama berkas, percaya gambar.
4. **Identifikasi domain.** Hitung statistik intensitas (rata-rata, simpangan baku), apakah gambar berwarna atau grayscale, dan beri label `domain`.
5. **Identifikasi grup/subjek.** Urutan upaya: (a) ID di nama berkas, (b) struktur folder, (c) kedekatan urutan berkas (frame dari video yang sama), (d) klaster near-duplicate sebagai pseudo-grup. Catat `group_source`. Jika hanya (d) yang mungkin, nyatakan jelas bahwa skor in-domain kemungkinan optimistis dan andalkan uji eksternal.
6. **Duplikat.** Hash MD5 (duplikat persis), hash perseptual (near-duplicate, ambang awal Hamming ≤ 3 pada pHash 64-bit). Cek **dalam** dan **antar** dataset. Lihat 20 pasangan contoh untuk memutuskan ambang. Laporkan jumlahnya.
7. **Keseimbangan kelas.** Per dataset, per domain, dan tabel silang `domain × label`.
8. **Uji konfounding domain-label.** Latih regresi logistik yang hanya memakai metadata (rata-rata dan simpangan baku intensitas, lebar, tinggi, `domain`) untuk memprediksi `label`, dengan validasi silang berkelompok. Jika AUC > 0,70, ada **risiko jalan pintas**: model bisa menebak label dari "asal gambar" tanpa melihat mata atau mulut. Catat dan tangani di notebook 02 (strata, penyeimbangan sel domain-label).
9. **Pemindaian kualitas label.** Ambil 200 sampel acak, tandai yang meragukan (mata setengah tertutup, blur parah, label jelas keliru). Estimasi proporsi noise label.
10. **Cakupan FaceMesh.** Untuk dataset wajah utuh, jalankan extractor pada sampel ≥ 500 gambar dan catat tingkat keberhasilan per domain. Gambar yang gagal dicatat, dan analisis apakah kegagalan terkonsentrasi di satu kelas (bias seleksi).
11. **Kecocokan gaya crop.** Bandingkan crop mata MRL dengan crop yang akan dihasilkan extractor runtime pada beberapa nilai `margin` (0,3, 0,6, 0,9). Pakai foto atau frame webcam anggota tim (dengan izin). Pilih margin dengan tampilan paling mirip. **Opsi kuantitatif:** latih klasifikator domain kecil (crop dataset vs crop runtime), margin terbaik adalah yang membuat AUC mendekati 0,5.
12. **Tetapkan peran dataset** dan tulis ke `eda_summary.json` dan `decisions.md`.

**Peran dataset (usulan, final setelah audit):**

| Dataset | Peran bila memenuhi syarat | Jika tidak memenuhi |
|---|---|---|
| MRL (`prasadvpatil`) | Data utama Eye CNN (domain `ir_eye`) | Jika tak bisa dipetakan ke open/closed, lapor |
| yawn-eye (`serenaraju`) | Data Mouth CNN dan data mata RGB. Jika gambarnya **wajah utuh**, ekstrak ROI dengan extractor | Lapor jika struktur kelas berbeda dari dugaan |
| drowsiness (`hoangtung719`) | Uji eksternal. Jika labelnya **tingkat wajah** ("drowsy"/"alert"), jangan jadikan label mata atau mulut. Pakai sebagai pemeriksaan lemah (kesepakatan prediksi pipeline vs label) dan uji stres cakupan FaceMesh | Jika tidak berguna, catat |

**Output:** `eda_summary.json`, figur di `reports/figures/`, `data/interim/manifest_raw.csv`, entri `decisions.md`.

**Gate G1 (lulus jika semua terpenuhi):**
- Ketiga dataset terinventaris, lisensi dicatat.
- Pemetaan label diverifikasi visual (oleh agent atau manusia).
- Strategi `group_id` ditetapkan per dataset.
- Uji konfounding dilakukan dan hasilnya dilaporkan.
- Peran dataset ditetapkan.

**Jebakan:** kode label terbalik, `yawn_eye` ternyata wajah utuh (ROI harus diekstrak), duplikat massal antar dataset, dataset `drowsiness` berlabel wajah (bukan mata/mulut).

---

### 6.2 Notebook 02: Preprocessing dan Split

**Tujuan:** menghasilkan manifest dan crop yang bersih, serta split yang bebas bocor.

**Langkah:**

1. **Ekstraksi ROI.** Dataset berisi crop bagian (mata/mulut) dilewatkan apa adanya. Dataset wajah utuh diproses dengan `FaceMeshExtractor`. Gambar gagal diberi `exclude_reason="landmark_fail"` (jangan dibuang diam-diam). Bandingkan distribusi kelas sebelum dan sesudah untuk mendeteksi bias.
2. **Deduplikasi.**
   - Duplikat persis (MD5): sisakan satu.
   - Near-duplicate: bentuk klaster. Sisakan **maksimal 5 gambar per klaster** (pilih acak dengan seed 42) untuk mengurangi redundansi, dan jadikan klaster sebagai satu grup jika `group_id` tidak diketahui.
   - Prioritas jika lintas dataset: dataset dengan metadata lebih kaya dipertahankan.
3. **Cache crop.** Terapkan `pad_to_square` + resize 64×64 (grayscale) ke `uint8`, simpan di `crops_*.npz`. **Normalisasi tidak disimpan**, dihitung saat pemuatan agar `PRE_VERSION` bisa berubah tanpa mengulang ekstraksi.
4. **Split.** `StratifiedGroupKFold(7)` seperti D8 (lihat Lampiran A). Tetapkan `external`. Simpan `split_v1.json` (jumlah per split dan hash daftar `image_id`).
5. **Audit kebocoran.** Jalankan seluruh invarian bab 5.3. Simpan `leakage_audit.json`. Jika ada yang gagal, perbaiki split, jangan lanjut.
6. **EDA pasca-split.** Proporsi kelas, campuran domain, jumlah grup, dan contoh gambar per split. Periksa konfounding domain-label sekali lagi di data latih.
7. **Class weight dan bobot sel.** Hitung dari **train saja**. Siapkan opsi bobot sel (domain, label) untuk ablation.

**Output:** `manifest.csv`, `crops_eye.npz`, `crops_mouth.npz`, `split_v1.json`, `leakage_audit.json`.

**Gate G2:** semua invarian lolos, laporan cakupan FaceMesh ada, distribusi kelas per split wajar, dan ambang kandidat (bab 3) dikonfirmasi manusia.

**Jebakan:** augmentasi sebelum split, statistik normalisasi dihitung dari seluruh data, `group_id` bocor lewat pseudo-grup yang terlalu kecil, hash dihitung pada preprocessing berbeda, BGR vs RGB.

---

### 6.3 Notebook 03: Baseline Geometri

**Tujuan:** menetapkan titik acuan tanpa neural network (dan neural network berbasis landmark), agar manfaat CNN bisa dibuktikan.

**Cakupan:** hanya subset dengan `landmark_ok=True` (gambar wajah utuh). Dataset crop-saja (misalnya MRL) **tidak bisa** dibaseline oleh pendekatan ini karena FaceMesh membutuhkan wajah. Catat ini sebagai batasan, jangan dipaksa.

**Fitur:** EAR kiri, EAR kanan, EAR rata-rata, MAR, sudut kepala (pitch, yaw, roll), dan koordinat landmark area mata/mulut yang dinormalisasi (geser ke pusat, skala dengan jarak antar-mata).

**Model:**

| Kode | Model | Catatan |
|---|---|---|
| A | Threshold tunggal pada EAR (mata) atau MAR (mulut) | Threshold dipilih di validasi |
| B1 | Regresi logistik | Pembanding linear |
| B2 | Random Forest | Pembanding non-linear klasik |
| B3 | MLP kecil pada fitur landmark | Neural network berbasis koordinat |

**Aturan keadilan perbandingan:** bandingkan CNN dan baseline pada **subset yang sama** (irisan gambar yang berhasil diekstrak landmark-nya), dan laporkan juga cakupan (berapa persen data bisa dinilai baseline).

**Output:** `reports/metrics/baseline_val.json`, tabel perbandingan.

**Gate G3:** baseline mata dan mulut ada dengan metrik validasi dan cakupan. Tidak ada pemakaian test.

**Jebakan:** EAR sensitif terhadap kacamata dan sudut kepala, threshold EAR tidak berpindah antar domain, evaluasi pada data yang berbeda dari CNN.

---

### 6.4 Notebook 04: Training CNN Mata

**Tujuan:** menghasilkan Eye CNN yang terkalibrasi, dengan threshold terpilih dan bukti stabilitas.

**Langkah:**

0. **Rangkaian uji kewarasan (WAJIB sebelum eksperimen):**
   - Cek bentuk, tipe, dan rentang nilai input dan label. Tampilkan satu batch hasil augmentasi.
   - **Overfit subset kecil:** 64 sampel harus mencapai akurasi latih ≥ 99% dalam ≤ 200 langkah. Jika tidak, ada bug pipeline.
   - **Kontrol label teracak:** latih beberapa epoch dengan label diacak. PR-AUC validasi harus mendekati tingkat acak (≈ proporsi positif). Jika jauh di atasnya, ada kebocoran atau bug.
   - **Baseline metadata-saja** (dari notebook 01) sebagai acuan batas bawah.
1. **Pipeline data.** Muat dari `crops_eye.npz` lewat `load_split("eye", "train" / "val")`. Normalisasi lewat `preprocess_roi`. Augmentasi hanya pada train.
2. **Spesifikasi augmentasi (train saja):**

| Augmentasi | Nilai |
|---|---|
| Flip horizontal | p = 0,5 |
| Rotasi | ±10° |
| Skala | 0,9-1,1 |
| Translasi | ±8% (mensimulasikan variasi margin crop) |
| Kecerahan | ±25% |
| Kontras | 0,7-1,3 |
| Gamma | 0,7-1,5 |
| Blur gaussian | σ ∈ [0, 1,5], p = 0,3 |
| Noise gaussian | σ ≤ 0,03, p = 0,3 |
| Penghapusan acak (silau kacamata) | patch kecil, p = 0,2 |
| Kompresi JPEG | kualitas 40-95, p = 0,2 |

   **Jangan** memakai flip vertikal, rotasi > 20°, atau distorsi elastis berat.

3. **Tangga eksperimen** (anggaran ≤ 20 run, tiap run seed 42 dulu):

| Eksperimen | Variasi |
|---|---|
| E1 | CNN default (filter 16-32-64, dropout 0,3, lr 1e-3) |
| E2 | Standardisasi per gambar aktif vs nonaktif |
| E3 | Ukuran input 48 / 64 / 96 |
| E4 | Augmentasi: mati / ringan / default / kuat |
| E5 | Kapasitas: (8,16,32), (16,32,64), (24,48,96) |
| E6 | Dropout 0,2 / 0,3 / 0,5 |
| E7 | Learning rate 1e-3 / 3e-4 |
| E8 | Penyeimbangan sel domain-label aktif vs nonaktif |
| E9 | (Opsional) MobileNetV2 α=0,35: beku lalu fine-tune |

   Dua konfigurasi terbaik diulang dengan **3 seed** (42, 43, 44). Laporkan rata-rata dan simpangan baku.

4. **Pengaturan training default:** Adam lr 1e-3, batch 64, maks 60 epoch, `EarlyStopping` pada `val_pr_auc` (sabar 8, pulihkan bobot terbaik), `ReduceLROnPlateau` (faktor 0,5, sabar 3), class weight dari train.
5. **Seleksi, kalibrasi, threshold** sesuai bab 8. Simpan semua run di `models/experiments/<run_id>/`. **Promosikan** satu model ke `models/eye_cnn_v1/` dengan `metadata.json` yang baru berisi metrik validasi (`test` masih `null`).
6. **Analisis kesalahan di validasi:** sampel salah dengan keyakinan tertinggi, grup dengan performa terburuk, dan **Grad-CAM** (pastikan model melihat area mata, bukan tepi atau latar). Tandai dugaan label keliru di manifest (`exclude_reason`), hanya untuk train dan val.
7. **Kurva pembelajaran:** latih dengan 25%, 50%, 75%, 100% grup latih untuk menilai apakah data tambahan masih bermanfaat.

**Output:** model terpromosi, `experiments.csv`, figur kurva dan Grad-CAM, entri `decisions.md`.

**Gate G4:**
- Model mengalahkan baseline terbaik pada subset yang sama, atau alasan jika tidak ditulis jelas.
- Simpangan baku PR-AUC antar seed ≤ ambang kandidat.
- Uji kewarasan lolos (terutama kontrol label teracak).
- Uji paritas preprocessing (bab 9) lolos.

**Jebakan:** akurasi validasi 99% terlalu cepat (cek kebocoran), model selalu menebak `open`, preprocessing berbeda antara notebook dan aplikasi, dominasi satu domain.

---

### 6.5 Notebook 05: Training CNN Mulut

Alur sama dengan 6.4, dengan perbedaan berikut.

| Aspek | Penyesuaian |
|---|---|
| Data | Dataset mulut biasanya kecil dan berasal dari sedikit subjek, dengan banyak near-duplicate. Risiko overfit lebih tinggi |
| Kapasitas | Mulai dari model lebih kecil (8,16,32) dan regularisasi lebih kuat |
| Augmentasi | Lebih agresif pada variasi skala dan translasi (margin ROI mulut dari extractor bisa bervariasi) |
| Negatif sulit | Jika rekaman sendiri tersedia dan disetujui, tambahkan negatif sulit (**berbicara, tersenyum, bernyanyi, mulut tertutup**) dari **orang-latih saja**. Orang itu tidak boleh dipakai untuk evaluasi event |
| Metrik utama | **Precision** terhadap `yawn` (mencegah berbicara terbaca menguap), lalu recall |
| Aturan threshold | Precision ≥ 0,90 dahulu, lalu maksimalkan recall |
| Definisi | Label dataset adalah level frame. "Menguap" level kejadian (≥ 1,5 detik) diuji di notebook 07 |

**Gate G4** berlaku juga untuk model mulut. Jika data terlalu kecil untuk hasil yang andal (CI sangat lebar), laporkan dan sarankan pengumpulan data, jangan memaksakan klaim.

---

### 6.6 Notebook 06: Evaluasi Model

**Tujuan:** satu-satunya tempat test dan uji eksternal dibuka. Menghasilkan angka yang jujur.

**Langkah:**

1. **Kunci uji.** Di sel pertama set `MSD_ALLOW_TEST=1`, catat waktu dan hash `split_v1`. Jika `reports/metrics/test_opened.json` sudah ada, tampilkan peringatan: test sudah pernah dibuka dan hasil ini tidak boleh dipakai menyetel apa pun.
2. **Prediksi sekali.** Hitung probabilitas untuk `test` dan `external`, lalu simpan ke `preds_{task}_{split}.csv` (`image_id, p, label, domain, group_id`). Semua analisis berikutnya membaca file ini, **tanpa memanggil ulang model**.
3. **Metrik utama** pada threshold dari `metadata.json` dan metrik bebas-threshold, dengan CI grup 95% (bab 7).
4. **Per domain dan per atribut** (kacamata, pencahayaan jika ada, `landmark_ok`).
5. **Baseline pada subset yang sama.** Selisih CNN vs baseline dengan bootstrap berpasangan.
6. **Kalibrasi:** diagram keandalan dan ECE.
7. **Suite robustness** (bab 7.6).
8. **Analisis kesalahan** sampel salah di test, dikelompokkan menurut penyebab.
9. **Isi metadata:** tulis blok `test` dan `external` ke `metadata.json` otomatis.
10. **Ringkasan** dengan keterbatasan yang jujur.

**Gate G5:** semua angka berasal dari file, CI dilaporkan, keterbatasan ditulis, tidak ada penyetelan setelah melihat hasil. Jika kinerja test jauh di bawah validasi (selisih PR-AUC atau recall > 0,10), **selidiki** (kebocoran? overfit ke validasi? domain berbeda?) dan **laporkan**. Dilarang menyetel ulang memakai test.

---

### 6.7 Notebook 07: Tuning Durasi dan Cooldown (Evaluasi Event)

**Tujuan:** mengubah probabilitas per frame menjadi keputusan peringatan yang andal, dan mengukur kinerja pada level kejadian.

**Prasyarat:** rekaman video dengan anotasi dan persetujuan, model final mata dan mulut, `shared/temporal_core.py`. Jika rekaman belum ada, **lapor dan lewati**, jangan menyimulasikan data palsu.

**Skema anotasi** (`data/raw/own_recordings/annotations.csv`):

| Kolom | Isi |
|---|---|
| `video_id`, `person_id`, `split` | Identitas video dan pembagian `dev` / `test` per orang |
| `event` | Jenis kejadian (tabel di bawah) |
| `start_s`, `end_s` | Waktu mulai dan selesai (detik) |
| `condition` | Terang, redup, kacamata, dan sebagainya |

**Jenis kejadian dan perannya:**

| `event` | Peran dalam evaluasi |
|---|---|
| `closed_long` (≥ 2,0 detik) | **Positif** untuk microsleep |
| `yawn_long` (≥ 2,0 detik) | **Positif** untuk menguap |
| `face_out` / `cam_blocked` (> 3 detik) | **Positif** untuk wajah hilang |
| `blink`, `closed_short` (< 1,5 detik) | **Negatif** (tidak boleh membunyikan alarm) |
| `talking`, `smile`, `look_down`, `normal` | **Negatif** |
| Penutupan mata 1,5-2,0 detik | **Zona abu-abu**, dikeluarkan dari penilaian |

**Langkah:**

1. **Cache keluaran per frame** sekali: jalankan pipeline (extractor, dua CNN) pada semua video dan simpan `t, face_ok, pitch, p_left, p_right, p_mouth` ke `data/interim/video_frames/`. Pencarian parameter berikutnya memakai cache ini, bukan memproses video ulang.
2. **Metrik frame pada video** (domain `webcam`) sebagai pemeriksaan tambahan.
3. **Pencarian parameter di orang-`dev`:**

| Parameter | Kisi nilai |
|---|---|
| Threshold mata | 0,3 hingga 0,9 |
| Hold time mata | 1,0 / 1,25 / 1,5 / 1,75 / 2,0 detik |
| Toleransi celah | 0 / 1 / 2 / 3 frame |
| Penghalusan (EMA α) | tidak ada / 0,3 / 0,5 |
| Batas sudut menunduk | 15 / 20 / 25 / 30 derajat |
| Parameter yang sama untuk menguap | threshold mulut dan hold time |

   **Kriteria berurutan:** (a) alarm palsu per jam di bawah batas, (b) maksimalkan recall kejadian positif, (c) minimalkan delay. Sajikan **garis Pareto** (alarm palsu per jam vs recall) dan tabel untuk hold time 1,0 / 1,5 / 2,0 sesuai `microsleep-detection.md`.

4. **Bekukan konfigurasi**, lalu evaluasi **sekali** di orang-`test`. Laporkan recall, delay (median dan persentil ke-90), jumlah alarm palsu, total menit negatif, dan laju alarm palsu dengan CI (bab 7.8).
5. **Keluaran:** nilai yang disarankan untuk `config.json` (`eye_closed_seconds`, `yawn_seconds`, `head_pitch_max_deg`, cooldown) dan `threshold_realtime` di `metadata.json`.

**Gate G6:** konfigurasi dipilih hanya dari orang-`dev`, evaluasi final di orang-`test` dilakukan sekali, jumlah menit negatif dilaporkan, dan keterbatasan (kantuk diperagakan, jumlah orang sedikit) ditulis.

**Jebakan:** alarm berbunyi lebih awal dari anotasi (offset anotasi, atasi dengan toleransi ε), logika temporal di notebook berbeda dari aplikasi (wajib memakai `temporal_core.py` yang sama), ekstrapolasi laju alarm palsu dari data pendek.

---

### 6.8 Notebook 08: Benchmark

**Tujuan:** memastikan model cukup cepat untuk CPU laptop target.

**Protokol:**

1. Catat model CPU, jumlah thread, RAM, versi framework di `environment.json`.
2. Pemanasan 50 iterasi, lalu ukur 300 iterasi. Laporkan median dan persentil ke-95.
3. Ukur terpisah: FaceMesh, preprocessing, inferensi Eye CNN (2 crop), inferensi Mouth CNN, dan total per frame.
4. Ukur FPS pipeline utuh dengan kamera, serta pemakaian CPU dan memori.
5. Bandingkan kandidat (CNN kustom vs MobileNetV2 jika ada) pada akurasi vs latensi.
6. Catat ukuran berkas model dan jumlah parameter.

**Gate G7:** latensi dan FPS memenuhi ambang kandidat, atau kekurangannya dilaporkan dengan opsi mitigasi (turunkan resolusi, proses tiap frame ganjil, model lebih kecil).

---

## 7. Protokol Evaluasi Rinci

### 7.1 Definisi metrik (kelas positif)

| Metrik | Keterangan |
|---|---|
| PR-AUC (average precision) | Bebas threshold, peka terhadap kelas positif. **Laporkan prevalensi** karena nilainya bergantung padanya |
| ROC-AUC | Pelengkap |
| Precision, recall, spesifisitas, F1, balanced accuracy, FPR | Pada threshold dari `metadata.json` |
| Matriks konfusi | Dengan jumlah mentah |

Selalu laporkan jumlah sampel positif dan negatif dan jumlah grup.

### 7.2 Interval kepercayaan

- **Bootstrap berkelompok:** resample **grup** (bukan gambar) dengan pengembalian, 1000 kali, persentil 2,5 dan 97,5.
- Jika jumlah grup < 10, nyatakan bahwa CI tidak andal.
- Metrik tak terdefinisi pada resample satu-kelas dilewati dan dihitung jumlahnya.

### 7.3 Perbandingan model

Gunakan **bootstrap berkelompok berpasangan** pada selisih metrik (model yang sama, resample yang sama). Klaim "A lebih baik dari B" hanya jika CI selisih tidak memuat 0.

### 7.4 Sub-kelompok

Per `domain`, per atribut (kacamata, pencahayaan jika ada), dan `landmark_ok`. Laporkan jika ada kelompok dengan performa jauh lebih buruk, karena itu menunjukkan di mana sistem tidak boleh diandalkan.

### 7.5 Kalibrasi

- Diagram keandalan (10 bin) dan **ECE**.
- Temperature scaling: cari `T` yang meminimalkan NLL di **validasi**, terapkan di test, dan laporkan ECE sebelum dan sesudah.

### 7.6 Suite robustness

Terapkan gangguan pada test (hanya untuk diagnosis, bukan penyetelan), tiga tingkat keparahan, dan laporkan ΔPR-AUC.

| Gangguan | Tingkat |
|---|---|
| Kecerahan | ±30%, ±50% |
| Gamma | 0,6 / 1,6 |
| Blur | σ = 1, 2, 3 |
| Noise | σ = 0,02, 0,05, 0,1 |
| JPEG | kualitas 70, 40, 20 |
| Pergeseran crop | ±5%, ±10%, ±15% |
| Skala | 0,85 / 1,15 |
| Rotasi | ±5°, ±10°, ±15° |
| Silau (blob terang acak) | kecil, sedang, besar |
| Resolusi rendah (downsample lalu upsample) | 32 / 24 / 16 piksel |

Tandai gangguan yang menurunkan kinerja paling besar. Hasilnya menjadi **batasan operasional** yang disampaikan ke tim real-time (misalnya "margin crop lebih dari ±10% menurunkan recall X poin").

### 7.7 Analisis kesalahan

- Tampilkan false positive dan false negative dengan keyakinan tertinggi sebagai grid.
- Kelompokkan menurut penyebab: kacamata/silau, blur, sudut kepala, setengah tertutup, label keliru, crop buruk.
- Grad-CAM untuk memeriksa bahwa perhatian model berada pada area yang benar.
- Catat pola kesalahan yang **berkorelasi** (satu subjek atau satu kondisi). Ini yang menentukan alarm palsu pada level event, karena kesalahan acak yang independen hampir tidak pernah bertahan selama puluhan frame berturut-turut.

### 7.8 Evaluasi level event

**Aturan pencocokan** (diimplementasikan di `shared/temporal_core.py`):

- Alarm pada waktu `t_a` dianggap **benar** untuk kejadian positif `[s, e]` jika `s + hold − ε ≤ t_a ≤ e + tol`, dengan `ε = 0,1` detik dan `tol = 1,0` detik. Satu alarm hanya cocok dengan satu kejadian.
- Alarm tambahan di dalam jendela kejadian yang sudah cocok dianggap **pengulangan**, bukan alarm palsu.
- Alarm di luar jendela positif mana pun adalah **alarm palsu**.
- Kejadian positif tanpa alarm cocok adalah **terlewat**.
- **Delay** = `t_a − s`.

**Laporkan:**

| Metrik | Cara |
|---|---|
| Recall kejadian | Kejadian terdeteksi dibagi kejadian positif |
| Delay | Median dan persentil ke-90 |
| Alarm palsu | Jumlah mentah dan total menit negatif |
| Laju alarm palsu per jam | `k / jam`, dengan CI Poisson eksak. Jika `k` alarm teramati dalam `H` jam: batas bawah `chi2.ppf(0.025, 2k)/2/H`, batas atas `chi2.ppf(0.975, 2(k+1))/2/H` |
| Rincian per kondisi | Kedipan, bicara, menunduk, kacamata, redup |

**Jangan mengekstrapolasi** ke "per jam" jika menit negatif jauh lebih pendek dari satu jam. Laporkan hitungan mentah dan nyatakan batas kesimpulannya.

---

## 8. Aturan Pemilihan Model dan Threshold

### Pemilihan model

1. Hitung rata-rata dan galat baku (SE) PR-AUC validasi dari 3 seed untuk tiap kandidat unggulan.
2. Cari kandidat dengan PR-AUC terbaik. Pilih **konfigurasi dengan parameter paling sedikit** yang PR-AUC rata-ratanya ≥ (terbaik − 1 SE). Jika SE tidak andal, pakai selisih 0,01.
3. Jika dua kandidat setara, pilih yang lebih cepat.
4. **Dilarang** memilih dengan melihat test atau uji eksternal.

### Pemilihan threshold awal (validasi)

- Cari threshold dengan **recall tertinggi** yang precision-nya ≥ `P_min` (default 0,90). Jika tidak ada, pakai threshold yang memaksimalkan F1 dan beri tanda `f1_max_fallback`.
- Simpan alasan aturan di `threshold_rule`.
- Simpan juga kurva precision-recall di `reports/figures/`.

### Threshold untuk aplikasi

`threshold` di metadata adalah titik awal level frame. Titik operasi akhir ditetapkan bersama parameter temporal di notebook 07 dan disimpan sebagai `threshold_realtime`. Aplikasi memakai `threshold_realtime` jika ada, jika tidak memakai `threshold`.

---

## 9. Handoff ke Aplikasi Real-Time

### Artefak per model

```
models/eye_cnn_v1/
├── model.keras          # atau model.pt
└── metadata.json        # bab 5.5, diisi kode
models/mouth_cnn_v1/
├── model.keras
└── metadata.json
```

### Kontrak pembungkus (wrapper)

Pembungkus di `realtime/eye_classifier.py` dan `realtime/mouth_classifier.py` harus menyediakan:

| Metode | Keluaran |
|---|---|
| `predict_proba(crops)` | Larik probabilitas kelas positif (setelah temperature scaling bila ada). **Dipakai oleh temporal engine** |
| `predict(crop)` | `(label, confidence)` untuk keperluan tampilan |

Pembungkus membaca ambang dan `pre_version` dari `metadata.json`, dan **menolak berjalan** jika `pre_version` tidak sama dengan `PRE_VERSION` di `shared/preprocessing.py`.

### Uji paritas (WAJIB lulus sebelum model dianggap siap)

Letakkan di `tests/`:

| Uji | Isi |
|---|---|
| T1 Paritas preprocessing | 20 gambar: hasil pipeline notebook dan `preprocess_roi` identik (`np.allclose`) |
| T2 Paritas model | Model dimuat dari disk memberi probabilitas sama dengan model di memori (toleransi 1e-5) |
| T3 Paritas extractor | Crop dari gambar wajah utuh yang dihasilkan notebook 02 sama dengan hasil `FaceMeshExtractor` yang dipakai aplikasi |
| T4 Metadata | Semua kunci wajib ada dan nilainya terisi |
| T5 Kontrak label | `closed=1` dan `yawn=1` konsisten antara manifest, model, dan pembungkus |

---

## 10. Pelaporan

### `reports/modelling_report.md` (disusun dari file JSON)

Kerangka: (1) ringkasan, (2) data dan audit, (3) metode, (4) hasil frame, (5) hasil per domain dan robustness, (6) hasil event, (7) benchmark, (8) keterbatasan, (9) keputusan dan penyimpangan. Setiap angka harus bisa ditelusuri ke file di `reports/metrics/`.

### `reports/decisions.md`

Satu entri per keputusan:

```
## YYYY-MM-DD: judul singkat
- Konteks:
- Keputusan:
- Alternatif yang dipertimbangkan:
- Dampak:
- Dibuat oleh: agent / manusia
```

### Pernyataan yang WAJIB ada di laporan

- Sistem adalah prototipe riset, bukan alat keselamatan bersertifikat.
- Kantuk yang diperagakan berbeda dari kantuk asli.
- Detail dataset yang tidak terverifikasi ditandai.
- Batasan jumlah subjek, domain, dan menit video negatif.

---

## 11. Jebakan dan Troubleshooting

| Gejala | Dugaan penyebab | Tindakan |
|---|---|---|
| Akurasi validasi ≥ 99% sangat cepat | Kebocoran, near-duplicate, atau jalan pintas domain | Jalankan ulang audit kebocoran, kontrol label teracak, baseline metadata-saja, cek split per grup |
| Validasi bagus, uji eksternal buruk | Pergeseran domain | Laporan per domain, augmentasi, cocokkan margin crop, standardisasi per gambar. **Jangan menyetel ke uji eksternal.** Pertimbangkan menambah data webcam sendiri (per orang) |
| Model selalu menebak `open` | Ketidakseimbangan, threshold, atau label terbalik | Cek class weight, kurva PR, dan verifikasi visual label |
| Recall bagus tetapi banyak alarm saat berkacamata | Silau terbaca tertutup | Augmentasi silau, negatif sulit, rincian per atribut |
| Metrik notebook berbeda dari aplikasi | Preprocessing berbeda, BGR vs RGB, interpolasi resize, margin crop, ekstraksi gagal | Jalankan T1-T3 |
| Training tidak konvergen | Learning rate, normalisasi, label terbalik | Overfit subset kecil, cek rentang input |
| Hasil tidak bisa diulang | Seed, determinisme, urutan data | Set seed, `enable_op_determinism`, urutan data deterministik |
| FaceMesh gagal pada gambar gelap atau inframerah | Keterbatasan detektor wajah | Catat cakupan, pakai data crop-saja, jangan dipaksa |
| Banyak alarm saat menunduk | Sudut kepala tidak dicek | Frame di atas batas pitch dianggap tidak valid dan menghentikan hitungan |
| Mulut terbaca menguap saat bicara | Negatif sulit kurang | Tambah negatif sulit, naikkan precision minimal, uji di video bicara |
| Alarm muncul sebelum mata tertutup menurut anotasi | Offset anotasi | Periksa anotasi, gunakan ε |
| Hasil event tidak cocok dengan simulasi | Logika temporal berbeda | Pastikan keduanya memakai `temporal_core.py` yang sama |
| Kinerja test jauh di bawah validasi | Overfit ke validasi atau kebocoran | Selidiki dan laporkan. Jangan menyetel dengan test |

---

## 12. Kapan Berhenti dan Bertanya ke Manusia

Berhenti dan tanyakan jika:

1. Struktur atau label dataset tidak bisa dipetakan dengan yakin (G1).
2. Uji kewarasan gagal dan penyebabnya tidak jelas.
3. Invarian kebocoran gagal dan perbaikannya mengubah ukuran data secara besar.
4. Dataset tidak punya cukup grup untuk split yang bermakna (< 5 grup per kelas per split).
5. Persetujuan perekaman tidak jelas.
6. Gate gagal dan satu-satunya jalan lanjut adalah melonggarkan kriteria.
7. Kamu tergoda memakai test atau uji eksternal untuk penyetelan.
8. Hasil sangat berbeda dari ekspektasi (terlalu bagus atau terlalu buruk) tanpa penjelasan.
9. Diperlukan keputusan di luar bab 3 (framework, ambang final, peran dataset).

Format pertanyaan: sebutkan situasi, bukti (angka atau figur), opsi yang dipertimbangkan, dan rekomendasimu.

---

## 13. Checklist Akhir

**Data**
- [ ] Tiga dataset diaudit, lisensi dan sitasi dicatat (G1)
- [ ] Pemetaan label diverifikasi visual
- [ ] Uji konfounding domain-label dilakukan
- [ ] Duplikat dibuang, split per grup, uji eksternal disisihkan
- [ ] Semua invarian bab 5.3 lolos, `leakage_audit.json` ada (G2)

**Model**
- [ ] Baseline (EAR/MAR, Random Forest, MLP landmark) dengan cakupan dilaporkan (G3)
- [ ] Uji kewarasan (overfit kecil, label teracak) lolos
- [ ] Eye CNN dan Mouth CNN dilatih dengan tangga eksperimen dan 3 seed (G4)
- [ ] Model dipilih dengan aturan bab 8, threshold dari validasi
- [ ] Model terpromosi ke `models/*_v1/` dengan `metadata.json`

**Evaluasi**
- [ ] Test dan eksternal dibuka sekali di notebook 06 (G5)
- [ ] CI berkelompok, per domain, kalibrasi, robustness, analisis kesalahan
- [ ] Perbandingan dengan baseline memakai bootstrap berpasangan
- [ ] Evaluasi event: konfigurasi dari orang-`dev`, laporan di orang-`test` (G6)
- [ ] Benchmark kecepatan (G7)

**Handoff dan laporan**
- [ ] Uji paritas T1-T5 lolos
- [ ] `temporal_core.py` dipakai bersama oleh notebook 07 dan aplikasi
- [ ] `modelling_report.md` dan `decisions.md` lengkap, semua angka dari file
- [ ] Semua notebook bisa dijalankan ulang dari atas ke bawah
- [ ] Tidak ada data mentah atau kunci rahasia di repositori

---

## Lampiran A: Kerangka Kode

Kerangka ini titik awal, bukan hasil akhir. Uji dan sesuaikan sebelum dipakai.

### Preprocessing (`shared/preprocessing.py`)

```python
import cv2
import numpy as np

PRE_VERSION = "pre_v1"

def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)   # BGR atau gray
    if img is None:
        raise ValueError(f"Gagal membaca {path}")
    return img

def pad_to_square(gray):
    h, w = gray.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(gray, top, s - h - top, left, s - w - left,
                              cv2.BORDER_REPLICATE)

def to_uint8_64(img, size=64):
    """Tahap yang dicache di crops_*.npz (sebelum normalisasi)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)     # BGR, bukan RGB
    img = pad_to_square(img)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

def normalize(gray_uint8, per_image_norm=True):
    x = gray_uint8.astype("float32") / 255.0
    if per_image_norm:
        x = (x - x.mean()) / (x.std() + 1e-6)
    return x[..., None]

def preprocess_roi(img, size=64, per_image_norm=True):
    """Satu-satunya jalur preprocessing, dipakai notebook DAN aplikasi."""
    return normalize(to_uint8_64(img, size), per_image_norm)
```

### Split berkelompok

```python
from sklearn.model_selection import StratifiedGroupKFold

def make_split(df, seed=42, n_splits=7):
    strata = df["label"].astype(int).astype(str) + "_" + df["domain"]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(df, strata, groups=df["group_id"])]
    df = df.copy()
    df["split"] = "train"
    df.iloc[folds[0], df.columns.get_loc("split")] = "test"
    df.iloc[folds[1], df.columns.get_loc("split")] = "val"
    return df
```

Setelah split, **wajib** memeriksa bahwa tidak ada `group_id` di lebih dari satu split dan proporsi kelas wajar.

### Klaster near-duplicate (pHash 64-bit, ambang ≤ 3)

```python
from collections import defaultdict
import imagehash
from PIL import Image

def phash_int(path):
    h = imagehash.phash(Image.open(path).convert("L"))   # hash 64-bit
    return int(str(h), 16)

def near_dup_clusters(hashes, thr=3, n_seg=4, max_bucket=500):
    """Pigeonhole: jika Hamming <= thr < n_seg, minimal satu segmen identik."""
    seg_bits = 64 // n_seg
    mask = (1 << seg_bits) - 1
    buckets = [defaultdict(list) for _ in range(n_seg)]
    for i, h in enumerate(hashes):
        for s in range(n_seg):
            buckets[s][(h >> (s * seg_bits)) & mask].append(i)
    parent = list(range(len(hashes)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for s in range(n_seg):
        for idxs in buckets[s].values():
            if len(idxs) > max_bucket:      # bucket sangat besar: tinjau manual
                continue
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[b]
                    if bin(hashes[i] ^ hashes[j]).count("1") <= thr:
                        parent[find(i)] = find(j)
    return [find(i) for i in range(len(hashes))]
```

Bucket yang dilewati karena terlalu besar harus dilaporkan (misalnya banyak gambar hampir seragam).

### Arsitektur CNN dan training (Keras)

```python
from tensorflow import keras
from tensorflow.keras import layers as L

def build_cnn(input_shape=(64, 64, 1), filters=(16, 32, 64), dropout=0.3):
    inp = keras.Input(shape=input_shape)
    x = inp
    for f in filters:
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPool2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(32, activation="relu")(x)
    x = L.Dropout(dropout)(x)
    out = L.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)

def class_weights(y_train):
    n, n1 = len(y_train), int(y_train.sum())
    n0 = n - n1
    return {0: n / (2 * n0), 1: n / (2 * n1)}

model = build_cnn()
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(curve="PR", name="pr_auc"),
             keras.metrics.AUC(name="roc_auc")])
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max",
                                  patience=8, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max",
                                      factor=0.5, patience=3, min_lr=1e-5)]
# model.fit(train_ds, validation_data=val_ds, epochs=60,
#           class_weight=class_weights(y_train), callbacks=callbacks)
```

### Metrik, threshold, kalibrasi, bootstrap (`shared/metrics.py`)

```python
import numpy as np
from sklearn.metrics import precision_recall_curve
from scipy.optimize import minimize_scalar

def select_threshold(y, p, p_min=0.90):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]               # selaraskan dengan thr
    ok = prec >= p_min
    if ok.any():
        i = int(np.argmax(np.where(ok, rec, -1)))
        return float(thr[i]), "recall_at_precision"
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.argmax(f1))]), "f1_max_fallback"

def ece(y, p, n_bins=10):
    idx = np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)

def fit_temperature(p, y, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    z = np.log(p / (1 - p))
    nll = lambda T: np.mean(np.logaddexp(0, z / T) - y * (z / T))
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)

def group_bootstrap_ci(y, p, groups, metric_fn, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        try:
            vals.append(metric_fn(y[idx], p[idx]))
        except ValueError:                      # resample satu-kelas
            continue
    return np.percentile(vals, [2.5, 97.5]), len(vals)
```

### Logika temporal murni dan pencocokan event (`shared/temporal_core.py`)

```python
import numpy as np

def aggregate_eye(p_left, p_right):
    """D13. NaN berarti mata tidak valid."""
    vals = [v for v in (p_left, p_right) if v == v]    # buang NaN
    return float(np.mean(vals)) if vals else float("nan")

def simulate(p_series, fps, thr, hold_s, gap_tol=2, cooldown_s=5.0):
    """p_series: probabilitas positif per frame, NaN bila frame tidak valid
    (wajah hilang atau menunduk melewati batas). Mengembalikan waktu alarm (detik)."""
    need = int(round(hold_s * fps))
    run = gap = 0
    alarms, cool_until = [], -1.0
    for i, p in enumerate(p_series):
        t = i / fps
        if p != p:                               # frame tidak valid: reset langsung
            run = gap = 0
            continue
        if p >= thr:
            run += 1
            gap = 0
        elif run > 0 and gap < gap_tol:          # toleransi celah pendek
            gap += 1
        else:
            run = gap = 0
        if run >= need and t >= cool_until:
            alarms.append(t)
            cool_until = t + cooldown_s
            run = gap = 0
    return alarms

def match_events(gt, alarms, hold_s, eps=0.1, tol=1.0):
    """gt: daftar (start, end) kejadian POSITIF. alarms: waktu alarm terurut.
    Mengembalikan (delays, missed_idx, false_alarms)."""
    matched = {}
    delays, missed = [], []
    for k, (s, e) in enumerate(gt):
        cands = [i for i, a in enumerate(alarms)
                 if i not in matched and s + hold_s - eps <= a <= e + tol]
        if cands:
            matched[cands[0]] = k
            delays.append(alarms[cands[0]] - s)
        else:
            missed.append(k)
    in_window = lambda a: any(s <= a <= e + tol for s, e in gt)
    false_alarms = [a for i, a in enumerate(alarms)
                    if i not in matched and not in_window(a)]
    return delays, missed, false_alarms
```

Logika di `simulate` harus **identik** dengan yang dipakai `realtime/temporal_engine.py`. Jika aplikasi menambah perilaku (misalnya tampilan, suara), pisahkan dari logika keputusan.

### Laju alarm palsu dengan CI Poisson eksak

```python
from scipy.stats import chi2

def fp_rate_ci(k, hours, alpha=0.05):
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2 / hours
    hi = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2 / hours
    return k / hours, lo, hi
```

---

## Lampiran B: Templat Tabel Hasil

### Tabel metrik model (level frame)

| Model | Subset | n+ / n- | PR-AUC (CI 95%) | Precision | Recall | F1 | ECE |
|---|---|---|---|---|---|---|---|
| EAR/MAR threshold | irisan landmark | ? | ? | ? | ? | ? | - |
| Random Forest | irisan landmark | ? | ? | ? | ? | ? | ? |
| MLP landmark | irisan landmark | ? | ? | ? | ? | ? | ? |
| CNN kustom | irisan landmark | ? | ? | ? | ? | ? | ? |
| CNN kustom | seluruh test | ? | ? | ? | ? | ? | ? |
| CNN kustom | uji eksternal | ? | ? | ? | ? | ? | ? |

### Tabel per domain

| Domain | n grup | PR-AUC (CI) | Recall | Precision |
|---|---|---|---|---|
| ir_eye | ? | ? | ? | ? |
| rgb_eye | ? | ? | ? | ? |
| rgb_face | ? | ? | ? | ? |
| webcam | ? | ? | ? | ? |

### Tabel eksperimen durasi (event-level, orang-test)

| Hold time | Threshold | Recall kejadian | Delay median (p90) | Alarm palsu (jumlah / menit negatif) | Laju per jam (CI) |
|---|---|---|---|---|---|
| 1,0 detik | ? | ? | ? | ? | ? |
| 1,5 detik | ? | ? | ? | ? | ? |
| 2,0 detik | ? | ? | ? | ? | ? |

### Tabel robustness

| Gangguan | Ringan | Sedang | Berat |
|---|---|---|---|
| Kecerahan | ΔPR-AUC | ΔPR-AUC | ΔPR-AUC |
| Blur | ? | ? | ? |
| Pergeseran crop | ? | ? | ? |
| Silau | ? | ? | ? |
| (dan seterusnya) | ? | ? | ? |

### Tabel benchmark

| Komponen | Median (ms) | p95 (ms) |
|---|---|---|
| FaceMesh | ? | ? |
| Preprocessing | ? | ? |
| Eye CNN (2 crop) | ? | ? |
| Mouth CNN | ? | ? |
| Total per frame | ? | ? |
| FPS pipeline | ? | - |
