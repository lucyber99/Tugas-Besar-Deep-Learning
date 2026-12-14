# Baseline Reproduksi — JointMatch (EMNLP 2023)

Folder ini berisi implementasi dan dokumentasi *baseline* reproduksi dari paper:
> **JointMatch: A Unified Approach for Diverse and Collaborative Pseudo-Labeling to Semi-Supervised Text Classification**  
> Henry Peng Zou & Cornelia Caragea (*EMNLP 2023*)

File utama: [`JointMatch_Baseline_AGNews.ipynb`](./JointMatch_Baseline_AGNews.ipynb)

---

## 1. Gambaran Umum

Notebook baseline ini mereproduksi metode utama yang diusulkan penulis, yaitu **JointMatch**, pada tugas *Semi-Supervised Text Classification* (SSTC). Fokus utama reproduksi adalah memastikan mekanisme pelatihan dua jaringan kolaboratif (*Adaptive Local Thresholding*, *Cross-Labeling*, dan *Weighted Disagreement & Agreement Update*) berjalan sesuai protokol paper dan kode resmi penulis.

**Target Kinerja Reproduksi (Tabel 3 Paper — AG News, 10 label/kelas):**
* **Accuracy Paper:** `87,68% ± 0,5` → Ambang capaian (`≥ 95%`): **`≥ 83,30%`**
* **Macro-F1 Paper:** `87,64% ± 0,5` → Ambang capaian (`≥ 95%`): **`≥ 83,26%`**

---

## 2. Komponen yang Dipilih pada Baseline

### A. Pemilihan Model & Dataset
* **Model yang Direproduksi:** **JointMatch** (model terbaik yang diusulkan pada paper) dengan *backbone* dua jaringan `bert-base-uncased` yang diinisialisasi secara berbeda ($f$ dan $g$).
* **Dataset yang Dipilih:** **AG News** (klasifikasi topik berita 4 kelas: *World*, *Sports*, *Business*, *Sci/Tech*) dari repositori resmi penulis (`HenryPengZou/JointMatch/data/ag_news`). AG News dipilih karena merupakan *benchmark* utama dengan performa tertinggi dan paling stabil (`±0,5%`) di Tabel 3 paper, sekaligus menjadi dataset acuan yang digunakan penulis untuk analisis komponen di Section 4 paper.

### B. Pembagian Data & Augmentasi
* **`train.csv` (`20.000` baris / `5.000` per kelas):** pada setiap *seed*, dibagi secara acak per kelas (`train_split`) menjadi:
  * **Data Berlabel (*Labeled*):** `10` sampel per kelas (`40` sampel total).
  * **Data Tak Berlabel (*Unlabeled*):** `4.990` sampel per kelas (`19.960` sampel total).
* **`dev.csv` (`8.000` baris / `2.000` per kelas):** digunakan untuk validasi berkala dan penentuan *early stopping*.
* **`test.csv` (`7.600` baris / `1.900` per kelas):** digunakan untuk pengujian akhir pada model terbaik.
* **Augmentasi Teks:**
  * *Weak Augmentation $\alpha(\cdot)$:* kolom `synonym_aug` (substitusi 30% kata dengan sinonim WordNet).
  * *Strong Augmentation $A(\cdot)$:* kolom `back_translation` (terjemahan Inggris → Jerman → Inggris).
  * *Online Stochastic Augmentation:* substitusi sinonim WordNet tambahan sebesar `5%` (`aug_p = 0.05`) saat pembentukan *batch* di `MyCollator`.

---

## 3. Konfigurasi Baseline

Seluruh *hyperparameter* dan protokol evaluasi disamakan dengan Tabel 10 (Appendix A paper) serta `panel_main.py` pada kode resmi penulis:

| Parameter | Nilai | Keterangan |
| :--- | :---: | :--- |
| `backbone` | `bert-base-uncased` | Arsitektur *pre-trained encoder* untuk kedua jaringan |
| `num_nets` | `2` | Jumlah jaringan yang saling melatih ($f$ dan $g$) |
| `n_labeled_per_class` ($N_c$) | `10` | Jumlah data berlabel per kelas |
| `batch_size` ($B$) | `8` | Ukuran *mini-batch* data berlabel & tak berlabel |
| `ul_ratio` ($\mu$) | `10` | Jumlah *step* data tak berlabel untuk setiap 1 *step* data berlabel |
| `optimizer` & `lr` | `AdamW` (`1e-5`, `eps=1e-8`) | Optimizer terpisah untuk masing-masing jaringan |
| `weight_u_loss` ($w_u$) | `1.0` | Bobot *unsupervised consistency loss* |
| `psl_threshold_h` ($\tau$) | `0.98` | *Threshold* dasar untuk seleksi *pseudo-label* |
| `adaptive_threshold` | `True` | Penyesuaian *threshold* lokal per kelas berbasis EMA |
| `ema_momentum` ($\lambda$) | `0.9` | Faktor *decay* EMA status belajar tiap kelas |
| `cross_labeling` | `True` | Pertukaran *pseudo-label* antar jaringan pasangan |
| `weight_disagreement` | `True` | Pembobotan sampel *disagreement* dan *agreement* |
| `disagree_weight` ($\delta$) | `0.9` | Bobot sampel *disagreement* (`0.1` untuk sampel *agreement*) |
| `ema_mode` | `False` | EMA bobot model (`False` untuk AG News sesuai konfigurasi resmi) |
| `max_length` | `255` | Panjang maksimum tokenisasi `BertTokenizer` |
| `val_interval` | `25` | Frekuensi evaluasi validasi (setiap 25 *step*) |
| `early_stop_tolerance` | `10` | Batas *early stopping* jika `acc_val` tidak meningkat |
| `seeds` | `[0, 1, 2, 3, 4]` | 5 kali *run* untuk melaporkan `Mean ± Std` (`ddof=0`) |

---

## 4. Perbedaan Baseline Ini dengan Paper Aslinya

Perbedaan antara yang dikerjakan pada baseline ini dibandingkan isi paper aslinya terbagi menjadi tiga poin berikut:

### A. Cakupan Dataset dan Metode Pembanding
* **Pada Paper Asli:** Penulis menguji JointMatch pada 6 dataset (3 dataset utama: AG News, Yahoo! Answer, IMDB; serta 3 dataset tambahan: Empathetic Dialogues, GoEmotions, Hurricane), melakukan eksperimen variasi jumlah label (`5` s.d. `1000`), melakukan *ablation study*, dan membandingkannya terhadap beberapa metode pendahulu (BERT, UDA, MixText, FixMatch, SAT, FreeMatch, SoftMatch).
* **Pada Baseline Ini:** Fokus diarahkan pada reproduksi **satu model utama terbaik (JointMatch)** menggunakan **satu dataset benchmark utama (AG News, 10 label/kelas, 5 seed)** dengan protokol pengujian yang sebanding (*apple-to-apple*) terhadap angka Tabel 3 paper.

### B. Penyelarasan terhadap Implementasi Kode Resmi vs Notasi Paper
Agar hasil evaluasi sebanding dengan angka yang dilaporkan penulis, notebook baseline ini mengikuti perilaku **kode resmi penulis (`main.py` & `dataloader.py`)**, yang memiliki beberapa perbedaan detail teknis dibanding penulisan persamaan di naskah paper:
1. **Definisi *Disagreement*:** Di Persamaan (4) paper, *disagreement* ditulis sebagai perbedaan kelas prediksi antar model ($\hat{q}_b^f \neq \hat{q}_b^g$). Pada kode resmi dan baseline ini, *disagreement* dihitung menggunakan `logical_xor` pada *confidence mask* (apakah hanya salah satu model yang melewati *threshold*).
2. **Urutan Pembaruan Bobot:** Di Algoritma 1 paper, fungsi objektif $\mathcal{L}_s + w_u \mathcal{L}_u$ ditulis dalam satu pembaruan gabungan. Pada kode resmi dan baseline ini, pembaruan dilakukan berurutan: `1×` *supervised update* diikuti `10×` (`ul_ratio`) *unsupervised update*.
3. **Estimasi Status Kelas Bersama (`cw_avg_prob`):** Vektor EMA status belajar kelas digunakan bersama (*shared*) oleh kedua jaringan di dalam *loop* pelatihan.
4. **Augmentasi Berlapis pada Collator:** Selain kolom `synonym_aug` (30%) dan `back_translation` di CSV, `MyCollator` juga menambahkan *stochastic synonym replacement* sebesar 5% setiap pembentukan *batch* latih.

### C. Penyesuaian Teknis untuk Lingkungan Google Colab (Tanpa Mengubah Algoritma)
* **Konsolidasi Modul:** Menggabungkan kode yang semula tersebar di beberapa file `.py` menjadi satu notebook berurutan (10 bagian, 15 cell kode) dengan seluruh `import` dikumpulkan dalam satu cell (`Cell 2`).
* **Kompatibilitas Pustaka Terbaru:** Menyesuaikan opsi `pandas >= 2.0` (`display.precision`), menghapus impor pustaka tak terpakai (`tweet-preprocessor`), memperbaiki tipe boolean pada parameter `weight_disagreement`, serta menginisialisasi objek `SynonymAug` satu kali agar tidak membebani CPU.
* **Otomatisasi Cache & Pelaporan:** Mengunduh dataset resmi otomatis ke *cache* Google Drive, membersihkan VRAM GPU antar *seed*, menghitung persentase capaian terhadap target paper, dan menyimpan grafik evaluasi secara otomatis.

---

## 5. Urutan Pekerjaan di Dalam Notebook & Cara Menjalankan

### Diagram Alur Proses Reproduksi Baseline

![Alur Proses Reproduksi Baseline JointMatch (EMNLP 2023)](./alur_reproduksi_baseline.jpg)

### Rincian Bagian Notebook
1. **Bagian 1 (`Cell 1–3`):** Instalasi pustaka, import seluruh modul (`Cell 2`), *mount* Google Drive, deteksi GPU, dan definisi `CONFIG`.
2. **Bagian 2 (`Cell 4`):** Mengunduh dan memuat `train.csv`, `dev.csv`, serta `test.csv` resmi AG News.
3. **Bagian 3 (`Cell 5`):** Validasi teks dan fungsi `train_split` untuk membagi data berlabel (40 sampel) dan tak berlabel (19.960 sampel).
4. **Bagian 4 (`Cell 6`):** Penyiapan kolom *weak/strong augmentation* dan objek *online* `SynonymAug(aug_p=0.05)`.
5. **Bagian 5 (`Cell 7–8`):** Definisi `SEMIDataset`, `SEMINoAugDataset`, `MyCollator`, dan pembentukan `DataLoader`.
6. **Bagian 6 (`Cell 9–10`):** Definisi arsitektur dua jaringan `NetGroup` beserta fungsi `ce_loss` dan `consistency_loss`.
7. **Bagian 7 (`Cell 11`):** Implementasi 3 komponen inti JointMatch (*Adaptive Local Thresholding*, *Cross-Labeling*, *Weighted Disagreement & Agreement*).
8. **Bagian 8 (`Cell 12–13`):** Fungsi evaluasi *ensemble softmax*, *training loop* per *seed*, dan *early stopping*.
9. **Bagian 9 (`Cell 14`):** Eksekusi 5 *seed*, perhitungan `Mean ± Std`, dan pengecekan ambang kinerja `≥ 95%`.
10. **Bagian 10 (`Cell 15`):** Pembuatan dan penyimpanan 4 grafik evaluasi (`learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, `confmat_norm.png`) beserta file CSV ringkasan.

### Cara Menjalankan
1. Buka [`JointMatch_Baseline_AGNews.ipynb`](./JointMatch_Baseline_AGNews.ipynb) di Google Colab dengan Runtime **GPU** (L4 / A100 / T4).
2. Jalankan berurutan dari **`Cell 1` hingga `Cell 15`**.
3. Hasil evaluasi, *checkpoint* terbaik tiap *seed*, tabel CSV, dan grafik akan tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/baseline_jointmatch_agnews/`.

---

## 6. Hasil Reproduksi Baseline

Eksekusi penuh 5 *seed* (`[0, 1, 2, 3, 4]`) pada Google Colab Pro (**GPU NVIDIA L4**, PyTorch `2.14.1+cu130`) selesai dalam total waktu **~184,7 menit (~3 jam 5 menit)**.

### A. Perbandingan Ringkas vs Paper (Tabel 3 — Test Set 7.600 Sampel)

| Metrik | Paper (Tabel 3) | Hasil Baseline (5 Seed) | Selisih | Capaian | Status Ambang (`≥ 95%`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Test Accuracy** | 87,68% ± 0,50% | **86,93% ± 1,08%** | −0,75% | **99,14%** | **TERCAPAI** |
| **Test Macro-F1** | 87,64% ± 0,50% | **86,91% ± 1,07%** | −0,73% | **99,16%** | **TERCAPAI** |

### B. Rincian Hasil per Seed

| Seed | Best Step | Best Val Acc | Test Accuracy | Test Macro-F1 | Durasi (menit) | Akurasi per Kelas (`World / Sports / Business / Sci-Tech`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 675 | 87,19% | 86,95% | 86,97% | 61,45 | `85,3% / 97,3% / 80,8% / 84,3%` |
| 1 | 150 | 85,04% | 84,86% | 84,86% | 27,06 | `86,9% / 96,1% / 74,4% / 82,1%` |
| **2** | **200** | **87,51%** | **87,88%** | **87,84%** | **30,57** | **`85,3% / 97,7% / 80,6% / 87,8%`** |
| 3 | 275 | 87,59% | 87,36% | 87,27% | 35,07 | `85,8% / 97,4% / 76,4% / 89,8%` |
| 4 | 200 | 87,92% | 87,59% | 87,60% | 30,51 | `85,9% / 96,8% / 82,6% / 85,1%` |
| **Rata-rata** | **300** | **87,05%** | **86,93% ± 1,08%** | **86,91% ± 1,07%** | **36,93** *(total 184,66)* | **`85,8% / 97,1% / 79,0% / 85,8%`** |

### C. Analisis Singkat Hasil

* **Seed Terbaik:** **Seed 2** menghasilkan performa tertinggi dengan Test Accuracy **`87,88%`** dan Macro-F1 **`87,84%`** (sedikit melampaui rata-rata paper `87,68%`).
* **Analisis Selisih & Variansi:** Selisih kecil rata-rata (`−0,75%`) serta standar deviasi yang sedikit lebih besar (`±1,08%` vs `±0,50%`) terutama dipengaruhi oleh **Seed 1** (`84,86%`), yang mengalami *early stopping* lebih awal (`best_step = 150`) dengan akurasi kelas *Business* turun ke `74,4%`, selain perbedaan versi perangkat keras/pustaka (PyTorch `2.14` + NVIDIA L4 dibanding PyTorch `1.12` + RTX A5000 pada paper).
* **Pola Kesulitan Antar Kelas:** Kelas **Sports** paling mudah diklasifikasikan (rata-rata `97,1%`), sedangkan kelas **Business** paling sulit (rata-rata `79,0%`) karena sering tumpang tindih secara topik dengan *Sci/Tech* dan *World*.

