# Replikasi JointMatch: Klasifikasi Teks Semi-Supervised pada AG News

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.

Repositori ini berisi reimplementasi dan reproduksi metode **JointMatch** untuk tugas *Semi-Supervised Text Classification* (SSTC) pada dataset **AG News** (4 kelas topik berita dengan hanya 10 data berlabel per kelas). Sebagai **baseline**, kami mereproduksi model utama **JointMatch** berbasis dua jaringan `bert-base-uncased` yang saling melatih melalui tiga mekanisme inti—*Adaptive Local Thresholding*, *Cross-Labeling*, dan *Weighted Disagreement & Agreement Update*—mengikuti protokol pengujian 5 *seed* pada paper dan kode resmi penulis, sebelum dilakukan eksperimen modifikasi lanjutan untuk menguji potensi peningkatan kinerja terhadap baseline.

---

## Daftar Anggota Kelompok

| No | Nama | NIM | Bagian | Eksperimen |
| :---: | :--- | :--- | :---: | :--- |
| 1 | Devina | 123140036 | E1 | Warm-up bobot unsupervised loss (`E1_unsupervised_loss_warmup`) |
| 2 | Muhammad Rafiq Ridho | 123140197 | E2 | Bobot kontinu per-sampel berbasis confidence dan konsistensi temporal |
| 3 | Andryano Shevchenko Limbong | 123140205 | E3 | Retune hyperparameter `CONFIG` (`E3-lite-config-retune`) |
| 4 | (isi) | (isi) | E4 | (isi keterangan eksperimen yang dilakukan) |
| 5 | Bonifasius Ezra Mariano | 123140196 | E5 | Label smoothing pada unsupervised consistency loss (`E5_label_smoothing_consistency`) |

---

## Paper yang Direproduksi

Zou, H. P., & Caragea, C. (2023). *JointMatch: A Unified Approach for Diverse and Collaborative Pseudo-Labeling to Semi-Supervised Text Classification*. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023), pp. 7290–7301. https://aclanthology.org/2023.emnlp-main.451/ (`arXiv:2310.14583`)

* **Kode penulis:** [HenryPengZou/JointMatch](https://github.com/HenryPengZou/JointMatch)
* **Yang direproduksi:** model utama **JointMatch** pada dataset benchmark **AG News** (4 kelas topik berita: *World*, *Sports*, *Business*, *Sci/Tech*) dengan pengaturan *10-shot* (`10` label per kelas, `5` *seed*).
* **Angka target (Tabel 3 paper):** Accuracy `87,68% ± 0,5`, Macro-F1 `87,64% ± 0,5`.
* **Ambang "Tercapai" (`≥ 95%` dari angka paper):** Accuracy `≥ 83,30%`, Macro-F1 `≥ 83,26%`.
* Dataset lain di paper (Yahoo! Answer, IMDB, Empathetic Dialogues, GoEmotions, Hurricane) dan model pembanding lama (UDA, MixText, FixMatch, SAT) tidak direproduksi penuh pada baseline; fokus diarahkan pada model terbaik yang diusulkan paper (**JointMatch**).
* Pemetaan bagian paper ke kode, beserta semua perbedaannya: [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

---

## Dataset

Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level Convolutional Networks for Text Classification*. Advances in Neural Information Processing Systems (NeurIPS 2015).

Notebook mengunduh langsung salinan dataset AG News (termasuk kolom augmentasi `synonym_aug` dan `back_translation`) dari repositori resmi penulis: `https://raw.githubusercontent.com/HenryPengZou/JointMatch/main/data/ag_news/` (sekitar 24 MB total, tidak disimpan di repository ini dan otomatis di-*cache* ke Google Drive).

| File | Jumlah / Kelas | Total Sampel | Dipakai Sebagai |
| :--- | :---: | :---: | :--- |
| `train.csv` | 5.000 | 20.000 | Di tiap *seed*: **10/kelas** (40) data latih berlabel + **4.990/kelas** (19.960) data latih tak berlabel |
| `dev.csv` | 2.000 | 8.000 | Data validasi & *early stopping* |
| `test.csv` | 1.900 | 7.600 | Data uji akhir |

---

## Struktur Repository

```text
Tugas-Besar-Deep-Learning/
├── README.md                                  # dokumen ini
├── PAPER_TO_CODE.md                           # peta bagian paper -> kode dan perbedaannya
├── .gitignore                                 # pengecualian file besar & folder internal
├── paper/                                     # paper rujukan
├── docs/                                      # bahan laporan dan presentasi
├── baseline/
│   ├── README.md                              # rincian konfigurasi & perbedaan baseline dengan paper
│   ├── JointMatch_Baseline_AGNews.ipynb       # baseline reproduksi paper (AG News, 5 seed)
│   └── hasil/                                 # metrik, riwayat latih, dan gambar baseline
└── eksperimen/
    ├── E1/                                    # satu folder per anggota
    │   ├── README.md                          # rancangan, hasil, dan analisis
    │   ├── E1.ipynb                           # salinan baseline dengan satu perubahan
    │   └── hasil/                             # metrik dan gambar hasil eksperimen
    └── E2/ … E5/
```

Semua notebook bersifat mandiri (tidak bergantung pada file lain di repository) dan dijalankan di Google Colab dengan GPU (L4 / A100 / T4).

---

## Baseline

[baseline/JointMatch_Baseline_AGNews.ipynb](baseline/JointMatch_Baseline_AGNews.ipynb) mengikuti kode resmi penulis (`panel_main.py`, `main.py`, `dataloader.py`, `netgroup.py`, `criterions.py`): PyTorch & HuggingFace Transformers, 2 jaringan `bert-base-uncased` berbeda inisialisasi ($f$ dan $g$), `AdamW` (`lr = 1e-5`, `eps = 1e-8`), `batch_size = 8`, `ul_ratio = 10`, `max_length = 255`, *weak augmentation* (`synonym_aug` 30% + *online* WordNet 5%), *strong augmentation* (`back_translation` EN→DE→EN), *adaptive local threshold* ($\tau = 0,98$, $\lambda = 0,9$), *cross-labeling*, *weighted disagreement & agreement* ($\delta = 0,9$), validasi tiap `25` *step* pada `dev.csv`, *early stopping* (`patience = 10`), dan evaluasi 5 *seed* (`0, 1, 2, 3, 4`). Penjelasan rincinya tersedia di [baseline/README.md](baseline/README.md).



## Eksperimen Tambahan

Tujuan: mencoba meningkatkan kinerja baseline. Setiap anggota mengusulkan dan mengerjakan satu eksperimen di foldernya sendiri (`eksperimen/E<n>/`), lalu mengisi kolom `(isi)`.

### Aturan Bersama
* Kerjakan di `eksperimen/E<n>/E<n>.ipynb`: salinan notebook baseline dengan mengubah `CONFIG["exp_name"] = "E<n>_..."` agar hasil tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/E<n>_.../`.
* Ubah satu hal saja; bagian lain, termasuk daftar *seed* (`[0, 1, 2, 3, 4]`) dan pembagian data, tetap sama dengan baseline.
* Salin file CSV (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke `eksperimen/E<n>/hasil/` (file bobot model `.pt` tidak di-*commit*).
* Bandingkan kinerja terhadap **baseline**, bukan hanya terhadap angka paper.
* Hasil yang tidak naik tetap dilaporkan secara jujur, beserta dugaan penyebabnya.

### Daftar Eksperimen

| ID | Kategori | Yang Dilakukan Baseline | Perubahan Kami | Alasan / Hipotesis | PIC | Hasil |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| E1 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E2 | Pembobotan *Loss* | Bobot biner *mask* XOR/AND (`0,9` / `0,1`) | **E2a_L4:** bobot kontinu berbasis *confidence* aktual (*True Agreement* `0,15–0,30`, *True Disagreement* `0,30–0,90`); **E2b_L4:** + memori keandalan temporal per-sampel $R_t(\text{idx})$ (EMA *margin* & konsistensi kelas, $\beta = 0,80$) | Pada baseline L4, sampel *agreement* bersih hanya berbobot `0,1` sementara *XOR* ber-*confidence* rendah/fluktuatif langsung berbobot `0,9` (memicu *drop* Seed 1 `84,86%` & kelas *Business*); diharapkan Acc/F1 naik & `std` menyempit | Muhammad Rafiq Ridho | **Semua di Colab L4 (3 seed `[1,0,2]` vs Base L4 `86,56 ± 1,26%`):** **E2a_L4:** Acc `86,89 ± 0,96%` (`+0,32%`), F1 `86,85 ± 0,98%` (`+0,29%`), *Business* `79,70%` (`+1,10%`). **E2b_L4:** Acc **`88,20 ± 0,31%`** (**`+1,64%`**, `std −0,96%`), F1 **`88,19 ± 0,32%`** (**`+1,63%`**), *Business* **`82,27%`** (**`+3,67%`**), menang 3/3 seed atas Base & E2a. [Rincian](eksperimen/E2/README.md) |
| E3 | Retune Hyperparameter | `lr = 1e-5`, `ul_ratio = 10`, `psl_threshold_h = 0,98`, `ema_momentum = 0,9`, `disagree_weight = 0,9`, `early_stop_tolerance = 10`; tanpa scheduler/model EMA/gradient clipping | **`E3-lite-config-retune`:** `lr = 8e-6`, `ul_ratio = 12`, `psl_threshold_h = 0,97`, `ema_momentum = 0,95`, `disagree_weight = 0,85`, `early_stop_tolerance = 20`; hanya `CONFIG` (Cell 3), kode `NetGroup`/loss tetap | Seed 1 runtuh (`84,86%`, best step 150) dan variansi tinggi (`±1,08%`); retune konservatif diharapkan menaikkan mean dan menstabilkan tanpa mengubah algoritma | Andryano | **5 seed `[0..4]`, RTX 5060 Ti:** Acc **`87,48 ± 0,91%`** (`+0,55%` vs baseline `86,93 ± 1,08%`, `std −0,17%`), F1 **`87,49 ± 0,89%`** (`+0,58%`), *Business* `82,66%` (`+3,70%`), *Sci/Tech* `83,92%` (`−1,90%`); menang 3/5 seed Accuracy (4/5 F1). Belum mencapai target internal `≥88%`. [Notebook](eksperimen/E3/E3-lite-config-retune.ipynb) |
| E4 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E5 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |

**Catatan untuk pengisi:**
* **Yang Dilakukan Baseline:** tulis pengaturan baseline yang akan diubah (misalnya *"bobot disagreement tetap $\delta = 0,9$"*).
* **Perubahan Kami:** tulis tepatnya apa yang diganti dan nilai parameternya.
* **Alasan / Hipotesis:** tulis masalah di baseline yang ingin diperbaiki dan metrik yang diharapkan naik.
* **Hasil:** isi Accuracy & Macro-F1 (rata-rata ± std), lalu selisihnya terhadap baseline.
* Rincian (konfigurasi, tabel, kurva, analisis, keterbatasan) ditulis di `eksperimen/E<n>/README.md`.

---

## Hasil

Semua angka diukur pada *test set* AG News (`7.600` sampel), rata-rata `5` *seed* (`[0, 1, 2, 3, 4]`) kecuali disebutkan lain.

| Model | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Status vs Paper |
| :--- | :---: | :---: | :--- |
| Paper (Tabel 3 — JointMatch) | 87,68% ± 0,5 | 87,64% ± 0,5 | target |
| Baseline (JointMatch, 5 seed) | 86,93% ± 1,08% | 86,91% ± 1,07% | Tercapai (accuracy 99,14%, Macro-F1 99,16%) |
| E1 — (isi) | (isi) | (isi) | (isi) |
| E2a_L4 — Confidence-Guided Soft Weighting (3 seed `[1,0,2]`, Colab L4) | 86,89% ± 0,96% | 86,85% ± 0,98% | Tercapai (accuracy 99,10%, Macro-F1 99,10%; +0,32% vs baseline L4 3-seed) |
| E2b_L4 — Confidence + Temporal Consistency Weighting (3 seed `[1,0,2]`, Colab L4) | 88,20% ± 0,31% | 88,19% ± 0,32% | Tercapai (accuracy 100,60%, Macro-F1 100,63%; +1,64% vs baseline L4 3-seed) |
| E3-lite — Config Retune (5 seed `[0..4]`, RTX 5060 Ti) | 87,48% ± 0,91% | 87,49% ± 0,89% | Tercapai (accuracy 99,77%, Macro-F1 99,83%; +0,55% vs baseline; belum mencapai target internal ≥88%) |
| E4 — (isi) | (isi) | (isi) | (isi) |
| E5 — (isi) | (isi) | (isi) | (isi) |
