# Replikasi JointMatch: Klasifikasi Teks Semi-Supervised pada AG News

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.

Repositori ini berisi reimplementasi dan reproduksi metode **JointMatch** untuk tugas *Semi-Supervised Text Classification* (SSTC) pada dataset **AG News** (4 kelas topik berita dengan hanya 10 data berlabel per kelas). Sebagai **baseline**, kami mereproduksi model utama **JointMatch** berbasis dua jaringan `bert-base-uncased` yang saling melatih melalui tiga mekanisme inti—*Adaptive Local Thresholding*, *Cross-Labeling*, dan *Weighted Disagreement & Agreement Update*—mengikuti protokol pengujian 5 *seed* pada paper dan kode resmi penulis, sebelum dilakukan eksperimen modifikasi lanjutan untuk menguji potensi peningkatan kinerja terhadap baseline.

---

## Daftar Anggota Kelompok

| No | Nama | NIM | Bagian | Eksperimen |
| :---: | :--- | :--- | :---: | :--- |
| 1 | Devina | 123140036 | E1 | Warm-up bobot unsupervised loss (`E1_unsupervised_loss_warmup`) |
| 2 | Muhammad Rafiq Ridho | 123140197 | E2 | Bobot kontinu per-sampel berbasis confidence dan konsistensi temporal |
| 3 | (isi) | (isi) | E3 | (isi keterangan eksperimen yang dilakukan) |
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
| E2 | Pembobotan *Loss* | Bobot biner *mask* XOR/AND (`0,9` / `0,1`) | **E2a:** bobot kontinu berbasis *confidence* aktual kedua jaringan (*True Agreement* `0,15–0,30`, *True Disagreement* `0,30–0,90`); **E2b:** + memori keandalan temporal $R_t(\text{idx})$ | Pada baseline, sampel *agreement* bersih hanya berbobot `0,1` sementara *XOR* ber-*confidence* rendah langsung berbobot `0,9` (memicu *drop* Seed 1 & kelas *Business*); diharapkan Acc/F1 naik & `std` menyempit | Muhammad Rafiq Ridho | **E2a (5 seed):** Acc `87,98 ± 0,34%` (`+1,05%`, `std −0,74%`), F1 `87,95 ± 0,36%` (`+1,05%`), *Business* `81,62%` (`+2,66%`), menang 5/5 seed. **E2a Ensemble:** Acc `89,16%`, F1 `89,13%`. **E2b:** *(menunggu hasil)*. [Rincian](eksperimen/E2/README.md) |
| E3 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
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
| E2a — Confidence-Guided Soft Weighting (rata-rata 5 seed) | 87,98% ± 0,34% | 87,95% ± 0,36% | Tercapai (accuracy 100,34%, Macro-F1 100,36%; +1,05% vs baseline) |
| E2a — Confidence-Guided Soft Weighting (ensemble 5 seed) | 89,16% | 89,13% | Tercapai (accuracy 101,69%, Macro-F1 101,70%; +2,23% vs baseline) |
| E2b — Temporal Consistency Weighting (5 seed) | (isi) | (isi) | (isi) |
| E3 — (isi) | (isi) | (isi) | (isi) |
| E4 — (isi) | (isi) | (isi) | (isi) |
| E5 — (isi) | (isi) | (isi) | (isi) |
