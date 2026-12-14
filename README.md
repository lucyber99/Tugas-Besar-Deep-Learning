# Replikasi JointMatch: Klasifikasi Teks Semi-Supervised pada AG News

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.

Repositori ini berisi reimplementasi dan reproduksi metode **JointMatch** untuk tugas *Semi-Supervised Text Classification* (SSTC) pada dataset **AG News** (4 kelas topik berita dengan hanya 10 data berlabel per kelas). Sebagai **baseline**, kami mereproduksi model utama **JointMatch** berbasis dua jaringan `bert-base-uncased` yang saling melatih melalui tiga mekanisme inti—*Adaptive Local Thresholding*, *Cross-Labeling*, dan *Weighted Disagreement & Agreement Update*—mengikuti protokol pengujian 5 *seed* pada paper dan kode resmi penulis, sebelum dilakukan eksperimen modifikasi lanjutan untuk menguji potensi peningkatan kinerja terhadap baseline.

---

## Daftar Anggota Kelompok

| No | Nama | NIM | Bagian | Eksperimen |
| :---: | :--- | :--- | :---: | :--- |
| 1 | Devina | 123140036 | E1 | Warm-up bobot unsupervised loss (`E1_unsupervised_loss_warmup`) |
| 2 | Muhammad Rafiq Ridho | 123140197 | E2 | Bobot kontinu per-sampel berbasis confidence dan konsistensi temporal |
| 3 | Andryano Shevchenko Limbong | 123140205 | E3 | Retune hyperparameter & stabilisasi training (`E3-lite-config-retune`, `E3-a-stabilized`, `E3-b-stabilized-retuned`) |
| 4 | Revolusi | 123140199 | E4 | *Soft thresholding* ala SoftMatch pada unsupervised consistency loss (`E4_softmatch_soft_threshold`) |
| 5 | Bonifasius Ezra Mariano | 123140196 | E5 | Label smoothing ($\epsilon = 0{,}1$) pada unsupervised consistency loss (`E5_label_smoothing_consistency`) |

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
├── LOG.md                                     # catatan perubahan kode & eksperimen
├── HOW_TO_RUN_NOTEBOOK.md                     # panduan menjalankan notebook (lokal/Colab)
├── HOW_TO_RUN_KAGGLE_E3A.md                   # panduan E3a di Kaggle + W&B
├── PLAN_ANDRYANO.md                           # rencana fase eksperimen E3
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
    ├── E3/                                    # eksperimen Andryano (beberapa varian)
    │   ├── E3-lite-config-retune.ipynb        # config-only retune
    │   ├── E3-a-stabilized.ipynb              # stabilisasi (EMA, grad clip, patience)
    │   ├── E3-b-stabilized-retuned.ipynb      # retune + stabilisasi (warmup + cosine)
    │   └── Hasil-E3-*/                        # hasil per varian
    └── E4/ … E5/
```

Semua notebook bersifat mandiri (tidak bergantung pada file lain di repository) dan dapat dijalankan di Google Colab atau Kaggle dengan GPU (L4 / A100 / T4).

---

## Baseline

[baseline/JointMatch_Baseline_AGNews.ipynb](baseline/JointMatch_Baseline_AGNews.ipynb) mengikuti kode resmi penulis (`panel_main.py`, `main.py`, `dataloader.py`, `netgroup.py`, `criterions.py`): PyTorch & HuggingFace Transformers, 2 jaringan `bert-base-uncased` berbeda inisialisasi ($f$ dan $g$), `AdamW` (`lr = 1e-5`, `eps = 1e-8`), `batch_size = 8`, `ul_ratio = 10`, `max_length = 255`, *weak augmentation* (`synonym_aug` 30% + *online* WordNet 5%), *strong augmentation* (`back_translation` EN→DE→EN), *adaptive local threshold* ($\tau = 0,98$, $\lambda = 0,9$), *cross-labeling*, *weighted disagreement & agreement* ($\delta = 0,9$), validasi tiap `25` *step* pada `dev.csv`, *early stopping* (`patience = 10`), dan evaluasi 5 *seed* (`0, 1, 2, 3, 4`). Penjelasan rincinya tersedia di [baseline/README.md](baseline/README.md).

Panduan menjalankan notebook secara lokal/Colab ada di [HOW_TO_RUN_NOTEBOOK.md](HOW_TO_RUN_NOTEBOOK.md). Khusus `E3-a-stabilized` di Kaggle + W&B: [HOW_TO_RUN_KAGGLE_E3A.md](HOW_TO_RUN_KAGGLE_E3A.md).



## Eksperimen Tambahan

Tujuan: mencoba meningkatkan kinerja baseline. Setiap anggota mengusulkan dan mengerjakan satu eksperimen di foldernya sendiri (`eksperimen/E<n>/`), lalu melengkapi kolom hasil pada tabel berikut.

> **Catatan E3:** E3 dipecah menjadi tiga notebook varian dengan folder hasil terpisah: `E3-lite-config-retune` (config-only), `E3-a-stabilized` (stabilisasi), dan `E3-b-stabilized-retuned` (retune + stabilisasi). `E3-a-stabilized` sudah menjalani screening 2 seed di Kaggle Tesla T4 dan **lolos gate dev** (mean dev `88,25%`), sehingga full 5 seed tinggal dijalankan. `E3-b-stabilized-retuned` sudah screening 2 seed di RTX 5060 Ti tetapi **gagal gate** karena Seed 1 collapse. Screening memakai seed `[0, 1]` dan keputusan gate memakai **dev**, bukan test.

### Aturan Bersama
* Kerjakan di notebook varian pada folder `eksperimen/E<n>/`; `CONFIG["exp_name"]` harus sama dengan nama notebook agar hasil tersimpan di `results/<exp_name>/` (Colab: `MyDrive/JointMatch_TubesDL/...`, Kaggle: `/kaggle/working/JointMatch_TubesDL/...`).
* Ubah satu hal saja; bagian lain, termasuk daftar *seed* (`[0, 1, 2, 3, 4]`) dan pembagian data, tetap sama dengan baseline.
* Salin file CSV (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke `eksperimen/E<n>/hasil/` (file bobot model `.pt` tidak di-*commit*).
* Bandingkan kinerja terhadap **baseline**, bukan hanya terhadap angka paper.
* Hasil yang tidak naik tetap dilaporkan secara jujur, beserta dugaan penyebabnya.

### Daftar Eksperimen

| ID | Kategori | Yang Dilakukan Baseline | Perubahan Kami | Alasan / Hipotesis | PIC | Hasil |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| E1 | Jadwal Bobot *Loss* | Bobot *unsupervised loss* tetap `weight_u_loss = 1,0` sejak awal training; tanpa warm-up | **`E1_unsupervised_loss_warmup`:** bobot naik linear `0 → 1,0` selama `unsup_warmup_steps = 100` optimizer update per model (`min(1.0, optimizer_steps / 100)`); perubahan di **Cell 3** dan **Cell 13** | Pseudo-label awal masih noisy; meredam bobot *unsupervised loss* di awal diharapkan menaikkan Macro-F1 dan menstabilkan training | Devina | **5 seed `[0..4]`, Colab A100:** Acc **`87,64 ± 0,50%`**, F1 **`87,64 ± 0,51%`** (`+0,71%`/`+0,73%` vs baseline; `std` menyempit); Seed 1 `88,25%` (`+3,39%`). [Notebook](eksperimen/E1/E1.ipynb) |
| E2 | Pembobotan *Loss* | Bobot biner *mask* XOR/AND (`0,9` / `0,1`) | **E2a_L4:** bobot kontinu berbasis *confidence* aktual (*True Agreement* `0,15–0,30`, *True Disagreement* `0,30–0,90`); **E2b_L4:** + memori keandalan temporal per-sampel $R_t(\text{idx})$ (EMA *margin* & konsistensi kelas, $\beta = 0,80$) | Pada baseline L4, sampel *agreement* bersih hanya berbobot `0,1` sementara *XOR* ber-*confidence* rendah/fluktuatif langsung berbobot `0,9` (memicu *drop* Seed 1 `84,86%` & kelas *Business*); diharapkan Acc/F1 naik & `std` menyempit | Muhammad Rafiq Ridho | **Semua di Colab L4 (3 seed `[1,0,2]` vs Base L4 `86,56 ± 1,26%`):** **E2a_L4:** Acc `86,89 ± 0,96%` (`+0,32%`), F1 `86,85 ± 0,98%` (`+0,29%`), *Business* `79,70%` (`+1,10%`). **E2b_L4:** Acc **`88,20 ± 0,31%`** (**`+1,64%`**, `std −0,96%`), F1 **`88,19 ± 0,32%`** (**`+1,63%`**), *Business* **`82,27%`** (**`+3,67%`**), menang 3/3 seed atas Base & E2a. [Rincian](eksperimen/E2/README.md) |
| E3 | Retune Hyperparameter | `lr = 1e-5`, `ul_ratio = 10`, `psl_threshold_h = 0,98`, `ema_momentum = 0,9`, `disagree_weight = 0,9`, `early_stop_tolerance = 10`; tanpa scheduler/model EMA/gradient clipping | **`E3-lite-config-retune`:** `lr = 8e-6`, `ul_ratio = 12`, `psl_threshold_h = 0,97`, `ema_momentum = 0,95`, `disagree_weight = 0,85`, `early_stop_tolerance = 20`; hanya `CONFIG` (Cell 3), kode `NetGroup`/loss tetap | Seed 1 runtuh (`84,86%`, best step 150) dan variansi tinggi (`±1,08%`); retune konservatif diharapkan menaikkan mean dan menstabilkan tanpa mengubah algoritma | Andryano | **5 seed `[0..4]`, RTX 5060 Ti:** Acc **`87,48 ± 0,91%`** (`+0,55%` vs baseline `86,93 ± 1,08%`, `std −0,17%`), F1 **`87,49 ± 0,89%`** (`+0,58%`), *Business* `82,66%` (`+3,70%`), *Sci/Tech* `83,92%` (`−1,90%`); menang 3/5 seed Accuracy (4/5 F1). Belum mencapai target internal `≥88%`. [Notebook](eksperimen/E3/E3-lite-config-retune.ipynb) |
| E3a | Stabilisasi Training | Tanpa model EMA/gradient clipping; `early_stop_tolerance = 10`; hyperparameter paper (`lr = 1e-5`, `ul_ratio = 10`, `psl_threshold_h = 0,98`, `ema_momentum = 0,9`, `disagree_weight = 0,9`) | **`E3-a-stabilized`:** `ema_mode = True`, `model_ema_decay = 0,999` (terpisah dari class EMA), `grad_clip = 1,0`, `early_stop_tolerance = 20`; nilai paper lain tetap; perubahan di `CONFIG`, `NetGroup`, dan training loop | Seed 1 runtuh (`84,86%`) dan variansi tinggi (`±1,08%`); model EMA + clipping + patience diharapkan menstabilkan tanpa retune hyperparameter | Andryano | **Screening 2 seed `[0,1]`, Kaggle Tesla T4:** Acc **`88,15 ± 0,02%`**, F1 **`88,17 ± 0,02%`**; Seed 0 `88,12/88,15%`, Seed 1 `88,17/88,18%`. Mean dev **`88,25%`** ≥ gate `87,72%` → **lolos screening**; full 5 seed belum dijalankan. [Notebook](eksperimen/E3/E3-a-stabilized.ipynb) |
| E3b | Retune + Stabilisasi | Hyperparameter paper + tanpa model EMA/gradient clipping/LR schedule | **`E3-b-stabilized-retuned`:** `lr = 8e-6`, `ul_ratio = 12`, `psl_threshold_h = 0,97`, `ema_momentum = 0,95`, `disagree_weight = 0,85`, `weight_decay = 0,02`, warmup `50` + cosine horizon `1000`; plus stabilisasi (`model_ema_decay = 0,999`, `grad_clip = 1,0`, `early_stop_tolerance = 20`) | Kandidat final untuk menembus target internal Accuracy & Macro-F1 `≥ 88%`; retune konservatif + stabilisasi untuk mengurangi noise pseudo-label dan variansi antar seed | Andryano | **Screening 2 seed `[0,1]`, RTX 5060 Ti:** Acc **`83,50 ± 4,33%`**, F1 **`83,72 ± 4,13%`**; Seed 0 `87,83/87,85%`, Seed 1 **`79,17/79,59%`**. Seed 1 collapse ke Sci/Tech (`cw_avg_prob` `97,7%` di step 100; pseudo-label acc `69,6% → 24,3%`). Mean dev `83,72%` < gate `87,72%` → **gagal screening**, full 5 seed tidak dijalankan. [Notebook](eksperimen/E3/E3-b-stabilized-retuned.ipynb) |
| E4 | Kualitas Pseudo-Label / *Thresholding* | *Gate* **hard mask** biner `u_psl_mask = max_probs.ge(tau * local_threshold[k])` (`tau = 0,98`); *unsupervised loss* dirata-ratakan dengan pembagi tetap `batch_size = B = 8` | **`E4_softmatch_soft_threshold`:** bobot kontinu *truncated Gaussian* ala SoftMatch `w_b = exp(-(p_b - mu_k)^2 / (2 sigma^2))` dengan `mu_k = tau * local_threshold[k]`, `sigma = 0,10`; loss diagregasi menurut massa bobot `sum(CE * w_b * w_disagree) / sum(w_b * w_disagree)`; *hard mask* tetap dipakai untuk `XOR`/`AND` dan statistik pseudo-label | Ambang `tau = 0,98` membuang hampir semua sampel di bawah *threshold* (kuantitas pseudo-label rendah) dan loss menyusut karena pembagi tetap `B`; SoftMatch menunjukkan *quantity–quality trade-off* lebih baik diselesaikan dengan pembobotan kontinu. Diharapkan Acc/F1 naik, kelas *Business* membaik, dan `std` menyempit | (isi nama) | **Run lokal 1 seed (seed 1, GPU 4 GB, 136,5 menit):** Acc `84,24%`, F1 `84,07%` vs baseline seed 1 `84,86%` → **−0,62%**; **hasil negatif — kolaps setelah step 50** (`psl_ratio` 0,002 → 0,945 sementara `acc_psl` 0,88 → 0,26). [Notebook](eksperimen/E4/E4.ipynb) · [Rincian + analisis](eksperimen/E4/README.md) · [hasil](eksperimen/E4/hasil/) |
| E5 | Fungsi Loss | Hard one-hot pseudo-label + standard CE pada `consistency_loss` ($\epsilon = 0$) | Tambah label smoothing $\epsilon = 0{,}1$ pada target `consistency_loss` (`Cell 3, 10, 13`) | Meredam *confirmation bias* dari ~10% pseudo-label salah, memperbaiki kelas *Business*, dan menekan variansi antar *seed* | Bonifasius Ezra Mariano | Acc `87,61% ± 0,49%` (+0,68%), F1 `87,59% ± 0,51%` (+0,68%) |

**Catatan:** Rincian konfigurasi, tabel, kurva, analisis, dan keterbatasan tiap eksperimen ada di `eksperimen/E<n>/README.md` masing-masing.

---

## Hasil

Semua angka diukur pada *test set* AG News (`7.600` sampel), rata-rata `5` *seed* (`[0, 1, 2, 3, 4]`) kecuali disebutkan lain.

| Model | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Status vs Paper |
| :--- | :---: | :---: | :--- |
| Paper (Tabel 3 — JointMatch) | 87,68% ± 0,5 | 87,64% ± 0,5 | target |
| Baseline (JointMatch, 5 seed) | 86,93% ± 1,08% | 86,91% ± 1,07% | Tercapai (accuracy 99,14%, Macro-F1 99,16%) |
| E1 — Unsupervised Loss Warm-up (5 seed `[0..4]`, Colab A100) | 87,64% ± 0,50% | 87,64% ± 0,51% | Tercapai (accuracy 99,96%, Macro-F1 100,00%; +0,71% vs baseline) |
| E2a_L4 — Confidence-Guided Soft Weighting (3 seed `[1,0,2]`, Colab L4) | 86,89% ± 0,96% | 86,85% ± 0,98% | Tercapai (accuracy 99,10%, Macro-F1 99,10%; +0,32% vs baseline L4 3-seed) |
| E2b_L4 — Confidence + Temporal Consistency Weighting (3 seed `[1,0,2]`, Colab L4) | 88,20% ± 0,31% | 88,19% ± 0,32% | Tercapai (accuracy 100,60%, Macro-F1 100,63%; +1,64% vs baseline L4 3-seed) |
| E3-lite — Config Retune (5 seed `[0..4]`, RTX 5060 Ti) | 87,48% ± 0,91% | 87,49% ± 0,89% | Tercapai (accuracy 99,77%, Macro-F1 99,83%; +0,55% vs baseline; belum mencapai target internal ≥88%) |
| E3a — Stabilized JointMatch (screening 2 seed `[0,1]`, Kaggle Tesla T4) | 88,15% ± 0,02% | 88,17% ± 0,02% | **Lolos gate dev**: mean dev `88,25%` ≥ `87,72%`; full 5 seed belum dijalankan |
| E3b — Stabilized + Retuned JointMatch (screening 2 seed `[0,1]`, RTX 5060 Ti) | 83,50% ± 4,33% | 83,72% ± 4,13% | **Gagal screening**: mean dev `83,72%` < gate `87,72%`; Seed 1 collapse ke Sci/Tech (test `79,17%`); full 5 seed tidak dijalankan |
| E4 — SoftMatch Soft Thresholding (`sigma = 0,10`, **1 seed** `[1]`, GPU 4 GB) | 84,24% *(1 seed, indikatif)* | 84,07% *(1 seed, indikatif)* | Tercapai (accuracy 96,08%, Macro-F1 95,93%) — tetapi **hasil negatif**: kolaps setelah step 50; belum 5 *seed* |
| E5 — Label Smoothing Consistency Loss ($\epsilon = 0{,}1$) | 87,61% ± 0,49% | 87,59% ± 0,51% | Tercapai (accuracy 99,92%, Macro-F1 99,95%; +0,68% vs baseline) |
