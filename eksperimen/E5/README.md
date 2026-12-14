# E5 — Label Smoothing pada Unsupervised Consistency Loss

**Penanggung jawab:** Bonifasius Ezra Mariano / 123140196

Folder ini berisi satu eksperimen modifikasi terhadap baseline JointMatch
(`../baseline/JointMatch_Baseline_AGNews.ipynb`).

---

## 1. Rancangan Eksperimen

| Item | Isi |
| :--- | :--- |
| Kategori | Fungsi Loss (*Unsupervised Consistency Loss*) |
| Yang dilakukan baseline | Menggunakan *hard one-hot pseudo-label* ($\hat{q}_b \in \{0, 1\}^C$) dengan *standard Cross-Entropy* pada `consistency_loss` tanpa *smoothing* ($\epsilon = 0$). |
| Perubahan kami | Menerapkan *label smoothing* sebesar $\epsilon = 0{,}1$ pada target *pseudo-label* di `consistency_loss`: $q_{\text{smooth}} = (1 - \epsilon)\hat{q}_b + \frac{\epsilon}{C}$ (untuk $C = 4$ kelas AG News, vektor target berubah dari `[1, 0, 0, 0]` menjadi `[0,925, 0,025, 0,025, 0,025]`). *Supervised loss* pada data berlabel, *adaptive thresholding*, *cross-labeling*, bobot *disagreement*, optimizer, augmentasi, serta *seed* tetap sama dengan baseline. |
| Lokasi kode yang diubah | `Cell 3` (`CONFIG["exp_name"]` dan `CONFIG["label_smoothing"] = 0.1`), `Cell 10` (fungsi `consistency_loss`), dan `Cell 13` (penerusan `label_smoothing` ke `consistency_loss` di `train_one_run`). |
| `CONFIG["exp_name"]` | `E5_label_smoothing_consistency` |
| Alasan / hipotesis | Hasil baseline menunjukkan kualitas *pseudo-label* yang lolos *threshold* mentok di ~89–90% (`pseudo_label_quantity_quality.png`), sehingga ~10–11% *pseudo-label* keliru (*confirmation bias*). Selain itu, kelas *Business* menjadi titik lemah utama dengan akurasi 79% (17% salah diprediksi sebagai *Sci/Tech* pada `confmat_norm.png`) dan variansi antar *seed* cukup lebar (`±1,08%`, dipengaruhi Seed 1 sebesar `84,86%`). *Hard one-hot* memaksa model terlalu yakin (*overconfident*) pada *pseudo-label* yang salah. Dengan *label smoothing* ($\epsilon = 0{,}1$) pada *consistency loss*, penalti dari *pseudo-label* keliru diharapkan teredam sehingga **Test Accuracy** dan **Test Macro-F1** meningkat melampaui baseline (`86,93%` / `86,91%`), akurasi kelas *Business* membaik, dan standar deviasi antar *seed* mengecil. |

**Aturan:** ubah satu hal saja; `seeds` (`[0, 1, 2, 3, 4]`) dan pembagian data tetap sama dengan baseline.

### Detail Perubahan Kode di [`E5.ipynb`](./E5.ipynb)

Modifikasi hanya menyentuh **3 bagian** berikut (dataset AG News, pembagian `10` label/kelas, augmentasi, arsitektur 2× `bert-base-uncased`, optimizer, *adaptive thresholding*, *cross-labeling*, *disagreement weight*, dan `seeds = [0, 1, 2, 3, 4]` tetap **100% sama dengan baseline**):

1. **`Cell 3` (`CONFIG`):**
   - Mengubah `"exp_name"` menjadi `"E5_label_smoothing_consistency"` agar direktori output terpisah dari baseline.
   - Menambahkan parameter `"label_smoothing": 0.1`.
2. **`Cell 10` (fungsi `consistency_loss`):**
   - Menambahkan argumen opsional `label_smoothing=0.0`.
   - Saat `loss_type != "mse"` dan `label_smoothing > 0.0`, target *one-hot* dihaluskan sebelum masuk `ce_loss`:
     ```python
     num_classes = target.size(-1)
     target = (1.0 - label_smoothing) * target + (label_smoothing / num_classes)
     ```
   - Fungsi `ce_loss` dan *supervised loss* pada data berlabel tidak diubah.
3. **`Cell 13` (fungsi `train_one_run`):**
   - Meneruskan `label_smoothing=config.get("label_smoothing", 0.0)` saat memanggil `consistency_loss(...)`.

---

## 2. Cara Menjalankan

1. Buka [`E5.ipynb`](./E5.ipynb) di Google Colab dengan Runtime **GPU** (L4 / A100 / T4).
2. Jalankan berurutan dari cell pertama hingga terakhir (semua notebook mandiri, tidak bergantung file lain di repository).
3. Hasil tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/E5_label_smoothing_consistency/`.
4. Salin CSV hasil (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke [`hasil/`](./hasil/). File bobot `.pt` tidak di-*commit*.

---

## 3. Hasil

Eksekusi penuh 5 *seed* (`[0, 1, 2, 3, 4]`) dilakukan di Kaggle GPU (total durasi `413,26` menit / ~6 jam 53 menit, rata-rata `82,65` menit per *seed*).

| Metrik | Paper (Tabel 3) | Baseline (5 seed) | E5 (5 seed) | Selisih vs Baseline | Capaian vs Paper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 87,68% ± 0,50% | 86,93% ± 1,08% | **87,61% ± 0,49%** | **+0,68%** *(std −0,59%)* | **99,92%** |
| **Test Macro-F1** | 87,64% ± 0,50% | 86,91% ± 1,07% | **87,59% ± 0,51%** | **+0,68%** *(std −0,56%)* | **99,95%** |

Rincian per seed:

| Seed | Best Step | Best Val Acc | Test Accuracy | Test Macro-F1 | Durasi (menit) | Akurasi per Kelas (`World / Sports / Business / Sci-Tech`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 325 | 86,78% | 87,51% | 87,53% | 77,85 | `86,1% / 96,5% / 87,2% / 80,3%` |
| **1** | **700** | **87,96%** | **88,37%** | **88,35%** | **125,58** | **`85,4% / 98,1% / 81,3% / 88,7%`** |
| 2 | 325 | 86,76% | 86,84% | 86,75% | 77,55 | `87,4% / 97,8% / 78,0% / 84,2%` |
| 3 | 150 | 87,66% | 87,57% | 87,57% | 54,64 | `84,7% / 96,9% / 80,1% / 88,6%` |
| 4 | 325 | 87,86% | 87,78% | 87,76% | 77,64 | `85,7% / 97,5% / 80,3% / 87,6%` |
| **Rata-rata** | **365** | **87,40%** | **87,61% ± 0,49%** | **87,59% ± 0,51%** | **82,65** *(total 413,26)* | **`85,9% / 97,4% / 81,4% / 85,9%`** |

Berkas di [`hasil/`](./hasil/): `summary_avgrun.csv`, `summary_per_seed.csv`, `training_statistics_seed0.csv` s.d. `training_statistics_seed4.csv`, `config_used.json`, `learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, dan `confmat_norm.png`.

---

## 4. Analisis

- **Peningkatan Kinerja & Kedekatan dengan Paper:** Menambahkan *label smoothing* ($\epsilon = 0{,}1$) pada `consistency_loss` menaikkan rata-rata **Test Accuracy** dari `86,93%` menjadi **`87,61%` (`+0,68%`)** dan **Test Macro-F1** dari `86,91%` menjadi **`87,59%` (`+0,68%`)**. Hasil ini nyaris menyamai target Tabel 3 paper (`87,68%` / `87,64%`) dengan capaian **`99,92%`** (Accuracy) dan **`99,95%`** (Macro-F1), bahkan **Seed 1** (`88,37%`) dan **Seed 4** (`87,78%`) melampaui rata-rata paper.
- **Penurunan Variansi Secara Drastis (Lebih Stabil):** Standar deviasi antar *seed* menyusut lebih dari setengahnya, dari `±1,08%` menjadi **`±0,49%`** (sedikit lebih rendah dari paper `±0,50%`). E5 mengungguli baseline pada **4 dari 5 seed** (Seed 0, 1, 3, 4). Dampak terbesar terlihat pada **Seed 1** — yang sebelumnya menjadi titik terlemah baseline (`84,86%`, *early stop* prematur di step 150) berubah menjadi *seed* terbaik E5 (**`88,37%`**, naik **`+3,51%`**, belajar stabil hingga step 700).
- **Perbaikan pada Kelas Terlemah (`Business`):** Sesuai hipotesis, rata-rata akurasi kelas **Business** naik signifikan dari `79,0%` (baseline) menjadi **`81,4%` (`+2,4%`)**. Pada `confmat_norm.png`, misklasifikasi *Business → Sci/Tech* turun dari `17%` menjadi **`15%`** dan *Business → World* turun dari `4%` menjadi **`3%`**, sementara kelas *Sports* (`97,4%`), *World* (`85,9%`), dan *Sci/Tech* (`85,9%`) tetap terjaga atau sedikit meningkat.
- **Mekanisme Seleksi *Pseudo-Label* Lebih Selektif & Terkalibrasi:** Pada `pseudo_label_quantity_quality.png` (Seed 0), *label smoothing* menjaga kepercayaan prediksi model agar tidak ekstrem (*overconfident*), sehingga rasio data *unlabeled* yang lolos *threshold* $\tau = 0{,}98$ tertahan lebih selektif di **~55–60%** (dibanding baseline ~75–83%), sementara kualitas/akurasi *pseudo-label* tetap tinggi di **~90–91%**. Efek kalibrasi ini efektif meredam *confirmation bias* dari ~10% *pseudo-label* yang keliru.
- **Kasus Penurunan di Seed 2:** Satu-satunya *seed* yang lebih rendah dari baseline adalah Seed 2 (`86,84%` vs `87,88%`, selisih `−1,04%`), kemungkinan karena kombinasi *label smoothing* dan *threshold* ketat `0,98` menahan sebagian *pseudo-label* benar yang sebenarnya bermanfaat pada *split* awal Seed 2.

---

## 5. Keterbatasan

- **Satu Nilai Hyperparameter $\epsilon$:** Eksperimen hanya menguji satu nilai *label smoothing* (`0,1`); belum dilakukan pencarian nilai optimal (mis. `0,05` atau `0,15`) maupun penyesuaian bersama *threshold* $\tau$ (karena *label smoothing* menurunkan *peak confidence* sehingga rasio lolos *threshold* ikut turun ke ~55–60%).
- **Satu Dataset & Skenario 10-Shot:** Pengujian terbatas pada dataset AG News (4 kelas, 10 label/kelas, 5 *seed*). Efektivitas pada dataset dengan jumlah kelas jauh lebih banyak (seperti Yahoo! Answer atau GoEmotions) belum diuji.
- **Perbedaan Lingkungan Eksekusi:** E5 dijalankan di Kaggle GPU (total ~413 menit), sedangkan baseline dijalankan di Google Colab NVIDIA L4 (~185 menit), sehingga sedikit perbedaan numerik *floating-point* dari perangkat keras/versi CUDA tetap mungkin ada di luar efek algoritma.
