# E5 — Label Smoothing pada Unsupervised Consistency Loss

**Penanggung jawab:** (nama / NIM)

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

| Metrik | Baseline (5 seed) | E5 (5 seed) | Selisih |
| :--- | :---: | :---: | :---: |
| Test Accuracy | 86,93% ± 1,08% | (isi) | (isi) |
| Test Macro-F1 | 86,91% ± 1,07% | (isi) | (isi) |

Rincian per seed:

| Seed | Best Step | Test Accuracy | Test Macro-F1 |
| :---: | :---: | :---: | :---: |
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

Berkas di [`hasil/`](./hasil/): (isi daftar file)

---

## 4. Analisis

- (isi: mengapa hasil naik/turun, bandingkan dengan baseline dan dengan angka paper)

---

## 5. Keterbatasan

- (isi: batasan eksperimen, misalnya satu dataset, satu hipotesis, jumlah seed)
