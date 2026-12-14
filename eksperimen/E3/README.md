# E3 — Stabilized & Retuned JointMatch (AG News, 10-shot)

**Penanggung jawab:** Andryano (`E3`)

Folder ini berisi eksperimen modifikasi stabilisasi training dan retuning hyperparameter terhadap baseline JointMatch
(`../baseline/JointMatch_Baseline_AGNews.ipynb`), termasuk varian `E3-a-stabilized.ipynb`, `E3-b-stabilized-retuned.ipynb`, dan `E3-lite-config-retune.ipynb`.

---

## 1. Rancangan Eksperimen (`E3-a-stabilized`)

| Item | Isi |
| :--- | :--- |
| Kategori | Stabilisasi training (Model EMA + Gradient Clipping + Patience) |
| Yang dilakukan baseline | Tanpa EMA bobot model (`ema_mode=False`), tanpa gradient clipping, `early_stop_tolerance=10` |
| Perubahan kami | `ema_mode=True` (`model_ema_decay=0.999`), `grad_clip=1.0`, `early_stop_tolerance=20`; hyperparameter paper lain tetap (`lr=1e-5`, `ul_ratio=10`, `psl_threshold_h=0.98`, `ema_momentum=0.9`, `disagree_weight=0.9`, `weight_decay=0.01`, tanpa LR scheduler) |
| Lokasi kode yang diubah | `E3-a-stabilized.ipynb` (Cell konfigurasi, loop training, dan evaluasi EMA) |
| `CONFIG["exp_name"]` | `E3-a-stabilized` |
| Alasan / hipotesis | Mengurangi variansi antar-seed dan mencegah fluktuasi/collapse pada training semi-supervised dengan tetap mempertahankan hyperparameter paper |

**Aturan:** pembagian data dan seed (`[0, 1]` untuk screening; `[0, 1, 2, 3, 4]` untuk final) tetap sama dengan baseline.

---

## 2. Cara Menjalankan

1. Buka [`E3-a-stabilized.ipynb`](./E3-a-stabilized.ipynb) di Google Colab / Kaggle dengan Runtime **GPU** (T4 / L4 / A100).
2. Jalankan berurutan dari cell pertama hingga terakhir (notebook mandiri).
3. Hasil tersimpan otomatis di `results/E3-a-stabilized/`.
4. Salin CSV hasil (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke [`Hasil-E3-a-stabilized/`](./Hasil-E3-a-stabilized/). File bobot `.pt` tidak di-*commit*.

---

## 3. Hasil (`E3-a-stabilized` — Screening 2 Seed, Kaggle Tesla T4)

| Metrik | Baseline (5 seed) | E3-a-stabilized (2 seed) | Selisih |
| :--- | :---: | :---: | :---: |
| Test Accuracy | 86,93% ± 1,08% | **88,15% ± 0,02%** | **+1,22%** |
| Test Macro-F1 | 86,91% ± 1,07% | **88,17% ± 0,02%** | **+1,26%** |

Rincian per seed:

| Seed | Best Step | Best Dev Acc | Best Dev F1 | Test Accuracy | Test Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 375 | 88,24% | 88,27% | 88,12% | 88,15% |
| 1 | 375 | 88,25% | 88,26% | 88,17% | 88,18% |

Berkas di [`Hasil-E3-a-stabilized/`](./Hasil-E3-a-stabilized/):
- `config_used.json`
- `summary_per_seed.csv`
- `summary_avgrun.csv`
- `training_statistics_seed0.csv`, `training_statistics_seed1.csv`
- `learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, `confmat_norm.png`

---

## 4. Analisis

- Penambahan `ema_mode=True` (`model_ema_decay=0.999`), `grad_clip=1.0`, dan `early_stop_tolerance=20` berhasil menstabilkan training pada kedua seed screening (`std` hanya `0,02%`) dan melampaui baik baseline (`86,93%`) maupun angka paper (`87,68%` / `87,64%`, capaian `100,53%` / `100,60%`).
- Kedua seed mencapai `best_step=375` tanpa mengalami *class collapse*.

---

## 5. Keterbatasan

- Hasil `E3-a-stabilized` saat ini masih tahap `screening` (2 seed: `[0, 1]`) pada GPU Kaggle Tesla T4; perlu dilanjutkan ke `run_stage="full"` (5 seed) untuk perbandingan penuh.
