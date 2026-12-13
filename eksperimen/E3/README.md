# E3 — (judul eksperimen)

**Penanggung jawab:** (nama / NIM)

Folder ini berisi satu eksperimen modifikasi terhadap baseline JointMatch
(`../baseline/JointMatch_Baseline_AGNews.ipynb`).

---

## 1. Rancangan Eksperimen

| Item | Isi |
| :--- | :--- |
| Kategori | (isi) |
| Yang dilakukan baseline | (isi) |
| Perubahan kami | (isi) |
| Lokasi kode yang diubah | (isi: cell / fungsi / baris) |
| `CONFIG["exp_name"]` | `E3_(isi)` |
| Alasan / hipotesis | (isi: masalah di baseline dan metrik yang diharapkan naik) |

**Aturan:** ubah satu hal saja; `seeds` (`[0, 1, 2, 3, 4]`) dan pembagian data tetap sama dengan baseline.

---

## 2. Cara Menjalankan

1. Buka [`E3.ipynb`](./E3.ipynb) di Google Colab dengan Runtime **GPU** (L4 / A100 / T4).
2. Jalankan berurutan dari cell pertama hingga terakhir (semua notebook mandiri, tidak bergantung file lain di repository).
3. Hasil tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/E3_(isi)/`.
4. Salin CSV hasil (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke [`hasil/`](./hasil/). File bobot `.pt` tidak di-*commit*.

---

## 3. Hasil

| Metrik | Baseline (5 seed) | E3 (5 seed) | Selisih |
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
