# E1 — Warm-up Bobot Unsupervised Loss JointMatch

**Penanggung jawab:** (nama / NIM)

Folder ini berisi satu eksperimen modifikasi terhadap baseline JointMatch
([notebook baseline](../../baseline/JointMatch_Baseline_AGNews.ipynb)).

---

## 1. Rancangan Eksperimen

| Item | Isi |
| :--- | :--- |
| Kategori | Jadwal bobot unsupervised loss |
| Yang dilakukan baseline | Bobot unsupervised loss tetap 1,0. |
| Perubahan kami | Bobot naik linear dari 0,0 ke 1,0 selama 100 update optimizer per model, kemudian tetap 1,0. |
| Lokasi kode yang diubah | Cell 3 untuk konfigurasi dan Cell 13 untuk penerapan di `train_one_run`. |
| `CONFIG["exp_name"]` | `E1_unsupervised_loss_warmup` |
| Alasan / hipotesis | Mengurangi pengaruh pseudo-label yang keliru di awal training diharapkan meningkatkan Macro-F1. |

Seed `[0, 1, 2, 3, 4]` dan pembagian data mengikuti baseline. Bobot dihitung sebelum update unsupervised dengan rumus `min(1.0, optimizer_steps / 100)`. Setiap pemanggilan `NetGroup.update` menambah satu update per model, baik supervised maupun unsupervised. Karena update pertama menggunakan data berlabel, bobot pada update unsupervised pertama adalah 0,01.

CSV training mencatat `optimizer_steps` dan bobot saat titik validasi. Interval validasi baseline tetap 25 iterasi supervised. Dengan 10 update unsupervised per iterasi, titik validasi setelah 25 iterasi sudah melewati akhir warm-up.

---

## 2. Cara Menjalankan

1. Buka [`E1.ipynb`](./E1.ipynb) di Google Colab dengan Runtime **GPU** (L4 / A100 / T4).
2. Jalankan berurutan dari cell pertama hingga terakhir (semua notebook mandiri, tidak bergantung file lain di repository).
3. Hasil tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/E1_unsupervised_loss_warmup/`.
4. Salin CSV hasil (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke [`hasil/`](./hasil/). File bobot `.pt` tidak di-*commit*.

---

## 3. Hasil

Training E1 belum dijalankan.

| Metrik | Baseline (5 seed) | E1 (5 seed) | Selisih |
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

Berkas di [`hasil/`](./hasil/): Belum ada hasil training E1.

---

## 4. Analisis

- Bandingkan Macro-F1 dan akurasi per seed dengan baseline. Laporkan rata-rata ± standar deviasi dan selisih dalam poin persentase.

---

## 5. Keterbatasan

- Evaluasi menggunakan satu dataset, lima seed, dan satu durasi warm-up.
