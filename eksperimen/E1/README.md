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

Eksperimen E1 telah dijalankan penuh pada **5 seed (`[0, 1, 2, 3, 4]`)** menggunakan **Google Colab NVIDIA A100-SXM4-40GB** (PyTorch `2.14.1+cu130`, total durasi **91,06 menit**).

| Metrik | Baseline (5 seed, L4) | E1 (5 seed, A100) | Selisih vs Baseline |
| :--- | :---: | :---: | :---: |
| Test Accuracy | 86,93% ± 1,08% | **87,64% ± 0,50%** | **+0,71%** (std −0,58%) |
| Test Macro-F1 | 86,91% ± 1,07% | **87,64% ± 0,51%** | **+0,73%** (std −0,56%) |

Capaian terhadap angka paper JointMatch (Accuracy `87,68%`, Macro-F1 `87,64%`): **99,96%** (Accuracy) dan **100,00%** (Macro-F1) — status **TERCAPAI** (`>= 95%`).

Rincian per seed:

| Seed | Best Step | Best Val Acc | Test Accuracy | Test Macro-F1 | $\Delta$ Acc vs Baseline | Durasi (menit) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 175 | 87,85% | 87,63% | 87,65% | +0,68% | 17,18 |
| 1 | 275 | 88,12% | **88,25%** | **88,22%** | **+3,39%** | 20,74 |
| 2 | 75 | 86,54% | 86,76% | 86,74% | −1,12% | 12,97 |
| 3 | 375 | 88,05% | 87,99% | 88,01% | +0,63% | 24,48 |
| 4 | 150 | 87,90% | 87,58% | 87,57% | −0,01% | 15,69 |

Berkas di [`hasil/`](./hasil/):
- `learning_curves.png`
- `pseudo_label_quantity_quality.png`
- `classwise_pseudo_labels.png`
- `confmat_norm.png`
- *(Catatan: berkas CSV `summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`, dan `config_used.json` tersimpan di Google Drive `MyDrive/JointMatch_TubesDL/results/E1_unsupervised_loss_warmup/`.)*

---

## 4. Analisis

- **Peningkatan rata-rata & penyempitan variansi:** *Warm-up* linear bobot *unsupervised loss* selama 100 *optimizer steps* meningkatkan rata-rata Test Accuracy sebesar **+0,71 poin persentase** (`86,93% → 87,64%`) dan Test Macro-F1 sebesar **+0,73 poin persentase** (`86,91% → 87,64%`), sekaligus memangkas simpangan baku hampir setengahnya (`1,08% → 0,50%`).
- **Pemulihan Seed 1:** Perubahan terbesar terjadi pada **Seed 1**, di mana akurasi naik dari `84,86%` (*baseline*, *best step* 150) menjadi **`88,25%`** (**`+3,39%`**, *best step* 275). Hal ini konsisten dengan hipotesis awal bahwa menahan kontribusi *pseudo-label* pada tahap awal pelatihan mencegah model terkunci pada *pseudo-label* yang keliru.
- **Performa per kelas (rata-rata 5 seed):**
  - *World*: `85,84% → 86,40%` (`+0,56%`)
  - *Sports*: `97,06% → 97,14%` (`+0,08%`)
  - *Business*: `78,96% → 83,24%` (**`+4,28%`**)
  - *Sci/Tech*: `85,82% → 83,78%` (`−2,04%`)
  Kenaikan paling signifikan terjadi pada kelas terlemah *Business* (`+4,28%`), meski terdapat sedikit penurunan pada *Sci/Tech* (`−2,04%`).

---

## 5. Keterbatasan

- Evaluasi menggunakan satu dataset (AG News), lima seed, dan satu durasi *warm-up* (`100` *optimizer steps*).
- Training E1 dijalankan pada **Google Colab NVIDIA A100-SXM4-40GB**, sedangkan *baseline* resmi pada repositori dijalankan pada **Google Colab NVIDIA L4**. Perbedaan perangkat keras dan versi CUDA/PyTorch (`2.14.1+cu130`) berpotensi memengaruhi urutan numerik pelatihan sehingga perbandingan lintas-GPU perlu dimaknai secara hati-hati.
