# E2 — Pembobotan Kontinu Per-Sampel Berbasis Keandalan (*Confidence* & Konsistensi Temporal)

**Penanggung jawab:** Muhammad Rafiq Ridho / 123140197

Folder ini berisi eksperimen modifikasi terhadap baseline JointMatch (`../../baseline/JointMatch_Baseline_AGNews.ipynb`) dengan dua variasi bertingkat:
* **`E2a.ipynb` (*Confidence-Guided Soft Weighting*):** pembobotan kontinu berbasis *confidence* aktual ($\max p$) kedua jaringan pada *batch* saat itu *(selesai 5 seed)*.
* **`E2b.ipynb` (*AUM-Inspired Temporal Consistency Weighting*):** memperluas `E2a` dengan memori keandalan temporal per-sampel $R_t(\text{idx})$ berbasis EMA *margin* ($p_{\text{top1}} - p_{\text{top2}}$) dan konsistensi prediksi kelas *(menunggu hasil selesai)*.

---

## 1. Rancangan Eksperimen

| Item | Isi |
| :--- | :--- |
| Kategori | Pembobotan *Unsupervised Loss* (*Disagreement & Reliability Weighting*) |
| Yang dilakukan baseline | Pembobotan biner berdasarkan *mask* XOR/AND: sampel yang hanya lolos *threshold* di satu jaringan (`XOR`) diberi bobot `0,9`, sedangkan sampel yang lolos di kedua jaringan (`AND`) diberi bobot `0,1` (termasuk jika keduanya lolos *threshold* namun berbeda kelas prediksi). |
| Perubahan kami (`E2a`) | Mengganti bobot biner (`0,9 / 0,1`) dengan bobot kontinu $w_{\text{base}}(f, g)$ berbasis *confidence* terkalibrasi di atas peluang acak ($\tilde{c} = \text{clamp}((\max p - 1/C)/(1 - 1/C), 0, 1)$):<br>• **True Agreement** (keduanya lolos *threshold* & prediksi kelas sama): bobot naik kontinu di rentang **`0,15 – 0,30`** sesuai rata-rata $\tilde{c}_f, \tilde{c}_g$.<br>• **True Disagreement** (`XOR` atau keduanya lolos *threshold* tetapi beda kelas): bobot diskalakan di rentang **`0,30 – 0,90`** oleh $\tilde{c}_{\text{peer}}$. |
| Perubahan kami (`E2b`) | Memakai $w_{\text{base}}(f, g)$ yang sama dengan `E2a`, lalu dimodulasi skor keandalan temporal per-sampel $R_t(\text{idx}) \in [0, 1]$ (EMA *margin* $p_{\text{top1}} - p_{\text{top2}}$ & konsistensi prediksi kelas): $w_b = w_{\text{base}}(f, g) \cdot (0{,}3 + 0{,}7 \cdot R_t(\text{idx}))$. |
| Lokasi kode yang diubah | `E2a.ipynb`: `Cell 3` (`CONFIG`), `Cell 11` (`compute_disagreement_weights`), `Cell 12–15` (logging `AND/XOR`, *paired diff*, & *Ensemble 5 Seed*).<br>`E2b.ipynb`: sama seperti `E2a` + `Cell 7` (`idx` sampel di `SEMIDataset`) & `TemporalReliabilityTracker` di `Cell 11`. |
| `CONFIG["exp_name"]` | `E2a_confidence_soft_weighting` & `E2b_temporal_reliability_weighting` |
| Alasan / hipotesis | Pada log baseline (`Seed 1`), saat *adaptive local threshold* turun ke `~0,58`, sampel ambigu dengan *confidence* rendah lolos di satu jaringan (`XOR`) dan langsung diberi bobot maksimum `0,9`, memicu penurunan tajam `acc_val` (`83,23% → 77,66%`) dan kelas *Business* (`74,4%`), sementara sampel *agreement* yang bersih justru hanya berbobot `0,1`. Pembobotan kontinu diharapkan menaikkan Accuracy & Macro-F1, mengangkat kelas *Business*, serta mempersempit standar deviasi antar *seed*. |

**Aturan:** seluruh komponen lain—dataset resmi, `train_split`, augmentasi, arsitektur `bert-base-uncased`, `lr = 1e-5`, `bs = 8`, `ul_ratio = 10`, *early stopping*, dan daftar `seeds = [0, 1, 2, 3, 4]`—dijaga **100% identik dengan baseline**.

---

## 2. Hasil

### A. Perbandingan Utama (`E2a` vs Baseline vs Paper — Test Set 7.600 Sampel)

| Model | Test Accuracy | Test Macro-F1 | Business Acc | $\Delta$ Acc vs Baseline | $\Delta$ Std vs Baseline | Capaian vs Paper (`87,68%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Paper (Tabel 3 — JointMatch) | 87,68% ± 0,50% | 87,64% ± 0,50% | — | — | — | 100,00% (Target) |
| Baseline Reproduksi (5 Seed) | 86,93% ± 1,08% | 86,91% ± 1,07% | 78,96% | — | — | 99,14% |
| **`E2a` — Rata-rata 5 Seed** | **`87,98% ± 0,34%`** | **`87,95% ± 0,36%`** | **`81,62%`** | **`+1,05%`** | **`−0,74%`** | **`100,34%`** |
| **`E2a` — Ensemble 5 Seed** | **`89,16%`** | **`89,13%`** | **`83,05%`** | **`+2,23%`** | — | **`101,69%`** |
| `E2b` — Rata-rata 5 Seed | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| `E2b` — Ensemble 5 Seed | (isi) | (isi) | (isi) | (isi) | — | (isi) |

### B. Rincian Berpasangan (*Paired Comparison*) per Seed — `E2a` vs Baseline

| Seed | Best Step | Baseline Acc | `E2a` Acc | $\Delta$ Acc | `E2a` Macro-F1 | Baseline Business | `E2a` Business | $\Delta$ Business | Durasi (A100) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 350 | 86,95% | **88,21%** | **`+1,26%`** | **88,21%** | 80,8% | **82,2%** | `+1,4%` | 23,48 m |
| 1 | 100 | 84,86% | **87,41%** | **`+2,55%`** | **87,34%** | 74,4% | **77,1%** | `+2,7%` | 13,86 m |
| 2 | 550 | 87,88% | **88,21%** | **`+0,33%`** | **88,20%** | 80,6% | **84,6%** | `+4,0%` | 30,79 m |
| 3 | 375 | 87,36% | **88,29%** | **`+0,93%`** | **88,29%** | 76,4% | **82,7%** | `+6,3%` | 24,19 m |
| 4 | 350 | 87,59% | **87,76%** | **`+0,17%`** | **87,73%** | 82,6% | 81,5% | `−1,1%` | 23,33 m |
| **Rata-rata** | **345** | **86,93% ± 1,08%** | **87,98% ± 0,34%** | **`+1,05%`** | **87,95% ± 0,36%** | **78,96%** | **81,62%** | **`+2,66%`** | **23,13 m** *(total 115,65 m)* |

Berkas di [`hasil/`](./hasil/): *(salin CSV, JSON, dan grafik PNG dari Drive setelah seluruh variasi selesai).*

---

## 3. Analisis (`E2a`)

1. **Peningkatan Konsisten di 5 dari 5 Seed (*100% Win Rate*):**
   `E2a` menaikkan rata-rata Test Accuracy sebesar **`+1,05%`** (`86,93% → 87,98%`) dan Test Macro-F1 sebesar **`+1,05%`** (`86,91% → 87,95%`) dengan seluruh 5 *seed* mencatat selisih positif (`+0,17%` s.d. `+2,55%`). Hal ini menunjukkan perbaikan yang sistematis, bukan kebetulan pada satu *seed* saja.
2. **Stabilitas Meningkat Tajam (`std` Menyempit >3× Lipat):**
   Standar deviasi turun drastis dari **`±1,08%`** menjadi **`±0,34%`** (`−0,74%`). Penyebab utamanya adalah terselamatkannya **Seed 1** yang di baseline anjlok ke `84,86%`, kini melonjak **`+2,55%`** ke **`87,41%`**. Dengan meredam bobot sampel *disagreement/XOR* ber-*confidence* rendah (dari `0,90` turun proporsional terhadap $\tilde{c}_{\text{peer}}$) sekaligus memperkuat *True Agreement* yang bersih (`0,15 – 0,30`), akumulasi *noise* di awal pelatihan berhasil dicegah.
3. **Lonjakan Akurasi pada Kelas Tersulit (*Business*):**
   Rata-rata akurasi kelas **Business** naik **`+2,66%`** (`78,96% → 81,62%`), dengan peningkatan terbesar pada Seed 3 (`+6,3%`) dan Seed 2 (`+4,0%`). Ini membuktikan bahwa membedakan *True Agreement* dari kasus "keduanya lolos *threshold* tapi berbeda kelas prediksi" efektif memperbaiki pemisahan topik yang saling tumpang tindih (*Business* vs *Sci/Tech* / *World*).
4. **Melampaui Angka Publikasi Paper (EMNLP 2023):**
   Rata-rata 5 *seed* `E2a` (**`87,98% ± 0,34%`**) melampaui angka resmi Tabel 3 paper (**`87,68% ± 0,50%`**) sebesar **`+0,30%`** dengan standar deviasi lebih kecil (`0,34%` vs `0,50%`). Pada evaluasi *post-hoc* **Ensemble 5 Seed**, akurasi mencapai **`89,16%`** (`+1,48%` di atas paper 10-shot, setara performa paper dengan 100 label/kelas yaitu `89,07%` di Tabel 5).

---

## 4. Keterbatasan

* **Satu Dataset Benchmark:** Pengujian baru dilakukan pada **AG News** (4 kelas, 10 label/kelas); generalisasi pada dataset dengan jumlah kelas jauh lebih banyak (seperti Yahoo! Answer atau GoEmotions) belum diuji.
* **Sifat Instan pada `E2a`:** `E2a` hanya memanfaatkan *confidence* pada *batch* saat itu tanpa riwayat prediksi lintas iterasi; potensi penyaringan *noise* temporal diuji lebih lanjut pada variasi `E2b`.
* **Biaya Inferensi *Ensemble* 5 Seed:** Hasil *Ensemble 5 Seed* (`89,16%`) menggabungkan probabilitas dari 5 *seed* (10 model BERT saat inferensi), sehingga perbandingan utama yang adil (*apple-to-apple*) tetap mengacu pada **Rata-rata 5 Seed (`87,98% ± 0,34%`)**.
