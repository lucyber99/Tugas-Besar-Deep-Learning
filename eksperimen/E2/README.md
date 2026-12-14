# E2 — Pembobotan Kontinu Per-Sampel Berbasis Keandalan (*Confidence* & Konsistensi Temporal)

**Penanggung jawab:** Muhammad Rafiq Ridho / `123140197`

Folder ini berisi eksperimen modifikasi bertingkat terhadap baseline **JointMatch** pada dataset **AG News** (*10-shot*, 4 kelas), di mana **seluruh pembandingan utama dijalankan pada perangkat keras yang sama persis (Google Colab GPU NVIDIA L4)** agar evaluasi bersifat 100% *apple-to-apple* dan bebas dari efek perbedaan GPU/CUDA:

* **`JointMatch_Baseline_AGNews_L4.ipynb` (*Baseline L4*):** salinan notebook baseline resmi yang dijalankan di Google Colab NVIDIA L4 (5 *seed* `[0, 1, 2, 3, 4]`; hasil tersimpan di [`hasil/baseline_L4/`](./hasil/baseline_L4/)).
* **`E2a_L4.ipynb` (*Confidence-Guided Soft Weighting*):** mengganti bobot biner `XOR/AND` (`0,9 / 0,1`) menjadi bobot kontinu berbasis *confidence* aktual ($\max p$) kedua jaringan pada *batch* saat itu *(selesai 3 seed berpasangan `[1, 0, 2]` di NVIDIA L4)*.
* **`E2b_L4.ipynb` (*Confidence + AUM-Inspired Temporal Consistency Weighting*):** memperluas `E2a_L4` dengan memori keandalan temporal per-sampel $R_t(\text{idx})$ berbasis EMA *margin* ($p_{\text{top1}} - p_{\text{top2}}$) dan konsistensi prediksi kelas lintas iterasi *(selesai 3 seed berpasangan `[1, 0, 2]` di NVIDIA L4)*.

---

## 1. Latar Belakang Masalah & Motivasi Eksperimen

Pada log pelatihan **Baseline L4**, ditemukan dua kelemahan utama pada mekanisme pembobotan *unsupervised loss* (`compute_disagreement_weights`):

1. **Pembobotan biner `XOR = 0,9` dan `AND = 0,1` terlalu kaku:**
   - Saat *adaptive local threshold* turun di fase awal pelatihan (misalnya pada **Seed 1** hingga `~0,58`), sampel ambigu dengan *confidence* relatif rendah yang lolos di salah satu jaringan (`XOR`) langsung diberi bobot maksimum **`0,9`**. Hal ini memicu akumulasi *pseudo-label noise* dan membuat *early stopping* berhenti terlalu cepat di **Seed 1** (`best_step = 150`, Test Accuracy hanya **`84,86%`**, kelas *Business* **`74,4%`**).
   - Sebaliknya, sampel yang disepakati kedua jaringan dengan *confidence* tinggi (`AND`) hanya diberi bobot **`0,1`**—bahkan kode baseline menyamakan kasus *"kedua jaringan lolos threshold dan kelasnya sama"* dengan *"kedua jaringan lolos threshold tetapi kelas prediksinya berbeda"*.
2. **Tidak ada memori kualitas sampel lintas iterasi:**
   - Pada `E2a`, penilaian keandalan sampel masih bersifat **sesaat (*instantaneous*)** hanya dari *batch* saat itu, sehingga sampel yang prediksinya sering berubah-ubah (*flip-flop*) antar-iterasi tetap dapat memperoleh bobot tinggi jika kebetulan sesaat memiliki *confidence* tinggi.

Berdasarkan masalah tersebut, eksperimen dirancang secara **bertingkat (*incremental ablation*)** dari **Baseline L4 → `E2a_L4` → `E2b_L4`** pada GPU dan *seed* yang sama persis (`[1, 0, 2]`), dimulai dari **Seed 1** sebagai kasus pencilan terburuk di baseline.

---

## 2. Rancangan & Detail Implementasi

### A. Ringkasan Konfigurasi Eksperimen

| Item | Keterangan |
| :--- | :--- |
| **Kategori** | Pembobotan *Unsupervised Loss* (*Confidence-Guided & Temporal Reliability Weighting*) |
| **Baseline (`JointMatch_Baseline_AGNews_L4.ipynb`)** | Bobot biner *mask*: `XOR = 0,90`, `AND = 0,10` (tanpa membedakan kesamaan kelas prediksi pada kelompok `AND`). |
| **Modifikasi Tahap 1 (`E2a_L4.ipynb`)** | Memisahkan ***True Agreement*** vs ***True Disagreement*** dan mengganti bobot biner dengan bobot kontinu $w_{\text{base}}(f, g)$ berbasis *confidence* terkalibrasi di atas peluang acak ($1/C$). |
| **Modifikasi Tahap 2 (`E2b_L4.ipynb`)** | Menggunakan $w_{\text{base}}(f, g)$ yang **100% identik dengan `E2a_L4`**, lalu memodulasinya dengan skor keandalan temporal per-sampel $R_t(\text{idx}) \in [0, 1]$ melalui `TemporalReliabilityTracker`. |
| **Perangkat Keras & Seed** | Seluruh pembandingan utama dijalankan di **Google Colab GPU NVIDIA L4** pada 3 *seed* berpasangan **`[1, 0, 2]`** (urutan mulai dari Seed 1). |
| **`CONFIG["exp_name"]`** | `E2a_confidence_soft_weighting_L4` dan `E2b_temporal_reliability_weighting_L4`. |

### B. Detail Perubahan Kode pada `E2a_L4.ipynb`

![Alur Proses Eksperimen E2a — Confidence-Guided Soft Weighting](./hasil/alur_proses_E2a_L4.png)

**Ringkasan Alur `E2a_L4`:** (1) Data AG News diunduh, ditokenisasi (`max_length = 255`), dan dibagi menjadi 40 sampel berlabel + 19.960 tak berlabel per *seed* (`[1, 0, 2]`); (2) di setiap iterasi, dua jaringan `bert-base-uncased` ($f, g$) menjalankan *Adaptive Local Thresholding* dan *Cross-Labeling* yang identik dengan baseline; (3) pada tahap pembobotan sampel *(modifikasi inti)*, *confidence* dinormalisasi di atas peluang acak untuk memisahkan **True Agreement** (`0,15–0,30`) dan **True Disagreement** (`0,30–0,90`) sebagai bobot kontinu $w_{\text{base}}$ sebelum *update* `1× Supervised → 10× Unsupervised`; (4) validasi berkala tiap 25 *step* hingga *early stopping*, lalu pengujian berpasangan pada 7.600 data *test* dan penyimpanan output ke Drive.

1. **Cell 3 (`CONFIG`):**
   - Menambahkan parameter batas bobot kontinu: `agree_min_weight = 0.15`, `agree_max_weight = 0.30`, `disagree_min_weight = 0.30` (dengan batas atas disagreement tetap memakai `disagree_weight = 0.90`).
   - Menyetel `exp_name = "E2a_confidence_soft_weighting_L4"` dan `seeds = [1, 0, 2]`.
2. **Cell 11 (`compute_disagreement_weights`):**
   - Menghitung *confidence* terkalibrasi di atas peluang acak ($C = 4$, $1/C = 0{,}25$) untuk jaringan saat ini ($f$) dan jaringan pasangan ($g$):
     $$\tilde{c}_m = \text{clamp}\!\left(\frac{\max p_m - 1/C}{1 - 1/C},\; 0,\; 1\right)$$
   - Memisahkan dua kelompok sampel secara tegas:
     - **True Agreement** (`mask_cur & mask_peer & (pred_cur == pred_peer)`): bobot kontinu pada rentang **`[0,15, 0,30]`** mengikuti rata-rata *confidence* kedua jaringan:
       $$w_{\text{agree}} = 0{,}15 + (0{,}30 - 0{,}15) \cdot \frac{\tilde{c}_{\text{cur}} + \tilde{c}_{\text{peer}}}{2}$$
     - **True Disagreement** (`mask_peer & ~true_agree_mask`, mencakup `XOR` maupun kasus keduanya lolos *threshold* namun berbeda kelas prediksi): bobot kontinu pada rentang **`[0,30, 0,90]`** mengikuti *confidence* jaringan pemberi *pseudo-label* (*peer*):
       $$w_{\text{disagree}} = 0{,}30 + (0{,}90 - 0{,}30) \cdot \tilde{c}_{\text{peer}}$$
   - Bobot dasar per sampel:
     $$w_{\text{base}}(f, g) = w_{\text{disagree}} \cdot \mathbb{I}[\text{True Disagree}] + w_{\text{agree}} \cdot \mathbb{I}[\text{True Agree}]$$
3. **Cell 12–15 (Logging & Evaluasi):**
   - Menambahkan pencatatan akurasi *pseudo-label* terpisah untuk grup `AND` vs `XOR`, rata-rata bobot kontinu (`avg_sample_weight`), serta perbandingan berpasangan (*paired comparison*) terhadap Baseline L4 **hanya pada seed yang sama** (`matched_seeds`).

### C. Detail Perubahan Kode pada `E2b_L4.ipynb` (Di Atas `E2a_L4`)

![Alur Proses Eksperimen E2b — Confidence + Temporal Reliability Weighting](./hasil/alur_proses_E2b_L4.png)

**Ringkasan Alur `E2b_L4`:** (1) Data AG News ditokenisasi dengan tambahan pelacakan indeks unik (`idx`) tiap sampel tak berlabel di `SEMIDataset` & `MyCollator`, serta inisialisasi memori `TemporalReliabilityTracker` (19.960 sampel, $\beta = 0{,}80$, *floor* $0{,}30$) per *seed* (`[1, 0, 2]`); (2) pada tiap iterasi, dua jaringan `bert-base-uncased` menjalankan *Adaptive Local Thresholding* dan *Cross-Labeling* yang identik dengan baseline, serta menghitung bobot dasar $w_{\text{base}}$ identik dengan `E2a_L4`; (3) secara bersamaan, *tracker* memperbarui EMA *margin* & EMA konsistensi kelas lintas step menjadi skor $R_t(\text{idx})$ untuk memodulasi bobot akhir $w_b = w_{\text{base}} \cdot (0{,}30 + 0{,}70 \cdot R_t(\text{idx}))$ sebelum *update* `1× Supervised → 10× Unsupervised`; (4) validasi berkala tiap 25 *step* (memantau *acc_psl* & rata-rata *reliability* `rel`) hingga *early stopping*, lalu uji berpasangan pada 7.600 data *test* dan simpan output ke Drive.

1. **Cell 3 (`CONFIG`):**
   - Mempertahankan seluruh parameter $w_{\text{base}}$ identik dengan `E2a_L4`, lalu menambahkan `temporal_ema_beta = 0.80` dan `reliability_floor = 0.30`.
   - Menyetel `exp_name = "E2b_temporal_reliability_weighting_L4"` dan `seeds = [1, 0, 2]`.
2. **Cell 7 (`SEMIDataset` & `MyCollator`):**
   - Mengembalikan indeks unik sampel tak berlabel (`idx`) pada setiap *batch* agar riwayat prediksi masing-masing dari 19.960 sampel latih tak berlabel dapat dilacak lintas iterasi.
3. **Cell 11 (`TemporalReliabilityTracker` & `compute_disagreement_weights`):**
   - Melacak dua sinyal keandalan per-sampel (terinspirasi konsep *Area Under the Margin* / AUM-ST):
     - **EMA Margin** ($\text{margin\_ema}(\text{idx})$): Exponential Moving Average ($\beta = 0{,}80$) dari rata-rata selisih probabilitas kelas tertinggi dan kedua tertinggi kedua jaringan, $\frac{1}{2}\bigl((p^{(0)}_{\text{top1}} - p^{(0)}_{\text{top2}}) + (p^{(1)}_{\text{top1}} - p^{(1)}_{\text{top2}})\bigr)$.
     - **EMA Konsistensi Kelas** ($\text{consist\_ema}(\text{idx})$): EMA ($\beta = 0{,}80$) apakah prediksi *ensemble* saat ini sama dengan prediksi iterasi sebelumnya ($\mathbb{I}[\hat{y}_t = \hat{y}_{t-1}]$; pada kemunculan pertama diinisialisasi kesepakatan lintas dua jaringan).
   - Skor keandalan temporal:
     $$R_t(\text{idx}) = 0{,}5 \cdot \text{margin\_ema}(\text{idx}) + 0{,}5 \cdot \text{consist\_ema}(\text{idx}) \in [0, 1]$$
   - Modulasi bobot akhir *unsupervised loss*:
     $$w_b = w_{\text{base}}(f, g) \cdot \bigl(0{,}30 + 0{,}70 \cdot R_t(\text{idx})\bigr)$$
     Sampel yang stabil dan bermargin tinggi tetap mendapat bobot penuh (`~1,0 × w_base`), sedangkan sampel yang prediksinya fluktuatif/ambigu lintas iterasi diredam hingga `0,30 × w_base`.
4. **Cell 13–15:**
   - Memperbarui `TemporalReliabilityTracker` di setiap langkah *unsupervised*, mencatat rata-rata skor reliabilitas (`rel`), dan menjalankan evaluasi berpasangan pada seed `[1, 0, 2]` terhadap Baseline L4.

### D. Komponen yang Dijaga 100% Identik dengan Baseline

Seluruh komponen lain—dataset resmi AG News, fungsi `train_split` (10 label/kelas = 40 berlabel + 19.960 tak berlabel), augmentasi (`synonym_aug`, `back_translation`, *online* WordNet 5%), arsitektur 2 jaringan `bert-base-uncased`, optimizer `AdamW` (`lr = 1e-5`, `eps = 1e-8`), `batch_size = 8`, `ul_ratio = 10`, *adaptive local threshold* ($\tau = 0{,}98$, $\lambda = 0{,}9$), *cross-labeling*, `val_interval = 25`, `early_stop_tolerance = 10`, dan GPU **NVIDIA L4**—dijaga **100% identik**.

---

## 3. Hasil Eksperimen (Test Set AG News — 7.600 Sampel)

### A. Perbandingan Utama & Ablasi Bertingkat (GPU NVIDIA L4)

| Model | GPU & Seed | Test Accuracy | Test Macro-F1 | Business Acc | $\Delta$ Acc vs Base L4 (3 Seed) | $\Delta$ Std vs Base L4 | Capaian vs Paper (`87,68%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Paper (Tabel 3 — JointMatch) | Paper (5 Seed) | 87,68% ± 0,50% | 87,64% ± 0,50% | — | — | — | 100,00% (Target) |
| Baseline Reproduksi (Penuh) | Colab L4 (`[0..4]`) | 86,93% ± 1,08% | 86,91% ± 1,07% | 78,96% | — | — | 99,14% |
| **Baseline L4 (Pembanding 3 Seed)** | **Colab L4 (`[1, 0, 2]`)** | **86,56% ± 1,26%** | **86,56% ± 1,25%** | **78,60%** | — | — | **98,72%** |
| **`E2a_L4` (+ Confidence Instan)** | **Colab L4 (`[1, 0, 2]`)** | **86,89% ± 0,96%** | **86,85% ± 0,98%** | **79,70%** | **`+0,32%`** | **`−0,30%`** | **99,10%** |
| **`E2b_L4` (+ Memori Temporal $R_t$)** | **Colab L4 (`[1, 0, 2]`)** | **`88,20% ± 0,31%`** | **`88,19% ± 0,32%`** | **`82,27%`** | **`+1,64%`** | **`−0,96%`** | **`100,60%`** |

### B. Rincian Berpasangan (*Paired Comparison*) per Seed di GPU NVIDIA L4

| Seed | Model | Best Step | Best Val Acc | Test Acc | $\Delta$ Acc vs Base | Test Macro-F1 | $\Delta$ F1 vs Base | Business Acc | $\Delta$ Bus vs Base | Durasi (L4) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Baseline L4 | 150 | 85,04% | 84,86% | — | 84,86% | — | 74,4% | — | 27,06 m |
| **1** | `E2a_L4` | 125 | 85,41% | 85,58% | `+0,72%` | 85,53% | `+0,67%` | 75,4% | `+1,0%` | 25,04 m |
| **1** | **`E2b_L4`** | **875** | **88,39%** | **`88,63%`** | **`+3,77%`** | **`88,64%`** | **`+3,78%`** | **`83,3%`** | **`+8,9%`** | 72,97 m |
| **0** | Baseline L4 | 675 | 87,19% | 86,95% | — | 86,97% | — | 80,8% | — | 61,45 m |
| **0** | `E2a_L4` | 300 | 87,28% | 87,20% | `+0,25%` | 87,12% | `+0,15%` | 80,4% | `−0,4%` | 36,65 m |
| **0** | **`E2b_L4`** | **425** | **87,66%** | **`87,93%`** | **`+0,98%`** | **`87,90%`** | **`+0,93%`** | **`81,3%`** | **`+0,5%`** | 44,71 m |
| **2** | Baseline L4 | 200 | 87,51% | 87,88% | — | 87,84% | — | 80,6% | — | 30,57 m |
| **2** | `E2a_L4` | 700 | 87,99% | 87,88% | `0,00%` | 87,89% | `+0,05%` | **83,3%** | **`+2,7%`** | 62,14 m |
| **2** | **`E2b_L4`** | **450** | **87,98%** | **`88,05%`** | **`+0,17%`** | **`88,03%`** | **`+0,19%`** | `82,2%` | `+1,6%` | 46,29 m |

### C. Rata-rata Akurasi per Kelas (3 Seed `[1, 0, 2]`, GPU NVIDIA L4)

| Model | World | Sports | Business *(Tersulit)* | Sci/Tech |
| :--- | :---: | :---: | :---: | :---: |
| Baseline L4 | 85,83% | 97,03% | 78,60% | 84,73% |
| `E2a_L4` | **86,90%** | 97,10% | 79,70% (`+1,10%`) | 83,83% |
| **`E2b_L4`** | 86,03% | **97,53%** | **`82,27%` (`+3,67%`)** | **87,07%** (`+2,33%`) |

Berkas hasil tersimpan di [`hasil/baseline_L4/`](./hasil/baseline_L4/), [`hasil/E2a_L4/`](./hasil/E2a_L4/), dan [`hasil/E2b_L4/`](./hasil/E2b_L4/) *(salin CSV, JSON, dan PNG `E2a_L4` & `E2b_L4` dari Drive ke masing-masing subfolder)*.

---

## 4. Analisis

1. **Bukti Ablasi Bertingkat yang Sangat Jelas pada GPU yang Sama (L4 → L4 → L4):**
   - Menambahkan pembobotan kontinu berbasis *confidence* instan (`E2a_L4`) memberi peningkatan moderat namun konsisten (**`+0,32%`** Accuracy, **`+0,29%`** Macro-F1, `std` turun `0,30%`, tidak pernah kalah di 3/3 seed).
   - Menambahkan memori keandalan temporal $R_t(\text{idx})$ (`E2b_L4`) di atas `E2a_L4` memberikan lonjakan terbesar: **`+1,31%`** di atas `E2a_L4` dan **`+1,64%`** di atas Baseline L4, serta **menang mutlak di 3/3 seed** atas Baseline L4 maupun `E2a_L4`. Ini membuktikan bahwa **riwayat konsistensi prediksi dan margin lintas iterasi** jauh lebih efektif menyaring *pseudo-label* ambigu dibanding *confidence* sesaat saja.
2. **Penyelamatan Total Seed 1 & Pencegahan *Early Stopping* Prematur:**
   - Pada Baseline L4 dan `E2a_L4`, Seed 1 berhenti dini di step `150` (`84,86%`) dan `125` (`85,58%`) karena *noise* pada *pseudo-label* awal.
   - Pada `E2b_L4`, peredaman bobot pada sampel yang prediksinya tidak konsisten lintas iterasi menjaga akurasi *pseudo-label* tetap tinggi (`~91–92%`), sehingga pelatihan terus berkembang stabil hingga **`best_step = 875`** dan melonjak **`+3,77%`** ke **`88,63%`** (dengan kelas *Business* naik **`+8,9%`** dari `74,4%` ke `83,3%`).
3. **Stabilitas Meningkat >4× Lipat & Melampaui Angka Paper EMNLP 2023:**
   - Standar deviasi antar-*seed* menyempit tajam dari **`±1,26%`** (Baseline L4) → **`±0,96%`** (`E2a_L4`) → **`±0,31%`** (`E2b_L4`).
   - Rata-rata `E2b_L4` (**`88,20% ± 0,31%`**) melampaui angka target Tabel 3 paper (**`87,68% ± 0,50%`**) sebesar **`+0,52%`** pada perangkat keras L4 yang sama dengan baseline (capaian **`100,60%`**).
4. **Perbaikan Tajam pada Kelas Tersulit (*Business* dan *Sci/Tech*):**
   - Kelas *Business* dan *Sci/Tech* merupakan dua kelas dengan tumpang tindih topik tertinggi di AG News. `E2b_L4` mengangkat rata-rata *Business* sebesar **`+3,67%`** (`78,60% → 82,27%`) dan *Sci/Tech* sebesar **`+2,33%`** (`84,73% → 87,07%`) tanpa mengorbankan kelas *World* maupun *Sports*.

---

## 5. Keterbatasan

* **Jumlah Seed pada Evaluasi Terkontrol L4 (3 Seed):** Karena keterbatasan kuota GPU Colab L4 dan batas waktu pengumpulan, evaluasi terkontrol `E2a_L4` dan `E2b_L4` dijalankan pada 3 *seed* berpasangan (`[1, 0, 2]`), bukan 5 *seed* penuh (`[0..4]`). Seluruh selisih ($\Delta$) dihitung secara adil terhadap 3 *seed* yang persis sama pada Baseline L4.
* **Satu Dataset Benchmark:** Pengujian baru dilakukan pada **AG News** (4 kelas, 10 label/kelas); generalisasi pada dataset dengan jumlah kelas lebih banyak atau distribusi tidak seimbang belum diuji.
* **Ablasi Terpisah pada `E2a_L4`:** `E2a_L4` menggabungkan pemisahan *True Agreement*, pergeseran rentang bobot, dan skala *confidence* kontinu; kontrol ablasi bobot konstan terpisah (misalnya bobot tetap `0,29 / 0,85` tanpa *confidence*) belum dijalankan.
* **Durasi Pelatihan `E2b_L4`:** Karena `E2b_L4` mencegah *early stopping* prematur saat performa masih naik (misalnya Seed 1 mencapai `best_step = 875`), total waktu latih 3 *seed* di L4 sedikit lebih lama (`164,0` menit vs `123,8` menit pada `E2a_L4` dan `119,1` menit pada Baseline L4).
