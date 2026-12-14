# E4 — Soft Thresholding ala SoftMatch pada Unsupervised Consistency Loss

**Penanggung jawab:** (nama / NIM)

Folder ini berisi satu eksperimen modifikasi terhadap baseline JointMatch
([notebook baseline](../baseline/JointMatch_Baseline_AGNews.ipynb)).

---

## 1. Rancangan Eksperimen

| Item | Isi |
| :--- | :--- |
| Kategori | Kualitas *pseudo-label* / *thresholding* (bukan pembobotan *disagreement*, bukan fungsi loss) |
| Yang dilakukan baseline | *Unsupervised consistency loss* hanya menerima sampel yang lolos **hard mask** biner `u_psl_mask = max_probs.ge(tau * local_threshold[k])` (`tau = 0,98`), lalu loss dirata-ratakan dengan pembagi tetap *batch size* `B = 8`. Sampel di bawah *threshold* dibuang sepenuhnya (bobot 0). |
| Perubahan kami | *Gate* biner diganti **bobot kontinu truncated-Gaussian** ala SoftMatch: `w_b = exp(-(p_b - mu_k)^2 / (2 * sigma^2))` dengan `mu_k = tau * local_threshold[k]` dan `sigma = 0,10`; loss agregat dirata-ratakan menurut **massa bobot** `sum(CE * w_b * w_disagree) / sum(w_b * w_disagree)`. |
| Lokasi kode yang diubah | **Cell 3** (`CONFIG`: `exp_name`, `soft_threshold`, `softmatch_sigma`, `soft_loss_normalize` + print audit), **Cell 10** (fungsi baru `consistency_loss_soft_weight`), **Cell 11** (fungsi baru `compute_soft_threshold_weights`; `select_peer_pseudo_label` mengembalikan `(pseudo_label, hard mask, bobot kontinu)`), **Cell 13** (`train_one_run`: bobot per jaringan peer, pemilihan jalur loss, kolom monitoring `soft_weight_mean`), serta markdown Bagian 6–8. |
| `CONFIG["exp_name"]` | `E4_softmatch_soft_threshold` |
| Alasan / hipotesis | Baseline memakai ambang `tau = 0,98` yang sangat ketat: hampir semua sampel di bawah ambang dibuang, sehingga sinyal unsupervised terbatas pada sekumpulan kecil pseudo-label (kuantitas rendah) — dan ketika *threshold* lokal kelas naik, loss unsupervised ikut menyusut karena pembaginya tetap `B`. SoftMatch menunjukkan *quantity–quality trade-off* lebih baik diselesaikan dengan bobot kontinu, bukan pemotongan biner. Diharapkan Akurasi & Macro-F1 naik, khususnya kelas *Business* yang paling banyak kehilangan pseudo-label, dan variansi antar *seed* menyempit. |

**Aturan:** ubah satu hal saja; `seeds` (`[0, 1, 2, 3, 4]`) dan pembagian data tetap sama dengan baseline.

### 1.1 Rumus yang dipakai

Threshold lokal kelas (Persamaan 2 paper JointMatch, tetap tidak diubah):

$$\tau_t(k) = \frac{\tilde{p}_t(k)}{\max_k \tilde{p}_t(k)} \cdot \tau$$

Bobot kontinu pengganti *hard mask* (SoftMatch — *truncated Gaussian*):

$$w_b = \exp\left(-\frac{(p_b - \mu_{k_b})^2}{2\sigma^2}\right), \qquad \mu_k = \tau \cdot \tau_t(k), \qquad p_b = \max_c \, q_b(c)$$

Agregasi *unsupervised loss* mengikuti resep SoftMatch (rata-rata berbobot):

$$\mathcal{L}_u = \frac{\sum_b \mathcal{H}(\hat{q}_b,\; f(s_b)) \cdot w_b \cdot w^{\text{disagree}}_b}{\sum_b w_b \cdot w^{\text{disagree}}_b}$$

### 1.2 Tiga peran *hard mask* di baseline, dan perlakuan pada E4

Di baseline, keluaran `compute_adaptive_threshold` (`u_psl_mask`) dipakai untuk **tiga** hal. E4 hanya mengubah peran pertama:

| Peran | Baseline | E4 |
| :--- | :--- | :--- |
| (a) *Gate* pada `consistency_loss` | `loss * mask` (0/1) | **diganti** `loss * w_b` (kontinu) |
| (b) Pembobotan *disagreement* (`XOR` / `AND`) | dihitung dari `u_psl_masks_nets` | **tetap** memakai *hard mask* (semantik `XOR`/`AND` tidak terdefinisi pada nilai kontinu) |
| (c) Statistik kuantitas (`psl_ratio`) & kualitas (`acc_psl`) pseudo-label | dari `u_psl_mask` jaringan peer | **tetap** memakai *hard mask* agar angkanya *apple-to-apple* dengan baseline |

Konsekuensi yang harus disadari: pada baseline, *hard mask* memainkan peran (a) dan (c) sekaligus, sehingga angka "akurasi pseudo-label" yang dilaporkan adalah akurasi **hanya pada sampel yang diterima**. Pada E4, karena semua sampel kini menerima bobot (walau sangat kecil), kolom `acc_psl` **tidak lagi mewakili seluruh sampel yang memengaruhi loss**; karena itu ditambahkan kolom `soft_weight_mean` (rata-rata `w_b`) pada `training_statistics_seed*.csv`.

### 1.3 Dua keputusan desain dan alasannya

1. **`soft_loss_normalize = True` (rata-rata berbobot) mengikuti resep SoftMatch, bukan `mean()` seperti baseline.** Ini disengaja: SoftMatch memakai pembobotan kontinu pada skala probabilitas, dan rata-rata terbobot adalah agregasi yang wajar untuk bobot kontinu. Konsekuensi magnitudo loss yang timbul dari pilihan ini dibahas pada §1.4 dan **wajib dilaporkan**; saklar `soft_loss_normalize = False` disediakan untuk varian yang mengubah **hanya** *gate* (bobot kontinu) sementara agregasi tetap dibagi `B` — pakai `False` bila ingin ablasi yang paling minimalis.
2. **`softmatch_sigma = 0,10` dipilih pada skala probabilitas `p ∈ [0, 1]` dengan `mu ≈ 0,98`.**
   Ini adalah **adaptasi**, bukan angka yang disalin dari paper SoftMatch: di kode asli SoftMatch, `sigma` bekerja pada probabilitas yang dinormalkan terhadap jumlah kelas, sehingga skala absolutnya tidak dapat dipindahkan langsung ke *softmax* BERT 4 kelas. Karena itu `softmatch_sigma` diekspos di `CONFIG` dan **wajib dilaporkan sebagai hyperparameter baru** pada laporan. Nilai yang disarankan untuk sensitivitas: `0,02` (seleksi sangat ketat, mendekati *hard mask*), `0,05`, dan `0,10` (default).

Nilai bobot untuk `sigma = 0,10`, `mu = 0,98` (dihitung, bukan perkiraan):

| `p_b` | 0,999 | 0,995 | 0,99 | 0,98 | 0,95 | 0,90 | 0,80 | 0,70 | 0,50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w_b` | 0,982 | 0,989 | 0,995 | 1,000 | 0,956 | 0,726 | 0,198 | 0,0198 | 0,00001 |
| *hard mask* baseline | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |

Perhatikan bahwa — sama seperti SoftMatch — bobot maksimum berada pada `p_b = mu_k`, bukan pada `p_b = 1`.

### 1.4 Confound magnitudo loss (wajib dibaca)

Dengan agregasi `sum(loss * w) / sum(w)`, **skala** *unsupervised loss* tidak lagi setara baseline: baseline membagi dengan `B = 8` penuh, termasuk slot yang di-*mask*, sedangkan E4 membaginya dengan massa bobot. Bila hanya `n` dari `B` sampel yang berkontribusi relevan, magnitudo naik kira-kira sebesar `B / n_efektif`.

Diukur pada uji *smoke* bertensor dummy (`B = 8`, **hanya 2 dari 8 sampel** lolos *hard mask* `tau = 0,98`, `sigma = 0,10`, `weight_u_loss = 1`):

| Varian agregasi | Nilai loss | Rasio terhadap baseline |
| :--- | :---: | :---: |
| Baseline `(CE * mask * w_disagree).mean()` | 0,249235 | 1,00× |
| E4 `sum(loss * w) / sum(w)` (`soft_loss_normalize = True`) | 1,426874 | **5,73×** |
| E4 `(loss * w).mean()` (`soft_loss_normalize = False`) | 0,337192 | 1,35× |

**Konsekuensinya:** bila E4 menang, sebagian perbaikan **bisa berasal dari besaran bobot loss unsupervised yang lebih tinggi**, bukan dari bentuk fungsi bobot itu sendiri. Karena itu:

* jalankan **dua varian** (`soft_loss_normalize = True` dan `False`) sebelum mengklaim efek *soft weighting*;
* bila hanya ada waktu untuk satu *run*, gunakan `soft_loss_normalize = False` — perubahan yang paling minimalis (hanya *gate* biner → bobot kontinu, pembagi tetap `B`);
* alternatif kalibrasi: jaga `weight_u_loss` tetap `1,0` (seperti di sini) dan laporkan rasio magnitudo loss rata-rata antara E4 dan baseline pada `training_statistics_seed*.csv` bila kolomnya ditambahkan.

### 1.5 Yang **tidak** diubah

* Ketiga komponen inti JointMatch: `compute_adaptive_threshold` (Pers. 1–2), `select_peer_pseudo_label` (Pers. 3), `compute_disagreement_weights` (Pers. 4–5).
* Hyperparameter Tabel 10 paper: `lr = 1e-5`, `batch_size = 8`, `ul_ratio = 10`, `psl_threshold_h = 0,98`, `ema_momentum = 0,9`, `disagree_weight = 0,9`, `max_length = 255`, `n_labeled_per_class = 10`.
* Protokol: `val_interval = 25`, `early_stop_tolerance = 10`, seed `[0, 1, 2, 3, 4]`, metrik Accuracy & Macro-F1, std populasi (`ddof = 0`), evaluasi = rata-rata *softmax* dua jaringan.
* Sumber data & augmentasi resmi penulis (CSV diunduh apa adanya dari repositori penulis).
* **`MEMORY-PATCH v4` diwarisi dari baseline terbaru** (gradient checkpointing per *encoder layer* via `torch.utils.checkpoint`, `retain_graph` dihapus, `PYTORCH_CUDA_ALLOC_CONF`): tidak mengubah rumus maupun hasil (loss & gradien bit-identik), hanya konsumsi VRAM — dan itulah yang membuat run di GPU 4 GB mungkin (peak terukur 3,73 GiB).
* Fungsi `consistency_loss` asli dibiarkan utuh sehingga baseline tetap dapat direproduksi dengan `soft_threshold = False`.

---

## 2. Cara Menjalankan

1. Buka [`E4.ipynb`](./E4.ipynb) di Google Colab dengan Runtime **GPU** (L4 / A100 / T4) atau di Kaggle.
2. Jalankan berurutan dari cell pertama hingga terakhir (notebook mandiri, tidak bergantung file lain di repository). Cell 3 akan mencetak baris audit `[E4-SOFTMATCH] ...` untuk memastikan mode soft threshold benar-benar aktif.
3. Hasil tersimpan otomatis di `MyDrive/JointMatch_TubesDL/results/E4_softmatch_soft_threshold/`.
4. Salin CSV hasil (`summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed*.csv`), `config_used.json`, dan grafik PNG ke [`hasil/`](./hasil/). File bobot `.pt` tidak di-*commit*.
5. *Screening* opsional dan lebih murah: set `CONFIG["seeds"] = [0, 1]` untuk uji awal sebelum 5 *seed* penuh. Hasil *screening* **jangan** dipakai sebagai klaim akhir — keputusan memakai `dev`, pelaporan memakai `test` 5 *seed*.

### 2.1 Menjalankan di GPU kecil (4 GB) — prosedur yang dipakai repo ini

1. **Env terpisah di luar repo** (agar `git status` bersih), mewarisi torch dari python global:
   ```bash
   python3 -m venv --system-site-packages "D:/deep learning course/.venv_jm_e4"
   ".venv_jm_e4/Scripts/python.exe" -m pip install "numpy==1.26.4" "scikit-learn==1.3.2" "nltk==3.8.1"
   ```
   Ini memperbaiki ABI numpy global (1.21.5) yang membuat `scipy`/`sklearn`/`nltk` gagal diimpor di mesin ini.
2. **`USE_TF=0` wajib** di mesin ini: `nlpaug` menarik `transformers.pipeline` yang memicu import TensorFlow global dan gagal (DLL). TensorFlow tidak dipakai eksperimen ini.
3. Eksekusi notebook tanpa Jupyter: cell dijalankan apa adanya, `CONFIG["seeds"]` di-override, plus shim `display` dan pencatat `runner_val_log.csv` (kurva validasi tetap tersimpan bila run dihentikan oleh batas waktu).
4. **Batas waktu**: jalankan dengan `timeout <detik>`; checkpoint terbaik (`model_seed<seed>_net{0,1}.pt`) dan `runner_val_log.csv` tetap ada di `OUTPUT_DIR`, sehingga seed yang terpotong masih bisa dievaluasi ke *test* secara terpisah — dengan catatan eksplisit bahwa itu run terpotong.
5. **Kapasitas**: peak VRAM terukur **3,73 GiB** untuk `batch_size=8`, `max_length=255`, 2 jaringan + AdamW + gradient checkpointing. Varian **model EMA** (E3a/E3b) terukur **4,53 GiB** → tidak muat di GPU 4 GB.

---

## 3. Hasil

**Run lokal 1 seed (seed 1) — RTX 3050 Laptop 4 GB, selesai 136,5 menit, `early stop` di step 300 (best step 50).** Angka 1 seed bersifat **indikatif**; protokol repo memakai 5 seed.

| Metrik | Baseline seed 1 | E4 seed 1 | Selisih |
| :--- | :---: | :---: | :---: |
| Test Accuracy | 84,86% | **84,24%** | **−0,62%** |
| Test Macro-F1 | — (baseline per-seed F1 tidak dipublikasikan di dokumen repo) | **84,07%** | — |

Pembanding antar-slot pada seed 1 (angka dari dokumen repo): E5 `88,37%` > E3-lite `85,91%` > baseline `84,86%` > **E4 `84,24%`** (terendah).

| Seed | Best Step | Best Val Acc | Test Accuracy | Test Macro-F1 | Durasi |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 50 | 83,93% | 84,24% | 84,07% | 136,5 menit |

Akurasi test per kelas (seed 1): **World 87,2% · Sports 98,5% · Business 77,8% · Sci/Tech 73,5%**

Berkas di [`hasil/`](./hasil/): `summary_per_seed.csv`, `summary_avgrun.csv`, `training_statistics_seed1.csv`, `config_used.json`, `analysis_seed1_trajectory.csv`, `classwise_test_acc_seed1.csv`, `runner_val_log.csv`, serta PNG `learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, `confmat_norm.png`, `e4_collapse_softweight.png`. Bobot `.pt` tidak di-*commit*.

> **Verdict: hipotesis TIDAK didukung pada seed 1.** Varian *soft threshold* dengan `sigma = 0,10` + agregasi `sum/sum(w)` **runtuh (kolaps)** setelah step 50. Hasil negatif ini dilaporkan apa adanya, beserta mekanismenya di §4.

---

## 4. Analisis

### 4.1 Kolaps setelah step 50 — jejaknya lengkap terekam

Trajektori tiap titik validasi (`analysis_seed1_trajectory.csv`; kolom `soft_weight_mean` adalah metrik baru E4):

| Step | Val Acc | `psl_ratio` | `acc_psl` | `soft_weight_mean` |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 77,65% | 0,002 | 1,000 | 0,019 |
| **50** | **83,93%** | 0,349 | 0,882 | 0,336 |
| 100 | 59,79% | 0,390 | 0,691 | 0,530 |
| 150 | 60,98% | 0,527 | 0,702 | 0,553 |
| 200 | 34,25% | 0,662 | 0,612 | 0,615 |
| 250 | 25,00% | 0,893 | 0,287 | 0,946 |
| 300 | 25,04% | 0,945 | 0,263 | 0,958 |

Akurasi 25,00% = `1/4` kelas = **tebakan acak**: model kolaps ke satu kelas mayoritas (`f1 = 0,10`). Kurva visualnya: `e4_collapse_softweight.png`.

### 4.2 Mekanisme: spiral *confirmation bias* yang justru dipicu oleh bobot kontinu

1. `w_b` bergantung pada jarak `p_b` dari `mu_k`. Seiring training model makin yakin pada sampel mudah (`p → 1`) sementara `mu_k = tau · local_threshold[k]` tetap di kisaran 0,7–0,98 → **jaraknya membesar** sehingga `w_b` mendekati 1. Terukur: `soft_weight_mean` 0,019 → 0,958.
2. Karena hampir semua sampel kini berbobot ≈ 1, *gate* praktis hilang: `psl_ratio` 0,002 → **0,945** → **94,5% sampel tak berlabel ikut melatih model**, padahal kualitas pseudo-label justru jatuh `0,88 → 0,26`.
3. Self-training pada kumpulan yang mayoritas label pseudonya salah (≈74%) memperkuat kesalahan itu sendiri → kolaps.

Jadi di sini `psl_ratio` naik **tanpa** `acc_psl` naik — persis sisi buruk *quantity–quality trade-off*: kuantitas pseudo-label meledak, kualitasnya hancur.

### 4.3 Dua penyebab yang bertumpuk — keduanya sudah kita dokumentasikan **sebelum** run

| Penyebab | Bukti |
| :--- | :--- |
| **`sigma = 0,10` terlalu lebar** untuk skala probabilitas BERT 4 kelas dengan `mu ≈ 0,98`: `p = 0,90 → w = 0,726`, `p = 0,80 → w = 0,198` (§1.3). SoftMatch memakai `sigma` pada probabilitas yang ternormalkan jumlah kelas, jadi 0,10 di sini adalah **adaptasi**, bukan salinan. | Sampel dengan `p ≈ 0,6–0,9` — kandidat label pseudo paling rawan salah — tetap menerima bobot signifikan |
| **Confound magnitudo loss (§1.4):** agregasi `sum(loss·w)/sum(w)` terukur ±5,73× lebih besar daripada baseline `mean/B` saat bobot padat, sementara `weight_u_loss` tetap 1,0 → bobot efektif term unsupervised jauh lebih kuat daripada setelan paper. | `soft_weight_mean > 0,5` tepat ketika kolaps mulai (step 75–100), dan terus naik sampai 0,96 |

Kesimpulan: ini bukan hasil negatif "netral", melainkan **kegagalan modulasi kuantitas yang terukur**. Varian yang menahan bobot agar tidak menggelembung adalah satu-satunya yang masuk akal diklaim sebagai perbaikan.

### 4.4 Uji lanjutan yang direkomendasikan (belum dijalankan)

1. **`softmatch_sigma = 0,02`** — mempersempit Gaussian sehingga sampel `p < 0,9` praktis tersaring lagi (lihat tabel §1.3); menguji apakah kolaps hilang.
2. **`soft_loss_normalize = False`** — varian paling minimalis: hanya *gate* biner → bobot kontinu, agregasi tetap `mean/B` (magnitudo terukur 1,35× vs 5,73×). Inilah yang memisahkan efek *soft weighting* dari efek besaran bobot loss.
3. **Membatasi/menurunkan bobot** agar tidak monoton naik (mis. `w_b ← min(w_b, 0,5)`, atau normalisasi terhadap maksimum batch, atau *ramp-down* jadwal bobot).
4. **Kombinasi dengan E5 (`label smoothing ε = 0,1`)** — E5 justru kuat di seed 1 (`88,37%`), diduga karena meredam *confirmation bias* dari arah berlawanan.

---

## 5. Keterbatasan

* **Hasil hanya 1 seed (seed 1)**, dan training berhenti oleh *early stopping* di step 300 dengan best step 50. Protokol repo memakai 5 seed → angka di §3 **indikatif** dan bukan klaim akhir.
* Seed 1 adalah seed tersulit di baseline (`84,86%`, terburuk dari 5 seed), sehingga hasil terburuk di seed tersulit belum otomatis menyimpulkan seluruh seed. Namun mekanismenya (`soft_weight_mean` naik monoton → `acc_psl` jatuh) tidak bergantung seed, jadi risikonya digeneralisasi tinggi.
* Jalan di GPU 4 GB dengan spill ke *shared memory* (peak terukur 4,18 GiB allocated / 4,48 GiB reserved), sehingga lebih lambat dari estimasi; tidak mengubah hasil, hanya waktu.
* `softmatch_sigma = 0,10` adalah **hyperparameter baru yang belum disetel**; hanya satu nilai yang diuji. Sensitivitas `sigma` (0,02 / 0,05 / 0,10) dan varian `soft_loss_normalize = False` belum dieksperimenkan dan merupakan kandidat lanjutan.
* Statistik `psl_ratio` & `acc_psl` tetap memakai *hard mask* `tau = 0,98`, sehingga analisis kuantitas pseudo-label **tidak lagi sepenuhnya mencerminkan** apa yang dipakai loss; hanya `soft_weight_mean` yang menutup sebagian celah ini.
* Bobot kontinu tetap dikalikan dengan bobot *disagreement* (`0,9` / `0,1`) yang dihitung dari *hard mask*; interaksinya bisa saling meniadakan (mis. sampel dengan bobot kontinu tinggi tetapi *weight disagreement* `0,1`).
* Evaluasi menggunakan satu dataset (AG News, 10-shot) dan lima *seed*; belum ada uji signifikansi berpasangan antar *seed*.
* Eksperimen ini hanya mengubah komponen *unsupervised*; *supervised cross-entropy* dan seluruh arsitektur tetap seperti paper.

---

## 6. Rujukan

* Zou, H. P., & Caragea, C. (2023). *JointMatch: A Unified Approach for Diverse and Collaborative Pseudo-Labeling to Semi-Supervised Text Classification*. EMNLP 2023, 7290–7301. `arXiv:2310.14583`
* Chen, H., Tao, R., Fan, Y., Wang, Y., Wang, J., Schiele, B., Xie, X., Raj, B., & Savvides, M. (2023). *SoftMatch: Addressing the Quantity-Quality Trade-off in Semi-supervised Learning*. ICLR 2023. `arXiv:2301.10921` (sumber bobot kontinu *truncated Gaussian* yang diadaptasi di sini)
