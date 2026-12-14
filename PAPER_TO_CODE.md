# PAPER_TO_CODE — JointMatch

Dokumen ini memetakan konsep, persamaan matematis, algoritma, hyperparameter, dan protokol eksperimen pada paper **JointMatch** ke implementasi kodenya (berbasis repositori resmi `JointMatch-main`).

---

## 1. Informasi Paper

* **Judul:** *JointMatch: A Unified Approach for Diverse and Collaborative Pseudo-Labeling to Semi-Supervised Text Classification*
* **Penulis:** Henry Peng Zou & Cornelia Caragea (University of Illinois Chicago)
* **Publikasi:** EMNLP 2023 (`arXiv:2310.14583`)
* **Backbone Model:** `bert-base-uncased` (HuggingFace Transformers)
* **Framework:** PyTorch

---

## 2. Struktur File Kode Utama

| File | Peran Utama |
| :--- | :--- |
| `code/panel_main.py` | Script eksekusi utama untuk mereproduksi hasil paper (Tabel 3: AG News, Yahoo! Answer, IMDB; 5 run). |
| `code/panel_num_labels.py` | Script eksperimen variasi jumlah label (`5, 10, 15, 25, 100, 1000`) untuk JointMatch, FixMatch, dan Vanilla Ensemble (Tabel 4 & 5). |
| `code/main.py` | Inti *training loop* (`oneRun`), evaluasi (`evaluation`), *early stopping*, agregasi multi-run (`multiRun`), penyimpanan CSV, dan visualisasi kurva. |
| `code/models/netgroup.py` | Kelas `NetGroup` untuk mengelola grup jaringan ($f$ dan $g$), optimizer `AdamW`, EMA, *forward pass*, *parameter update*, dan *save/load checkpoint*. |
| `code/models/model.py` | Definisi alternatif `TextClassifier` (`bert-base-uncased-2`, tidak dipakai secara default). |
| `code/criterions/criterions.py` | Implementasi `ce_loss` (Cross-Entropy) dan `consistency_loss` (dengan *masking* pseudo-label dan bobot *disagreement*). |
| `code/utils/dataloader.py` | Pemuatan dataset CSV, pemisahan data berlabel/tak berlabel (`train_split`), tokenisasi BERT (`MyCollator`), serta augmentasi tambahan `nlpaug`. |
| `code/utils/ema.py` | Implementasi *Exponential Moving Average* (EMA) untuk bobot model. |
| `code/utils/helper.py` | Utilitas format waktu (`format_time`), `linear_rampup`, dan `freematch_fairness_loss`. |
| `code/utils/aug.py` | Utilitas augmentasi teks manual (*synonym replacement* & *random swap*). |

---

## 3. Pemetaan Konsep & Persamaan Paper ke Kode

| Komponen / Persamaan di Paper | Bagian Paper | File & Lokasi Kode | Penjelasan Implementasi |
| :--- | :--- | :--- | :--- |
| **Pemisahan Data Berlabel & Tak Berlabel** ($N_c$ sampel/kelas) | Sec. 3.1–3.2 (Tabel 2) | `code/utils/dataloader.py` (`train_split` L72–100, `get_dataloader` L102–149) | Mengacak indeks tiap kelas, mengambil `n_labeled_per_class` sebagai `train_l_df`, dan sisanya sebagai `train_u_df`. Khusus IMDB, memuat `train_10.csv` agar sama dengan split SAT. |
| **Augmentasi Lemah $\alpha(\cdot)$ & Kuat $A(\cdot)$** | Sec. 2.1, 3.1 | `code/utils/dataloader.py` (`SEMIDataset` L10–21, `MyCollator` L34–70) | Kolom `synonym_aug` (lemah) dan `back_translation` (kuat) sudah *pre-computed* di CSV. Di `MyCollator`, ditambahkan *stochastic synonym replacement* 5% (`naw.SynonymAug(aug_p=0.05)`), lalu ditokenisasi BERT (`max_length=255`). |
| **Dua Jaringan Berbeda Inisialisasi ($f, g$)** | Sec. 2.1, 2.3 | `code/models/netgroup.py` (`NetGroup.__init__` L18–35, `init_net` L38–44) | Menginisialisasi `num_nets = 2` model `AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=n_classes)` dengan *classification head* terinisialisasi acak berbeda dan optimizer `AdamW` terpisah. |
| **Supervised Loss ($\mathcal{L}_s$)**<br>$\mathcal{L}_s = \frac{1}{B}\sum_{b=1}^{B}\mathcal{H}(y_b, p_m(\alpha(x_b)))$ | Sec. 2.4 (Pers. 7) | `code/main.py` (L288–295)<br>`code/criterions/criterions.py` (`ce_loss` L7–19) | `outs_x_lb = netgroup.forward(x_lb, y_lb)` lalu menghitung `ce_loss` untuk masing-masing jaringan dan memperbarui bobot lewat `netgroup.update(sup_loss_nets)`. |
| **Estimasi Status Belajar Kelas ($\tilde{p}_t$)**<br>$\tilde{p}_t = \lambda \tilde{p}_{t-1} + (1-\lambda)\frac{1}{\mu B}\sum q_b$ | Sec. 2.2 (Pers. 1) | `code/main.py` (L208, L331, L340) | Diinisialisasi seragam `cw_avg_prob = torch.ones(n_classes) / n_classes` (L208). Diperbarui via EMA: `cw_avg_prob = cw_avg_prob * ema_momentum + torch.mean(probs_x_ulb_w, dim=0) * (1 - ema_momentum)` (L340). |
| **Adaptive Local Threshold ($\tau_t(c)$)**<br>$\tau_t(c) = \frac{\tilde{p}_t(c)}{\max_c(\tilde{p}_t(c))} \cdot \tau$ | Sec. 2.2 (Pers. 2) | `code/main.py` (L338–343) | `local_threshold = cw_avg_prob / torch.max(cw_avg_prob, dim=-1)[0]` lalu membentuk *mask* confidence: `u_psl_mask = max_probs.ge(pslt_global * local_threshold[max_idx])`. |
| **Pembuatan Hard Pseudo-Label ($\hat{q}_b$)** | Sec. 2.3 (Alg. 1) | `code/main.py` (L322–329) | Mengambil `max_idx = torch.argmax(logits_x_ulb_w, dim=-1)` dan mengubahnya ke *one-hot* (`F.one_hot`) pada cabang *weak augmentation* (`with torch.no_grad():`, L314). |
| **Cross-Labeling** ($\mathcal{L}_u^f, \mathcal{L}_u^g$) | Sec. 2.3 (Pers. 3) | `code/main.py` (L348–355) | Jika `cross_labeling=True`, jaringan ke-`i` mengambil `pseudo_label` dan `u_psl_mask` milik jaringan pasangannya `[(i+1) % num_nets]`. |
| **Weighted Disagreement & Agreement Update ($w_b$)**<br>$w_b = \delta \mathbb{1}(\text{disagree}) + (1-\delta)\mathbb{1}(\text{agree})$ | Sec. 2.4 (Pers. 4 & 5) | `code/main.py` (L357–376)<br>`code/criterions/criterions.py` (`consistency_loss` L21–36) | Menghitung `disagree_mask` dan `agree_mask`, menggabungkannya menjadi `disagree_weight_masked = disagree_weight * disagree_mask + (1 - disagree_weight) * agree_mask`, lalu mengalikan pada `consistency_loss`. |
| **Total Objective ($\mathcal{L} = \mathcal{L}_s + w_u \mathcal{L}_u$)** | Sec. 2.4 (Pers. 6) | `code/main.py` (L295, L375–379) | `total_unsup_loss = weight_u_loss * unsup_loss`, lalu parameter di-update via `netgroup.update(total_unsup_loss_nets)`. |
| **Evaluasi & Ensemble Probabilitas** | Sec. 3.1–3.2 | `code/main.py` (`evaluation` L141–186) | Prediksi akhir dihitung dari rata-rata probabilitas softmax kedua jaringan: `probs = torch.mean(torch.softmax(torch.stack(outs), dim=2), dim=0)`. Metrik: `accuracy_score` & `f1_score(..., average='macro')`. |
| **Early Stopping & Best Checkpoint** | Sec. 3.1 | `code/main.py` (L220–279, L417–418) | Validasi tiap `val_interval=25` step pada `dev_loader`. Model terbaik disimpan (`save_model`). Berhenti jika `acc_val` tidak naik selama `early_stop_tolerance=10` evaluasi, lalu uji model terbaik di `test_loader`. |
| **Multi-Run (5 Seed, Mean ± Std)** | Sec. 3.1–3.2 | `code/main.py` (`multiRun` L493–565) | Menjalankan `oneRun` sebanyak `num_runs=5` kali dengan *seed* berbeda, lalu menghitung rata-rata dan standar deviasi ke `summary_avgrun.csv`. |

---

## 4. Pemetaan Algoritma 1 (Paper) ke Baris Kode (`code/main.py`)

| Langkah Algoritma 1 (Paper) | Baris Kode di `code/main.py` |
| :--- | :--- |
| **Baris 1:** Input model $f, g$, batch $\mathcal{X}, \mathcal{U}$, hyperparameter | L41–74 (hyperparameter), L100 (`get_dataloader`), L113 (`NetGroup`) |
| **Baris 2–3:** Hitung *supervised loss* $\mathcal{L}_s$ untuk $f, g$ | L289–295 (`outs_x_lb`, `sup_loss_nets`, `netgroup.update`) |
| **Baris 4:** Estimasi *learning status* $\tilde{p}_t$ via EMA | L314–315 (forward *weak*), L331 (`probs_x_ulb_w`), L340 (`cw_avg_prob`) |
| **Baris 5–7:** Hitung *adaptive local threshold* $\tau_t(c)$ tiap kelas | L341–343 (`local_threshold`, `u_psl_mask`) |
| **Baris 9–11:** Hitung bobot sampel $w_b$ (*disagreement & agreement*) | L357–369 (`disagree_mask`, `agree_mask`, `disagree_weight_masked`) |
| **Baris 12:** Hitung *unsupervised loss* $\mathcal{L}_u^f, \mathcal{L}_u^g$ (*cross-labeling*) | L348–355 (tukar *pseudo-label*), L372–376 (`consistency_loss`) |
| **Baris 13:** Return & update parameter dengan $\mathcal{L}_s + w_u \mathcal{L}_u$ | L295 (update *sup*) & L379 (update *unsup* tiap iterasi `ul_ratio`) |

---

## 5. Pemetaan Hyperparameter (Tabel 10 Appendix A → Kode)

| Hyperparameter | Simbol Paper | Variabel Kode | AG News | Yahoo! Answer | IMDB |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Labeled Data / Class | $N_c$ | `n_labeled_per_class` | `10` | `20` | `10` |
| Batch Size | $B$ | `bs` | `8` | `4` | `4` |
| Learning Rate | $lr$ | `lr` | `1e-5` | `2e-5` | `2e-5` |
| Unsupervised Loss Weight | $w_u$ | `weight_u_loss` | `1` | `1` | `0.05` |
| EMA Decay | $\lambda$ | `ema_momentum` | `0.9` | `0.9` | `0.9` |
| Fixed Threshold | $\tau$ | `psl_threshold_h` | `0.98` | `0.98` | `0.98` |
| Disagreement Weight | $\delta$ | `disagree_weight` | `0.9` | `0.9` | `0.9` |
| Unlabeled Data Ratio | $\mu$ | `ul_ratio` | `10` | `10` | `10` |
| Model EMA Mode | — | `ema_mode` | `False` | `False` | `True` |

---

## 6. Pemetaan Eksperimen Paper ke Script

| Eksperimen di Paper | Target Tabel | Cara Menjalankan di Kode |
| :--- | :--- | :--- |
| **Perbandingan Utama (AG News, Yahoo!, IMDB)** | Tabel 3 | Jalankan `code/panel_main.py` (`num_runs=5`, `num_nets=2`, `cross_labeling=True`, `adaptive_threshold=True`, `weight_disagreement='True'`). |
| **Variasi Jumlah Label (5, 10, 15, 25, 100, 1000)** | Tabel 4 & 5 | Jalankan `code/panel_num_labels.py` (membandingkan `jointmatch`, `fixmatch`, dan `vanilla_ensemble`). |
| **Generalisasi Banyak Kelas (Empathetic, GoEmotions, Hurricane)** | Tabel 6 | Ubah `dataset` di `panel_main.py` ke `'empatheticdialogues'`, `'goemotions'`, atau `'hurricane'` dengan `n_labeled_per_class=10`. |
| **Ablation Study Komponen** | Tabel 8 | Ubah flag di `panel_main.py`: matikan salah satu dari `adaptive_threshold=False`, `cross_labeling=False`, atau `weight_disagreement=False`. |
| **Ablation Bobot Disagreement ($\delta$)** | Tabel 9 | Ubah `disagree_weight` di `panel_main.py` ke `0, 0.3, 0.5, 0.7, 0.9, 1.0`. |

---

## 7. Catatan Perbedaan Teknis: Paper vs Kode Resmi

Bagian ini penting untuk transparansi reproduksi dan persiapan tanya jawab:

1. **Definisi `disagree_mask` (`code/main.py` L360–362):**
   * Di paper (Pers. 4), *disagreement* didefinisikan berdasarkan perbedaan **label kelas prediksi** ($\hat{q}_b^f \neq \hat{q}_b^g$).
   * Di kode resmi, `disagree_mask` dihitung dengan `torch.logical_xor` pada **mask confidence** (`u_psl_masks_nets`), yakni ketika hanya salah satu model yang melewati *threshold* (dan `agree_mask` via `logical_and` saat keduanya melewati *threshold*).
2. **Pemisahan Step Update Loss (`code/main.py` L295 & L379):**
   * Di Algoritma 1 paper, $\mathcal{L}_s + w_u \mathcal{L}_u$ dioptimasi bersama dalam satu langkah.
   * Di kode resmi, bobot diperbarui terpisah: `1×` update dari *supervised loss* lalu diikuti `ul_ratio` (`10×`) update dari *unsupervised loss*.
3. **Shared `cw_avg_prob` (`code/main.py` L208 & L340):**
   * Variabel `cw_avg_prob` (estimasi *learning status* tiap kelas) digunakan bersama oleh semua jaringan di dalam loop `for i in range(num_nets):`, bukan disimpan terpisah per jaringan.
4. **Tipe Data `weight_disagreement` (`code/main.py` L357):**
   * Pengecekan menggunakan string `if weight_disagreement == 'True':` (bukan boolean `True`). Pemanggilan fungsi harus meneruskan string `'True'` agar fitur aktif.
5. **Augmentasi Berlapis (`code/utils/dataloader.py` L57–65):**
   * Selain augmentasi *pre-computed* di CSV (`synonym_aug` & `back_translation`), `MyCollator` juga menambahkan *stochastic synonym replacement* sebesar 5% (`aug_p=0.05`) secara *on-the-fly* saat pembentukan batch.

---

## 8. Peta Modifikasi / Eksperimen Tambahan (Tugas Besar)

> Ringkasan modifikasi tiap anggota; detail rancangan, hasil, dan analisis ada di README eksperimen masing-masing.

| No | Penanggung Jawab | Ide Modifikasi / Eksperimen | Lokasi Kode yang Dimodifikasi | Hipotesis / Tujuan Peningkatan |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Devina / `123140036` | **Warm-up bobot unsupervised loss** (`E1_unsupervised_loss_warmup`): bobot naik linear `0 → 1,0` selama `unsup_warmup_steps = 100` optimizer update per model | `eksperimen/E1/E1.ipynb` — **Cell 3** (`CONFIG["exp_name"]`, `unsup_warmup_steps=100`) dan **Cell 13** (`train_one_run`: `unsup_weight_at(optimizer_steps)`, logging `optimizer_steps` & `weight_u_loss`) | Mengurangi pengaruh pseudo-label keliru di awal training; diharapkan Macro-F1 naik dibanding baseline. Status: belum dijalankan. |
| 2 | Muhammad Rafiq Ridho / `123140197` | **E2a_L4:** *Confidence-Guided Soft Weighting* (bobot kontinu *True Agreement* `0,15–0,30`, *True Disagreement* `0,30–0,90`); **E2b_L4:** + *Temporal Reliability Tracker* `R_t(idx)` (EMA *margin* dan konsistensi kelas, `beta = 0,80`) | `eksperimen/E2/E2a_L4.ipynb` — **Cell 3**, **Cell 11**, **Cell 12–15**; `E2b_L4.ipynb` — **Cell 3**, **Cell 7**, **Cell 11**, **Cell 13–15** | Mengganti bobot biner XOR/AND (`0,9/0,1`) yang terlalu kaku; sampel *disagreement* ber-*confidence* rendah diredam dan sampel *agreement* bersih diberi bobot lebih tinggi. Diharapkan Acc/F1 naik, *Business* membaik, dan `std` menyempit. Hasil 3 seed L4: E2a_L4 `86,89 ± 0,96%`, E2b_L4 `88,20 ± 0,31%`. |
| 3 | Andryano Shevchenko Limbong / `123140205` | **E3-lite:** retune `CONFIG` (`lr=8e-6`, `ul_ratio=12`, `psl_threshold_h=0,97`, `ema_momentum=0,95`, `disagree_weight=0,85`, `early_stop_tolerance=20`); **E3a:** stabilisasi (model EMA `0,999`, grad clip `1,0`, patience `20`); **E3b:** paket stabilisasi E3a + retune + `weight_decay=0,02` + warmup `50` + cosine horizon `1000` | `eksperimen/E3/E3-lite-config-retune.ipynb` — **Cell 3**; `E3-a-stabilized.ipynb` — **Cell 3, 9, 13**; `E3-b-stabilized-retuned.ipynb` — **Cell 3, 9, 13, 14, W&B** | Menstabilkan Seed 1 yang runtuh (`84,86%`) dan menekan variansi `±1,08%`; E3-lite menguji retune tanpa ubah kode, E3a mengisolasi paket stabilisasi, E3b kandidat final untuk target internal `≥88%`. Status: E3-lite 5 seed selesai (`87,48 ± 0,91%`); E3a belum dijalankan; E3b screening gagal gate (Seed 1 collapse). |
| 4 | Revolusi / `123140199` | *Soft Thresholding* ala SoftMatch pada *unsupervised consistency loss* (`E4_softmatch_soft_threshold`) | `eksperimen/E4/E4.ipynb` — **Cell 3** (`CONFIG`: `soft_threshold`, `softmatch_sigma`, `soft_loss_normalize`), **Cell 10** (baru: `consistency_loss_soft_weight`), **Cell 11** (baru: `compute_soft_threshold_weights`; `select_peer_pseudo_label` + argumen `u_psl_weights_nets`), **Cell 13** (`train_one_run`, kolom `soft_weight_mean`) | Mengganti *gate* biner `max_probs.ge(tau * local_threshold[k])` dengan bobot kontinu *truncated Gaussian* agar sampel di bawah *threshold* tetap berkontribusi dengan bobot kecil; menaikkan kuantitas pseudo-label tanpa mengorbankan kualitas → Akurasi & Macro-F1 naik, khususnya kelas *Business* |
| 5 | Bonifasius Ezra Mariano / `123140196` | **Label smoothing** pada *unsupervised consistency loss* (`E5_label_smoothing_consistency`): `epsilon = 0,1`, target `q_smooth = (1-epsilon) q_hat + epsilon/C` | `eksperimen/E5/E5.ipynb` — **Cell 3** (`CONFIG["exp_name"]`, `label_smoothing=0.1`), **Cell 10** (`consistency_loss`: smoothing target one-hot), **Cell 13** (`train_one_run`: meneruskan `label_smoothing`) | Meredam *confirmation bias* dari ~10–11% pseudo-label keliru, memperbaiki kelas *Business*, dan menekan variansi antar seed. Hasil 5 seed: Acc `87,61 ± 0,49%`, F1 `87,59 ± 0,51%` (+0,68%). |
