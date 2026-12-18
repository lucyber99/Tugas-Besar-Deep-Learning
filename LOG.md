# LOG — Catatan Perubahan Kode

Dokumen ini mencatat seluruh perubahan kode yang dilakukan pada repositori Tugas Besar
Deep Learning (reproduksi **JointMatch**, EMNLP 2023). Entri terbaru ditulis paling atas.

Cara membaca:
- Nomor **Cell** mengikuti komentar `# [CELL n]` di dalam notebook. Baseline memiliki **15 cell kode**
  (total **26 cell** termasuk markdown).
- Setiap perubahan wajib menyebut: tanggal, file/cell, apa yang diubah, dan alasannya.
- Perubahan algoritma/eksperimen juga wajib dicatat di `eksperimen/E<n>/README.md` masing-masing.

---

## 25. Anotasi Kode Inti Soft Thresholding di `E4.ipynb` (Blok Teks) — 2026-12-14

**File:** `eksperimen/E4/E4.ipynb` (+3 cell markdown, header diperluas), `LOG.md`
**Penanggung jawab:** E4 (nama/NIM belum diisi)
**Jenis:** dokumentasi dalam-notebook (tanpa perubahan kode)

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| Notebook E4 tidak menunjuk secara eksplisit di mana kode inti *soft thresholding* berada | Menambahkan **3 cell markdown** tepat di sebelah kode terkait + satu bagian peta kode di header: (1) sebelum `[CELL 10]` — agregasi loss `sum(loss*w)/sum(w)` dan peringatan confound 5,73x; (2) sebelum `[CELL 11]` — **INTI** 3 baris `compute_soft_threshold_weights` beserta rumus, tabel nilai bobot, catatan `sigma` = adaptasi, dan hasil kolaps; (3) sebelum `[CELL 13]` — empat titik pemakaian (baris 165–173, 180, 189, 91/223) termasuk kolom monitoring `soft_weight_mean` | Membuat kode inti eksperimen dapat ditemukan dan dipahami langsung dari notebook (untuk laporan, presentasi, dan tanya jawab) |

**Dampak (tanpa perubahan hasil):** 26 -> **29 cell** (15 kode + 14 markdown). Verifikasi: **0 cell kode hilang dan 0 cell kode berubah** (perbandingan set sumber sebelum/sesudah), 0 *output* tersisa, seluruh cell kode lolos kompilasi. Indeks JSON cell bergeser karena penyisipan markdown — ini **penting untuk eksekusi headless**: cell harus dipilih berdasarkan label `# [CELL n]`, bukan indeks numerik.

---

## 24. Hasil Run Lokal E4 (Seed 1) — Soft Thresholding Kolaps — 2026-12-14

**File:** `eksperimen/E4/hasil/*` (7 CSV/JSON + 5 PNG), `eksperimen/E4/README.md`, `README.md`, `LOG.md`
**Penanggung jawab:** E4 (nama/NIM belum diisi)
**Jenis:** hasil eksperimen (run lokal 1 seed, GPU 4 GB) — **hasil negatif**

| Metrik | Baseline seed 1 | E4 seed 1 | Selisih |
| :--- | :---: | :---: | :---: |
| Test Accuracy | `84,86%` | **`84,24%`** | **`−0,62%`** |
| Test Macro-F1 | — | `84,07%` | — |

Selesai 136,5 menit, `early stop` di step 300 (best step 50), capaian paper `96,08%` / `95,93%`.
Per kelas: World `87,2%`, Sports `98,5%`, Business `77,8%`, Sci/Tech `73,5%`. Di antara slot repo pada seed 1: E5 `88,37%` > E3-lite `85,91%` > baseline `84,86%` > **E4 `84,24%`**.

**Hasil run lokal seed 1 (selesai 2026-12-14, 136,5 menit, `early stop` step 300, best step 50) — HASIL NEGATIF:**

- **Test Accuracy `84,24%` | Test Macro-F1 `84,07%`** vs baseline seed 1 `84,86%` → **`−0,62%`**; capaian paper `96,08%` / `95,93%`. Di antara slot repo pada seed 1: E5 `88,37%` > E3-lite `85,91%` > baseline `84,86%` > **E4 `84,24%`**.
- Per kelas: World `87,2%`, Sports `98,5%`, Business `77,8%`, Sci/Tech `73,5%`.
- **Mekanisme kolaps (terekam penuh):** `soft_weight_mean` naik monoton 0,019 → 0,958 sehingga *gate* praktis hilang (`psl_ratio` 0,002 → **0,945**) sementara `acc_psl` jatuh 0,88 → 0,26; model lalu kolaps ke satu kelas (Val Acc 25,00% = tebakan acak, `f1 = 0,10`).
- Penyebab bertumpuk: `sigma = 0,10` (adaptasi, bukan angka SoftMatch) terlalu lebar, **dan** confound magnitudo loss yang sudah didokumentasikan di §1.4 (agregasi `sum/sum(w)` = 5,73× baseline `mean/B`) membuat bobot efektif term unsupervised jauh lebih kuat dari setelan paper.
- Artefak disalin ke `eksperimen/E4/hasil/` (7 CSV/JSON + 5 PNG; bobot `.pt` tidak di-*commit*): termasuk `analysis_seed1_trajectory.csv` dan `e4_collapse_softweight.png` sebagai bukti.
- **Catatan teknis run lokal:** cell plot notebook distop oleh `timeout` cap karena `plt.show()` nge-block pada proses headless; PNG yang belum terbentuk diregenerasi dengan `MPLBACKEND=Agg` dari `training_statistics_seed1.csv` + evaluasi ulang checkpoint terbaik ke *test* (`84,24%` / `84,07%` konsisten dengan nilai saat run).
- **Uji lanjutan (belum dijalankan):** `sigma = 0,02`; `soft_loss_normalize = False`; pembatasan bobot; kombinasi dengan E5.

**Dampak:** slot E4 terisi dengan hasil jujur; `eksperimen/E4/hasil/` menyimpan bukti kolaps (`analysis_seed1_trajectory.csv`, `e4_collapse_softweight.png`) dan `eksperimen/E4/README.md` §4 memuat mekanisme lengkapnya. **Belum ada run 5 seed**; uji lanjutan yang direkomendasikan (`sigma = 0,02`, `soft_loss_normalize = False`) belum dijalankan.

---

## 23. Finalisasi Laporan IEEE (Email 5 Anggota, Abstract, Sinkronisasi E1/E3a/E3b, Hapus Baris Strip & Pernyataan) — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Devina Kartika (123140036)  
**Jenis:** penyelarasan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| Blok penulis pada `docs/laporan/main.tex` hanya mencantumkan 1 alamat email (`muhammad.123140197@student.itera.ac.id`) | Melengkapi 5 alamat email anggota kelompok sesuai format `<nama_depan>.<nim>@student.itera.ac.id` | Menampilkan kontak seluruh penulis pada *header* makalah IEEE |
| Bagian `Abstract` dan `Acknowledgment` masih berisi *placeholder*; Bab I, III, IV, dan V belum menyertakan hasil final E1 serta hasil penyaringan E3a/E3b | Mengisi penuh `Abstract` dan `Acknowledgment`, menghapus kalimat *placeholder* di bawah `\section{Introduction}`, memperbarui Bab I, III (`E1`, `E3`), IV (`Protokol Evaluasi`, `Table I`, `Analisis dan Pembahasan`), serta V (`Conclusion`) sesuai versi PDF terbaru | Menyelaraskan seluruh isi makalah dengan hasil eksperimen E1, E2, E3, dan E5 terbaru |
| `Table I` memuat baris `E4` bertanda `---` beserta catatan kakinya, dan akhir dokumen masih memuat bagian `PERNYATAAN` | Menghapus baris `E4` yang bertanda `---` beserta catatan kaki di `Table I`, serta menghapus bagian `PERNYATAAN` di akhir `docs/laporan/main.tex` | Memastikan tabel hanya menampilkan eksperimen yang memiliki hasil uji dan merapikan bagian penutup makalah |
| `docs/laporan/main.pdf` versi sebelum penyelarasan (5 halaman, 298.758 bytes) | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (5 halaman, 304.280 bytes) tanpa *error* atau *undefined citation* | Memverifikasi tata letak akhir 5 halaman dan kompilasi bersih |

**Dampak:** Seluruh isi laporan `docs/laporan/main.tex` telah selaras dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (5 halaman; tidak mengubah kode eksperimen).

---

## 22. Hasil Eksperimen E1 (5 Seed, Colab A100) & Ekstraksi Grafik — 2026-12-14

**File:** `eksperimen/E1/E1.ipynb`, `eksperimen/E1/README.md`, `eksperimen/E1/hasil/learning_curves.png`, `eksperimen/E1/hasil/pseudo_label_quantity_quality.png`, `eksperimen/E1/hasil/classwise_pseudo_labels.png`, `eksperimen/E1/hasil/confmat_norm.png`  
**Penanggung jawab:** Devina Kartika (123140036)  
**Jenis:** dokumentasi hasil eksperimen E1 (5 seed penuh) & push ke GitHub (`a034796`)

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `eksperimen/E1/README.md` masih berstatus belum dijalankan dan `eksperimen/E1/hasil/` kosong (hanya `.gitkeep`) | Mengisi hasil 5 *seed* E1 pada `eksperimen/E1/README.md` (Test Accuracy `87,64% ± 0,50%`, Test Macro-F1 `87,64% ± 0,51%`, rincian per *seed*, analisis kelas, dan keterbatasan lintas-GPU), mengekstrak 4 grafik PNG dari output `E1.ipynb` ke `eksperimen/E1/hasil/`, serta mem-*push* commit `a034796` ke cabang `main` | Mendokumentasikan hasil penuh eksperimen E1 (*warm-up* bobot *unsupervised loss*) |

**Dampak (5 Seed `[0..4]`, Google Colab NVIDIA A100-SXM4-40GB, total 91,06 menit):**
- **Test Accuracy:** **`87,64% ± 0,50%`** (`+0,71%` vs baseline `86,93% ± 1,08%`, `std −0,58%`, capaian `99,96%` dari paper `87,68%`).
- **Test Macro-F1:** **`87,64% ± 0,51%`** (`+0,73%` vs baseline `86,91% ± 1,07%`, `std −0,56%`, capaian `100,00%` dari paper `87,64%`).
- **Per Seed & Kelas:** Seed 1 melonjak `84,86% → 88,25%` (`+3,39%`), dan rata-rata akurasi kelas *Business* naik dari `78,96%` menjadi `83,24%` (`+4,28%`).

---

## 21. Artefak Visual E2 (`E2a_L4` & `E2b_L4`) dan Diagram Alur — 2026-12-14

**File:** `eksperimen/E2/README.md`, `eksperimen/E2/hasil/E2a_L4/*` (4 PNG), `eksperimen/E2/hasil/E2b_L4/*` (4 PNG), `eksperimen/E2/hasil/alur_proses_E2a_L4.png`, `eksperimen/E2/hasil/alur_proses_E2b_L4.png`, `LOG.md`  
**Penanggung jawab:** Muhammad Rafiq Ridho (123140197)  
**Jenis:** pelengkapan artefak visual eksperimen `E2` & pembersihan berkas lama

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| Grafik evaluasi `E2a_L4` & `E2b_L4` belum terunggah ke `eksperimen/E2/hasil/` dan masih terdapat `eksperimen/E2/alur_eksperimen_E2a.jpg` lama | Menambahkan masing-masing 4 grafik PNG (`learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, `confmat_norm.png`) ke `eksperimen/E2/hasil/E2a_L4/` dan `eksperimen/E2/hasil/E2b_L4/`, menambahkan diagram `alur_proses_E2a_L4.png` & `alur_proses_E2b_L4.png`, serta menghapus `alur_eksperimen_E2a.jpg` dan duplikat CSV `baseline_L4` | Melengkapi bukti visual eksperimen berpasangan E2 pada Colab NVIDIA L4 dan merapikan struktur folder `eksperimen/E2/hasil/` |
| `eksperimen/E2/README.md` merujuk pada path berkas lama | Diperbarui agar selaras dengan daftar berkas grafik & diagram alur terbaru | Konsistensi dokumentasi eksperimen E2 |

**Dampak:** Seluruh artefak visual `E2a_L4` dan `E2b_L4` beserta diagram alurnya kini terdokumentasi lengkap di repositori (tidak mengubah angka hasil eksperimen).

---

## 20. Screening E3-a (2 Seed) — Stabilized JointMatch (Lulus Gate) — 2026-12-14

**File:** `eksperimen/E3/E3-a-stabilized.ipynb`, `eksperimen/E3/Hasil-E3-a-stabilized/*` (CSV/JSON/PNG), `eksperimen/E3/README.md`, `LOG.md`  
**Penanggung jawab:** Andryano (`E3`)  
**Jenis:** eksperimen (`E3-a-stabilized`, screening 2 seed) & ekstraksi artefak hasil

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| E3-a-stabilized sudah dijalankan di Kaggle (Tesla T4) untuk screening seed `[0, 1]`, tetapi artefak hasil belum ada di `eksperimen/E3/Hasil-E3-a-stabilized/` | Mengekstrak 4 grafik PNG (`learning_curves.png`, `pseudo_label_quantity_quality.png`, `classwise_pseudo_labels.png`, `confmat_norm.png`), `config_used.json`, `summary_per_seed.csv`, `summary_avgrun.csv`, serta `training_statistics_seed0.csv` & `training_statistics_seed1.csv` dari output notebook ke `eksperimen/E3/Hasil-E3-a-stabilized/` | Menyediakan bukti hasil screening E3-a di repositori |
| `eksperimen/E3/README.md` masih berupa template kosong | Mengisi rancangan eksperimen, hasil screening 2 seed E3-a-stabilized, daftar berkas di `Hasil-E3-a-stabilized/`, analisis, dan keterbatasan | Dokumentasi eksperimen sesuai kondisi terbaru |

**Dampak (screening 2 seed `[0, 1]`, Kaggle Tesla T4):**
- **Accuracy `88,15% ± 0,02%`**, **Macro-F1 `88,17% ± 0,02%`** (100,53% / 100,60% dari angka paper `87,68%` / `87,64%`); mean dev Acc `88,25% ± 0,01%`, mean dev F1 `88,27% ± 0,00%`.
- Per seed: Seed 0 test `88,12%` / `88,15%` (best step 375, durasi 133,67 menit); Seed 1 test `88,17%` / `88,18%` (best step 375, durasi 131,99 menit).
- Kedua seed stabil tanpa class collapse dan melampaui gate dev (`87,25%`).

---

## 19. Screening E3-b (2 Seed) — Class Collapse Seed 1 — 2026-12-14

**File:** `eksperimen/E3/E3-b-stabilized-retuned.ipynb`, `eksperimen/E3/JointMatch_TubesDL/results/E3-b-stabilized-retuned/*` (lokal), `eksperimen/E3/Hasil-E3-b-stabilized-retuned/*` (CSV/JSON/PNG), `eksperimen/E3/README.md`, `README.md`, `LOG.md`  
**Penanggung jawab:** Andryano (`E3`)  
**Jenis:** eksperimen (`E3-b-stabilized-retuned`, screening 2 seed) & perbaikan memori/W&B

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| E3-b sudah diimplementasikan, tetapi belum punya hasil dan masih berisiko OOM di GPU 8 GB | `EMA.apply_shadow()`/`restore()` memakai swap referensi tanpa `backup` clone; `EMA.update()` in-place; checkpoint disimpan lewat CPU; gradien dibebaskan sebelum dev/test eval; eval batch size `8` | Menghindari OOM saat evaluasi dan menjaga training tetap berjalan |
| Cell W&B menolak `run_stage="screening"` | Screening diarahkan ke group terpisah `E3-b-stabilized-retuned-screening` (run `...-screening-seed0/1` + aggregate); group final tetap untuk 5 seed | Menyimpan bukti screening tanpa mencampurnya dengan hasil final |
| E3-b belum punya angka | Menjalankan screening seed `[0, 1]`; 9 artefak disalin ke `eksperimen/E3/Hasil-E3-b-stabilized-retuned/` | Menyediakan bukti awal dan bahan analisis |
| `eksperimen/E3/README.md` masih template | Diisi ringkasan varian E3-lite/E3a/E3b, hasil E3-lite & screening E3-b, analisis class collapse Seed 1, cara menjalankan, dan keterbatasan | Dokumentasi eksperimen sesuai kondisi terbaru |

**Dampak (screening 2 seed `[0,1]`, RTX 5060 Ti):**
- **Accuracy `83,50% ± 4,33%`**, **Macro-F1 `83,72% ± 4,13%`**; mean dev Acc `83,72% ± 4,17%`.
- Per seed: Seed 0 test `87,83%`/`87,85%` (best step 675); Seed 1 test `79,17%`/`79,59%` (best step 100).
- **Seed 1 class collapse:** `cw_avg_prob` menjadi `[0,006, 0,008, 0,008, 0,977]` di step 100 (97,7% Sci/Tech); pseudo-label accuracy `83,7%` (step 75) → `69,6%` (step 100) → `24,3%` (step 125); dev turun `66,9%` (step 125) lalu `40,6%` (step 600).
- Gate dev E3-b (`E3-lite dev mean 87,52% + 0,2 = 87,72%`) tidak lulus; **full 5 seed tidak dijalankan**.
- E3a belum dijalankan. Kandidat perbaikan: matikan/shorten warmup, kembalikan `psl_threshold_h=0,98`, atau turunkan `ul_ratio=10`; uji satu perubahan per screening.

---

## 18. Pembaruan Laporan IEEE Bab V (Conclusion) — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Devina Kartika (123140036)  
**Jenis:** penyusunan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `docs/laporan/main.tex` masih berisi *placeholder* 1 baris pada Bab V (`\section{Conclusion}`) | Mengisi penuh Bab V dengan 3 paragraf: ringkasan reproduksi *baseline* (86,93 $\pm$ 1,08\% akurasi, 86,91 $\pm$ 1,07\% Macro-F1, melampaui ambang 95\% dari paper rujukan~\cite{zou2023jointmatch}), temuan utama E2b berpasangan di Colab NVIDIA L4 (88,20 $\pm$ 0,31\% akurasi, 88,19 $\pm$ 0,32\% Macro-F1, +1,64 poin persentase dengan `std` turun menjadi 0,31), serta capaian E3-lite/E5 dan rencana pekerjaan lanjutan (E1, E3a, E3b, E4, perluasan E2 ke 5 *seed*, serta protokol evaluasi seragam) | Melengkapi Bab V laporan teknis sesuai format `IEEEtran` |
| `docs/laporan/main.pdf` versi setelah Bab IV (5 halaman, 296.810 bytes) | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (5 halaman, 298.158 bytes) tanpa *error* atau *undefined citation* | Memverifikasi tata letak akhir Bab V dan kesiapan kompilasi laporan |

**Dampak:** Bab V (*Conclusion*) selesai disusun dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (5 halaman; tidak mengubah kode eksperimen).

---

## 17. Pembaruan Laporan IEEE Bab IV (Experiments and Results) & Gambar Matriks Konfusi — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/figures/confmat_norm.png` (baru), `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Muhammad Rafiq Ridho (123140197)  
**Jenis:** penyusunan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `docs/laporan/main.tex` masih berisi *placeholder* pada Bab IV (`Protokol Evaluasi`, `Hasil Baseline dan Eksperimen`, `Analisis dan Pembahasan`), tabel contoh 3 baris, serta kotak *placeholder* gambar | Mengisi penuh Bab IV: `A. Protokol Evaluasi` (metrik akurasi & Macro-F1, protokol berpasangan Colab L4 3 *seed* untuk E2, serta transparansi perbedaan lingkungan GPU), `B. Hasil Baseline dan Eksperimen` dengan `Table I` 2-kolom lengkap (`Lingkungan GPU`, `Seed`, `Akurasi`, `Macro-F1` untuk paper, baseline, E1–E5, memakai tanda `---` untuk varian belum selesai) dan `Fig. 1` (`figures/confmat_norm.png`), serta `C. Analisis dan Pembahasan` (capaian baseline `99,14%` / `99,16%` $\ge 95\%$, analisis kelas *Sports* vs *Business* pada `Fig. 1`, hasil kausal berpasangan E2a/E2b pada L4, serta interpretasi lintas-GPU E3-lite & E5) | Melengkapi Bab IV laporan teknis secara akurat, transparan terhadap perbedaan perangkat keras, dan sesuai standar IEEE |
| `docs/laporan/figures/` kosong (`.gitkeep`) | Menyalin `eksperimen/E2/hasil/baseline_L4/confmat_norm.png` ke `docs/laporan/figures/confmat_norm.png` | Menyediakan gambar matriks konfusi ternormalisasi *baseline* agar `main.tex` mandiri saat di-*compile* |
| `docs/laporan/main.pdf` versi setelah Bab III (4 halaman, 188.659 bytes) | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (**5 halaman**, 296.810 bytes) tanpa *error* | Memverifikasi tata letak tabel 2-kolom, gambar, sitasi, dan batas 4–6 halaman IEEE |

**Dampak:** Bab IV (*Experiments and Results*) selesai disusun dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (5 halaman; tidak mengubah kode eksperimen).

---

## 16. Pembaruan Laporan IEEE Bab III (Methodology) — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Devina Kartika (123140036)  
**Jenis:** penyusunan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `docs/laporan/main.tex` masih berisi *placeholder* 1 baris pada Bab III (`Dataset dan Pra-pemrosesan`, `Arsitektur dan Reproduksi Baseline`, dan `Rancangan Eksperimen Modifikasi`) | Mengisi penuh subbab `A. Dataset dan Pra-pemrosesan` (2 paragraf: pembagian AG News 40 berlabel / 19.960 tak berlabel / 8.000 validasi / 7.600 uji, augmentasi sinonim & *back-translation*, panjang 255 token), `B. Arsitektur dan Reproduksi Baseline` (3 paragraf: 2× `bert-base-uncased`, *cross-labeling*, persamaan $\tau_t(c)$ dan $\mathcal{L}$, jadwal 1:10, XOR/AND 0,9/0,1, AdamW $10^{-5}$, *early stopping*, 5 *seed*), dan `C. Rancangan Eksperimen Modifikasi` (rancangan E1–E5 beserta protokol evaluasi per lingkungan komputasi), dengan sitasi terpetakan ke `references.bib` (`zou2023jointmatch`, `zhang2015agnews`, `chen2023softmatch`, `sosea2022aumst`) | Menyusun Bab III laporan teknis sesuai format `IEEEtran` |
| `docs/laporan/main.pdf` versi setelah Bab II (3 halaman, 102.064 bytes) | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (4 halaman, 188.659 bytes) tanpa *error* atau *undefined citation* | Memverifikasi tata letak persamaan, sitasi, dan hasil kompilasi laporan setelah penambahan Bab III |

**Dampak:** Bab III (*Methodology*) selesai disusun dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (tidak mengubah kode eksperimen).

---

## 15. Pembaruan Laporan IEEE Bab II (Related Work) & Sitasi — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/references.bib`, `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Devina Kartika (123140036)  
**Jenis:** penyusunan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `docs/laporan/main.tex` masih berisi *placeholder* 1 baris pada Bab II (`Semi-Supervised Text Classification` dan `Metode JointMatch`) | Mengisi penuh subbab `A. Semi-Supervised Text Classification` (3 paragraf: tinjauan pendekatan SSTC generatif/graf/*self-training*, *pseudo-labeling* & dinamika pelatihan/konsistensi, serta batas antarkelas & pembobotan kontinu menuju E2a/E2b/E4) dan `B. Metode JointMatch` (2 paragraf: mekanisme *cross-labeling* & *disagreement weighting* serta landasan eksperimen E1–E5 pada skenario AG News 10 label/kelas), dengan pemformatan istilah asing `\textit{...}` dan sitasi `~\cite{...}` | Menyusun Bab II laporan teknis sesuai format `IEEEtran` dan menghubungkan tinjauan pustaka dengan desain eksperimen |
| `docs/laporan/references.bib` belum memuat rujukan Duarte & Berton (2023), SAT (Chen dkk., 2022), dan ProtoS2 (Yang dkk., 2023) | Menambahkan 3 entri BibTeX terverifikasi (`duarte2023review`, `chen2022sat`, `yang2023protos2`) melengkapi entri yang sudah ada (`zou2023jointmatch`, `sosea2022aumst`, `chen2023softmatch`) | Memenuhi kebutuhan sitasi Bab II sesuai gaya `IEEEtran` tanpa menyertakan tautan mentah di badan naskah |
| `docs/laporan/main.pdf` versi setelah Bab I (2 halaman, 95.393 bytes) | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (3 halaman, 102.064 bytes) tanpa *error* atau *undefined citation* | Memverifikasi tata letak, sitasi, dan hasil kompilasi laporan setelah penambahan Bab II |

**Dampak:** Bab II (*Related Work*) beserta seluruh sitasi terkait selesai disusun dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (tidak mengubah kode eksperimen).

---

## 14. Pembaruan Laporan IEEE Bab I (Latar Belakang, Rumusan Masalah, Tujuan) & Sitasi — 2026-12-14

**File:** `docs/laporan/main.tex`, `docs/laporan/references.bib`, `docs/laporan/main.pdf`, `LOG.md`  
**Penanggung jawab:** Muhammad Rafiq Ridho (123140197)  
**Jenis:** penyusunan dokumen laporan teknis IEEE & kompilasi PDF

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `docs/laporan/main.tex` masih berisi *placeholder* 1 baris pada Bab I (`Latar Belakang`, `Rumusan Masalah`, `Tujuan`) dan belum memuat pengaturan *justify* eksplisit untuk teks 2 kolom | Mengisi penuh subbab `A. Latar Belakang` (4 paragraf: konteks SSTC, mekanisme JointMatch, ringkasan reproduksi baseline AG News, dan ikhtisar varian E1, E2, E3, E5), memisahkan `B. Rumusan Masalah` dan `C. Tujuan` (masing-masing 2 poin bernomor), serta menambahkan `\usepackage{ragged2e}`, `\usepackage{microtype}`, `\emergencystretch=1.5em`, dan `\justifying` (judul `\subsection` tetap gaya standar `IEEEtran` tidak *bold*) | Menyusun Bab I laporan teknis sesuai format IEEE 4–6 halaman dengan perataan teks rapi |
| `docs/laporan/references.bib` hanya memuat 2 referensi (`zou2023jointmatch`, `zhang2015agnews`) | Melengkapi daftar pustaka BibTeX menjadi 7 entri terverifikasi (`sohn2020fixmatch`, `wang2023freematch`, `arazo2020pseudo`, `zou2023jointmatch`, `chen2023softmatch`, `sosea2022aumst`, `zhang2015agnews`) | Menyelaraskan sitasi `[1]`–`[6]` pada Bab I dengan gaya `IEEEtran` |
| `docs/laporan/main.pdf` versi template awal | Di-*compile* ulang via MiKTeX (`pdflatex → bibtex → pdflatex → pdflatex`) menjadi PDF terbaru (2 halaman, 95.393 bytes) tanpa *error* atau *undefined citation* | Memverifikasi tata letak, sitasi, dan kesiapan kompilasi laporan |

**Dampak:** Bab I laporan IEEE beserta sitasi `[1]`–`[6]` selesai disusun dan terverifikasi ter-*compile* bersih ke `docs/laporan/main.pdf` (tidak mengubah kode eksperimen).

---

## 13. Notebook Eksperimen E4 (Soft Thresholding ala SoftMatch) — 2026-12-14

**File:** `eksperimen/E4/E4.ipynb` (Cell 0, 3, 10, 11, 13 + markdown Bagian 6–8; output dibersihkan), `eksperimen/E4/README.md` (baru), `README.md`, `PAPER_TO_CODE.md` (§8), `LOG.md`
**Penanggung jawab:** E4 (nama/NIM belum diisi di `README.md`)
**Jenis:** implementasi notebook eksperimen baru (belum ada training)

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `eksperimen/E4/E4.ipynb` masih salinan mentah baseline dengan 26 cell penuh *output* dan `CONFIG["exp_name"] = "baseline_jointmatch_agnews"` | Notebook E4 dengan `CONFIG["exp_name"] = "E4_softmatch_soft_threshold"`, seluruh *output* dibersihkan, dan konfigurasi baru `soft_threshold = True`, `softmatch_sigma = 0,10`, `soft_loss_normalize = True` + baris audit `[E4-SOFTMATCH]` di Cell 3 | Menyiapkan satu eksperimen modifikasi (*soft threshold* ala SoftMatch) dengan folder hasil terpisah `results/E4_softmatch_soft_threshold/`, mengikuti aturan "ubah satu hal saja" |
| `u_psl_mask = max_probs.ge(tau * local_threshold[k])` dipakai sebagai *gate* biner pada `consistency_loss` (`loss * mask`) | Cell 11 menambah `compute_soft_threshold_weights` (bobot kontinu *truncated Gaussian* `w_b = exp(-(p_b - mu_k)^2 / (2 sigma^2))`, `mu_k = tau * local_threshold[k]`); Cell 10 menambah `consistency_loss_soft_weight` dengan agregasi `sum(loss * w) / sum(w)`; Cell 13 memilih jalur loss berdasarkan `config["soft_threshold"]` | Menerapkan gagasan inti SoftMatch: sampel di bawah *threshold* tidak lagi dipotong menjadi 0, melainkan diberi bobot kecil sehingga kuantitas pseudo-label naik tanpa menurunkan kualitas. Fungsi `consistency_loss` asli dibiarkan utuh agar baseline tetap reproducible dengan `soft_threshold = False` |
| `select_peer_pseudo_label` mengembalikan `(pseudo_label, u_psl_mask)` | Mengembalikan `(pseudo_label, u_psl_mask, u_psl_weight)` dengan argumen opsional `u_psl_weights_nets` (default `None` → perilaku identik baseline) | Bobot kontinu harus berasal dari jaringan *peer* yang sama dengan pseudo-label & *hard mask*-nya (*cross-labeling*), sementara pemanggilan lama tetap kompatibel |
| Statistik training hanya mencatat `psl_ratio` & `acc_psl` (dihitung dari *hard mask* `tau = 0,98`) | Menambah kolom `soft_weight_mean` (rata-rata bobot kontinu per titik validasi) di `training_statistics_seed*.csv`; `psl_ratio`/`acc_psl` **tetap** memakai *hard mask* | Menjaga angka kuantitas/kualitas pseudo-label *apple-to-apple* dengan baseline sekaligus menyediakan metrik baru untuk memantau efek *soft threshold* |
| Belum ada dokumen rancangan, hasil, dan analisis E4 | `eksperimen/E4/README.md` diisi penuh: rancangan, rumus, tabel tiga peran *hard mask*, tabel nilai bobot untuk `sigma = 0,10`, dua keputusan desain (normalisasi massa bobot & pemilihan `sigma`), cara menjalankan, tabel hasil kosong, rencana analisis, dan keterbatasan | Mengisi slot E4 pada struktur repository dan menyiapkan kerangka pelaporan |
| Tabel `PAPER_TO_CODE.md` §8 baris 4, tabel "Daftar Eksperimen" & "Hasil" di `README.md` masih `(isi)` untuk E4 | Diisi ringkasan E4 (kategori, perubahan, lokasi kode, hipotesis, status belum dijalankan) | Konsistensi lintas dokumen |

**Revisi — 2026-12-14 (setelah commit pertama, sebelum push):**

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `eksperimen/E4/E4.ipynb` diturunkan dari salinan lama `eksperimen/E2/JointMatch_Baseline_AGNews_L4.ipynb` yang **belum** memuat `MEMORY-PATCH v4` (masih `retain_graph=True`, tanpa `torch.utils.checkpoint`) | Notebook diturunkan ulang dari `baseline/JointMatch_Baseline_AGNews.ipynb` **terbaru** (`MEMORY-PATCH v4`: gradient checkpointing per encoder layer, `retain_graph` dihapus, `PYTORCH_CUDA_ALLOC_CONF`) dan seluruh 21 edit E4 diterapkan ulang melalui spec + patcher (setiap edit divalidasi tepat satu kecocokan) | Tanpa v4, training 2×BERT `batch_size=8`, `max_length=255` memakai ±6,55 GiB VRAM (OOM di GPU 8 GB, mustahil di GPU 4 GB) dan notebook tidak lagi *apple-to-apple* dengan baseline terbaru repo |

> **Temuan penting untuk pemilik slot lain:** `eksperimen/E1/E1.ipynb` dan `eksperimen/E5/E5.ipynb` juga masih turunan salinan lama (mengandung `retain_graph=True`, tanpa `MEMORY-PATCH v4`). Efek v4 sudah diverifikasi tidak mengubah hasil (loss & gradien bit-identik), jadi angka E1/E5 tetap sah — tetapi keduanya lebih boros VRAM daripada baseline repo. **Belum diubah** oleh E4; menunggu keputusan pemiliknya.

**Catatan desain yang wajib dibaca sebelum menjalankan:**
- `softmatch_sigma = 0,10` adalah **hyperparameter adaptasi**, bukan angka dari paper SoftMatch (di kode asli SoftMatch `sigma` bekerja pada probabilitas ternormalkan jumlah kelas). Sensitivitas `sigma` (0,02 / 0,05 / 0,10) dan saklar `soft_loss_normalize = False` (varian yang hanya mengganti *gate*, agregasi tetap dibagi `batch_size`) belum dieksperimenkan.
- *Hard mask* **tetap dihitung** dan masih dipakai untuk (a) pembobotan `XOR`/`AND` pada `compute_disagreement_weights` dan (b) statistik pseudo-label; yang berubah hanya perannya sebagai *gate* pada `consistency_loss`.

**Dampak:**
- **Belum ada training E4**; belum ada angka Accuracy/Macro-F1 baru. Notebook berstatus siap dijalankan.
- Validasi statis: notebook lolos parse JSON dan kompilasi seluruh cell Python kecuali Cell 2 (`!pip install …`, *magic* Colab yang memang tidak valid sebagai Python murni dan sudah ada di baseline); 0 *output* tersisa, 0 `execution_count`.
- Validasi eksekusi (uji *smoke* CPU, `torch 2.6.0`, tanpa GPU): ketiga fungsi baru dieksekusi nyata pada tensor dummy `B = 8`, `C = 4` — (i) `compute_soft_threshold_weights` mengembalikan bentuk `(B,)` bernilai `(0, 1]`; (ii) `select_peer_pseudo_label` mengembalikan *peer* yang benar dan tetap memberi pseudo-label/mask sama bila bobot tidak diberikan; (iii) jalur `soft_threshold = False` **bit-identik baseline** (`0,249235`); (iv) `backward()` jalur soft mengalirkan gradien (`|grad| = 0,588`). Skrip uji ada di luar repository (scratch).
- **Confound magnitudo loss terukur:** pada uji *smoke* (`B = 8`, hanya `2/8` sampel lolos *hard mask* `tau = 0,98`), agregasi `sum/sum(w)` menghasilkan loss **5,73×** lebih besar daripada baseline `mean/B`, sedangkan varian `soft_loss_normalize = False` hanya **1,35×**. Bila E4 menang, kedua varian **harus** dijalankan agar efek *soft weighting* terpisah dari efek besaran bobot loss (didokumentasikan di `eksperimen/E4/README.md` §1.4 dan header `E4.ipynb`).
- Bobot `w_b` untuk `sigma = 0,10`, `mu = 0,98` dihitung dan dicatat di `eksperimen/E4/README.md` (mis. `p = 0,95 → w = 0,956` yang di baseline bernilai 0; `p = 0,80 → w = 0,198`).
- Langkah berikutnya: jalankan *screening* (mis. seed `[0, 1]`) untuk melihat apakah `psl_ratio` dan akurasi naik, lalu 5 *seed* penuh dan salin CSV/PNG ke `eksperimen/E4/hasil/`.

**Run lokal seed 1 dengan batas waktu 2,5 jam (GPU 4 GB):**

- Environment: venv terpisah `.venv_jm_e4` **di luar repo** (`D:/deep learning course/.venv_jm_e4`) berbasis `--system-site-packages` (mewarisi `torch 2.6.0+cu124`, `transformers 4.22.2`, `nlpaug 1.1.11`), ditumpangi `numpy 1.26.4` + `scikit-learn 1.3.2` + `nltk 3.8.1` untuk memperbaiki ABI numpy global 1.21.5 yang membuat `scipy`/`sklearn`/`nltk` gagal diimpor. Venv sengaja di luar repo agar `git status` tetap bersih.
- `USE_TF=0` diperlukan di mesin ini: `nlpaug` menarik `transformers.pipeline` yang memicu import TensorFlow global (gagal, DLL). TF tidak dipakai eksperimen.
- Runner mengeksekusi cell notebook **apa adanya** (tanpa mengubah algoritma), hanya `CONFIG["seeds"] = [1]`, ditambah shim `display` (fungsi khas Jupyter) dan *side-channel* `runner_val_log.csv` agar kurva validasi tetap tersimpan bila run dihentikan cap waktu.
- Verifikasi *dry-run* (data AG News asli + 1 supervised + 1 unlabeled step jalur E4): **peak VRAM 3,73 GiB** dari 4,00 GiB GPU; `soft_threshold=False` tetap bit-identik baseline.
- Angka test seed 1 diisi setelah run selesai. **Status: 1 seed = indikatif**, bukan pengganti protokol 5 seed.

> **Hasil run (1 seed) sudah keluar:** lihat entri **24** di atas — Test Acc `84,24%` / Macro-F1 `84,07%` (kolaps setelah step 50).
---

## 12. Notebook Eksperimen E3a & E3b (Fase 3–4) + Panduan Kaggle — 2026-12-14

> **Update:** hasil screening E3-b ada di entri #19 (2026-12-14).

**File:** `eksperimen/E3/E3-a-stabilized.ipynb` (baru), `eksperimen/E3/E3-b-stabilized-retuned.ipynb` (baru), `eksperimen/E3/Hasil-E3-a-stabilized/.gitkeep`, `eksperimen/E3/Hasil-E3-b-stabilized-retuned/.gitkeep`, `HOW_TO_RUN_KAGGLE_E3A.md` (baru), `PLAN_ANDRYANO.md`, `README.md`, `LOG.md`  
**Penanggung jawab:** Andryano (`E3`)  
**Jenis:** implementasi notebook eksperimen (`E3a`, `E3b`) & panduan menjalankan di Kaggle

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| E3 baru memiliki `E3-lite-config-retune.ipynb`; varian stabilisasi/retune belum ada | Menambahkan `E3-a-stabilized.ipynb` (stabilisasi, hyperparameter paper tetap) dan `E3-b-stabilized-retuned.ipynb` (retune + stabilisasi), keduanya diturunkan dari notebook E3-lite dan menulis ke folder hasil masing-masing | Menjalankan Fase 3–4 `PLAN_ANDRYANO.md` sebagai kandidat perbaikan setelah E3-lite (`87,48% ± 0,91%`) belum mencapai target internal `≥88%` |
| `NetGroup` memakai `ema_momentum` (class EMA) sebagai decay model EMA dan belum punya gradient clipping/LR scheduler | Menambahkan parameter terpisah `model_ema_decay=0,999`, `weight_decay`, `grad_clip=1,0`, `use_scheduler`, `warmup_steps`, `scheduler_total_steps`; `clip_grad_norm_` sebelum `optimizer.step()`; `LambdaLR` warmup + cosine; `scheduler_step()` sekali per supervised step; `current_lr()` dicatat ke CSV/W&B | Memisahkan class EMA dari model EMA, menstabilkan update, dan memberi LR schedule yang direncanakan untuk E3b |
| Multi-run hanya memakai `CONFIG["seeds"]`; W&B akan meng-upload berapa pun seed yang dijalankan | Menambahkan `run_stage` (`"screening"` = seed `[0,1]`, `"full"` = seed `[0,1,2,3,4]`), `SEEDS_TO_RUN`, gate screening berbasis dev (`best_val_acc`/`best_val_f1`), dan guard W&B yang menolak upload saat screening | Menerapkan protokol screening di dev tanpa memilih config dari test; 5 run seed + 1 aggregate hanya di-upload setelah full |
| Training hanya menyimpan `best_val_acc`; LR tidak tercatat | Menambahkan `best_val_f1` dan kolom `lr` di `training_statistics_seed*.csv`; ringkasan menyimpan parameter retune/stabilisasi | Membuat gate dev dan audit W&B dapat dilakukan tanpa membuka log training |
| Belum ada panduan menjalankan E3a di luar Colab/lokal | Menambahkan `HOW_TO_RUN_KAGGLE_E3A.md`: setup GPU/internet, secret `WANDB_API_KEY` via `kaggle_secrets`, mode screening/full, Commit, pengambilan hasil, dan troubleshooting | Memungkinkan E3a dijalankan di Kaggle dengan hasil tetap terekam di W&B |
| Status `PLAN_ANDRYANO.md` masih menyebut hanya Fase 2 yang sudah dibuat | Memperbarui status menjadi Fase 2–4 sudah diimplementasikan sebagai notebook; E3c–E3e belum dibuat | Menjaga dokumen rencana sesuai kondisi repo |

**Dampak:**
- **Belum ada training baru** untuk E3a/E3b; belum ada angka Accuracy/Macro-F1 baru. Kedua notebook masih berupa implementasi yang siap dijalankan.
- Konfigurasi E3a: `lr=1e-5`, `ul_ratio=10`, `psl_threshold_h=0,98`, `ema_momentum=0,9`, `disagree_weight=0,9`, `weight_decay=0,01`, tanpa scheduler; tambahan `ema_mode=True`, `model_ema_decay=0,999`, `grad_clip=1,0`, `early_stop_tolerance=20`.
- Konfigurasi E3b: `lr=8e-6`, `ul_ratio=12`, `psl_threshold_h=0,97`, `ema_momentum=0,95`, `disagree_weight=0,85`, `weight_decay=0,02`, warmup `50` + cosine horizon `1000`, `ema_mode=True`, `model_ema_decay=0,999`, `grad_clip=1,0`, `early_stop_tolerance=20`.
- Hasil E3-lite `87,48% ± 0,91%` / `87,49% ± 0,89%` tetap menjadi pembanding; gate E3a memakai dev mean E3-lite (fallback baseline `87,05%` + `0,2` = `87,25%`).
- Validasi statis: kedua notebook lolos parse JSON dan kompilasi seluruh cell Python; `MEMORY-PATCH v4` ada dan tidak ada `retain_graph`.
- Langkah berikutnya: screening seed `0` dan `1`, cek gate dev, lalu full 5 seed + upload W&B hanya jika lulus.

---

## 11. Eksperimen E3-lite (Retune `CONFIG` Saja) di RTX 5060 Ti — 2026-12-14

**File:** `eksperimen/E3/E3-lite-config-retune.ipynb` (baru), `eksperimen/E3/JointMatch_TubesDL/results/E3-lite-config-retune/*` (lokal, *gitignored*), W&B group `E3-lite-config-retune`, `README.md`, `LOG.md`  
**Penanggung jawab:** Andryano (`E3`)  
**Jenis:** eksperimen (`E3-lite-config-retune`, *config-only retune*)

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `eksperimen/E3/E3.ipynb` masih salinan lama (masih `retain_graph=True`, tanpa `MEMORY-PATCH v4`) dan belum ada run E3 | Menambahkan `eksperimen/E3/E3-lite-config-retune.ipynb` yang diturunkan dari baseline terbaru (`MEMORY-PATCH v4`, `loss.backward()` tanpa `retain_graph`, gradient checkpointing per encoder layer) + satu cell W&B *post-hoc* di akhir notebook | Menjaga perbandingan *apple-to-apple* dengan baseline terbaru dan aman di GPU 8 GB; cell W&B membaca CSV/JSON/PNG sehingga tidak mengubah RNG/training |
| `CONFIG` baseline: `lr=1e-5`, `ul_ratio=10`, `psl_threshold_h=0,98`, `ema_momentum=0,9`, `disagree_weight=0,9`, `early_stop_tolerance=10` | `CONFIG` E3-lite: `lr=8e-6`, `ul_ratio=12`, `psl_threshold_h=0,97`, `ema_momentum=0,95`, `disagree_weight=0,85`, `early_stop_tolerance=20`; `ema_mode=False`, `batch_size=8`, `weight_u_loss=1,0`, tanpa scheduler/gradient clipping tetap | Retune konservatif untuk menstabilkan Seed 1 dan menaikkan mean tanpa mengubah arsitektur, loss, split, atau seed |
| Hasil E3 belum ada | Menjalankan 5 seed `[0, 1, 2, 3, 4]` di **NVIDIA RTX 5060 Ti 8 GB**; 12 artefak hasil (5 CSV statistik, 2 CSV ringkasan, `config_used.json`, 4 PNG) tersimpan di `.../results/E3-lite-config-retune/`; W&B mencatat 5 run seed + 1 run aggregate | Menyediakan bukti eksperimen dan tracking W&B; file bobot `.pt` tidak di-*commit* |

**Dampak (5 Seed `[0..4]`, RTX 5060 Ti, total 292,2 menit):**
- **Accuracy `87,48% ± 0,91%`**, **Macro-F1 `87,49% ± 0,89%`** (baseline repo `86,93% ± 1,08%` / `86,91% ± 1,07%`).
  Selisih **`+0,55%` / `+0,58%`**, `std` menyempit **`−0,17%` / `−0,18%`**; menang **3/5 seed** pada Accuracy (4/5 pada Macro-F1).
- Per seed `[0..4]`: Accuracy **`88,32 / 85,91 / 87,42 / 87,28 / 88,46`**; paired delta vs baseline **`+1,37 / +1,05 / −0,46 / −0,08 / +0,87`**.
- **Seed 1 (terburuk) pulih `84,86% → 85,91%`** (`+1,05%`) dan best step bergeser `150 → 1100`, menunjukkan `early_stop_tolerance=20` memberi kesempatan recovery.
- **Business `78,96% → 82,66%`** (`+3,70%`), tetapi **Sci/Tech `85,82% → 83,92%`** (`−1,90%`); World `+0,36%`, Sports `+0,06%`.
- Terhadap paper (`87,68%` / `87,64%`): capaian **`99,77%` / `99,83%`** → status **TERCAPAI** (ambang `≥95%`), tetapi **belum mencapai target internal `≥88%`**. Sesuai *decision tree* `PLAN_ANDRYANO.md` (§8.4), hasil ini menjadi baseline baru untuk lanjut ke **E3a/E3b**.
- Artefak hasil sudah disalin dari folder output lokal `.../JointMatch_TubesDL/results/E3-lite-config-retune/` ke `eksperimen/E3/Hasil-E3-lite-config-retune/` (12 file: 7 CSV, 1 JSON, 4 PNG; checksum identik); file checkpoint `.pt` tidak disalin.

---

## 10. Eksperimen E5: Label Smoothing pada Unsupervised Consistency Loss — 2026-12-14

**File:** `eksperimen/E5/E5.ipynb` (`Cell 0, 3, 10, 13`), `eksperimen/E5/hasil/*`, `eksperimen/E5/README.md`, `README.md`  
**Penanggung jawab:** Bonifasius Ezra Mariano (`123140196`)  
**Jenis:** modifikasi eksperimen & dokumentasi hasil 5 seed

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `consistency_loss` memakai *hard one-hot pseudo-label* ($\epsilon = 0$) dengan `exp_name = "baseline_jointmatch_agnews"` | Menambahkan `CONFIG["label_smoothing"] = 0.1` (`exp_name = "E5_label_smoothing_consistency"`) di `Cell 3`, menerapkan $q_{\text{smooth}} = (1 - \epsilon)\hat{q}_b + \epsilon / C$ di `consistency_loss` (`Cell 10`), dan meneruskan argumennya di `train_one_run` (`Cell 13`) | Meredam *confirmation bias* dari ~10–11% *pseudo-label* keliru pada baseline, memperbaiki kelas *Business*, dan menekan variansi antar *seed* |

**Dampak (5 Seed Penuh `[0, 1, 2, 3, 4]` di Kaggle GPU):**
- **Test Accuracy:** **`87,61% ± 0,49%`** (**`+0,68%`** vs Baseline `86,93% ± 1,08%`, std menyusut `−0,59%`, capaian **`99,92%`** dari paper `87,68%`).
- **Test Macro-F1:** **`87,59% ± 0,51%`** (**`+0,68%`** vs Baseline `86,91% ± 1,07%`, std menyusut `−0,56%`, capaian **`99,95%`** dari paper `87,64%`).
- **Per Kelas & Seed:** Menang di **4/5 seed** (Seed 1 melonjak `84,86% → 88,37%`, `+3,51%`; Seed 4 mencapai `87,78%`), akurasi kelas *Business* naik dari `79,0%` menjadi **`81,4%` (`+2,4%`)**, dan kesalahan *Business → Sci/Tech* turun dari `17%` menjadi `15%`.

---

## 9. Eksperimen E2 Terkontrol di Colab L4 (`E2a_L4` & `E2b_L4`) & Diagram Alur Baseline — 2026-12-14

**File:** `eksperimen/E2/JointMatch_Baseline_AGNews_L4.ipynb`, `eksperimen/E2/E2a_L4.ipynb`, `eksperimen/E2/E2b_L4.ipynb`, `eksperimen/E2/hasil/baseline_L4/*`, `eksperimen/E2/README.md`, `README.md`, `baseline/README.md`, `baseline/alur_reproduksi_baseline.jpg`  
**Penanggung jawab:** Muhammad Rafiq Ridho (`123140197`)  
**Jenis:** eksperimen terkontrol (ablasi bertingkat L4) & dokumentasi

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `eksperimen/E2/E2a.ipynb` dijalankan di Colab **A100** (`87,98% ± 0,34%`), sedangkan baseline resmi di Colab **L4** (`86,93% ± 1,08%`), dan `E2b` belum dijalankan | Menghapus `E2a.ipynb` lama dan menggantinya dengan 3 notebook pada perangkat keras yang sama persis (**Colab NVIDIA L4**): `JointMatch_Baseline_AGNews_L4.ipynb` (+ 12 artefak `hasil/baseline_L4/`), `E2a_L4.ipynb` (*Confidence-Guided Soft Weighting*), dan `E2b_L4.ipynb` (+ `TemporalReliabilityTracker` berbasis EMA *margin* & konsistensi kelas lintas iterasi $R_t(\text{idx})$, $\beta = 0,80$) | Menghilangkan bias perbedaan GPU/CUDA agar perbandingan **Baseline L4 → `E2a_L4` → `E2b_L4`** bersifat 100% *apple-to-apple* pada 3 *seed* berpasangan `[1, 0, 2]` |
| `Cell 14` mencocokkan nilai baseline memakai indeks loop `idx_s`, menghitung rata-rata baseline dari 5 seed penuh, dan mencantumkan baris *Ensemble 5 Seed* | Memperbaiki lookup baseline per nomor `seed`, menghitung `baseline_matched_acc` hanya dari `CONFIG["seeds"]` (`[1, 0, 2]`), serta menghapus baris *Ensemble* dari notebook, `eksperimen/E2/README.md`, dan `README.md` | Menjamin perhitungan selisih ($\Delta$) akurat saat menjalankan urutan seed `[1, 0, 2]` dan perbandingan tetap adil tanpa *ensemble* |
| `baseline/README.md` hanya memiliki uraian teks alur notebook | Menambahkan diagram `baseline/alur_reproduksi_baseline.jpg` dan menyematkannya pada Bagian 5 `baseline/README.md` | Memvisualisasikan alur reproduksi Baseline JointMatch secara ringkas untuk dokumentasi & presentasi |

**Dampak (Evaluasi Terkontrol di Colab NVIDIA L4, 3 Seed Berpasangan `[1, 0, 2]`):**
- **Baseline L4 (`[1, 0, 2]`):** Accuracy **`86,56% ± 1,26%`**, Macro-F1 **`86,56% ± 1,25%`**, *Business* **`78,60%`**.
- **`E2a_L4` (+ *Confidence* Instan):** Accuracy **`86,89% ± 0,96%`** (`+0,32%`, `std −0,30%`), Macro-F1 **`86,85% ± 0,98%`** (`+0,29%`), *Business* **`79,70%`** (`+1,10%`).
- **`E2b_L4` (+ Memori Temporal $R_t(\text{idx})$):** Accuracy **`88,20% ± 0,31%`** (**`+1,64%`** vs Baseline L4, **`+1,31%`** vs `E2a_L4`, `std −0,96%`), Macro-F1 **`88,19% ± 0,32%`** (**`+1,63%`**), *Business* **`82,27%`** (**`+3,67%`**). Menang **3/3 seed** atas Baseline L4 maupun `E2a_L4` (Seed 1 melonjak `84,86% → 88,63%`, `+3,77%`) dan melampaui angka publikasi Paper EMNLP 2023 (`87,68%`, capaian **`100,60%`**).

---

## 8. Backfill Hasil Baseline ke Weights & Biases — 2026-12-13

**File:** `baseline/wandb_backfill.py` (baru), `requirements.txt`
**Jenis:** pelengkap pelaporan (tidak mengubah hasil training)

Notebook tidak pernah memanggil W&B, sehingga run 5 seed baseline tidak punya histori di W&B
(walaupun metriknya tersimpan lengkap sebagai CSV/JSON/PNG). Supaya hasil yang sudah selesai tetap
bisa ditampilkan di project W&B `deep-tubes`, dibuat script backfill yang membaca file hasil lokal
dan mengirimkannya sebagai run, tanpa training ulang.

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| Tidak ada kode W&B di repo | `baseline/wandb_backfill.py` membaca `training_statistics_seed*.csv`, `summary_per_seed.csv`, `summary_avgrun.csv`, `config_used.json`, dan PNG, lalu membuat 5 run seed + 1 run agregat (`group=jointmatch-baseline`) | Kurva `val/acc`, `val/f1`, statistik pseudo-label, akurasi per kelas, dan hasil test tampil di W&B tanpa GPU |
| `wandb` hanya terpasang di `.venv` | `wandb>=0.31` dicatat di `requirements.txt` | Script baru membutuhkan `wandb` |

**Dampak:** tidak ada perubahan pada notebook, hyperparameter, maupun hasil training. Metrik
divisualisasikan ulang saja. `train_loss` per step tidak ikut di-backfill karena tidak pernah
disimpan saat run; nilai `train_loss` hanya bisa didapat bila nanti run ulang dengan logging aktif.

---

## 7. Gradient Checkpointing BERT Ternyata Tidak Berefek (Perbaikan v4) — 2026-12-13

**File:** `baseline/JointMatch_Baseline_AGNews.ipynb` dan `eksperimen/E1/E1.ipynb` … `eksperimen/E5/E5.ipynb` (Cell 2, 9, 13)
**Jenis:** perbaikan bug memori GPU 8 GB (lanjutan Bagian 6)

Gejala: setelah patch v3, `torch.OutOfMemoryError` tetap muncul di Cell 13
(`netgroup.forward(x_ulb_w)`) dengan ±6,17 GiB dialokasikan PyTorch.

Akar masalah: pada `transformers 4.57.6` yang terpasang di `.venv`, `net.gradient_checkpointing_enable(...)`
**tidak melakukan apa pun** untuk BERT. `BertEncoder.forward` memanggil `layer_module(...)` langsung
(`modeling_bert.py` L650) dan tidak pernah memakai `_gradient_checkpointing_func`; setelah enable pun
model tidak memiliki atribut tersebut. Diverifikasi dengan model uji kecil: jumlah pemanggilan fungsi
checkpoint = 0, sehingga seluruh aktivasi 2 × 12 layer tetap disimpan. Inilah sebabnya patch v3 tidak
menurunkan VRAM, bukan karena buffer kernel (koreksi atas catatan di Bagian 6).

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` (no-op di BERT) | `enable_gradient_checkpointing(net)` membungkus `forward` setiap `model.bert.encoder.layer[*]` dengan `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (Cell 9) | Checkpointing benar-benar aktif: hanya input tiap layer yang disimpan, aktivasi dihitung ulang saat backward; hemat ±2 GiB pada `batch_size=8`, `max_length=255` |
| `from torch.utils.data import Dataset, DataLoader` (Cell 2) | Tambah `from torch.utils.checkpoint import checkpoint` | Notebook hanya mengizinkan import di Cell 2 |
| Penanda `MEMORY-PATCH v3` (Cell 9, 13) | `MEMORY-PATCH v4` | Memudahkan memastikan kernel memakai kode terbaru |

**Verifikasi:** pada model BERT uji, loss dan seluruh gradien identik bit-per-bit dengan training tanpa
checkpointing; `state_dict` tetap memakai nama key yang sama sehingga checkpoint lama tetap kompatibel;
jalur `eval()`/`torch.no_grad()` melewati checkpointing (0 panggilan). Pembungkusan dilakukan lewat
instance `layer.forward`, bukan modul wrapper, agar struktur model tidak berubah.

**Dampak:** tidak ada perubahan rumus, hyperparameter, `batch_size`, `max_length`, `ul_ratio`, urutan
training, maupun seed. Hanya status aktivasi di VRAM yang berubah. Saat backward, tiap layer dihitung
ulang sehingga training sedikit lebih lambat (namun GPU memang tidak menjadi bottleneck karena
augmentasi SynonymAug berjalan di CPU).

---

## 6. Perbaikan Memori GPU untuk Training 2× BERT — 2026-12-13

**File:** `baseline/JointMatch_Baseline_AGNews.ipynb` dan `eksperimen/E1/E1.ipynb` … `eksperimen/E5/E5.ipynb`
**Jenis:** perbaikan bug / kompatibilitas GPU 8 GB (7,52 GiB usable)

Gejala: `torch.OutOfMemoryError` saat `netgroup.forward(x_ulb_s)` di Cell 13 pada iterasi
unlabeled pertama, padahal tidak ada proses GPU lain yang berarti.

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `loss.backward(retain_graph=(idx < self.num_nets - 1))` di `NetGroup.update` (Cell 9) | `loss.backward()` | Kedua loss berasal dari model terpisah; `retain_graph=True` menahan graf aktivasi net 0 sampai list loss diganti, menambah ±1–1,5 GB peak VRAM |
| Belum ada pengaturan allocator (Cell 2) | `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")` sebelum `import torch` | Mengurangi fragmentasi (411 MiB reserved-unallocated saat crash) |
| Tensor perantara ditahan sampai iterasi berikutnya (Cell 13) | `del` referensi `outs_x_lb`, `sup_loss_nets`, `outs_x_ulb_s_nets`, `outs_x_ulb_w_nets`, `total_unsup_loss_nets` setelah `update()` | Melepas graf/tensor lebih awal |
| Tidak ada pengukuran VRAM (Cell 13) | `empty_cache()` + `reset_peak_memory_stats()` di awal seed dan print peak allocated/reserved setelah evaluasi test | Verifikasi apakah patch cukup di GPU 8 GB |
| Aktivasi 2× BERT disimpan penuh (Cell 9) | `net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` + `net.config.use_cache = False` untuk kedua jaringan | Menurunkan peak aktivasi ±60–70%; `use_reentrant=False` mempertahankan status RNG sehingga dropout mask sama dengan forward biasa |
| Tidak ada konfirmasi versi kode (Cell 2, 9, 13) | Print `PYTORCH_CUDA_ALLOC_CONF`, `MEMORY-PATCH v3` di Cell 9, dan `[MEMORY-PATCH v3]` di awal `train_one_run` | Memastikan kernel menjalankan notebook versi baru, bukan buffer lama VS Code |

**Dampak:** tidak ada perubahan rumus, hyperparameter, `batch_size`, `max_length`, `ul_ratio`,
urutan training, maupun seed — hasil 5 seed tetap setara dengan run L4. Gradient checkpointing
sudah aktif, dengan biaya training ±30% lebih lambat. OOM terakhir (setelah patch pertama)
disebabkan kernel masih menjalankan Cell 13 lama dari buffer editor, bukan oleh kode patch.

---

## Ringkasan

| Tanggal | Area | Ringkasan Perubahan |
| :--- | :--- | :--- |
| 2026-12-14 | Laporan LaTeX (Finalisasi) | Lengkapi email 5 anggota, isi `Abstract` & `Acknowledgment`, selaraskan Bab I–V dengan hasil E1 & screening E3a/E3b, hapus baris `---` (E4) di `Table I` & bagian `PERNYATAAN`, lalu compile ulang `docs/laporan/main.pdf` (5 halaman, 304.280 bytes) |
| 2026-12-14 | Eksperimen E1 | Isi hasil 5 *seed* E1 (Colab A100: Acc `87,64 ± 0,50%`, F1 `87,64 ± 0,51%`, Seed 1 `88,25%`) di `eksperimen/E1/README.md`, ekstrak 4 grafik PNG ke `eksperimen/E1/hasil/`, dan push `a034796` ke `main` |
| 2026-12-14 | Eksperimen E3-b (screening) | 2 seed: Acc `83,50 ± 4,33%`, F1 `83,72 ± 4,13%`; Seed 1 collapse ke Sci/Tech (test `79,17%`); mean dev `83,72%` < gate `87,72%`; full 5 seed tidak dijalankan |
| 2026-12-14 | Laporan LaTeX (Bab V) | Isi Bab V *Conclusion* di `docs/laporan/main.tex` (ringkasan reproduksi *baseline*, E2b berpasangan L4, capaian E3-lite/E5, dan pekerjaan lanjutan) serta compile ulang `docs/laporan/main.pdf` (5 halaman, 298.158 bytes) |
| 2026-12-14 | Laporan LaTeX (Bab III) | Isi Bab III *Methodology* (`Dataset dan Pra-pemrosesan`, `Arsitektur dan Reproduksi Baseline`, `Rancangan Eksperimen Modifikasi` E1–E5) di `docs/laporan/main.tex` dan compile ulang `docs/laporan/main.pdf` (4 halaman, 188.659 bytes) |
| 2026-12-14 | Laporan LaTeX (Bab II) | Isi Bab II *Related Work* (`Semi-Supervised Text Classification` & `Metode JointMatch`) di `docs/laporan/main.tex`, tambah `duarte2023review`, `chen2022sat`, `yang2023protos2` di `docs/laporan/references.bib`, dan compile ulang `docs/laporan/main.pdf` (3 halaman, 102.064 bytes) |
| 2026-12-14 | Eksperimen E4 | Tambah notebook `eksperimen/E4/E4.ipynb` (Soft Thresholding ala SoftMatch: `compute_soft_threshold_weights` kontinu menggantikan *gate* hard mask `max_probs.ge(tau)`, agregasi `sum(loss*w)/sum(w)`, `sigma = 0,10`, `CONFIG["exp_name"] = "E4_softmatch_soft_threshold"`, kolom `soft_weight_mean`), bersihkan *output*; isi `eksperimen/E4/README.md`; lengkapi baris E4 di `README.md` dan `PAPER_TO_CODE.md` §8; belum ada training |
| 2026-12-14 | Eksperimen E3 (`E3a`, `E3b`) | Tambah notebook `E3-a-stabilized` dan `E3-b-stabilized-retuned` dari E3-lite: model EMA terpisah, grad clip, LR warmup + cosine (E3b), screening/full + gate dev; tambah panduan Kaggle `HOW_TO_RUN_KAGGLE_E3A.md`; belum ada training, hasil menunggu |
| 2026-12-14 | Eksperimen E3 (`E3-lite-config-retune`) | Config-only retune 5 seed di **RTX 5060 Ti**: Acc `87,48 ± 0,91%`, F1 `87,49 ± 0,89%` (`+0,55%`/`+0,58%` vs baseline, `std` menyempit); Seed 1 pulih `84,86% → 85,91%`; Business `+3,70%` tetapi Sci/Tech `−1,90%`; belum mencapai target internal `≥88%` |
| 2026-12-14 | Baseline README | Tambah diagram `baseline/alur_reproduksi_baseline.jpg` dan sematkan di Bagian 5 `baseline/README.md` |
| 2026-12-14 | Eksperimen E2 (`E2a_L4`, `E2b_L4`) | Jalankan evaluasi terkontrol di **Colab L4** (`[1, 0, 2]`): `E2a_L4` (`86,89 ± 0,96%`, `+0,32%`) dan `E2b_L4` (`88,20 ± 0,31%`, **`+1,64%`**, `std −0,96%`, menang 3/3 seed); hapus *Ensemble* & `E2a.ipynb` A100 lama; perbarui `eksperimen/E2/README.md` & `README.md` |
| 2026-12-13 | Pelaporan | `baseline/wandb_backfill.py` meng-upload 5 run seed + 1 run agregat baseline ke W&B dari CSV lokal, tanpa run ulang |
| 2026-12-13 | Semua notebook | Ganti gradient checkpointing HF yang no-op untuk BERT di `transformers 4.57.x` dengan `torch.utils.checkpoint` per encoder layer (`MEMORY-PATCH v4`); tanpa perubahan hyperparameter |
| 2026-12-13 | Semua notebook | Perbaikan OOM GPU 8 GB: hapus `retain_graph`, `expandable_segments`, gradient checkpointing (`use_reentrant=False`), lepas referensi tensor, ukur peak VRAM, penanda `MEMORY-PATCH v3` (tanpa perubahan hasil) |
| 2026-12-13 | Laporan LaTeX & `.gitignore` | Tambah template laporan IEEE LaTeX (`docs/laporan/main.tex`, `references.bib`, `main.pdf`, `figures/.gitkeep`) sesuai `IEEE-Paper-Template-Stima-2026` dengan afiliasi ITERA & BibTeX; abaikan file build LaTeX di `.gitignore` |
| 2026-12-13 | Eksperimen E1 | Tambah rancangan & implementasi *Warm-up Bobot Unsupervised Loss* (`min(1.0, optimizer_steps / 100)`) pada `eksperimen/E1/E1.ipynb` (`Cell 3`, `Cell 13`) dan `eksperimen/E1/README.md` |
| 2026-12-13 | Eksperimen E2 (`E2a`) | Tambah `eksperimen/E2/E2a.ipynb` (*Confidence-Guided Soft Weighting*), hapus salinan lama `E2.ipynb`, update hasil & analisis di `eksperimen/E2/README.md` dan `README.md` |
| 2026-12-13 | Baseline hasil & `.gitignore` | Tambah 12 artefak hasil baseline ke `baseline/hasil/`; pertahankan pengecualian `foder rahasia/` & `folder rahasia/` di `.gitignore` |
| 2026-12-13 | Struktur repositori | Menyesuaikan struktur folder: tambah `docs/`, `baseline/hasil/`, `eksperimen/E1`–`E5`; hapus `src/` dan scaffolding Python package |
| 2026-12-13 | Dokumentasi & environment | Tambah `LOG.md`, `HOW_TO_RUN_NOTEBOOK.md`, dan `requirements.txt` |
| 2026-12-13 | `.gitignore` | Abaikan `.venv/`, `wandb/`, output lokal notebook, `.commandcode/`, `.env*`; perbaiki typo `folder rahasia/` |
| 2026-12-13 | Baseline notebook | Percobaan sinkronisasi aliran RNG dengan kode resmi **dibatalkan**; notebook dan `E1`–`E5` dikembalikan ke versi commit `HEAD` |
| — | Baseline notebook | Konsolidasi 8 file kode resmi penulis menjadi satu notebook mandiri (10 bagian, 15 cell) dengan penyesuaian teknis (lihat Bagian 2) |

---

## 8. Template Laporan IEEE LaTeX & `.gitignore` — 2026-12-13

**File:** `docs/laporan/main.tex`, `docs/laporan/references.bib`, `docs/laporan/main.pdf`, `docs/laporan/figures/.gitkeep`, `.gitignore`\
**Jenis:** dokumentasi & template laporan

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| Folder `docs/` masih kosong (`.gitkeep`) | Menambahkan template laporan IEEE 2-kolom A4 (`IEEEtran`) di `docs/laporan/` sesuai `IEEE-Paper-Template-Stima-2026` dengan afiliasi Institut Teknologi Sumatera, daftar penulis dari `README.md`, ringkasan 6 kata per bab/subbab, referensi BibTeX (`references.bib`), blok `PERNYATAAN`, dan hasil compile `main.pdf` | Menyiapkan kerangka laporan resmi yang konsisten dengan format IEEE tugas besar sebelum pengisian konten penuh |
| File sementara kompilasi LaTeX belum diabaikan Git | Menambahkan pola `*.aux`, `*.bbl`, `*.blg`, `*.log`, `*.out`, `*.toc`, `*.lof`, `*.lot`, `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`, `*.nav`, `*.snm` ke `.gitignore` | Menjaga repositori tetap bersih dari file build sementara saat compile lokal dengan MiKTeX |

**Dampak:** Template berhasil di-compile dengan MiKTeX (`pdflatex` + `bibtex`) menjadi `docs/laporan/main.pdf` (2 halaman, 0 error).

---

## 7. Eksperimen E1 (Warm-up Bobot Unsupervised Loss) — 2026-12-13

**File:** `eksperimen/E1/E1.ipynb` (`Cell 3`, `Cell 13`), `eksperimen/E1/README.md`\
**Jenis:** modifikasi eksperimen (`E1_unsupervised_loss_warmup`)

| Sebelum (Baseline) | Sesudah (`E1`) | Alasan |
| :--- | :--- | :--- |
| Bobot *unsupervised loss* tetap `weight_u_loss = 1,0` sejak awal training (`Cell 3`, `Cell 13`) | Bobot *unsupervised loss* naik linear dari `0,0` ke `1,0` selama `100` *optimizer update* per model (`min(1.0, optimizer_steps / 100)`), lalu tetap `1,0`; CSV training mencatat `optimizer_steps` dan bobot *warm-up* pada titik validasi | Mengurangi pengaruh *pseudo-label* yang keliru pada fase awal pelatihan agar Macro-F1 meningkat |

**Dampak:** Training E1 belum dijalankan (menunggu hasil evaluasi 5 seed vs baseline).

---

## 6. Eksperimen E2a (Confidence-Guided Soft Weighting) & Artefak Baseline — 2026-12-13

**File:** `eksperimen/E2/E2a.ipynb` (`Cell 3`, `Cell 11`, `Cell 12–15`), `eksperimen/E2/README.md`, `README.md`, `baseline/hasil/*`, `.gitignore`\
**Penanggung jawab:** Muhammad Rafiq Ridho (123140197)\
**Jenis:** modifikasi eksperimen (`E2a`) & pelengkapan artefak baseline

| Sebelum (Baseline) | Sesudah (`E2a`) | Alasan |
| :--- | :--- | :--- |
| Pembobotan biner *mask* `XOR = 0,9` dan `AND = 0,1` (`Cell 11`) | Bobot kontinu $w_{\text{base}}(f, g)$ berbasis *confidence* aktual ($\max p$) kedua jaringan: *True Agreement* (`0,15–0,30`) dan *True Disagreement* (`0,30–0,90`) | Memanfaatkan sampel *agreement* yang bersih sekaligus meredam sampel *XOR* ber-*confidence* rendah yang memicu *drop* Seed 1 & kelas *Business* |
| Evaluasi hanya melaporkan rata-rata 5 seed (`Cell 12–15`) | Menambahkan pencatatan akurasi *pseudo-label* `AND` vs `XOR`, selisih berpasangan (*paired diff*) per seed, akurasi kelas *Business*, dan *Ensemble 5 Seed* | Analisis mekanisme internal *pseudo-label* dan evaluasi komprehensif untuk laporan |
| `eksperimen/E2/E2.ipynb` (salinan mentah baseline) | Dihapus & digantikan `eksperimen/E2/E2a.ipynb` | Memisahkan variasi `E2a` dan `E2b` secara rapi |
| `baseline/hasil/` kosong | Diisi 12 artefak baseline (4 PNG, `config_used.json`, 7 CSV) + menambahkan `foder rahasia/` di `.gitignore` | Melengkapi bukti reproduksi baseline di repositori tanpa ikut meng-*commit* folder internal |

**Dampak (`E2a`, 5 seed, GPU NVIDIA A100 — total 115,65 menit):**
- **Rata-rata 5 Seed:** Accuracy **`87,98% ± 0,34%`** (`+1,05%` vs baseline `86,93% ± 1,08%`; `std −0,74%`), Macro-F1 **`87,95% ± 0,36%`** (`+1,05%`), akurasi kelas *Business* **`81,62%`** (`+2,66%`). Menang di **5 dari 5 seed** dan melampaui angka paper Tabel 3 (`87,68% ± 0,50%`).
- **Ensemble 5 Seed:** Accuracy **`89,16%`** (`+2,23%` vs baseline), Macro-F1 **`89,13%`** (`+2,22%`), *Business* **`83,05%`** (`+4,09%`).

---

## 1. Perubahan Struktur Repositori — 2026-12-13

### 1.1 Ditambahkan

| Path | Keterangan |
| :--- | :--- |
| `docs/` | Wadah bahan laporan dan presentasi (masih kosong) |
| `baseline/hasil/` | Wadah salinan metrik, riwayat latih, dan gambar baseline (masih kosong, menunggu penyalinan hasil dari Google Drive) |
| `eksperimen/E1/` … `eksperimen/E5/` | Satu folder per anggota: `README.md` (template rancangan/hasil/analisis), `E<n>.ipynb` (salinan baseline), dan `hasil/` |
| `LOG.md` | Dokumen ini |
| `HOW_TO_RUN_NOTEBOOK.md` | Panduan menjalankan notebook dengan CUDA |
| `requirements.txt` | Daftar dependensi Python notebook (tanpa PyTorch; PyTorch CUDA dipasang terpisah agar sesuai driver GPU) |
| `docs/.gitkeep`, `baseline/hasil/.gitkeep`, `eksperimen/E<n>/hasil/.gitkeep` | Menjaga folder kosong tetap ter-*track* Git |

### 1.2 Dihapus

| Path | Alasan |
| :--- | :--- |
| `src/` (`src/tugas_besar_deep_learning/__init__.py`) | Tidak dipakai. Seluruh kode berada di dalam notebook mandiri yang dijalankan di Colab/lokal, bukan sebagai Python package |
| `pyproject.toml` | Scaffolding `uv` yang mendefinisikan package `src/` dan entry point `tugas_besar_deep_learning:main`; sudah tidak relevan. Dependensi dipindah ke `requirements.txt` |
| `.python-version` | Ikut scaffolding `uv`; versi interpreter sekarang didokumentasikan di `HOW_TO_RUN_NOTEBOOK.md` |

### 1.3 Tidak disentuh

- `baseline/JointMatch_Baseline_AGNews.ipynb` — kode dan output eksekusi tidak diubah.
- `README.md`, `PAPER_TO_CODE.md`, `baseline/README.md`, `.gitignore`, `paper/`.
- `.venv/` — lingkungan lokal dibiarkan apa adanya (Python 3.12, `torch 2.11.0+cu128`, `wandb 0.31.3`, JupyterLab).
- `wandb/` — folder *run* lokal dibiarkan apa adanya dan tidak dipakai oleh notebook.

> Catatan: `eksperimen/E1`–`E5` saat ini berisi **salinan identik** baseline. Masing-masing anggota
> mengubah satu area saja di notebook miliknya (lihat Bagian 3).

### 1.4 Pembaruan `.gitignore` — 2026-12-13

| Pola | Alasan |
| :--- | :--- |
| `.venv/`, `venv/`, `env/` | Virtualenv lokal tidak di-*commit*; dibuat ulang via `requirements.txt` |
| `wandb/`, `*.wandb` | Log *run* Weights & Biases bersifat lokal dan tidak dipakai notebook |
| `JointMatch_TubesDL/`, `data_cache/`, `.cache/` | Output notebook saat dijalankan lokal (`PROJECT_ROOT = "./JointMatch_TubesDL"`), termasuk cache dataset & model |
| `.commandcode/` | Folder internal perkakas Command Code |
| `.pytest_cache/`, `.ruff_cache/` | Cache perkakas pengujian/linting |
| `*.safetensors` | Bobot model berukuran besar, setara `*.pt`/`*.bin` |
| `.env`, `.env.*` | File konfigurasi berpotensi memuat kredensial (mis. `HF_TOKEN`) |
| `folder rahasia/` | Memperbaiki typo dari `foder rahasia/` agar aturan benar-benar berlaku |

Semua file hasil yang memang di-*commit* (`baseline/hasil/`, `eksperimen/E<n>/hasil/` berisi CSV, JSON, PNG)
tidak terkena aturan di atas.

---

## 2. Perubahan Baseline Notebook vs Kode Resmi Penulis

Notebook `baseline/JointMatch_Baseline_AGNews.ipynb` mereplikasi perilaku kode resmi
[`HenryPengZou/JointMatch`](https://github.com/HenryPengZou/JointMatch). Perubahan yang dilakukan
hanya seputar **pengemasan ulang dan kompatibilitas lingkungan**; rumus, hyperparameter, dan protokol
tidak diubah.

### 2.1 Konsolidasi file kode resmi → cell notebook

| File resmi | Isi yang direplikasi | Cell notebook |
| :--- | :--- | :---: |
| — (setup) | Instalasi dependensi | Cell 1 |
| — (import) | Seluruh `import`, unduh resource NLTK, set opsi pandas | Cell 2 |
| `panel_main.py` (argumen) | `CONFIG` terpusat, deteksi GPU, mount Drive | Cell 3 |
| `utils/dataloader.py` (load CSV) | Unduh & muat `train/dev/test.csv` resmi | Cell 4 |
| `utils/dataloader.py` `train_split` (L72–100) | Validasi teks + pemisahan labeled/unlabeled | Cell 5 |
| `utils/dataloader.py` (L57, L65) | Kolom augmentasi + inisialisasi `SynonymAug(aug_p=0.05)` | Cell 6 |
| `utils/dataloader.py` (`SEMIDataset`, `SEMINoAugDataset`, `MyCollator`) | Dataset & collator | Cell 7 |
| `utils/dataloader.py` `get_dataloader` (L102–149) | `get_tokenizer`, `build_dataloaders` | Cell 8 |
| `utils/ema.py` + `models/netgroup.py` | `EMA`, `NetGroup` (`AdamW(lr, eps=1e-8)`, 2 jaringan) | Cell 9 |
| `criterions/criterions.py` | `ce_loss`, `consistency_loss` | Cell 10 |
| `main.py` (L330–370) | 3 komponen inti JointMatch dipisah menjadi fungsi | Cell 11 |
| `main.py` `evaluation()` (L141–186) | `evaluate_model` (ensemble softmax) | Cell 12 |
| `main.py` `oneRun()` (L26–487) | `set_author_seed`, `train_one_run` | Cell 13 |
| `main.py` `multiRun()` (L493–565) | Loop 5 seed, Mean ± Std, status ambang paper | Cell 14 |
| — (visualisasi) | 4 grafik: kurva belajar, pseudo-label, per kelas, confusion matrix | Cell 15 |

### 2.2 Penyesuaian teknis per cell

| Cell | Perubahan | Alasan |
| :---: | :--- | :--- |
| 1 | `!pip install -q transformers nlpaug nltk scikit-learn seaborn matplotlib tqdm` | Menyiapkan dependensi di Colab |
| 2 | Seluruh `import` dikumpulkan di satu cell | Mempermudah audit dan menghindari import tersebar |
| 2 | `pd.set_option("display.precision", 4)` | Kompatibel dengan `pandas >= 2.0` |
| 2 | Menghapus import `tweet-preprocessor` | Tidak terpakai dan menambah beban instalasi |
| 2 | Unduh resource NLTK `wordnet`, `omw-1.4`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng` | Dibutuhkan `nlpaug.SynonymAug` |
| 2 | `try: from google.colab import drive except ImportError: drive = None` | Notebook bisa dijalankan lokal (tanpa Colab) |
| 3 | `CONFIG` terpusat + `PROJECT_ROOT` kondisional (`USE_GOOGLE_DRIVE and drive is not None`) | Satu sumber konfigurasi; otomatis jatuh ke `./JointMatch_TubesDL` saat lokal |
| 3 | `device = torch.device("cuda" if ...)` + peringatan bila GPU tidak ada | Menegaskan prasyarat GPU |
| 4 | Unduh CSV ke cache (`DATA_CACHE_DIR`) bila belum ada | Hemat unduhan (~24 MB) dan konsisten antar seed |
| 5 | `train_split(..., unlabeled_per_class=None)` | Fleksibel; default perilaku sama dengan kode resmi |
| 6 | `online_syn_augmenter` dibuat **sekali** di level modul | Kode resmi membuat augmenter berulang; versi ini lebih ringan di CPU |
| 7 | `MyCollator` mendeteksi `len(batch[0]) == 4` (`has_aug`) | Satu collator menangani dataset train (augmentasi) sekaligus dev/test (tanpa augmentasi) |
| 7 | Label dikonversi `torch.LongTensor(labels) - 1` | CSV penulis memakai label 1..4; model memakai 0..3 (sama seperti `dataloader.py` L54) |
| 8 | `build_dataloaders(...)` mengembalikan 4 loader; eval `batch_size = 2 * bs` | Memisahkan konstruksi loader dari loop latih; mempercepat evaluasi |
| 9 | `NetGroup.forward(tokenized_batch, labels=None)` menerima dict tokenisasi | Menghindari pengulangan `.to(device)` di loop latih |
| 9 | `update()` memanggil `loss.backward()` per jaringan (tanpa `retain_graph`) | Kedua loss berasal dari model terpisah, jadi graf net 0 tidak perlu ditahan; menghemat ±1–1,5 GB VRAM (lihat Bagian 6) |
| 9 | `save_best`/`load_best` menyimpan state dict per jaringan (`.pt` per net) | Menyimpan model terbaik tiap seed |
| 9 | `EMA` hanya aktif bila `ema_mode=True` (default `False` untuk AG News) | Sesuai konfigurasi resmi AG News |
| 10 | `ce_loss` menangani target indeks maupun one-hot | Diperlukan pseudo-label one-hot dan label integer |
| 11 | 3 komponen (`compute_adaptive_threshold`, `select_peer_pseudo_label`, `compute_disagreement_weights`) dipisah | Kode resmi menaruhnya inline di `main.py`; dipisah agar mudah dimodifikasi eksperimen |
| 11 | `weight_disagreement` bertipe **boolean** (`if not weight_disagreement`) | Kode resmi membandingkan string `'True'`; notebook menghindari jebakan tipe |
| 12 | Evaluasi mengembalikan `acc_classwise` dan (opsional) `confmat` | Untuk analisis per kelas dan confusion matrix |
| 13 | Statistik validasi mencatat `psl_ratio`, `acc_psl`, `cw_psl_c*`, `cw_avg_prob`, `local_threshold` | Mereproduksi analisis Gambar 1b & 3 paper |
| 13 | `empty_cache()` + `reset_peak_memory_stats()` di awal seed, `empty_cache()` di akhir seed, dan print peak VRAM | Menghindari OOM antar seed dan memudahkan verifikasi penggunaan memori |
| 14 | Menyimpan `summary_per_seed.csv`, `summary_avgrun.csv`, `config_used.json`; hitung capaian `%` dan status ambang | Otomatisasi pelaporan dibanding kode resmi |
| 15 | Menyimpan 4 PNG ke `OUTPUT_DIR` | Bukti visual untuk laporan |

### 2.3 Perbedaan perilaku yang disengaja (paper vs notebook/kode resmi)

Tercatat juga di `PAPER_TO_CODE.md` Bagian 7 dan `baseline/README.md` Bagian 4B:

1. **`disagree_mask`** memakai `torch.logical_xor` pada *confidence mask* (kode resmi), bukan perbandingan
   label prediksi seperti Persamaan (4) paper.
2. **Urutan update**: `1×` update supervised lalu `ul_ratio = 10×` update unsupervised (kode resmi),
   bukan satu pembaruan gabungan seperti Algoritma 1.
3. **`cw_avg_prob`** (status belajar kelas) dipakai bersama kedua jaringan.
4. **Augmentasi berlapis**: selain `synonym_aug` dan `back_translation` dari CSV, `MyCollator` menambah
   synonym replacement 5% secara *on-the-fly*.

### 2.4 Yang **tidak** diubah

- Rumus `ce_loss`, `consistency_loss`, adaptive threshold, cross-labeling, dan disagreement weighting.
- Hyperparameter Tabel 10 paper: `lr=1e-5`, `batch_size=8`, `ul_ratio=10`, `psl_threshold_h=0.98`,
  `ema_momentum=0.9`, `disagree_weight=0.9`, `max_length=255`, `n_labeled_per_class=10`.
- Protokol: `val_interval=25`, `early_stop_tolerance=10`, seed `[0,1,2,3,4]`, metrik Accuracy & Macro-F1,
  std populasi (`ddof=0`).
- Sumber data dan augmentasi resmi penulis (CSV diunduh apa adanya dari repositori penulis).

### 2.5 Percobaan Sinkronisasi RNG dengan Kode Resmi — DIBATALKAN (2026-12-13)

Sempat dilakukan sinkronisasi aliran RNG (collator per sampel, evaluasi dev + train, `retain_graph=True`,
statistik `cw_psl_*`). Atas permintaan pemilik repo, seluruh perubahan tersebut **dibatalkan**:
`baseline/JointMatch_Baseline_AGNews.ipynb` dan `eksperimen/E1`–`E5` dikembalikan ke versi commit `HEAD`
(tanpa perubahan).

---

## 3. Perubahan untuk Eksperimen E1–E5

Setiap folder `eksperimen/E<n>/` berisi salinan baseline. Aturan perubahan:

1. Ubah **satu hal saja** per eksperimen. Area yang disediakan sudah ditandai `# [AREA MODIFIKASI]` di:
   - `Cell 3` — `CONFIG["exp_name"]` (wajib diubah, mis. `"E1_ganti_threshold"`) dan hyperparameter.
   - `Cell 6` — jenis augmentasi.
   - `Cell 9` — arsitektur/optimizer.
   - `Cell 10` — fungsi loss.
   - `Cell 11` — tiga komponen inti JointMatch.
2. Jangan mengubah `CONFIG["seeds"]`, `n_labeled_per_class`, atau fungsi `train_split` agar perbandingan
   dengan baseline tetap *apple-to-apple*.
3. Catat perubahan di `eksperimen/E<n>/README.md` (tabel Bagian 1) **dan** tambahkan entri di dokumen ini.

---

## 4. Catatan Lingkungan dan Artefak

| Item | Status |
| :--- | :--- |
| `.venv/` | Python 3.12, `torch 2.11.0+cu128`, `wandb 0.31.3`, JupyterLab. Dependensi notebook dipasang dengan `uv pip install --python .venv/bin/python -r requirements.txt` (transformers, nlpaug, nltk, pandas, scikit-learn, matplotlib, seaborn) |
| `wandb/` | Tidak diubah dan tidak dipakai notebook (tidak ada pemanggilan `wandb` di kode) |
| `data_cache/` | Dibuat otomatis oleh notebook saat pertama kali dijalankan (tidak di-*commit*) |
| Checkpoint `.pt` | Disimpan di `OUTPUT_DIR/checkpoints/`; dikecualikan `.gitignore` |
| Notebook baseline | Pernah dieksekusi di Colab GPU **NVIDIA L4** dengan PyTorch `2.14.1+cu130`; hasil tercatat di `baseline/README.md` Bagian 6 |
| `eksperimen/E<n>/hasil/` | Hanya menerima CSV, JSON, dan PNG. File bobot `.pt` tidak di-*commit* |

---

## 5. Format Entri Berikutnya

Tambahkan entri baru di **atas** tabel Ringkasan dan bagian bernomor baru:

```markdown
## <n>. <Judul Perubahan> — YYYY-MM-DD

**File:** `eksperimen/E2/E2.ipynb` (Cell 11)
**Jenis:** modifikasi eksperimen / perbaikan bug / penyesuaian environment

| Sebelum | Sesudah | Alasan |
| :--- | :--- | :--- |
| `psl_threshold_h = 0.98` | `psl_threshold_h = 0.95` | Menguji apakah threshold lebih rendah menaikkan kualitas pseudo-label |

**Dampak:** hasil 5 seed, Accuracy & Macro-F1 vs baseline.
```
