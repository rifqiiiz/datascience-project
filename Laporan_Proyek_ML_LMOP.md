**INFORMASI PROYEK**

**Judul Proyek:**  
Prediksi Tingkat Kepadatan Lalu Lintas Perkotaan Menggunakan Algoritma Klasifikasi Machine Learning dan Multilayer Perceptron (PyTorch) Berbasis Data Sensor Jalan Raya

**Nama Mahasiswa:** Muhammad Rifqi Maulana / 244311018 - Vicky Rizkyanto / 244311030  
**NIM:** 244311018 & 244311030  
**Program Studi:** D4 Teknologi Rekayasa Perangkat Lunak – Politeknik Negeri Madiun  
**Mata Kuliah:** Data Science (TRPL22406)  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026 / Semester 5  
**Link GitHub Repository:** https://github.com/rifqiiiz/datascience-project  
**Link Video Pembahasan:** [URL Video (YouTube/Drive)]  
**SDG yang Dipilih:** SDG 11 – Kota dan Permukiman yang Berkelanjutan  
**Target SDG yang Relevan:** Target 11.2 – Menyediakan akses ke sistem transportasi yang aman, terjangkau, mudah diakses, dan berkelanjutan bagi semua  

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti kerangka kerja **ML Lifecycle (L-M-O-P)** yang terdiri dari empat tahap berulang (iteratif) sesuai kaidah *Dasar-dasar Machine Learning*:

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.7) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 *(Tahap Minggu 6)* |

```text
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan:** Setiap bagian laporan telah diberi penanda **[L]**, **[M]**, **[O]**, atau **[P]** untuk memperjelas alur eksperimen dan keterkaitan antar tahap lifecycle.

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari ide mandiri yang selaras dengan **SDG 11 (Target 11.2)** serta merumuskan problem statement, target, objective, dan data tabular secara sistematis.
2. **[L]** Melakukan Exploratory Data Analysis (EDA) komprehensif pada dataset tabular lalu lintas dan cuaca.
3. **[L]** Melakukan penyiapan data (*data preparation*) yang tepat menggunakan pola baku Scikit-Learn (`fit` pada data latih, `transform` pada data validasi/uji) untuk mencegah kebocoran data (*data leakage*).
4. **[M]** Merancang tiga model secara bertahap (Baseline: Logistic Regression, Advanced ML: Random Forest Classifier, Deep Learning Tabular: Multilayer Perceptron berbasis PyTorch `nn.Module`) dengan pemaparan *hypothesis space* dan *inductive bias*.
5. **[O]** Mengoptimasi model melalui *hyperparameter tuning*, pengaturan parameter regularisasi, pencegahan overfitting (*dropout*, *weight decay*, & pembatasan kedalaman pohon), diagnosis kurva konvergensi (*loss* & *metric*), serta penyimpanan artefak model terbaik.
6. **[P]** Mengevaluasi performa akhir seluruh model secara adil pada *test set* menggunakan *Accuracy*, *Precision*, *Recall*, dan *F1-Score (Macro)* serta menganalisis performa per kelas.
7. Menyajikan seluruh hasil eksperimen secara ilmiah, terstruktur, dan dapat direproduksi (*reproducible*).
8. Mengunggah seluruh kode dan aset ke repositori publik GitHub.

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Kemacetan lalu lintas di area perkotaan merupakan salah satu tantangan transportasi terbesar yang berdampak langsung pada pemborosan bahan bakar, penurunan produktivitas masyarakat, serta peningkatan emisi gas rumah kaca. Manajemen lalu lintas konvensional yang hanya mengandalkan pengaturan jadwal tetap (*fixed-time traffic signals*) sering kali gagal beradaptasi dengan lonjakan volume kendaraan yang dipengaruhi oleh faktor jam sibuk, hari kerja/libur, serta perubahan kondisi cuaca.

Dengan memanfaatkan rekaman data sensor lalu lintas per jam (*traffic volume*) yang dipadukan dengan parameter meteorologi (suhu, curah hujan, tutupan awan, kondisi cuaca) dan atribut waktu, algoritma *Machine Learning* untuk data tabular mampu memodelkan pola kepadatan jalan raya secara akurat. Sistem ini mengklasifikasikan kondisi arus jalan menjadi tiga tingkat: *Lancar* ($< 2.500$ kendaraan/jam), *Padat* ($2.500 - 4.999$ kendaraan/jam), dan *Macet* ($\ge 5.000$ kendaraan/jam). Informasi prediksi ini dapat dimanfaatkan oleh dinas perhubungan untuk rekayasa lalu lintas maupun sistem navigasi publik.

**Referensi:**
1. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
2. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
3. Syah, R. (2021). *Pengantar Machine Learning: Teori dan Aplikasi dengan Python*. Andi Publisher.
4. Hogue, J. (2019). *Metro Interstate Traffic Volume Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek dirancang untuk mendukung **SDG 11: Kota dan Permukiman yang Berkelanjutan**.

| Komponen | Pertanyaan Panduan | Jawaban Mahasiswa |
|----------|--------------------|-------------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 11 – Kota dan Permukiman yang Berkelanjutan |
| **Target SDG** | Target mana yang paling relevan? | Target 11.2 – Menyediakan akses ke sistem transportasi yang aman, terjangkau, mudah diakses, dan berkelanjutan bagi semua |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Kemacetan kronis pada koridor jalan utama perkotaan akibat fluktuasi volume kendaraan harian dan gangguan cuaca yang merugikan komuter, angkutan umum, serta meningkatkan polusi udara. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan yang dibantu? | Algoritma ML dan Jaringan Saraf Tiruan (MLP) tabular mampu mempelajari pola interaksi non-linier antara waktu, hari libur, dan kondisi cuaca untuk memprediksi kepadatan lalu lintas secara cepat dan ringan tanpa memerlukan perangkat keras komputasi berat. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG? | Memberikan prediksi dini tingkat kepadatan jalan untuk penyesuaian durasi lampu lalu lintas adaptif dan rekomendasi rute alternatif bagi pengguna transportasi perkotaan. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | Privasi pengguna jalan terlindungi sepenuhnya karena model hanya memproses data agregat sensor jalan dan cuaca (tanpa kamera/identitas pribadi). Risiko bias cuaca ekstrem dimitigasi melalui validasi stratifikasi. |

**Sumber ide:** Pengamatan langsung terhadap pola kepadatan lalu lintas perkotaan yang sangat dipengaruhi oleh jam berangkat/pulang kerja, akhir pekan, serta kondisi hujan, yang dapat dimodelkan secara efisien menggunakan data tabular sensor dan cuaca.

### 2.3 Ringkasan Alur Lifecycle Proyek
Proyek dimulai dengan perumusan masalah klasifikasi multikelas berbasis data tabular (**L**), dilanjutkan dengan eksplorasi, pembersihan, rekayasa fitur waktu siklikal (`hour_sin`, `hour_cos`), encoding, penskalaan, dan pembagian data 60% Train / 20% Validation / 20% Test (**L**). Selanjutnya dirancang tiga model secara bertahap (**M**): Logistic Regression (baseline linier), Random Forest Classifier (advanced non-linier), dan Multilayer Perceptron / MLP berbasis PyTorch `nn.Module` (deep learning tabular). Tahap optimasi (**O**) dilakukan sesuai karakteristik masing-masing model: Logistic Regression menggunakan regularisasi L2 dan pemilihan parameter `C`, Random Forest menggunakan `RandomizedSearchCV`, sedangkan MLP dioptimasi melalui eksperimen hyperparameter (`learning_rate`, `batch_size`, `dropout_rate`, `weight_decay`), pelatihan ulang model final selama 30 epoch, diagnosis kurva *training/validation loss* dan *metric*, serta penyimpanan bobot *checkpoint* terbaik (`dl_mlp_best.pt`) untuk dievaluasi pada tahap akhir (**P**).

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
1. Bagaimana melakukan rekayasa fitur (*feature engineering*) siklikal dan transformasi pada data tabular sensor jalan raya dan cuaca agar siap diproses oleh algoritma pembelajaran mesin tanpa terjadi *data leakage*?
2. Bagaimana perbandingan performa model linier sederhana (*Logistic Regression*) sebagai tolok ukur dasar dibandingkan model berbasis pohon keputusan (*Random Forest*) dan jaringan saraf tiruan tabular (*Multilayer Perceptron* di PyTorch)?
3. Bagaimana mengoptimalkan hyperparameter, fungsi aktivasi non-linier, dan regularisasi model untuk mencapai keseimbangan antara *underfitting* dan *overfitting* (*sweet spot* generalisasi)?

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Mahasiswa |
|----------|--------------------|-------------------|
| **Target** | Apa yang diprediksi? Jenis tugas? | Kategori tingkat kepadatan lalu lintas (*Lancar*, *Padat*, *Macet*) yang diturunkan dari ambang operasional volume kendaraan per jam ($< 2.500$, $2.500 - 4.999$, $\ge 5.000$). Jenis tugas: **Klasifikasi Multikelas (*Multiclass Classification*)**. |
| **Objective** | Apa yang dioptimalkan secara matematis? Metrik utama? | Objective disesuaikan dengan model: Logistic Regression mengoptimalkan *multinomial log-loss* dengan regularisasi L2; Random Forest membangun pohon berdasarkan kriteria *Gini impurity* (default Scikit-Learn); MLP meminimalkan **Cross-Entropy Loss (`nn.CrossEntropyLoss`)**. Evaluasi menggunakan **Accuracy, Precision, Recall, dan Macro F1-Score**. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data? | Dataset *Metro Interstate Traffic Volume* (UCI ML Repository / Kaggle), 48.204 baris mentah (48.177 baris bersih) data tabular CSV dengan fitur numerik cuaca, waktu siklikal, dan kategorikal. Diasumsikan sampel dapat dibagi secara terstratifikasi untuk mengukur kemampuan generalisasi. |

### 3.3 Goals
1. Membangun pipeline pemrosesan data tabular yang bersih, terbebas dari *data leakage*, dan dapat direproduksi menggunakan Scikit-Learn.
2. Mengevaluasi dan membandingkan tiga tingkat kompleksitas model (Baseline Linier, Advanced Ensemble, dan Deep Learning MLP PyTorch) secara objektif.
3. Mencapai target akurasi di atas 80% dengan *generalization gap* antara data latih dan validasi yang terkendali sebagai bukti awal dukungan terhadap sistem perencanaan transportasi berkelanjutan (SDG 11.2).
4. Menyediakan repositori kode yang terdokumentasi lengkap dengan *environment* standar yang mudah diuji ulang.

### 3.4 Solution Approach  **[M]**

Mengikuti prinsip pemilihan keluarga model secara bertahap (mulai dari model linier dengan rekayasa fitur yang baik, lalu menaikkan kompleksitas secara bertahap ke pohon keputusan/ensemble dan jaringan saraf tiruan):

#### **Model 1 – Baseline Model**
- **Algoritma:** Logistic Regression (Multinomial - Scikit-Learn)
- **Pendekatan Fitur:** 10 fitur numerik terstandarisasi (`StandardScaler`) dan 2 fitur kategorikal hasil `OneHotEncoder` (total 33 fitur input).
- **Justifikasi:** Model linier yang cepat dilatih, mudah ditafsirkan, dan berfungsi sebagai tolok ukur (*baseline*) yang jujur untuk melihat sejauh mana batas keputusan linier dapat memisahkan tingkat kepadatan jalan.

#### **Model 2 – Advanced / ML Model**
- **Algoritma:** Random Forest Classifier (Scikit-Learn)
- **Pendekatan Fitur:** Kombinasi fitur meteorologi, fitur rekayasa waktu siklikal (`hour_sin`, `hour_cos`), indikator domain (`is_weekend`, `is_rush_hour`), serta variabel kategorikal cuaca dan hari libur.
- **Justifikasi:** Model ensemble berbasis pohon keputusan non-linier yang mampu menangkap interaksi kompleks (misalnya: pengaruh hujan pada jam sibuk hari kerja dibandingkan pada hari libur) serta tahan terhadap pencilan (*outliers*).

#### **Model 3 – Deep Learning Model (WAJIB)**
- **Algoritma:** Multilayer Perceptron (`MLPModel` berbasis `torch.nn.Module` di **PyTorch**)
- **Arsitektur:** Dua *hidden layers* (`nn.Linear(33, 64)` $\rightarrow$ `nn.Linear(64, 32)`) dengan aktivasi non-linier **ReLU** ($f(x) = \max(0, x)$), diikuti output 3 kelas (`nn.Linear(32, 3)`). Parameter dropout diatur per eksperimen (`0.0` pada konfigurasi final terpilih dan `0.2` pada konfigurasi pembanding).
- **Justifikasi:** Model linier memiliki keterbatasan mendasar pada data yang tidak terpisah secara linier (*non-linearly separable*, seperti analogi gerbang XOR). Berdasarkan *Universal Approximation Theorem* dan efisiensi jaringan berlapis (*deep*), MLP mempelajari representasi fitur non-linier langsung dari data (*data-dependent basis*) khusus untuk data tabular tanpa menggunakan CNN.

---

## 4. DATA UNDERSTANDING  **[L]**

### 4.1 Informasi Dataset
- **Sumber Dataset:** UCI Machine Learning Repository / Kaggle – *Metro Interstate Traffic Volume* (https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
- **Jumlah Baris (Rows):** 48.204 observasi mentah (48.177 observasi bersih setelah pembersihan)
- **Jumlah Kolom (Columns/Features):** 9 kolom asli (dikembangkan menjadi 12 fitur terpilih dan 33 dimensi fitur setelah *One-Hot Encoding*)
- **Tipe Data:** Tabular (Numerik Kontinu, Diskret, Kategorikal, dan Datetime)
- **Ukuran Berkas:** ~3.2 MB
- **Format Berkas:** CSV (`.csv` / `.csv.gz`)

### 4.2 Deskripsi Fitur

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| `holiday` | Categorical | Status hari libur nasional AS atau hari biasa (`None`) | `"None"`, `"Labor Day"`, `"Thanksgiving Day"` |
| `temp` | Float | Suhu rata-rata udara dalam satuan Kelvin | `288.28`, `295.14`, `265.40` |
| `rain_1h` | Float | Curah hujan dalam milimeter pada 1 jam terakhir | `0.0`, `1.25`, `5.40` |
| `snow_1h` | Float | Curah salju dalam milimeter pada 1 jam terakhir | `0.0`, `0.51` |
| `clouds_all` | Integer | Persentase tutupan awan di langit ($0\% - 100\%$) | `40`, `75`, `90` |
| `weather_main` | Categorical | Deskripsi kategori cuaca utama | `"Clear"`, `"Clouds"`, `"Rain"`, `"Mist"` |
| `weather_description` | Categorical | Deskripsi detail kondisi cuaca | `"sky is clear"`, `"light rain"`, `"broken clouds"` |
| `date_time` | Datetime | Stempel waktu pencatatan sensor dalam format waktu lokal | `"2012-10-02 09:00:00"` |
| `traffic_volume` | Integer | Jumlah kendaraan per jam (dikonversi menjadi label `target_label`) | `5545` (Macet), `3100` (Padat), `850` (Lancar) |

### 4.3 Kondisi Data
- **Missing Values:** Terdapat 48.143 nilai kosong (`NaN`) pada kolom `holiday` saat dimuat oleh `pandas` karena string `"None"` otomatis diinterpretasikan sebagai nilai hilang (diisi kembali menjadi kategori `"None"`).
- **Duplicate Data:** Ditemukan 17 baris duplikat identik di seluruh kolom yang dihapus menggunakan `drop_duplicates()`.
- **Outliers:** Terdapat pencilan fisik pada fitur `temp` bernilai $0\text{ K}$ (kesalahan bacaan sensor suhu di bawah $200\text{ K}$, sebanyak 10 baris).
- **Imbalanced Data:** Dengan membagi `traffic_volume` berdasarkan ambang batas operasional jalan raya ($< 2.500$: Lancar, $2.500 - 4.999$: Padat, $\ge 5.000$: Macet), proporsi ketiga kelas pada keseluruhan dataset bersih terdistribusi cukup merata (**36.32% Lancar**, **40.12% Padat**, **23.56% Macet**).
- **Noise:** Terdapat variasi deskripsi teks yang tumpang tindih pada kolom `weather_description` (38 sub-kategori) yang memiliki informasi identik dengan `weather_main` (11 kategori utama).
- **Asumsi Data:** Ekstraksi informasi waktu siklikal (`hour_sin`, `hour_cos`, `day_of_week`, `month`, `is_weekend`, `is_rush_hour`) menjadikan setiap baris observasi dapat diperlakukan sebagai sampel independen dan terdistribusi identik (*i.i.d.*) untuk tugas klasifikasi tabular.

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Distribusi Kelas Target (`traffic_density`)
```text
[Lancar (< 2,500)      ] ██████████████████   17,498 (36.32%)
[Padat  (2,500 - 4,999)] ████████████████████ 19,329 (40.12%)
[Macet  (>= 5,000)     ] ████████████         11,350 (23.56%)
```
**Insight:** Distribusi ketiga kelas target cukup berimbang tanpa kelas minoritas ekstrem sehingga metrik *Accuracy* dan *Macro F1-Score* dapat digunakan secara objektif.

#### Visualisasi 2: Pola Kepadatan Berdasarkan Jam (`hour`) dan Akhir Pekan (`is_weekend`)
```text
Rata-rata Volume Kendaraan per Jam:
Hari Kerja (Sen-Jum) : Puncak ganda pada pukul 07:00-09:00 (~5,400) & 16:00-18:00 (~5,800)
Akhir Pekan (Sab-Min): Puncak tunggal landai pada pukul 12:00-15:00 (~4,100)
```
**Insight:** Interaksi antara atribut jam (`hour`) dan status akhir pekan (`is_weekend`) merupakan pembeda utama (*key driver*) antara kondisi arus lancar dan macet.

#### Visualisasi 3: Deteksi Pencilan (`Outliers`) dan Korelasi Antarfitur
```text
Statistik Fitur Numerik Sebelum Pembersihan:
- temp    : Min = 0.0 K (anomali sensor), Median = 282.45 K, Max = 310.07 K
- rain_1h : Min = 0.0 mm, P99 = 2.54 mm, Max = 9831.3 mm
```
**Insight:** Nilai `temp < 200 K` ($0.0\text{ K}$) merupakan anomali sensor yang wajib dibersihkan sebelum penskalaan fitur (`StandardScaler`) agar nilai rata-rata dan standar deviasi tidak terdistorsi.

---

## 5. DATA PREPARATION  **[L]**

### 5.1 Data Cleaning
- **Penghapusan Duplikat:** Menghapus 17 baris duplikat identik menggunakan `df.drop_duplicates()`.
- **Penanganan Outliers Sensor:** Menghapus 10 baris anomali suhu fisik tidak valid dengan filter `df[df["temp"] > 200]`, menyisakan **48.177 baris bersih**.
- **Penanganan Nilai Hilang `holiday`:** Mengisi nilai `NaN` pada kolom `holiday` dengan string `"None"` (`df["holiday"].fillna("None")`).
- **Diskretisasi Variabel Target:** Mengonversi `traffic_volume` menjadi kolom target `target_label` dengan aturan: `"Lancar"` ($< 2.500$), `"Padat"` ($2.500 - 4.999$), dan `"Macet"` ($\ge 5.000$), lalu di-encode menggunakan `LabelEncoder` (`0: Lancar`, `1: Macet`, `2: Padat`).

### 5.2 Feature Engineering
- **Ekstraksi Fitur Temporal & Siklikal dari `date_time`:**
  - `hour_sin` dan `hour_cos`: Transformasi trigonometri siklikal ($\sin(2\pi \cdot \text{hour}/24)$ dan $\cos(2\pi \cdot \text{hour}/24)$) agar model memahami bahwa pukul 23:00 berdekatan secara kontinu dengan pukul 00:00.
  - `day_of_week`: Indeks hari ($0 = \text{Senin}$ hingga $6 = \text{Minggu}$).
  - `month`: Bulan ($1 - 12$) untuk menangkap variasi musiman.
  - `is_weekend`: Fitur biner ($1$ jika Sabtu/Minggu, $0$ jika Senin–Jumat).
  - `is_rush_hour`: Fitur domain spesifik bernilai $1$ jika hari kerja pada rentang jam berangkat ($07.00 - 09.00$) atau jam pulang kerja ($16.00 - 18.00$).
- **Feature Selection:** Mempertahankan 10 fitur numerik (`temp`, `rain_1h`, `snow_1h`, `clouds_all`, `hour_sin`, `hour_cos`, `day_of_week`, `month`, `is_weekend`, `is_rush_hour`) dan 2 fitur kategorikal (`holiday`, `weather_main`), serta membuang `date_time`, `traffic_volume` (mencegah target leakage), dan `weather_description` (redundan).

### 5.3 Data Transformation
Menggunakan `ColumnTransformer` dari Scikit-Learn dengan pemisahan tipe fitur:
- **Fitur Numerik (10 kolom):** Ditransformasikan dengan `StandardScaler()` sehingga memiliki distribusi berpusat pada $\mu = 0$ dan $\sigma = 1$.
- **Fitur Kategorikal (`holiday` & `weather_main`):** Diubah menggunakan `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` menghasilkan 23 kolom biner, sehingga total dimensi fitur input adalah **33 fitur**.

### 5.4 Data Splitting
Membagi dataset bersih (48.177 sampel) menjadi 3 bagian menggunakan `train_test_split` terstratifikasi dengan `random_state=42`:
```text
Total Data Bersih : 48,177 sampel (33 fitur setelah transformasi)
├── Training Set   (60%): 28,905 sampel (melatih model & melakukan fit preprocessor)
├── Validation Set (20%):  9,636 sampel (penyetelan hyperparameter & arsitektur)
└── Test Set       (20%):  9,636 sampel (disimpan rapat & hanya dipakai SEKALI di Bab 7)
```

> **Pencegahan Kebocoran Data (Data Leakage):** Seluruh transformer (`StandardScaler` dan `OneHotEncoder`) **hanya di-fit pada `X_train`** (`preprocessor.fit_transform(X_train)`), kemudian diterapkan pada `X_val` dan `X_test` menggunakan `.transform()`.

### 5.5 Data Balancing
Tidak dilakukan teknik *oversampling* (seperti SMOTE) maupun *undersampling* karena ketiga kelas memiliki jumlah sampel yang memadai di setiap *split* (pada Validation Set: 3.500 Lancar, 3.866 Padat, 2.270 Macet) dan metrik evaluasi menggunakan *Macro F1-Score*.

### 5.6 Ringkasan Data Preparation (Apa – Mengapa – Bagaimana)

| Langkah | **Apa** yang Dilakukan | **Mengapa** Penting | **Bagaimana** Implementasinya |
|---------|------------------------|---------------------|-------------------------------|
| **1. Data Cleaning** | Menghapus 17 duplikat, membuang 10 anomali suhu $< 200\text{ K}$, dan mengisi `holiday` kosong. | Mencegah distorsi parameter rata-rata dan standar deviasi saat penskalaan fitur. | `drop_duplicates()`, filter `df["temp"] > 200`, dan `fillna("None")`. |
| **2. Feature Engineering** | Membuat fitur siklikal `hour_sin`, `hour_cos`, serta `is_weekend` dan `is_rush_hour`. | Merepresentasikan siklus waktu 24 jam secara kontinu dan memberi sinyal jam sibuk. | Transformasi $\sin/\cos$ pada `hour` dan indikator biner hari kerja. |
| **3. Data Splitting** | Membagi data menjadi 60% Train (28.905), 20% Val (9.636), dan 20% Test (9.636). | Menjamin evaluasi generalisasi yang jujur pada data yang belum pernah dilihat model. | Dua tahap `train_test_split(..., stratify=y, random_state=42)`. |
| **4. Transformation** | Standarisasi 10 fitur numerik dan *One-Hot Encoding* 2 fitur kategorikal (33 dimensi). | Menyamakan skala fitur kontinu dan mencegah bias urutan pada kategori cuaca/libur. | `ColumnTransformer` dengan `fit` khusus pada `X_train` saja. |

---

## 6. MODELING  **[M + O]**

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**
- **Nama Model:** Logistic Regression (Multinomial)
- **Teori Singkat:** Menghitung kombinasi linier dari fitur input ($z = W x + b$) untuk setiap kelas dan mengubahnya menjadi probabilitas melalui fungsi *Softmax*.
- **Alasan Pemilihan:** Menjadi tolok ukur dasar (*baseline*) yang cepat, deterministik, dan mudah dijelaskan sebelum beralih ke model non-linier yang lebih kompleks.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**
- **Model Family:** Generalized Linear Model (Multinomial Logistic Regression).
- **Hypothesis Space:** Himpunan seluruh bidang datar (*hyperplane*) pemisah linier $h_W(x) = \text{softmax}(W x + b)$ pada ruang 33 fitur hasil transformasi.
- **Inductive Bias:** Mengasumsikan bahwa log-odds setiap kelas kepadatan lalu lintas merupakan kombinasi linier dari fitur waktu siklikal dan cuaca, serta mengasumsikan batas keputusan antar-kelas dapat dipisahkan secara linier.
- **Implikasi terhadap Dataset:** Cukup baik dalam mengenali kondisi arus *Lancar* (F1 = 0.88), namun kesulitan memisahkan batas transisi non-linier antara kelas *Padat* (F1 = 0.69) dan *Macet* (F1 = 0.65).

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.linear_model import LogisticRegression

model_baseline = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500, random_state=42)
model_baseline.fit(X_train, y_train)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**
- **Objective/Loss:** *Multinomial log-loss* (setara dengan cross-entropy untuk klasifikasi multikelas) dengan penalti regularisasi $L_2$ yang dikendalikan oleh parameter `C`. Pada Scikit-Learn, nilai `C` yang lebih besar berarti regularisasi yang lebih lemah.
- **Eksperimen Parameter Regularisasi `C` pada Training dan Validation Set:**

| `C` (Regularization) | Train Accuracy | Val Accuracy | Val F1-Macro | Training Time (s) |
|----------------------|----------------|--------------|--------------|-------------------|
| `0.01` | 0.7514 | 0.7493 | 0.7352 | 2.59 |
| `0.10` | 0.7534 | 0.7505 | 0.7386 | 1.27 |
| `1.00` | 0.7528 | 0.7509 | 0.7392 | 1.16 |
| **`10.00`** | **0.7528** | **0.7510** | **0.7393** | 4.64 |

#### 6.1.5 Hasil Awal  **[O → P]**
- **Best Parameter:** `C = 10.0`, `solver = 'lbfgs'`, `max_iter = 500`
- **Akurasi Validation Set:** **75.10%** (`0.7510`) | **Macro F1-Score:** **0.7393** (Train Accuracy: 75.28% — menunjukkan model linier mengalami *underfitting* karena batas keputusan bersifat non-linier).

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**
- **Nama Model:** Random Forest Classifier
- **Teori Singkat:** Algoritma *ensemble* yang melatih banyak pohon keputusan (*Decision Trees*) secara paralel pada subsampel data (*bootstrap aggregating*) dan mengambil keputusan akhir berdasarkan suara terbanyak (*majority voting*).
- **Alasan Pemilihan:** Sangat unggul untuk data tabular campuran (numerik dan kategorikal) dan mampu menangkap interaksi non-linier antarfitur secara otomatis.
- **Keunggulan:** Tahan terhadap *overfitting* dibanding pohon keputusan tunggal, tidak sensitif terhadap skala fitur, dan menyediakan skor *feature importance*.
- **Kelemahan:** Ukuran model lebih besar dan waktu penyetelan hyperparameter lebih lama dibandingkan model linier.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**
- **Model Family:** Ensemble Decision Trees (Bagging).
- **Hypothesis Space:** Gabungan fungsi konstan sepotong-sepotong (*piecewise constant*) dari ratusan pohon keputusan yang mempartisi ruang fitur secara rekursif sejajar sumbu (*axis-aligned splits*).
- **Inductive Bias:** Data tabular dapat dipisahkan secara efektif menggunakan aturan ambang batas dan interaksi non-linier antarfitur (misalnya kombinasi jam sibuk pada hari kerja saat cuaca hujan) tanpa memerlukan hubungan linier global.
- **Perbandingan dengan Baseline:** Pada *validation set*, akurasi Random Forest hasil tuning mencapai 90.60%, meningkat **15.50 poin persentase** dibanding Logistic Regression sebesar 75.10%.

#### 6.2.3 Implementasi Awal & Perbandingan Validation Set  **[M]**
```python
from sklearn.ensemble import RandomForestClassifier

rf_default = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_default.fit(X_train, y_train)
```

**Perbandingan Awal Baseline vs Advanced (Validation Set):**

| Model | Konfigurasi Awal | Train Accuracy | Val Accuracy | Val F1-Macro |
|-------|------------------|----------------|--------------|--------------|
| **Model 1 — Baseline (Logistic Regression)** | `C=10.0, solver='lbfgs'` | 75.28% | 75.10% | 0.7393 |
| **Model 2 — Advanced (Random Forest Default)** | `n_estimators=100, max_depth=None` | 99.99% | **89.77%** | **0.8951** |

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**
- **Metode:** `RandomizedSearchCV` (`n_iter=12`, `cv=3`, `scoring='f1_macro'`, `random_state=42`) pada data latih (`X_train`, `y_train`).
- **Search Space:**
  - `n_estimators`: `[100, 200, 300]`
  - `max_depth`: `[10, 15, 20, None]`
  - `min_samples_split`: `[2, 5, 10]`
  - `min_samples_leaf`: `[1, 2, 4]`
  - `max_features`: `['sqrt', 'log2']`
- **Best Parameters:** `{'n_estimators': 100, 'max_depth': 20, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 'log2'}`.
- **Hasil pada Validation Set (Sebelum vs Sesudah Tuning):**
  - **Sebelum Tuning (Default RF):** Train Accuracy = `99.99%`, Val Accuracy = `89.77%`, Val Macro F1 = `0.8951`.
  - **Sesudah Tuning (Tuned RF):** Train Accuracy = `95.58%`, Val Accuracy = **`90.60%`**, Val Macro F1 = **`0.9035`**.
  - **Waktu Tuning:** `106.20 detik` menggunakan `n_jobs=-1`.

#### 6.2.5 Kontrol Overfitting  **[O]**
Untuk menekan *overfitting* pada pohon keputusan yang tumbuh tanpa batas (`Train Acc = 99.99%`), diterapkan tiga mekanisme regularisasi struktural:
1. **Pembatasan Kedalaman Pohon (`max_depth=20`):** Mencegah pohon membentuk cabang terlalu dalam yang hanya menghafal *noise* cuaca sesaat.
2. **Ambang Batas Pembelahan Simpul (`min_samples_split=5`):** Mewajibkan minimal 5 sampel sebelum simpul internal dibelah lebih lanjut.
3. **Sub-sampling Fitur Logaritmik (`max_features='log2'`):** Mengurangi korelasi antar-pohon dalam *ensemble* sehingga varians prediksi menurun.
Hasilnya, selisih (*generalization gap*) antara akurasi latih dan validasi menyusut dari **10.22 poin persentase** pada model default menjadi **4.98 poin persentase** setelah tuning. Akurasi validasi juga meningkat dari 89.77% menjadi **90.60%**.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**
- **Nama Model:** Multilayer Perceptron (`MLPModel` berbasis `torch.nn.Module` di **PyTorch**)
- **Jenis Deep Learning:**
  - [x] Multilayer Perceptron (MLP) - untuk tabular
  - [ ] Convolutional Neural Network (CNN) - untuk image
  - [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- **Alasan Pemilihan:** Dataset berupa data tabular terstruktur (fitur numerik meteorologi dan waktu siklikal) sehingga arsitektur *Multilayer Perceptron* (MLP) adalah pilihan paling tepat dibandingkan CNN (khusus citra) maupun RNN (khusus sekuens panjang). Dengan menyusun dua lapisan tersembunyi (*hidden layers*) dan fungsi aktivasi non-linier **ReLU** ($f(x) = \max(0, x)$), MLP mampu melakukan aproksimasi fungsi kompleks (*Universal Approximation*) untuk memisahkan batas kepadatan jalan yang tidak terpisah secara linier.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**
- **Inductive Bias Arsitektur:** *Fully-connected feedforward network* yang menghubungkan seluruh fitur tabular secara global pada setiap lapisan ($a_j^{(l)} = \sum w_{ji}^{(l)} z_i^{(l-1)} + b_j^{(l)}$) dengan fungsi aktivasi non-linier $\text{ReLU}(z) = \max(0, z)$. Kelas model menyertakan lapisan `nn.Dropout(dropout_rate)` setelah setiap aktivasi hidden layer yang aktif saat `model.train()` dan otomatis nonaktif saat `model.eval()`.
- **Hypothesis Space:** Himpunan seluruh fungsi komposisi non-linier berparameter bobot dan bias $h_W(x) = W^{(3)} \text{ReLU}(W^{(2)} \text{ReLU}(W^{(1)} x + b^{(1)}) + b^{(2)}) + b^{(3)}$ dengan dimensi layer `[33, 64, 32, 3]`.

**Deskripsi Layer & Ringkasan Parameter:**
```text
1. Input Layer   : torch.tensor shape (33,), dtype=torch.float32
2. Hidden Layer 1: nn.Linear(33, 64) + F.relu + Dropout(dropout_rate) -> (33 * 64) + 64 = 2,176 params
3. Hidden Layer 2: nn.Linear(64, 32) + F.relu + Dropout(dropout_rate) -> (64 * 32) + 32 = 2,080 params
4. Output Layer  : nn.Linear(32, 3)  -> Raw Logits                 -> (32 * 3)  + 3  =    99 params
--------------------------------------------------------------------------------------------------
Total Trainable Parameters: 4,355
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**
- **Input Shape:** Vektor tensor 1D berdimensi `(33,)` bertipe `torch.float32` (10 fitur numerik terstandarisasi + 23 fitur biner *one-hot encoded*), dan label target bertipe `torch.long`.
- **Preprocessing Khusus DL:** Memuat `X_train`, `X_val`, dan `X_test` dari berkas `traffic_splits.npz`, mengonversi array NumPy ke tensor PyTorch (`torch.float32` untuk fitur, `torch.long` untuk target), lalu membungkusnya ke dalam `TensorDataset` dan `DataLoader`. `shuffle=True` hanya diterapkan pada `train_loader` (dengan `torch.Generator().manual_seed(42)`), sedangkan `val_loader` menggunakan `shuffle=False` dan `batch_size=64`.

#### 6.3.4 Optimization: Konfigurasi Training, Callbacks & Regularisasi  **[O]**
Konfigurasi pelatihan jaringan saraf tiruan ditetapkan secara terstruktur di dalam notebook `05_deep_learning_optimization.ipynb`:
- **Loss Function:** `nn.CrossEntropyLoss()` (menggabungkan *LogSoftmax* dan *Negative Log-Likelihood Loss* untuk klasifikasi 3 kelas secara numerik stabil langsung dari *raw logits*).
- **Optimizer:** `torch.optim.Adam` (pembaruan gradien adaptif momen pertama dan kedua) dengan variasi *learning rate* `0.01` dan `0.001`.
- **Batch Size & Epochs:** Menggunakan *mini-batch gradient descent* dengan variasi `batch_size` (`128` dan `64`) serta dilatih selama **30 epoch** ($\ge 10$ epoch sesuai ketentuan) untuk mengamati kurva konvergensi secara utuh.
- **Callbacks / Model Checkpointing:** Diimplementasikan melalui mekanisme pelacakan `best_val_loss` pada setiap akhir epoch. Setiap kali `val_loss < best_val_loss`, bobot model terbaik (`state_dict`) dan nomor epoch terbaik disimpan secara otomatis, lalu dipulihkan kembali (`model.load_state_dict(best_weights)`) di akhir pelatihan.
- **Regularisasi:** Menguji kombinasi `Dropout(dropout_rate)` setelah fungsi aktivasi ReLU dan penalti *L2 weight decay* (`weight_decay`) pada optimizer Adam untuk membandingkan perilaku model tanpa regularisasi eksplisit (`dropout=0.0, weight_decay=0.0`) terhadap model teregularisasi (`dropout=0.2, weight_decay=1e-4`).
- **Reproducibility:** Mengunci seluruh generator bilangan acak (`random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`).

**Kode Implementasi Arsitektur & Training Loop (`05_deep_learning_optimization.ipynb`):**
```python
class MLPModel(nn.Module):
    def __init__(self, dims=[33, 64, 32, 3], dropout_rate=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1])
            for i in range(len(dims) - 1)
        ])
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return x

# Konfigurasi Final Terpilih (Eksperimen 1)
model = MLPModel(dims=[33, 64, 32, 3], dropout_rate=0.0).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.0)
```

#### 6.3.5 Eksperimen Optimasi Hyperparameter Deep Learning  **[O]**
Dua skenario eksperimen dijalankan selama **30 epoch** pada perangkat komputasi **CPU** (`device: cpu`, Python 3 / PyTorch lokal) dengan memvariasikan *learning rate*, *batch size*, *dropout rate*, dan *weight decay*:

| Eksperimen | Learning Rate | Batch Size | Dropout | Weight Decay | Epochs | Min Val Loss | Best Val Acc | Best Val Macro F1 | Training Time |
|------------|---------------|------------|---------|--------------|--------|--------------|--------------|-------------------|---------------|
| **Eksperimen 1 (Final)** | **`0.01`** | **`128`** | **`0.0`** | **`0.0`** | **`30`** | **`0.2599`** | **`90.02%`** | **`0.8977`** | **`35.11 detik`** |
| **Eksperimen 2 (Pembanding)** | `0.001` | `64` | `0.2` | `0.0001` | `30` | `0.2614` | `89.78%` | `0.8955` | `50.88 detik` |

**Analisis & Alasan Pemilihan Konfigurasi Final:**
1. **Performa Validasi Lebih Unggul:** **Eksperimen 1** mencapai *minimum validation loss* lebih rendah (**0.2599** vs **0.2614**), *validation accuracy* puncak lebih tinggi (**90.02%** vs **89.78%**), serta *validation Macro F1-Score* lebih tinggi (**0.8977** vs **0.8955**).
2. **Kapasitas Representasi yang Pas:** Arsitektur `[33, 64, 32, 3]` hanya memiliki **4.355 parameter** untuk melatih **28.905 sampel** (rasio sampel terhadap parameter $> 6,6\times$). Karena kapasitas jaringan sudah kompak, penambahan `Dropout(0.2)` dan `weight_decay=1e-4` pada Eksperimen 2 justru sedikit membatasi kapasitas representasi (*mild under-capacity*) sehingga *validation loss* tertahan di `0.2614`.
3. **Efisiensi Komputasi:** Penggunaan `batch_size=128` dengan `lr=0.01` mempercepat waktu pelatihan sebesar **31%** (**35.11 detik** dibandingkan **50.88 detik** pada `batch_size=64`) tanpa mengorbankan kualitas generalisasi.

#### 6.3.6 Pelatihan Model Final, Kurva Konvergensi & Diagnosis  **[O]**
- **Resource & Waktu Training Model Final:** Setelah konfigurasi terbaik dipilih dari tabel eksperimen, **Model Final (`Final MLP`)** dilatih kembali dengan hyperparameter terpilih (`lr=0.01`, `batch_size=128`, `dropout_rate=0.0`, `weight_decay=0.0`) selama **30 epoch** ($\ge 10$ epoch) pada perangkat **CPU** (`device: cpu`, Python 3 / PyTorch lokal) dengan catatan waktu training sekitar **35.11 detik** (~1.17 detik/epoch).
- **Ringkasan Trajektori Training & Validation Loss serta Accuracy:**
  - **Awal Pelatihan (Epoch 1):** Model memulai dengan *train loss* tinggi dan segera beradaptasi dengan cepat pada struktur data tabular.
  - **Pertengahan Pelatihan (Epoch 10–20):** Kurva *validation loss* terus menurun secara stabil hingga menyentuh titik terendah (**0.2599**) dan *validation accuracy* menembus **90.02%**, sejajar dengan peningkatan *training accuracy*.
  - **Akhir Pelatihan (Epoch 30):** *Training accuracy* berada di angka **89.74%** sedangkan *validation accuracy* berada di **89.07%**.

```text
Ilustrasi Kurva Konvergensi Model Final (30 Epochs):

Loss (Cross-Entropy)                         Accuracy (%)
0.50 ┤ ╲                                     92% ┤          ╭── Best Val Acc: 90.02%
0.40 ┤  ╲                                    90% ┤      ╭───╯─────── Train (89.74%)
0.32 ┤   ╲───╮                               88% ┤    ╭─╯─────────── Val   (89.07%)
0.26 ┤       ╰──── Min Val Loss: 0.2599      85% ┤  ╭─╯
0.22 ┼────┬────┬────┬────┬────┬────          80% ┼──┴────┬────┬────┬────┬────┬────
     1    5    10   15   20   25   30            1       5    10   15   20   25   30
                  Epoch                                           Epoch
```
*(Visualisasi grafik resolusi tinggi `Training & Validation Loss` serta `Training & Validation Accuracy / Macro F1` per epoch tersedia pada notebook `05_deep_learning_optimization.ipynb`.)*

**Diagnosis Model Deep Learning:**
1. **Apakah terjadi Overfitting?** **Tidak signifikan (terkendali dengan baik).** Pada akhir epoch ke-30, selisih (*generalization gap*) antara *training accuracy* (`89.74%`) dan *validation accuracy* (`89.07%`) hanya **0.67 poin persentase**. Mekanisme *model checkpointing* berdasarkan `min_val_loss` (`0.2599`) juga memastikan bobot yang disimpan berasal dari titik generalisasi terbaik sebelum fluktuasi minor di epoch akhir.
2. **Apakah model sudah Converge?** **Ya, sudah konvergen.** Penurunan *training loss* dan *validation loss* melandai secara stabil setelah epoch ke-15 hingga epoch ke-30 tanpa lonjakan gradien (*exploding/oscillating loss*).
3. **Apakah perlu lebih banyak epoch?** **Tidak perlu.** Pelatihan selama 30 epoch sudah cukup untuk mencapai titik jenuh konvergensi (*plateau*); menambah epoch lebih jauh berisiko memicu *overfitting* pada *noise* data latih tanpa peningkatan signifikan pada *validation loss*.
4. **Apakah Learning Rate sudah sesuai?** **Sudah sesuai.** `lr=0.01` dengan optimizer Adam memberikan langkah pembaruan gradien yang cepat dan mulus menuju *minimum validation loss* (`0.2599`), mengungguli `lr=0.001` yang konvergensinya lebih lambat.

#### 6.3.7 Penyimpanan Model Terbaik & Model Summary  **[O]**
Bobot *checkpoint* terbaik dari Model Final berdasarkan *minimum validation loss* (`0.2599`) telah disimpan ke disk (`models/dl_mlp_best.pt`) beserta metadata konfigurasi arsitekturnya menggunakan `torch.save()`, sehingga siap dimuat ulang tanpa pelatihan ulang pada tahap evaluasi akhir (**Bab 7 — Predict & Evaluate**).

**Arsitektur & Ringkasan Parameter Model Final (`MLPModel`):**
```text
========================================================================
Layer (type)                   Output Shape              Param #
========================================================================
Linear-1 (33 -> 64)            (batch, 64)                 2,176
  + ReLU + Dropout(0.0)        (batch, 64)                     0
Linear-2 (64 -> 32)            (batch, 32)                 2,080
  + ReLU + Dropout(0.0)        (batch, 32)                     0
Linear-3 (32 -> 3)             (batch, 3)                     99
========================================================================
Total Trainable Parameters : 4,355
Saved Model Artifact       : models/dl_mlp_best.pt
========================================================================
```

---

## 7. PREDICT & EVALUATE  **[P]**

### 7.1 Pemilihan dan Justifikasi Metrik Evaluasi
Evaluasi proyek difokuskan pada tugas **klasifikasi multikelas** tiga tingkat kepadatan lalu lintas (*Lancar*, *Padat*, *Macet*) dengan mempertimbangkan komposisi data dan tujuan operasional pada **SDG 11 (Target 11.2)**:

- **Accuracy:** Mengukur proporsi prediksi yang tepat secara keseluruhan untuk melihat gambaran umum ketepatan klasifikasi pada 9.636 sampel *validation* maupun *test set*.
- **Precision, Recall, dan F1-Score per Kelas:** Diperlukan karena dampak kesalahan prediksi berbeda antar kondisi lalu lintas (misalnya membedakan *Macet* dan *Padat* vs *Lancar*).
- **Macro F1-Score:** Dijadikan metrik komposit utama untuk menilai keseimbangan performa di seluruh kelas secara setara tanpa didominasi kelas dengan jumlah sampel terbanyak.
- **Waktu Komputasi (Training / Tuning Time):** Dicatat sebagai indikator efisiensi sumber daya komputasi antar pendekatan model.

### 7.2 Evaluasi pada Test Set & Artefak Evaluasi
Berdasarkan dokumen eksperimen yang tersedia saat ini, evaluasi pada **test set** (9.636 sampel) baru tercatat untuk model **MLP (PyTorch)**:

| Metrik Evaluasi MLP (Test Set) | Nilai | Catatan |
|---|---:|---|
| **Test Loss** | `0.3798` | Dievaluasi pada 9.636 sampel *test set* |
| **Test Accuracy** | **89.47%** | Tercapai pada model MLP terpilih (berbasis *validation loss* minimum) |
| **Test Macro F1-Score** | **0.8919** | Rata-rata F1 antar kelas secara setara |
| **Jumlah Sampel Test** | `9.636` | 20% dari 48.177 sampel bersih |

**Rincian Classification Report MLP pada Test Set (`0 = Lancar`, `1 = Macet`, `2 = Padat`):**

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Lancar** | 0.96 | 0.92 | **0.94** | 3.500 |
| **Macet** | 0.86 | 0.87 | **0.86** | 2.271 |
| **Padat** | 0.86 | 0.88 | **0.87** | 3.865 |
| **Macro Average** | **0.89** | **0.89** | **0.89** | **9.636** |
| **Weighted Average** | **0.90** | **0.89** | **0.90** | **9.636** |

- **Catatan Confusion Matrix, Visualisasi & Feature Importance:** Pada dokumen yang tersedia, rincian per kelas MLP sudah tersaji melalui *classification report* di atas, sedangkan *confusion matrix* visual, *feature importance* Random Forest, serta hasil evaluasi *test set* untuk Logistic Regression dan Random Forest belum dicantumkan sebagai tabel/angka di laporan. Ketiganya perlu dijalankan dan dilampirkan langsung dari notebook evaluasi agar seluruh artefak visual dan metrik *test set* lengkap.

### 7.3 Perbandingan Tiga Model & Waktu Komputasi
Karena evaluasi *test set* seragam untuk Logistic Regression dan Random Forest belum tersedia pada dokumen saat ini, tabel berikut merangkum performa yang sudah tercatat pada *validation set* (serta *test set* khusus MLP) beserta waktu yang tercatat:

| Model | Konfigurasi | Train Acc | Val Acc | Val Macro F1 | Test Acc / F1 | Waktu Tercatat |
|---|---|---|---|---|---|---|
| **Logistic Regression** | `C=10.0, solver='lbfgs', max_iter=500` | 75.28% | 75.10% | 0.7393 | Belum dilaporkan | `4.64 s` (untuk `C=10.0`) |
| **Random Forest (Default)** | `n_estimators=100, max_depth=None` | 99.99% | 89.77% | 0.8951 | Belum dilaporkan | Belum dilaporkan |
| **Random Forest (Tuned)** | `n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=1, max_features='log2'` | 95.58% | **90.60%** | **0.9035** | Belum dilaporkan | `106.20 s` (proses tuning) |
| **MLP Eksperimen 1 (Terpilih)** | `lr=0.01, batch_size=128, dropout=0.0, weight_decay=0.0` (30 epoch) | 89.74% (ep-30) | Maks. 90.02% (89.07% ep-30) | Maks. 0.8977 | **89.47%** / **0.8919** (Loss `0.3798`) | `35.11 s` (CPU) |
| **MLP Eksperimen 2** | `lr=0.001, batch_size=64, dropout=0.2, weight_decay=0.0001` (30 epoch) | — | Maks. 89.78% | Maks. 0.8955 | Belum dilaporkan | `50.88 s` (CPU) |

- **Catatan Waktu Inference:** Waktu *inference* per model belum diukur secara terpisah di dokumen ini. Secara arsitektural, *inference* model tabular terlatih pada data yang sudah diproses umumnya berlangsung cepat pada CPU, namun angka pastinya wajib diukur langsung saat evaluasi *test set* bersama.

### 7.4 Analisis Hasil, Trade-off, Error Analysis, Generalization Gap & Inductive Bias
- **Perbandingan Model & Trade-off:** Logistic Regression mengalami *underfitting* karena batas keputusan linier kurang mampu memisahkan interaksi non-linier antarfitur waktu dan cuaca. Random Forest Tuned mencatat *validation accuracy* tertinggi (`90.60%`) dan *validation Macro F1* tertinggi (`0.9035`), tetapi memerlukan proses tuning yang lebih lama (`106.20 s`). MLP mencapai akurasi *test set* `89.47%` (`Macro F1 = 0.8919`) dengan pelatihan 30 epoch selama `35.11 s` di Eksperimen 1.
- **Generalization Gap:** Pada *validation set*, gap akurasi *train–val* sangat kecil pada Logistic Regression (`0.18` poin persentase: `75.28%` vs `75.10%`) dan MLP Eksperimen 1 pada epoch ke-30 (`0.67` poin persentase: `89.74%` vs `89.07%`). Pada Random Forest, tuning berhasil menekan gap *train–val* dari `10.22` poin persentase (`99.99%` vs `89.77%`) menjadi `4.98` poin persentase (`95.58%` vs `90.60%`).
- **Inductive Bias:** Batas keputusan linier Logistic Regression cocok untuk pola sederhana namun terbatas pada interaksi non-linier; pemisahan *axis-aligned* pada Random Forest menangkap interaksi fitur tabular dengan kuat; sedangkan MLP (`[33, 64, 32, 3]` dengan `ReLU`) mempelajari kombinasi non-linier berlapis.
- **Error Analysis:** Pada hasil *test set* MLP, kelas **Lancar** memiliki performa tertinggi (`F1 = 0.94`, *precision* `0.96`, *recall* `0.92`), sedangkan kelas **Macet** (`F1 = 0.86`, *precision* `0.86`, *recall* `0.87`) dan **Padat** (`F1 = 0.87`, *precision* `0.86`, *recall* `0.88`) memiliki skor lebih rendah akibat area transisi volume kendaraan di sekitar batas ambang (`2.500` dan `5.000` kendaraan/jam).

### 7.5 Umpan Balik Lifecycle (Satu Iterasi Perbaikan L/M/O/P)

| Tahap Lifecycle | Temuan Evaluasi | Aksi Perbaikan (Satu Iterasi) | Dampak / Status |
|---|---|---|---|
| **[L] Data & Split** | Evaluasi *test set* belum seragam untuk semua model pada dokumen saat ini | Menjalankan evaluasi `X_test, y_test` yang sama untuk Logistic Regression dan Random Forest menggunakan preprocessor yang di-fit pada `X_train` saja | Menjadikan perbandingan akhir antar-tiga model setara di *test set* |
| **[M] Model & Fitur** | Kelas *Macet* dan *Padat* memiliki F1 lebih rendah dibanding kelas *Lancar* pada MLP | Menambahkan fitur interaksi domain tambahan (misalnya kombinasi jam puncak dan hari libur/cuaca) pada pipeline fitur tabular sebelum melatih ulang | Membantu memperjelas batas keputusan di sekitar ambang kepadatan |
| **[O] Optimization** | Eksperimen 1 (`lr=0.01`) lebih cepat dan mencapai *val loss* minimum lebih rendah dibanding Eksperimen 2 (`lr=0.001`) | Mempertahankan checkpoint berbasis *minimum validation loss* dan mencatat waktu *inference* saat pengujian akhir | Menjaga stabilitas generalisasi tanpa *over-tuning* pada *validation set* |
| **[P] Predict & Evaluate** | *Confusion matrix* dan *feature importance* belum dilampirkan di laporan | Mengekspor *confusion matrix* dan *feature importance* dari notebook ke laporan | Memperkuat analisis kesalahan prediksi per kelas |

---

## 8. KESIMPULAN & KEY INSIGHTS

1. **Ketercapaian Goals (Bab 3.3):** Pipeline pemrosesan data tabular terstratifikasi (`28.905` train / `9.636` val / `9.636` test) dengan transformasi di-fit hanya pada data latih telah diterapkan, ketiga keluarga model telah dibandingkan, dan performa di atas 80% telah tercapai pada model non-linier/DL (`90.60%` val accuracy pada Random Forest Tuned; `89.47%` test accuracy pada MLP terpilih).
2. **Peran Rekayasa Fitur & Non-linearitas:** Transformasi waktu siklikal (`hour_sin`, `hour_cos`), indikator `is_weekend` dan `is_rush_hour`, serta pembersihan anomali suhu (`temp <= 200 K`) dan duplikat sangat menentukan kualitas pemisahan kelas kepadatan lalu lintas.
3. **Keseimbangan Performa & Efisiensi:** Random Forest Tuned unggul pada validasi (`90.60%` accuracy, `0.9035` Macro F1), sementara MLP terpilih memberikan `89.47%` akurasi dan `0.8919` Macro F1 pada *test set* dengan pelatihan 30 epoch berdurasi `35.11 s` pada CPU.
4. **Kontribusi SDG 11.2:** Prediksi tingkat kepadatan lalu lintas berbasis data sensor dan cuaca mendukung informasi awal arus jalan tanpa pengumpulan data identitas pribadi pengguna.

---

## 9. RINGKASAN PER TAHAP LIFECYCLE & FUTURE WORK

- **Ringkasan L-M-O-P:** Tahap **L** merumuskan klasifikasi 3 kelas kepadatan jalan dan menyiapkan 48.177 data bersih; tahap **M** merancang Logistic Regression, Random Forest, dan PyTorch `MLPModel` (`[33, 64, 32, 3]`); tahap **O** melakukan tuning/eksperimen dan kontrol regularisasi; tahap **P** mengevaluasi performa dan merumuskan iterasi perbaikan.
- **Future Work:**
  - Melengkapi evaluasi *test set* yang seragam, *confusion matrix*, *feature importance*, dan pengukuran waktu *inference* untuk seluruh model pada *test set*.
  - Menguji algoritma *gradient boosted trees* tambahan dan fitur deret waktu lag sensor yang lebih kaya pada iterasi berikutnya.

---

## 10. FINALISASI GITHUB, REPRODUCIBILITY & PENGUMPULAN

- **Repositori & Kelengkapan Berkas:** Pastikan repositori `https://github.com/rifqiiiz/datascience-project` memuat struktur folder yang rapi, `README.md` yang informatif, `requirements.txt`, `.gitignore` yang tepat (mengecualikan file sementara/cache/lingkungan virtual yang tidak diperlukan), serta *notebook* yang sudah dijalankan dan menyimpan *output*.
- **Video Pembahasan & Dokumentasi:** Cantumkan tautan video pembahasan pada bagian **Informasi Proyek** dan pastikan seluruh tautan (laporan, repositori GitHub, dan video) dapat diakses sebelum pengumpulan.
- **Pengecekan Reproducibility:** Jalankan ulang seluruh *notebook* dari awal sampai akhir (`Run All`) dengan *random seed* yang konsisten dan pastikan *test set* hanya dipakai untuk evaluasi akhir.
