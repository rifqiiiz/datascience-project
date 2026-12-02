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
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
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
5. **[O]** Mengoptimasi model melalui *hyperparameter tuning*, pengaturan parameter regularisasi, pencegahan overfitting (*dropout* & pembatasan kedalaman pohon), serta pelatihan berbasis *Autograd* dan *mini-batch DataLoader*.
6. **[P]** Mengevaluasi performa model menggunakan *Accuracy*, *Precision*, *Recall*, dan *F1-Score (Macro)* pada *validation set* serta *test set* untuk model yang memang diuji pada masing-masing notebook. Menganalisis performa per kelas tanpa mengklaim hasil *test set* untuk model yang belum diuji.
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
Proyek dimulai dengan perumusan masalah klasifikasi multikelas berbasis data tabular (**L**), dilanjutkan dengan eksplorasi, pembersihan, rekayasa fitur waktu siklikal (`hour_sin`, `hour_cos`), encoding, penskalaan, dan pembagian data 60% Train / 20% Validation / 20% Test (**L**). Selanjutnya dirancang tiga model secara bertahap (**M**): Logistic Regression (baseline linier), Random Forest Classifier (advanced non-linier), dan Multilayer Perceptron / MLP berbasis PyTorch `nn.Module` (deep learning tabular). Tahap optimasi (**O**) dilakukan sesuai karakteristik masing-masing model: Logistic Regression menggunakan regularisasi L2 dan pemilihan parameter `C`, Random Forest menggunakan `RandomizedSearchCV`, sedangkan MLP menggunakan *mini-batch training* dan optimizer Adam. Evaluasi pada notebook Logistic Regression dan Random Forest menggunakan *validation set*, sementara notebook MLP juga melakukan evaluasi akhir pada *test set*.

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
| **Objective** | Apa yang dioptimalkan secara matematis? Metrik utama? | Objective disesuaikan dengan model: Logistic Regression mengoptimalkan *multinomial log-loss* dengan regularisasi L2; Random Forest membangun pohon berdasarkan kriteria *Gini impurity* (default Scikit-Learn); MLP meminimalkan **Cross-Entropy Loss (`nn.CrossEntropyLoss`)**. Evaluasi menggunakan **Accuracy, Precision, Recall, dan Macro F1-Score** pada *validation set* serta *test set* jika tersedia. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data? | Dataset *Metro Interstate Traffic Volume* (UCI ML Repository / Kaggle), 48.204 baris mentah (48.177 baris bersih) data tabular CSV dengan fitur numerik cuaca, waktu siklikal, dan kategorikal. Diasumsikan sampel dapat dibagi secara terstratifikasi untuk mengukur kemampuan generalisasi. |

### 3.3 Goals
1. Membangun pipeline pemrosesan data tabular yang bersih, terbebas dari *data leakage*, dan dapat direproduksi menggunakan Scikit-Learn.
2. Mengevaluasi dan membandingkan tiga tingkat kompleksitas model (Baseline Linier, Advanced Ensemble, dan Deep Learning MLP PyTorch) secara objektif.
3. Mencapai target akurasi di atas 80% dan mengamati selisih (*gap*) akurasi latih-validasi sebagai indikator generalisasi. Pada notebook yang tersedia, evaluasi *test set* dilaporkan untuk MLP, sedangkan Logistic Regression dan Random Forest dilaporkan pada *validation set*. Hasil ini menjadi bukti awal untuk mendukung sistem perencanaan transportasi berkelanjutan (SDG 11.2).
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
- **Arsitektur:** Dua *hidden layers* (`nn.Linear(33, 64)` $\rightarrow$ `nn.Linear(64, 32)`) dengan aktivasi non-linier **ReLU** ($f(x) = \max(0, x)$), diikuti output 3 kelas. Parameter dropout dapat diatur pada setiap eksperimen; konfigurasi terpilih menggunakan `dropout_rate=0.0`, sedangkan eksperimen pembanding menggunakan `0.2`.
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
```
[Lancar (< 2,500)      ] ██████████████████   17,498 (36.32%)
[Padat  (2,500 - 4,999)] ████████████████████ 19,329 (40.12%)
[Macet  (>= 5,000)     ] ████████████         11,350 (23.56%)
```
**Insight:** Distribusi ketiga kelas target cukup berimbang tanpa kelas minoritas ekstrem sehingga metrik *Accuracy* dan *Macro F1-Score* dapat digunakan secara objektif.

#### Visualisasi 2: Pola Kepadatan Berdasarkan Jam (`hour`) dan Akhir Pekan (`is_weekend`)
```
Rata-rata Volume Kendaraan per Jam:
Hari Kerja (Sen-Jum) : Puncak ganda pada pukul 07:00-09:00 (~5,400) & 16:00-18:00 (~5,800)
Akhir Pekan (Sab-Min): Puncak tunggal landai pada pukul 12:00-15:00 (~4,100)
```
**Insight:** Interaksi antara atribut jam (`hour`) dan status akhir pekan (`is_weekend`) merupakan pembeda utama (*key driver*) antara kondisi arus lancar dan macet.

#### Visualisasi 3: Deteksi Pencilan (`Outliers`) dan Korelasi Antarfitur
```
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
```
Total Data Bersih : 48,177 sampel (33 fitur setelah transformasi)
├── Training Set   (60%): 28,905 sampel (melatih model & melakukan fit preprocessor)
├── Validation Set (20%):  9,636 sampel (penyetelan hyperparameter & arsitektur)
└── Test Set       (20%):  9,636 sampel (disimpan rapat & hanya dipakai SEKALI di akhir)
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
  - Waktu tuning yang tercatat pada notebook adalah **106.20 detik**. `RandomizedSearchCV` menggunakan `cv=3` dan `scoring='f1_macro'`; notebook tidak menampilkan nilai `best_score_`, sehingga skor CV terbaik tidak dicantumkan sebagai angka.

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
- **Alasan Pemilihan:** Dataset berupa data tabular terstruktur (fitur numerik meteorologi dan waktu siklikal) sehingga arsitektur *Multilayer Perceptron* (MLP) adalah pilihan paling tepat dibandingkan CNN (khusus citra) maupun RNN (khusus sekuens panjang). Dengan menyusun minimal 2 lapisan tersembunyi (*hidden layers*) dan fungsi aktivasi non-linier **ReLU** ($f(x) = \max(0, x)$), MLP mampu melakukan aproksimasi fungsi kompleks (*Universal Approximation*) untuk memisahkan batas kepadatan jalan yang tidak terpisah secara linier.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**
- **Inductive Bias Arsitektur:** *Fully-connected feedforward network* yang menghubungkan seluruh fitur tabular secara global pada setiap lapisan ($a_j^{(l)} = \sum w_{ji}^{(l)} z_i^{(l-1)} + b_j^{(l)}$) dengan fungsi aktivasi non-linier $\text{ReLU}(z) = \max(0, z)$. Kelas model menyediakan `Dropout(dropout_rate)` sebagai regularisasi yang dapat diatur; nilai dropout aktual mengikuti konfigurasi eksperimen (0.0 pada eksperimen terpilih dan 0.2 pada eksperimen pembanding).
- **Hypothesis Space:** Himpunan seluruh fungsi komposisi non-linier berparameter bobot dan bias $h_W(x) = W^{(3)} \text{ReLU}(W^{(2)} \text{ReLU}(W^{(1)} x + b^{(1)}) + b^{(2)}) + b^{(3)}$ dengan dimensi layer `[33, 64, 32, 3]`.

**Catatan konsistensi notebook:** Bagian deskripsi Markdown awal pada notebook 04 menyebut arsitektur 128 dan 64 neuron dengan nilai dropout yang berbeda. Namun, implementasi `MLPModel` yang dijalankan, model summary, serta fungsi eksperimen menggunakan dimensi `[33, 64, 32, 3]`. Karena hasil eksperimen berasal dari implementasi kode tersebut, laporan ini mengikuti arsitektur yang benar-benar dijalankan, yaitu 33 input, 64 dan 32 neuron pada dua *hidden layers*, serta 3 output.

**Deskripsi Layer & Ringkasan Parameter (`model.summary()`):**
```
1. Input Layer   : torch.tensor shape (33,), dtype=torch.float32
2. Hidden Layer 1: nn.Linear(33, 64) + F.relu + Dropout(dropout_rate) -> (33 * 64) + 64 = 2,176 params
3. Hidden Layer 2: nn.Linear(64, 32) + F.relu + Dropout(dropout_rate) -> (64 * 32) + 32 = 2,080 params
4. Output Layer  : nn.Linear(32, 3)  -> Raw Logits                 -> (32 * 3)  + 3  =    99 params
--------------------------------------------------------------------------------------------------
Total Trainable Parameters: 4,355
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**
- **Input Shape:** Vektor tensor 1D berdimensi `(33,)` bertipe `torch.float32` (10 fitur numerik terstandarisasi + 23 fitur biner *one-hot encoded*), dan label target bertipe `torch.long`.
- **Preprocessing Khusus DL:** Notebook memuat `X_train`, `X_val`, dan `X_test` dari berkas `traffic_splits.npz`, lalu mengonversi fitur menjadi `torch.float32` dan label menjadi `torch.long`. Setiap split dibungkus dalam `TensorDataset` dan `DataLoader`. `shuffle=True` hanya digunakan pada data training. Ukuran *mini-batch* training diatur per eksperimen: 128 pada Eksperimen 1 dan 64 pada Eksperimen 2; validation dan test loader menggunakan batch size 64.

#### 6.3.4 Optimization: Loss, Optimizer & Pengaturan Eksperimen **[O]**

- **Loss Function:** `nn.CrossEntropyLoss()` untuk klasifikasi multikelas. Model menghasilkan *logits* untuk tiga kelas, sedangkan target disimpan sebagai indeks kelas bertipe `torch.long`.
- **Optimizer:** `torch.optim.Adam` dengan *learning rate* yang diuji sebesar `0.01` dan `0.001`.
- **Jumlah Epoch:** Setiap konfigurasi dilatih selama **30 epoch**.
- **Regularisasi:** Eksperimen membandingkan `dropout_rate=0.0` tanpa *weight decay* dan `dropout_rate=0.2` dengan `weight_decay=0.0001`.
- **Reproducibility:** `torch.manual_seed(42)`, `random.seed(42)`, `np.random.seed(42)`, dan generator DataLoader menggunakan seed 42.
- **Pemilihan checkpoint:** Fungsi `train_model()` menyimpan bobot model dengan *validation loss* terendah selama pelatihan, lalu memuat kembali bobot tersebut sebelum model dikembalikan.
- **Perangkat komputasi:** Notebook mencatat penggunaan **CPU** (`device: cpu`).

#### 6.3.5 Implementasi Training **[M + O]**

Arsitektur MLP dibuat sebagai `nn.Module` dengan dua lapisan tersembunyi. Fungsi `train_model()` membangun ulang model dan DataLoader untuk setiap konfigurasi eksperimen, sehingga *learning rate*, *batch size*, *dropout*, dan *weight decay* dapat dibandingkan secara terkontrol.

```python
class MLPModel(nn.Module):
    def __init__(self, dims, dropout_rate=0.2):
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

model = MLPModel(
    dims=[33, 64, 32, 3],
    dropout_rate=0.0
).to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.0
)
```

#### 6.3.6 Hasil Eksperimen Deep Learning **[O → P]**

Dua konfigurasi MLP diuji selama 30 epoch. Ringkasan berikut diambil dari tabel hasil eksperimen pada notebook.

| Parameter / Metrik | Eksperimen 1 | Eksperimen 2 |
|---|---:|---:|
| Learning Rate | `0.01` | `0.001` |
| Batch Size | `128` | `64` |
| Dropout | `0.0` | `0.2` |
| Weight Decay | `0.0` | `0.0001` |
| Epoch | `30` | `30` |
| Minimum Validation Loss | **0.2599** | 0.2614 |
| Validation Accuracy Tertinggi | **90.02%** | 89.78% |
| Validation Macro F1 Tertinggi | **0.8977** | 0.8955 |
| Training Time | **35.11 detik** | 50.88 detik |

**Pemilihan model:** Notebook memilih **Eksperimen 1** karena menghasilkan *minimum validation loss* yang lebih rendah, yaitu `0.2599` dibandingkan `0.2614` pada Eksperimen 2. Dengan demikian, konfigurasi terpilih adalah `learning_rate=0.01`, `batch_size=128`, `dropout_rate=0.0`, dan `weight_decay=0.0`.

**Catatan interpretasi:** Nilai *validation accuracy* dan *validation Macro F1* pada tabel merupakan nilai maksimum yang tercatat sepanjang 30 epoch pada masing-masing eksperimen. Pemilihan checkpoint model dilakukan berdasarkan *validation loss* minimum, bukan berdasarkan nilai maksimum accuracy atau F1 secara terpisah.

Pada epoch ke-30 Eksperimen 1, *training accuracy* tercatat `89.74%` dan *validation accuracy* `89.07%`, sehingga selisihnya `0.67` poin persentase. Nilai ini menunjukkan gap yang relatif kecil pada akhir riwayat pelatihan. Notebook tetap menggunakan bobot dari epoch dengan *validation loss* terendah untuk evaluasi akhir.

---

## 7. PREDICT & EVALUATE **[P]**

### 7.1 Perbandingan Hasil pada Validation Set

Logistic Regression dan Random Forest dievaluasi pada *validation set* dalam notebook masing-masing. MLP juga memiliki hasil validasi dari dua eksperimen. Ringkasan berikut membedakan model Random Forest sebelum dan sesudah tuning.

| Model | Train Accuracy | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|---:|
| Logistic Regression (`C=10.0`) | 75.28% | 75.10% | 0.7393 |
| Random Forest Default | 99.99% | 89.77% | 0.8951 |
| Random Forest Tuned | 95.58% | **90.60%** | **0.9035** |
| MLP Eksperimen 1 | Tidak disajikan sebagai satu checkpoint pada tabel ringkasan | Maks. 90.02% | Maks. 0.8977 |
| MLP Eksperimen 2 | Tidak disajikan sebagai satu checkpoint pada tabel ringkasan | Maks. 89.78% | Maks. 0.8955 |

**Interpretasi:**
1. Logistic Regression menghasilkan akurasi validasi `75.10%` dan Macro F1 `0.7393`. Hasil ini menjadi baseline linier.
2. Random Forest default meningkatkan akurasi validasi menjadi `89.77%`, tetapi memiliki selisih akurasi latih-validasi yang besar (`10.22` poin persentase).
3. Setelah *hyperparameter tuning*, Random Forest mencapai akurasi validasi `90.60%` dan Macro F1 `0.9035`. Generalization gap berkurang menjadi `4.98` poin persentase.
4. MLP Eksperimen 1 mencatat *validation accuracy* tertinggi `90.02%` dan *validation Macro F1* tertinggi `0.8977` di antara dua konfigurasi MLP yang diuji. Eksperimen 1 dipilih berdasarkan *validation loss* minimum.

**Batas perbandingan:** Angka Logistic Regression dan Random Forest pada tabel merupakan hasil *validation set*. Angka MLP pada tabel merupakan ringkasan nilai terbaik sepanjang riwayat validasi 30 epoch. Karena itu, tabel ini digunakan sebagai ringkasan eksperimen validasi, bukan sebagai perbandingan performa akhir pada *test set* yang sepenuhnya setara.

### 7.2 Evaluasi Akhir MLP pada Test Set

Notebook Deep Learning melakukan evaluasi akhir terhadap model MLP terpilih pada **9.636 sampel test set** yang tidak digunakan untuk pembaruan bobot selama training.

| Metrik | Hasil Test |
|---|---:|
| Test Loss | 0.3798 |
| Test Accuracy | **89.47%** |
| Test Macro F1-Score | **0.8919** |
| Jumlah Sampel | 9.636 |

Hasil tersebut menunjukkan bahwa model MLP terpilih mampu mengklasifikasikan tingkat kepadatan lalu lintas dengan akurasi `89.47%` pada test set. Nilai Macro F1 `0.8919` menunjukkan performa rata-rata antar kelas yang relatif seimbang.

### 7.3 Classification Report MLP pada Test Set

Label hasil `LabelEncoder` mengikuti urutan kelas `0 = Lancar`, `1 = Macet`, dan `2 = Padat`.

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Lancar | 0.96 | 0.92 | **0.94** | 3.500 |
| Macet | 0.86 | 0.87 | 0.86 | 2.271 |
| Padat | 0.86 | 0.88 | 0.87 | 3.865 |
| **Macro Average** | **0.89** | **0.89** | **0.89** | **9.636** |
| **Weighted Average** | **0.90** | **0.89** | **0.90** | **9.636** |

**Analisis per kelas:**
- **Lancar** memperoleh F1-score tertinggi (`0.94`), dengan precision `0.96` dan recall `0.92`.
- **Macet** memperoleh F1-score `0.86`, terendah di antara ketiga kelas. Ini menunjukkan bahwa pengenalan kelas Macet masih menjadi bagian yang relatif lebih menantang bagi model.
- **Padat** memperoleh F1-score `0.87`, sedikit lebih tinggi dibanding kelas Macet.
- Perbedaan F1-score antar kelas tidak terlalu besar, tetapi model masih memiliki ruang perbaikan terutama pada kelas Macet dan Padat.

### 7.4 Catatan Keterbatasan Evaluasi

1. Notebook Logistic Regression hanya melaporkan evaluasi pada *validation set*. Tidak terdapat hasil evaluasi *test set* untuk model tersebut pada notebook yang diperiksa.
2. Notebook Random Forest melaporkan hasil model default dan hasil tuning pada *validation set*. Notebook tidak menampilkan evaluasi *test set* maupun nilai `best_score_` dari `RandomizedSearchCV`.
3. Notebook MLP melaporkan evaluasi *test set* untuk model terpilih, sehingga hasil test yang tersedia pada laporan ini hanya berlaku untuk MLP.
4. Perbandingan yang adil untuk ketiga model pada *test set* memerlukan proses evaluasi tambahan untuk Logistic Regression dan Random Forest menggunakan `X_test` dan `y_test` yang sama. Hasil tersebut belum tersedia di ketiga notebook yang diperiksa.

Dengan batasan tersebut, laporan ini tidak menyimpulkan bahwa MLP atau Random Forest merupakan model terbaik secara mutlak berdasarkan perbandingan *test set*. Kesimpulan yang dapat dibuat dari eksperimen saat ini adalah Random Forest Tuned memperoleh hasil validasi tertinggi di antara model yang diuji pada validation set, sedangkan MLP terpilih memperoleh akurasi test `89.47%` dan Macro F1 `0.8919` pada evaluasi test yang tersedia.
