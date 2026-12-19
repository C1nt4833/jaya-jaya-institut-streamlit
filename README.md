<img width="978" height="203" alt="image" src="https://github.com/user-attachments/assets/b18b3e48-c6a1-4d67-88b6-58ffb6c176fd" /># Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Jaya Jaya Institut — Analisis dan Prediksi Status Mahasiswa

Proyek ini menggunakan data historis mahasiswa Jaya Jaya Institut untuk memahami pola status studi serta membangun prototype Machine Learning yang membantu mengidentifikasi mahasiswa dengan karakteristik yang menyerupai kelompok Dropout.

Analisis deskriptif mempertahankan tiga status pada dataset, yaitu **Dropout**, **Graduate**, dan **Enrolled**. Namun, model Machine Learning hanya dilatih untuk membedakan dua status akhir: **Dropout** dan **Graduate**. Data **Enrolled** dipisahkan karena status akhirnya belum diketahui dan tidak digunakan dalam training maupun evaluasi.

Model menggunakan informasi yang tersedia hingga akhir semester kedua. Dengan demikian, prototype ini bukan alat prediksi risiko dropout pada saat mahasiswa baru mendaftar.

## 1. Business Understanding

### Permasalahan

1. Bagaimana distribusi status Dropout, Graduate, dan Enrolled pada data historis?
2. Bagaimana perbedaan karakteristik akademik, demografi, program studi, dan finansial antara mahasiswa Dropout dan Graduate?
3. Bagaimana proporsi dropout bervariasi menurut usia, gender, program studi, pembayaran biaya kuliah, utang, beasiswa, dan performa akademik?
4. Seberapa baik model Machine Learning mengklasifikasikan status akhir Dropout atau Graduate?
5. Bagaimana data Enrolled dapat dipisahkan sebagai kandidat prediksi tanpa mencampurkannya ke data training dan evaluasi?

### Cakupan

- Melakukan pemeriksaan kualitas data dan Exploratory Data Analysis (EDA).
- Membandingkan karakteristik akademik, demografi, program studi, dan finansial.
- Melatih model hanya menggunakan data berstatus akhir Dropout atau Graduate.
- Menggunakan target biner: **1 = Dropout** dan **0 = Graduate**.
- Memisahkan data berlabel menjadi train, validation, dan test secara stratified dengan proporsi 60:20:20.
- Membandingkan Logistic Regression, Random Forest, dan Extra Trees menggunakan Macro F1 pada validation set, dengan Recall Dropout sebagai metrik pendukung.
- Mengevaluasi model terpilih pada test set.
- Menyediakan dashboard Looker Studio dan prototype prediksi berbasis Streamlit.

## 2. Dataset dan Persiapan Data

Sumber data: dataset *Students' Performance* dari [Dicoding Dataset](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md).

File sumber yang digunakan adalah `data.csv`, dengan 4.424 baris dan 37 kolom (36 fitur dan satu target `Status`). File menggunakan pemisah titik koma (`;`).

### Distribusi status historis

| Status | Jumlah | Persentase |
|---|---:|---:|
| Graduate | 2.209 | 49,93% |
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| **Total** | **4.424** | **100%** |

### Pembagian data untuk pemodelan

| Kelompok | Jumlah | Perlakuan |
|---|---:|---|
| Dropout | 1.421 | Digunakan dengan target 1 |
| Graduate | 2.209 | Digunakan dengan target 0 |
| Enrolled | 794 | Dikeluarkan dari training dan evaluasi; disimpan sebagai kandidat prediksi |
| **Data berlabel** | **3.630** | **Dropout + Graduate** |

Pemeriksaan awal pada dataset menunjukkan tidak ada missing values dan tidak ada baris duplikat. Data Enrolled dipisahkan tanpa menjadikannya kelas target model.

## 3. Environment dan Instalasi

Environment yang digunakan saat pengembangan:

- Python 3.13.5
- NumPy 2.3.5
- Pandas 2.2.3
- Matplotlib 3.10.8
- Seaborn 0.13.2
- Scikit-learn 1.8.0
- Joblib 1.5.3
- Streamlit versi `>=1.40,<2.0`

### Persiapan environment

Pastikan Python 3.13.5 tersedia. Jalankan perintah berikut dari direktori proyek.

**Windows PowerShell:**

```powershell
python -m venv venv_jaya_jaya
venv_jaya_jaya\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS/Linux:**

```bash
python3 -m venv venv_jaya_jaya
source venv_jaya_jaya/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Menjalankan Notebook

Letakkan `data.csv` pada direktori yang sesuai dengan path yang digunakan notebook. Kemudian jalankan:

```bash
jupyter notebook notebook_jaya_jaya_institut_final.ipynb
```

Jalankan seluruh sel notebook secara berurutan. Notebook melakukan persiapan data, EDA, preprocessing, pemodelan, evaluasi, dan penyimpanan artefak. Output yang dihasilkan mencakup folder `artifacts/`, `powerbi_students_performance.csv`, `enrolled_future_prediction_pool.csv`, dan `enrolled_prediction_preview.csv`.

## 5. Hasil Pemodelan

Model dilatih menggunakan 3.630 baris dengan status akhir Dropout dan Graduate. Target didefinisikan sebagai:

- `1` = Dropout
- `0` = Graduate

Sebanyak 794 baris Enrolled tidak digunakan dalam fitting, pemilihan model, maupun evaluasi.

### Pembagian data

| Subset | Jumlah |
|---|---:|
| Train (60%) | 2.178 |
| Validation (20%) | 726 |
| Test (20%) | 726 |

Logistic Regression dipilih karena memperoleh Macro F1 tertinggi pada validation set. Hasil evaluasi pada test set:

| Metrik | Nilai |
|---|---:|
| Accuracy | 92,01% |
| Precision Dropout | 86,69% |
| Recall Dropout | 94,01% |
| F1-score Dropout | 90,20% |
| Macro F1 | 91,73% |
| ROC-AUC | 97,57% |

Confusion matrix dengan urutan kelas `[Graduate, Dropout]`:

| Aktual / Prediksi | Graduate | Dropout |
|---|---:|---:|
| Graduate | 401 | 41 |
| Dropout | 17 | 267 |

Recall Dropout sebesar 94,01% berarti 267 dari 284 data Dropout pada test set berhasil dikenali. Sebanyak 17 data Dropout salah diprediksi sebagai Graduate. Karena itu, hasil model tidak boleh dijadikan dasar keputusan otomatis.

Data Enrolled disimpan pada `enrolled_future_prediction_pool.csv` tanpa label akhir. Notebook juga menghasilkan `enrolled_prediction_preview.csv` sebagai contoh hasil scoring. Hasil scoring Enrolled belum dapat dievaluasi karena ground truth status akhirnya belum tersedia.

## 6. Business Dashboard

Dashboard **Student Performance Analytics** dibuat menggunakan Google Looker Studio dengan sumber data dari `powerbi_students_performance.csv`.

**Tautan dashboard:** [Buka Student Performance Analytics — Looker Studio](https://datastudio.google.com/reporting/27572560-0d7a-4686-833d-b675b2b74e15)

Dashboard menampilkan distribusi status mahasiswa serta analisis dropout berdasarkan program studi, kelompok usia, gender, pembayaran biaya kuliah, utang, beasiswa, dan performa akademik semester pertama serta kedua.

Distribusi status keseluruhan mencakup ketiga status historis. Namun, perhitungan dropout rate biner hanya menggunakan mahasiswa dengan status akhir Dropout dan Graduate. Berdasarkan 3.630 mahasiswa dengan status akhir, dropout rate adalah **39,15%** (1.421 dari 3.630 mahasiswa).

Temuan dashboard merupakan pola atau asosiasi deskriptif, bukan bukti hubungan sebab-akibat. Pastikan akses berbagi dashboard mengizinkan reviewer membukanya.

## 7. Menjalankan Prototype Streamlit

Prototype menggunakan model Logistic Regression untuk mengklasifikasikan dua status akhir:

- `1 = Dropout`
- `0 = Graduate`

Enrolled bukan kelas keluaran model. Data Enrolled yang belum memiliki status akhir dapat digunakan sebagai kandidat untuk proses scoring, tetapi hasilnya belum dapat diverifikasi sampai status akhirnya diketahui.

**Aplikasi online:** [Jaya Jaya Institut — Streamlit Community Cloud](https://jaya-jaya-institut-app-y5wpfy4ygksrcnbra6z6g5.streamlit.app/)

Aplikasi menyediakan dua mode:

1. **Prediksi satu mahasiswa:** pengguna mengisi fitur mahasiswa melalui formulir.
2. **Prediksi batch CSV:** pengguna mengunggah file CSV dengan kolom fitur yang diperlukan. `enrolled_future_prediction_pool.csv` dapat digunakan sebagai contoh data kandidat Enrolled.

Hasil prediksi menampilkan kelas Graduate atau Dropout beserta probabilitas masing-masing kelas. Hasil ini merupakan alat bantu analisis, bukan keputusan otomatis.

### Menjalankan secara lokal

Pastikan struktur file berikut tersedia:

```text
project/
├── app.py
├── requirements.txt
├── enrolled_future_prediction_pool.csv
└── artifacts/
    ├── dropout_status_model.joblib
    └── feature_metadata.json
```

Setelah environment aktif dan dependensi terpasang, jalankan:

```bash
streamlit run app.py
```

Streamlit akan menampilkan alamat aplikasi lokal pada terminal.

## 8. Deployment ke Streamlit Community Cloud

Aplikasi dipublikasikan melalui Streamlit Community Cloud. Untuk memperbarui deployment:

1. Pastikan `app.py`, `requirements.txt`, file yang dibutuhkan aplikasi, dan folder `artifacts/` tersedia di repository GitHub.
2. Commit dan push perubahan ke branch yang terhubung dengan aplikasi Streamlit Community Cloud.
3. Tunggu proses deployment selesai.
4. Buka URL aplikasi dan uji prediksi satu mahasiswa serta prediksi batch CSV.

## 9. Kesimpulan dan Rekomendasi

Dataset historis berisi 4.424 mahasiswa: 2.209 Graduate (49,93%), 1.421 Dropout (32,12%), dan 794 Enrolled (17,95%). Untuk pemodelan, hanya 3.630 mahasiswa dengan status akhir Dropout atau Graduate yang digunakan. Model Logistic Regression memperoleh Accuracy 92,01%, Recall Dropout 94,01%, Macro F1 91,73%, dan ROC-AUC 97,57% pada test set.

EDA dan dashboard memperlihatkan variasi pola dropout menurut performa akademik, usia, gender, program studi, pembayaran biaya kuliah, utang, dan beasiswa. Temuan tersebut bersifat deskriptif dan tidak membuktikan sebab-akibat. Prototype Streamlit menyediakan prediksi biner untuk membantu analisis lebih lanjut, sementara data Enrolled dipisahkan sebagai kandidat scoring yang belum memiliki label akhir.

### Rekomendasi tindak lanjut

1. Gunakan prediksi Dropout sebagai sinyal untuk pemeriksaan lebih lanjut oleh dosen wali atau unit pendampingan, bukan sebagai keputusan otomatis.
2. Prioritaskan pemantauan akademik bagi mahasiswa dengan nilai dan jumlah mata kuliah yang disetujui rendah.
3. Koordinasikan pendampingan finansial bagi mahasiswa yang memiliki tunggakan atau mengalami keterlambatan pembayaran.
4. Gunakan dashboard untuk membandingkan kelompok usia, gender, program studi, utang, pembayaran biaya kuliah, dan beasiswa. Sertakan jumlah sampel pada setiap kelompok.
5. Evaluasi hasil scoring Enrolled setelah status akhir mahasiswa tersedia.
6. Evaluasi performa model secara berkala, terutama Recall Dropout, dan lakukan validasi dengan data institusi yang lebih baru sebelum implementasi operasional.
7. Lindungi data mahasiswa, batasi akses hasil prediksi, dan pastikan keputusan pendampingan tetap melibatkan peninjauan manusia.
