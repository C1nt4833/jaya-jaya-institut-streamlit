# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut membutuhkan gambaran yang lebih jelas mengenai status studi mahasiswa dan karakteristik yang berkaitan dengan keberlanjutan studi. Data historis dapat digunakan untuk mengidentifikasi pola akademik, demografi, program studi, dan kondisi finansial yang berbeda antara mahasiswa yang menyelesaikan studi dan mahasiswa yang mengalami dropout.

Proyek ini menggunakan dataset *Students' Performance* dari Dicoding. Analisis deskriptif tetap menampilkan tiga status yang tersedia, yaitu **Dropout**, **Graduate**, dan **Enrolled**. Namun, sesuai definisi target yang diminta pada proses review, model Machine Learning hanya dilatih untuk membedakan dua status akhir: **Dropout** dan **Graduate**. Status **Enrolled** diperlakukan sebagai data yang belum memiliki label akhir dan dipisahkan untuk kebutuhan prediksi pada masa mendatang.

Pemodelan menggunakan fitur yang tersedia sampai akhir semester kedua. Oleh karena itu, model bukan sistem prediksi saat mahasiswa baru mendaftar, melainkan prototype klasifikasi berdasarkan informasi hingga semester kedua.

### Permasalahan Bisnis

1. Bagaimana distribusi status Dropout, Graduate, dan Enrolled pada data historis mahasiswa?
2. Bagaimana perbedaan karakteristik akademik, demografi, program studi, dan finansial antara mahasiswa Dropout dan Graduate?
3. Kelompok mahasiswa mana yang menunjukkan proporsi dropout lebih tinggi jika ditinjau dari usia, gender, program studi, pembayaran biaya kuliah, utang, beasiswa, dan performa akademik?
4. Seberapa baik model Machine Learning mengklasifikasikan status akhir Dropout atau Graduate?
5. Bagaimana data Enrolled yang belum memiliki label akhir dapat dipisahkan dan diproses sebagai kandidat prediksi tanpa mencampurkannya ke data training maupun evaluasi?

### Cakupan Proyek

1. Memahami kualitas dan distribusi data historis yang berisi tiga status mahasiswa.
2. Melakukan EDA untuk membandingkan karakteristik akademik, demografi, finansial, dan program studi. Untuk analisis tingkat dropout biner, denominator hanya menggunakan mahasiswa dengan status akhir Dropout atau Graduate.
3. Memisahkan data menjadi dua kelompok: 3.630 mahasiswa berstatus akhir Dropout/Graduate untuk pemodelan dan 794 mahasiswa Enrolled untuk kandidat prediksi masa mendatang.
4. Membuat target biner dengan pemetaan **1 = Dropout** dan **0 = Graduate**.
5. Membagi data berlabel secara stratified menjadi train, validation, dan test dengan proporsi 60:20:20.
6. Membandingkan Logistic Regression, Random Forest, dan Extra Trees menggunakan Macro F1 pada validation set, dengan Recall Dropout sebagai metrik pendukung.
7. Mengevaluasi model terpilih pada test set, menyimpan pipeline preprocessing dan model, serta menyediakan prototype Streamlit untuk prediksi satu mahasiswa maupun batch CSV.
8. Menyediakan dataset turunan untuk dashboard Looker Studio yang tetap mempertahankan tiga status historis dan menyediakan kolom khusus untuk analisis biner Dropout/Graduate.

### Persiapan

**Sumber data:** dataset *Students' Performance* dari [Dicoding Dataset](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md). File sumber yang digunakan adalah `data.csv` (4.424 baris dan 37 kolom, terdiri dari 36 fitur dan 1 target `Status`) dengan pemisah titik koma (`;`).

Distribusi seluruh data historis:

| Status | Jumlah | Persentase |
|---|---:|---:|
| Graduate | 2.209 | 49,93% |
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| **Total** | **4.424** | **100%** |

Pembagian populasi untuk pemodelan:

| Kelompok | Jumlah | Perlakuan |
|---|---:|---|
| Dropout | 1.421 | Digunakan untuk training, validation, dan test dengan target 1 |
| Graduate | 2.209 | Digunakan untuk training, validation, dan test dengan target 0 |
| Enrolled | 794 | Dikeluarkan dari training/evaluasi dan disimpan sebagai kandidat prediksi tanpa label akhir |
| **Data berlabel untuk model** | **3.630** | **Dropout + Graduate** |

Pemeriksaan data awal menunjukkan tidak ada missing values dan tidak ada baris duplikat. Notebook utama mempertahankan struktur template Dicoding dan berisi 14 sel, termasuk lima sel kode yang menjalankan persiapan, EDA, preprocessing, modeling, evaluasi, dan penyimpanan artefak.

#### Environment yang digunakan

- **Python:** 3.13.5
- NumPy: 2.3.5
- Pandas: 2.2.3
- Matplotlib: 3.10.8
- Seaborn: 0.13.2
- Scikit-learn: 1.8.0
- Joblib: 1.5.3

#### Setup environment

Pastikan Python 3.13.5 tersedia. Jalankan perintah berikut dari direktori proyek.

```bash
# Membuat virtual environment
python -m venv .venv

# Aktivasi pada Windows PowerShell
.venv\Scripts\Activate.ps1

# Aktivasi pada macOS/Linux
source .venv/bin/activate

# Memperbarui pip dan memasang seluruh dependensi proyek
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Menjalankan notebook

Pastikan `data.csv` berada pada direktori yang sama dengan notebook. Jalankan:

```bash
jupyter notebook notebook_jaya_jaya_institut_final.ipynb
```

Jalankan seluruh sel secara berurutan dari atas ke bawah. Notebook akan menghasilkan folder `artifacts/`, `powerbi_students_performance.csv`, `enrolled_future_prediction_pool.csv`, dan `enrolled_prediction_preview.csv`.

## Hasil Pemodelan

Model dilatih hanya menggunakan 3.630 baris dengan status akhir Dropout dan Graduate. Target didefinisikan sebagai:

- `1` = Dropout
- `0` = Graduate

Sebanyak 794 baris Enrolled tidak dimasukkan ke proses fitting, pemilihan model, maupun evaluasi.

Pembagian data berlabel dengan stratified split:

| Subset | Jumlah |
|---|---:|
| Train (60%) | 2.178 |
| Validation (20%) | 726 |
| Test (20%) | 726 |

Logistic Regression dipilih karena memperoleh Macro F1 tertinggi pada validation set. Hasil evaluasi test set:

| Metrik | Nilai |
|---|---:|
| Accuracy | 92,01% |
| Precision Dropout | 86,69% |
| Recall Dropout | 94,01% |
| F1-score Dropout | 90,20% |
| Macro F1 | 91,73% |
| ROC-AUC | 97,57% |

Confusion matrix dengan urutan kelas `[Graduate, Dropout]`:

| Aktual \ Prediksi | Graduate | Dropout |
|---|---:|---:|
| Graduate | 401 | 41 |
| Dropout | 17 | 267 |

Recall Dropout 94,01% berarti 267 dari 284 catatan Dropout pada test set berhasil dikenali. Sebanyak 17 catatan Dropout salah diprediksi sebagai Graduate, sehingga model tetap tidak boleh menjadi dasar keputusan otomatis.

Status Enrolled dipisahkan ke `enrolled_future_prediction_pool.csv` tanpa kolom target `Status`. Notebook juga menghasilkan `enrolled_prediction_preview.csv` sebagai contoh hasil scoring. Hasil scoring Enrolled **tidak memiliki ground truth pada dataset ini dan bukan evaluasi model**.

## Business Dashboard

Dashboard **Student Performance Analytics** menggunakan Google Looker Studio dengan sumber data Google Sheets yang berasal dari `powerbi_students_performance.csv`.

**Tautan dashboard:** [Buka Student Performance Analytics — Looker Studio](https://datastudio.google.com/reporting/27572560-0d7a-4686-833d-b675b2b74e15)

Dashboard digunakan untuk analisis deskriptif dan monitoring. Distribusi status keseluruhan tetap menampilkan Dropout, Graduate, dan Enrolled. Untuk visualisasi tingkat dropout sebagai outcome biner, mahasiswa Enrolled harus dikeluarkan dari denominator melalui filter `Is_Final_Outcome = TRUE` atau penggunaan `Binary_Outcome` yang tidak kosong.

Dataset dashboard menyertakan kolom antara lain `Course_name`, `Gender_label`, `Age_group`, `Debtor_label`, `Tuition_fees_up_to_date_label`, `Scholarship_holder_label`, `Curricular_units_1st_sem_grade`, `Curricular_units_2nd_sem_grade`, `Binary_Outcome`, `Dropout_flag`, dan `Is_Final_Outcome`. Dengan kolom tersebut, dashboard dapat diperluas untuk *multivariate analysis*:

1. Distribusi status mahasiswa dan KPI keseluruhan.
2. Dropout rate berdasarkan program studi, disertai jumlah mahasiswa dan jumlah Dropout.
3. Dropout rate berdasarkan kelompok usia dan gender.
4. Dropout rate berdasarkan status utang, ketepatan pembayaran biaya kuliah, dan kepemilikan beasiswa.
5. Perbandingan nilai dan jumlah mata kuliah yang disetujui pada semester pertama dan kedua berdasarkan status akhir.

**Catatan pembaruan dashboard:** setelah mengganti sumber data Google Sheets dengan CSV hasil notebook revisi, tambahkan visualisasi multivariat tersebut di Looker Studio sebelum penilaian ulang. Gunakan `Looker_Studio_Multivariate_Guide.md` sebagai panduan pembuatan calculated field, filter, dan grafik. Setiap persentase dropout biner harus menggunakan denominator Dropout + Graduate, bukan memasukkan Enrolled sebagai non-Dropout.

Pastikan pengaturan berbagi Looker Studio mengizinkan reviewer membuka laporan. Uji tautan menggunakan jendela privat/incognito sebelum submission.

## Menjalankan Sistem Machine Learning

Prototype Machine Learning menggunakan Streamlit dan model Logistic Regression untuk mengklasifikasikan dua status akhir:

- `1 = Dropout`
- `0 = Graduate`

Status Enrolled bukan kelas keluaran model. Data Enrolled yang belum memiliki label akhir disediakan terpisah dan dapat diunggah melalui fitur prediksi batch.

**Aplikasi online:** [Streamlit Community Cloud — Jaya Jaya Institut](https://jaya-jaya-institut-app-n2zjb5bv6j72phtsvx4kapp.streamlit.app/)

Aplikasi menyediakan dua mode:

1. **Prediksi satu mahasiswa:** pengguna memasukkan 36 fitur yang tersedia sampai akhir semester kedua.
2. **Prediksi batch CSV:** pengguna mengunggah file yang memiliki kolom fitur yang sama. File `enrolled_future_prediction_pool.csv` dapat digunakan sebagai contoh kandidat Enrolled.

Hasil prediksi menampilkan kelas Graduate/Dropout dan probabilitas masing-masing kelas. Prediksi pada data Enrolled bersifat eksploratif karena status akhirnya belum tersedia untuk memeriksa benar atau salahnya prediksi.

#### Menjalankan aplikasi secara lokal

Pastikan susunan file `app.py`, `requirements.txt`, `artifacts/`, dan `enrolled_future_prediction_pool.csv` tetap berada dalam satu direktori proyek.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Model tersimpan pada `artifacts/dropout_status_model.joblib`, sedangkan `artifacts/feature_metadata.json` menyimpan daftar fitur, kategori, rentang numerik, versi library, dan pemetaan target.

## Conclusion

Dataset historis berisi 4.424 mahasiswa. Untuk analisis deskriptif, ketiga status tetap digunakan: 2.209 Graduate (49,93%), 1.421 Dropout (32,12%), dan 794 Enrolled (17,95%). Untuk pemodelan sesuai arahan reviewer, hanya 3.630 mahasiswa yang memiliki status akhir Dropout atau Graduate digunakan. Target biner ditetapkan sebagai 1 = Dropout dan 0 = Graduate. Sebanyak 794 mahasiswa Enrolled dikeluarkan dari training serta evaluasi dan disimpan sebagai kandidat prediksi masa mendatang tanpa label akhir.

Pada test set, Logistic Regression mencapai Accuracy 92,01%, Recall Dropout 94,01%, F1-score Dropout 90,20%, Macro F1 91,73%, dan ROC-AUC 97,57%. Walaupun performanya baik pada pembagian data ini, terdapat 17 catatan Dropout yang masih diprediksi sebagai Graduate. Model perlu diuji lagi menggunakan data institusi yang lebih baru dan representatif sebelum digunakan secara operasional.

EDA menunjukkan perbedaan pola Dropout/Graduate menurut performa akademik, usia, gender, program studi, pembayaran biaya kuliah, utang, dan beasiswa. Perbedaan ini merupakan asosiasi deskriptif, bukan bukti hubungan sebab-akibat. Dashboard Looker Studio dipakai untuk membantu eksplorasi faktor-faktor tersebut, sedangkan Streamlit menyediakan prototype prediksi biner dan scoring kandidat Enrolled.

### Rekomendasi Action Items

1. Gunakan prediksi Dropout sebagai sinyal pemeriksaan lanjutan. Verifikasi kondisi mahasiswa melalui dosen wali atau unit pendampingan sebelum memberikan intervensi.
2. Prioritaskan pemantauan akademik bagi mahasiswa dengan nilai dan jumlah mata kuliah yang disetujui rendah, terutama setelah semester kedua.
3. Koordinasikan pendampingan finansial bagi mahasiswa yang memiliki tunggakan atau mengalami keterlambatan pembayaran biaya kuliah.
4. Gunakan dashboard untuk membandingkan kelompok usia, gender, program studi, utang, UKT, dan beasiswa. Selalu sertakan jumlah sampel pada setiap kelompok.
5. Jangan memperlakukan hasil prediksi untuk Enrolled sebagai hasil yang sudah tervalidasi. Evaluasi hasilnya hanya setelah status akhir mereka tersedia.
6. Evaluasi performa model secara berkala, terutama Recall Dropout, dan lakukan validasi eksternal dengan data internal institusi sebelum implementasi operasional.
7. Terapkan perlindungan data mahasiswa, batasi akses hasil prediksi, dan pastikan keputusan pendampingan tetap melibatkan peninjauan manusia.
