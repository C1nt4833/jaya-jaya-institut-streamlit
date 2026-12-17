# Prediksi Status Mahasiswa — Jaya Jaya Institut

Prototype Machine Learning untuk mengklasifikasikan status mahasiswa ke dalam tiga kategori: **Dropout**, **Enrolled**, dan **Graduate**. Aplikasi dibuat menggunakan Streamlit dan menggunakan model Logistic Regression yang telah dilatih pada dataset *Students' Performance*.

## Aplikasi Online

**Streamlit Community Cloud:**  
https://jaya-jaya-institut-app-n2zjb5bv6j72phtsvx4kapp.streamlit.app/

Aplikasi menerima informasi mahasiswa melalui formulir yang dikelompokkan berdasarkan pendaftaran, demografi dan keluarga, kondisi finansial, performa akademik semester pertama dan kedua, serta kondisi ekonomi makro. Setelah formulir dikirim, aplikasi menampilkan kelas hasil prediksi dan probabilitas untuk masing-masing kelas.

## Tujuan dan Batasan Penggunaan

Prototype ini dibuat sebagai alat bantu penyaringan dan eksplorasi pola status mahasiswa. Model menggunakan informasi yang tersedia **sampai akhir semester kedua**. Oleh karena itu, aplikasi tidak ditujukan untuk memprediksi risiko dropout pada saat mahasiswa baru mendaftar.

Kategori `Enrolled` merupakan status mahasiswa pada dataset, bukan kepastian bahwa mahasiswa tersebut akan dropout di masa mendatang. Hasil prediksi dan probabilitas bukan keputusan otomatis, diagnosis, atau kepastian kondisi seorang mahasiswa. Hasilnya perlu diverifikasi oleh pihak kampus dan digunakan sebagai salah satu masukan untuk menentukan tindak lanjut yang sesuai.

## Menjalankan Aplikasi Secara Lokal

### 1. Persiapan

Pastikan Python sudah terpasang. Buka terminal pada direktori `streamlit_deployment`.

### 2. Buat virtual environment

Windows PowerShell:

```powershell
python -m venv venv_jaya_jaya
venv_jaya_jaya\Scripts\Activate.ps1
```

Jika menggunakan Command Prompt (CMD):

```bat
venv_jaya_jaya\Scripts\activate.bat
```

macOS/Linux:

```bash
python3 -m venv venv_jaya_jaya
source venv_jaya_jaya/bin/activate
```

### 3. Instal dependensi

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Jalankan Streamlit

```bash
streamlit run app.py
```

Streamlit akan menampilkan alamat aplikasi lokal di terminal dan biasanya membuka browser secara otomatis.

## Deployment ke Streamlit Community Cloud

Aplikasi telah dipublikasikan melalui Streamlit Community Cloud pada tautan berikut:

https://jaya-jaya-institut-app-n2zjb5bv6j72phtsvx4kapp.streamlit.app/

Untuk memperbarui deployment:
1. Pastikan `app.py`, `requirements.txt`, dan seluruh isi folder `artifacts/` berada di repository GitHub.
2. Commit dan push perubahan ke branch yang terhubung dengan Streamlit Community Cloud.
3. Tunggu proses deployment selesai.
4. Buka URL aplikasi dan uji pengisian formulir serta hasil prediksi.


