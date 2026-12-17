# Streamlit — Prediksi Status Mahasiswa

Prototype klasifikasi status mahasiswa Jaya Jaya Institut.

## Struktur
```text
streamlit_deployment/
├── app.py
├── requirements.txt
└── artifacts/
    ├── dropout_status_model.joblib
    └── feature_metadata.json
```

## Menjalankan secara lokal
Disarankan menggunakan Python 3.11 atau versi yang kompatibel dengan versi paket pada `requirements.txt`.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Unggah seluruh isi folder ini ke sebuah repository GitHub.
2. Buka https://share.streamlit.io/ dan hubungkan GitHub.
3. Pilih repository dan branch yang berisi aplikasi.
4. Atur Main file path menjadi `app.py`.
5. Deploy dan tunggu proses instalasi dependency selesai.
6. Buka URL aplikasi dan uji satu prediksi dari awal sampai hasil probabilitas tampil.

## Catatan penggunaan
- Isi fitur sesuai informasi yang tersedia sampai akhir semester kedua.
- Hasil prediksi adalah alat bantu screening, bukan keputusan otomatis.
- Kategori `Enrolled` merupakan status pada dataset, bukan kepastian dropout di masa depan.
- Jangan mengganti versi scikit-learn tanpa melatih ulang atau menguji kompatibilitas model.
