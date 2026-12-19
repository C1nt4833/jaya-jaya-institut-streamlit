from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import sklearn

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "dropout_status_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "feature_metadata.json"
ENROLLED_SAMPLE_PATH = BASE_DIR / "enrolled_future_prediction_pool.csv"

st.set_page_config(
    page_title="Prediksi Dropout Mahasiswa | Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)
st.title("🎓 Prediksi Potensi Dropout Mahasiswa")
st.caption("Jaya Jaya Institut · Prototype Machine Learning")
st.info(
    "Model dilatih hanya menggunakan mahasiswa dengan status akhir Graduate (0) dan Dropout (1). "
    "Data Enrolled tidak digunakan dalam training atau evaluasi karena belum memiliki label akhir. "
    "Prediksi adalah sinyal awal untuk verifikasi, bukan keputusan otomatis."
)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Model atau metadata tidak ditemukan. Pastikan folder artifacts/ disertakan.")
    st.stop()

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

@st.cache_data
def load_metadata(path: str):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

model = load_model(str(MODEL_PATH))
meta = load_metadata(str(METADATA_PATH))
if sklearn.__version__ != meta.get("sklearn_version"):
    st.warning(
        f"Versi scikit-learn aplikasi ({sklearn.__version__}) berbeda dengan versi training "
        f"({meta.get('sklearn_version')}). Gunakan requirements.txt agar konsisten."
    )

FEATURES = meta["feature_columns"]
CAT_COLS = set(meta["categorical_columns"])
CAT_OPTIONS = meta["categorical_options"]
NUM_META = meta["numeric_metadata"]
CLASS_NAMES = {int(k): v for k, v in meta["class_names"].items()}

FIELD_LABELS = {
    "Marital_status": "Status perkawinan (kode sumber)",
    "Application_mode": "Jalur pendaftaran (kode sumber)",
    "Application_order": "Urutan pilihan program",
    "Course": "Program studi (kode sumber)",
    "Daytime_evening_attendance": "Jadwal perkuliahan (0=Evening, 1=Daytime)",
    "Previous_qualification": "Kualifikasi pendidikan sebelumnya (kode sumber)",
    "Previous_qualification_grade": "Nilai kualifikasi sebelumnya",
    "Nacionality": "Kewarganegaraan (kode sumber)",
    "Mothers_qualification": "Kualifikasi pendidikan ibu (kode sumber)",
    "Fathers_qualification": "Kualifikasi pendidikan ayah (kode sumber)",
    "Mothers_occupation": "Pekerjaan ibu (kode sumber)",
    "Fathers_occupation": "Pekerjaan ayah (kode sumber)",
    "Admission_grade": "Nilai penerimaan",
    "Displaced": "Status displaced (0=No, 1=Yes)",
    "Educational_special_needs": "Kebutuhan pendidikan khusus (0=No, 1=Yes)",
    "Debtor": "Memiliki utang (0=No, 1=Yes)",
    "Tuition_fees_up_to_date": "Pembayaran biaya kuliah tepat waktu (0=No, 1=Yes)",
    "Gender": "Jenis kelamin (0=Female, 1=Male)",
    "Scholarship_holder": "Penerima beasiswa (0=No, 1=Yes)",
    "Age_at_enrollment": "Usia saat mendaftar",
    "International": "Mahasiswa internasional (0=No, 1=Yes)",
    "Curricular_units_1st_sem_credited": "Unit kurikulum diakui — semester 1",
    "Curricular_units_1st_sem_enrolled": "Unit kurikulum diambil — semester 1",
    "Curricular_units_1st_sem_evaluations": "Jumlah evaluasi — semester 1",
    "Curricular_units_1st_sem_approved": "Unit kurikulum disetujui — semester 1",
    "Curricular_units_1st_sem_grade": "Nilai rata-rata — semester 1",
    "Curricular_units_1st_sem_without_evaluations": "Unit tanpa evaluasi — semester 1",
    "Curricular_units_2nd_sem_credited": "Unit kurikulum diakui — semester 2",
    "Curricular_units_2nd_sem_enrolled": "Unit kurikulum diambil — semester 2",
    "Curricular_units_2nd_sem_evaluations": "Jumlah evaluasi — semester 2",
    "Curricular_units_2nd_sem_approved": "Unit kurikulum disetujui — semester 2",
    "Curricular_units_2nd_sem_grade": "Nilai rata-rata — semester 2",
    "Curricular_units_2nd_sem_without_evaluations": "Unit tanpa evaluasi — semester 2",
    "Unemployment_rate": "Tingkat pengangguran (%)",
    "Inflation_rate": "Tingkat inflasi (%)",
    "GDP": "Indikator GDP (skala sumber)",
}

GROUPS = {
    "Pendaftaran": ["Marital_status", "Application_mode", "Application_order", "Course", "Daytime_evening_attendance", "Previous_qualification", "Previous_qualification_grade", "Admission_grade"],
    "Demografi dan Keluarga": ["Nacionality", "Mothers_qualification", "Fathers_qualification", "Mothers_occupation", "Fathers_occupation", "Gender", "Age_at_enrollment", "International", "Displaced", "Educational_special_needs"],
    "Kondisi Finansial": ["Debtor", "Tuition_fees_up_to_date", "Scholarship_holder"],
    "Akademik Semester 1": ["Curricular_units_1st_sem_credited", "Curricular_units_1st_sem_enrolled", "Curricular_units_1st_sem_evaluations", "Curricular_units_1st_sem_approved", "Curricular_units_1st_sem_grade", "Curricular_units_1st_sem_without_evaluations"],
    "Akademik Semester 2": ["Curricular_units_2nd_sem_credited", "Curricular_units_2nd_sem_enrolled", "Curricular_units_2nd_sem_evaluations", "Curricular_units_2nd_sem_approved", "Curricular_units_2nd_sem_grade", "Curricular_units_2nd_sem_without_evaluations"],
    "Ekonomi Makro": ["Unemployment_rate", "Inflation_rate", "GDP"],
}

st.markdown("### Pilih cara menggunakan prototype")
mode = st.radio(
    "Mode prediksi",
    ["Prediksi satu mahasiswa", "Prediksi banyak mahasiswa (CSV)"],
    horizontal=True,
)


def prediction_result(input_df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURES if col not in input_df.columns]
    if missing:
        raise ValueError("Kolom fitur belum lengkap: " + ", ".join(missing))
    scored = input_df[FEATURES].copy()
    numeric_prediction = model.predict(scored).astype(int)
    probabilities = model.predict_proba(scored)
    class_to_index = {int(label): idx for idx, label in enumerate(model.named_steps["model"].classes_)}
    result = pd.DataFrame(index=input_df.index)
    if "Record_ID" in input_df.columns:
        result["Record_ID"] = input_df["Record_ID"].astype(str).values
    else:
        result["Record_ID"] = [f"ROW_{i+1:05d}" for i in range(len(input_df))]
    result["Predicted_Status"] = [CLASS_NAMES[int(value)] for value in numeric_prediction]
    result["Probability_Graduate"] = probabilities[:, class_to_index[0]]
    result["Probability_Dropout"] = probabilities[:, class_to_index[1]]
    result["Probability_Dropout_Percent"] = (result["Probability_Dropout"] * 100).round(2)
    return result.reset_index(drop=True)

if mode == "Prediksi satu mahasiswa":
    st.markdown("Isi informasi mahasiswa. Prediksi menggunakan fitur yang tersedia sampai akhir semester kedua.")
    values = {}
    with st.form("binary_prediction_form"):
        tabs = st.tabs(list(GROUPS.keys()))
        for tab, (group_name, columns) in zip(tabs, GROUPS.items()):
            with tab:
                visible = [col for col in columns if col in FEATURES]
                ui_cols = st.columns(2)
                for i, col in enumerate(visible):
                    with ui_cols[i % 2]:
                        label = FIELD_LABELS.get(col, col.replace("_", " ").title())
                        if col in CAT_COLS:
                            options = CAT_OPTIONS[col]
                            values[col] = st.selectbox(label, options=options, key=f"single_{col}")
                        else:
                            meta_num = NUM_META[col]
                            low, high = float(meta_num["min"]), float(meta_num["max"])
                            default = float(meta_num["median"])
                            if meta_num["is_integer"]:
                                values[col] = st.number_input(
                                    label, min_value=int(low), max_value=int(high),
                                    value=int(round(default)), step=1, key=f"single_{col}"
                                )
                            else:
                                values[col] = st.number_input(
                                    label, min_value=low, max_value=high,
                                    value=min(max(default, low), high), step=0.1,
                                    format="%.3f", key=f"single_{col}"
                                )
        submitted = st.form_submit_button("Prediksi Status", type="primary", use_container_width=True)

    if submitted:
        try:
            result = prediction_result(pd.DataFrame([values]))
            prediction = result.loc[0, "Predicted_Status"]
            p_dropout = result.loc[0, "Probability_Dropout_Percent"]
            st.divider()
            st.subheader("Hasil Prediksi")
            c1, c2 = st.columns(2)
            c1.metric("Status prediksi", prediction)
            c2.metric("Probabilitas Dropout", f"{p_dropout:.2f}%")
            if prediction == "Dropout":
                st.warning("Pola input lebih dekat dengan mahasiswa berstatus Dropout pada data latih. Lakukan verifikasi dan pertimbangkan pendampingan; jangan mengambil keputusan otomatis.")
            else:
                st.success("Pola input lebih dekat dengan mahasiswa berstatus Graduate pada data latih. Hasil ini bukan jaminan kelulusan.")
            st.caption("Model hanya memiliki dua kelas keluaran: 0 = Graduate dan 1 = Dropout. Enrolled bukan kelas prediksi.")
        except Exception as exc:
            st.error(f"Prediksi gagal: {exc}")

else:
    st.markdown("Unggah CSV yang berisi 36 kolom fitur. File `enrolled_future_prediction_pool.csv` dapat digunakan sebagai contoh data kandidat Enrolled.")
    if ENROLLED_SAMPLE_PATH.exists():
        st.download_button(
            "Unduh contoh data kandidat Enrolled",
            data=ENROLLED_SAMPLE_PATH.read_bytes(),
            file_name="enrolled_future_prediction_pool.csv",
            mime="text/csv",
        )
    uploaded = st.file_uploader("Unggah file CSV kandidat mahasiswa", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            result = prediction_result(batch)
            st.success(f"Berhasil menghasilkan prediksi untuk {len(result):,} baris.")
            summary = result["Predicted_Status"].value_counts().rename_axis("Predicted_Status").reset_index(name="Jumlah")
            st.dataframe(summary, hide_index=True, use_container_width=True)
            st.dataframe(result.head(50), hide_index=True, use_container_width=True)
            st.download_button(
                "Unduh hasil prediksi CSV",
                data=result.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_prediksi_status_mahasiswa.csv",
                mime="text/csv",
                type="primary",
            )
            st.caption("Prediksi terhadap data Enrolled tidak dapat dievaluasi pada dataset ini karena label akhir Graduate/Dropout belum tersedia.")
        except Exception as exc:
            st.error(f"File tidak dapat diproses: {exc}")

with st.expander("Informasi model dan batasan penggunaan"):
    st.write(f"**Model terpilih:** {meta['best_model_name']}")
    st.write(f"**Versi scikit-learn saat training:** {meta['sklearn_version']}")
    st.write(f"**Data training:** {meta['training_rows']:,} mahasiswa Dropout/Graduate")
    st.write(f"**Data Enrolled dikeluarkan dari training:** {meta['enrolled_rows_excluded_from_training']:,} mahasiswa")
    st.write("**Target:** 1 = Dropout; 0 = Graduate")
    st.write("**Waktu prediksi:** setelah informasi semester kedua tersedia")
    st.write("Prediksi merupakan alat bantu penyaringan awal. Hasil perlu diverifikasi oleh pihak akademik dan tidak boleh digunakan sebagai keputusan otomatis.")
