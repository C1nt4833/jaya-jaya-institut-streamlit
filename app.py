from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import sklearn

st.set_page_config(page_title="Prediksi Status Mahasiswa | Jaya Jaya Institut", page_icon="🎓", layout="wide")
st.title("🎓 Prediksi Status Mahasiswa")
st.caption("Prototype klasifikasi status mahasiswa — Jaya Jaya Institut")
st.info(
    "Isi informasi yang tersedia sampai akhir semester kedua. "
    "Hasil model merupakan sinyal untuk verifikasi dan pendampingan, bukan keputusan otomatis."
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "artifacts" / "dropout_status_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "feature_metadata.json"
if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Model atau metadata tidak ditemukan. Sertakan folder artifacts hasil notebook di repository deployment.")
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

@st.cache_data
def load_metadata(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

model = load_model(MODEL_PATH)
meta = load_metadata(METADATA_PATH)
if sklearn.__version__ != meta.get("sklearn_version"):
    st.warning(
        f"Versi scikit-learn aplikasi ({sklearn.__version__}) berbeda dari versi training "
        f"({meta.get('sklearn_version')}). Samakan versi pada requirements.txt untuk menghindari masalah kompatibilitas."
    )

COURSE_LABELS = {int(k): v for k, v in meta.get("course_labels", {}).items()}
MARITAL_LABELS = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}
APPLICATION_MODE_LABELS = {
    1: "1st phase - general contingent", 2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores Island)", 7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira Island)", 17: "2nd phase - general contingent",
    18: "3rd phase - general contingent", 26: "Ordinance No. 533-A/99, item b2 (Different Plan)",
    27: "Ordinance No. 533-A/99, item b3 (Other Institution)", 39: "Over 23 years old",
    42: "Transfer", 43: "Change of course", 44: "Technological specialization diploma holders",
    51: "Change of institution/course", 53: "Short cycle diploma holders",
    57: "Change of institution/course (International)"
}
PREVIOUS_QUALIFICATION_LABELS = {
    1: "Secondary education", 2: "Higher education - bachelor's degree",
    3: "Higher education - degree", 4: "Higher education - master's",
    5: "Higher education - doctorate", 6: "Frequency of higher education",
    9: "12th year - not completed", 10: "11th year - not completed",
    12: "Other - 11th year", 14: "10th year", 15: "10th year - not completed",
    19: "Basic education 3rd cycle", 38: "Basic education 2nd cycle",
    39: "Technological specialization course", 40: "Higher education - degree (1st cycle)",
    42: "Professional higher technical course", 43: "Higher education - master (2nd cycle)"
}
NATIONALITY_LABELS = {
    1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian", 13: "Dutch", 14: "English",
    17: "Lithuanian", 21: "Angolan", 22: "Cape Verdean", 24: "Guinean", 25: "Mozambican",
    26: "Santomean", 32: "Turkish", 41: "Brazilian", 62: "Romanian", 100: "Moldova",
    101: "Mexican", 103: "Ukrainian", 105: "Russian", 108: "Cuban", 109: "Colombian"
}
BINARY_LABELS = {
    "Daytime_evening_attendance": {0: "Evening", 1: "Daytime"},
    "Displaced": {0: "No", 1: "Yes"},
    "Educational_special_needs": {0: "No", 1: "Yes"},
    "Debtor": {0: "No debt", 1: "Has debt"},
    "Tuition_fees_up_to_date": {0: "Not up to date", 1: "Up to date"},
    "Gender": {0: "Female", 1: "Male"},
    "Scholarship_holder": {0: "Not scholarship holder", 1: "Scholarship holder"},
    "International": {0: "Domestic", 1: "International"}
}
CATEGORY_LABELS = {
    "Marital_status": MARITAL_LABELS,
    "Application_mode": APPLICATION_MODE_LABELS,
    "Course": COURSE_LABELS,
    "Previous_qualification": PREVIOUS_QUALIFICATION_LABELS,
    "Nacionality": NATIONALITY_LABELS,
    **BINARY_LABELS
}
FIELD_LABELS = {
    "Marital_status": "Status perkawinan",
    "Application_mode": "Jalur pendaftaran",
    "Application_order": "Urutan pilihan (0 = pertama; 9 = terakhir)",
    "Course": "Program studi",
    "Daytime_evening_attendance": "Jadwal kuliah",
    "Previous_qualification": "Pendidikan sebelumnya",
    "Previous_qualification_grade": "Nilai pendidikan sebelumnya (0–200)",
    "Nacionality": "Kewarganegaraan",
    "Mothers_qualification": "Kode pendidikan ibu",
    "Fathers_qualification": "Kode pendidikan ayah",
    "Mothers_occupation": "Kode pekerjaan ibu",
    "Fathers_occupation": "Kode pekerjaan ayah",
    "Admission_grade": "Nilai penerimaan (0–200)",
    "Displaced": "Indikator displaced",
    "Educational_special_needs": "Kebutuhan pendidikan khusus",
    "Debtor": "Status tunggakan",
    "Tuition_fees_up_to_date": "Pembayaran biaya kuliah tepat waktu",
    "Gender": "Jenis kelamin",
    "Scholarship_holder": "Status beasiswa",
    "Age_at_enrollment": "Usia saat mendaftar",
    "International": "Mahasiswa internasional",
    "Curricular_units_1st_sem_credited": "Unit kurikulum diakui — semester 1",
    "Curricular_units_1st_sem_enrolled": "Unit kurikulum diambil — semester 1",
    "Curricular_units_1st_sem_evaluations": "Jumlah evaluasi — semester 1",
    "Curricular_units_1st_sem_approved": "Unit kurikulum lulus — semester 1",
    "Curricular_units_1st_sem_grade": "Nilai rata-rata — semester 1 (0–20)",
    "Curricular_units_1st_sem_without_evaluations": "Unit tanpa evaluasi — semester 1",
    "Curricular_units_2nd_sem_credited": "Unit kurikulum diakui — semester 2",
    "Curricular_units_2nd_sem_enrolled": "Unit kurikulum diambil — semester 2",
    "Curricular_units_2nd_sem_evaluations": "Jumlah evaluasi — semester 2",
    "Curricular_units_2nd_sem_approved": "Unit kurikulum lulus — semester 2",
    "Curricular_units_2nd_sem_grade": "Nilai rata-rata — semester 2 (0–20)",
    "Curricular_units_2nd_sem_without_evaluations": "Unit tanpa evaluasi — semester 2",
    "Unemployment_rate": "Tingkat pengangguran (%)",
    "Inflation_rate": "Tingkat inflasi (%)",
    "GDP": "Indikator GDP (skala sumber)"
}

GROUPS = {
    "Informasi Pendaftaran": ["Marital_status", "Application_mode", "Application_order", "Course", "Daytime_evening_attendance", "Previous_qualification", "Previous_qualification_grade", "Admission_grade"],
    "Demografi dan Keluarga": ["Nacionality", "Mothers_qualification", "Fathers_qualification", "Mothers_occupation", "Fathers_occupation", "Gender", "Age_at_enrollment", "International", "Displaced", "Educational_special_needs"],
    "Kondisi Finansial": ["Debtor", "Tuition_fees_up_to_date", "Scholarship_holder"],
    "Akademik — Semester 1": ["Curricular_units_1st_sem_credited", "Curricular_units_1st_sem_enrolled", "Curricular_units_1st_sem_evaluations", "Curricular_units_1st_sem_approved", "Curricular_units_1st_sem_grade", "Curricular_units_1st_sem_without_evaluations"],
    "Akademik — Semester 2": ["Curricular_units_2nd_sem_credited", "Curricular_units_2nd_sem_enrolled", "Curricular_units_2nd_sem_evaluations", "Curricular_units_2nd_sem_approved", "Curricular_units_2nd_sem_grade", "Curricular_units_2nd_sem_without_evaluations"],
    "Kondisi Ekonomi Makro": ["Unemployment_rate", "Inflation_rate", "GDP"]
}

cat_cols = set(meta["categorical_columns"])
feature_cols = meta["feature_columns"]
cat_options = meta["categorical_options"]
num_meta = meta["numeric_metadata"]

st.markdown("#### Informasi Mahasiswa")
st.caption("Isi nilai berdasarkan catatan mahasiswa. Kode kategori yang tidak memiliki label di dokumentasi tetap ditampilkan sebagai kode sumber.")
input_values = {}

with st.form("student_prediction_form"):
    tabs = st.tabs(list(GROUPS.keys()))
    for tab, (group_title, fields) in zip(tabs, GROUPS.items()):
        with tab:
            st.subheader(group_title)
            cols = st.columns(2)
            visible_fields = [c for c in fields if c in feature_cols]
            for i, col in enumerate(visible_fields):
                with cols[i % 2]:
                    label = FIELD_LABELS.get(col, col.replace("_", " ").title())
                    help_text = "Kode kategori mengikuti dokumentasi dataset." if col in cat_cols else "Nilai awal menggunakan median dataset; sesuaikan dengan catatan mahasiswa."
                    if col in cat_cols:
                        options = cat_options[col]
                        labels = CATEGORY_LABELS.get(col, {})
                        selected = st.selectbox(
                            label, options=options,
                            format_func=lambda value, labels=labels: f"{value} — {labels.get(int(value), 'source code')}" if isinstance(value, (int, float)) else str(value),
                            help=help_text, key=f"feature_{col}"
                        )
                        input_values[col] = selected
                    else:
                        info = num_meta[col]
                        low, high = float(info["min"]), float(info["max"])
                        default = min(max(float(info["median"]), low), high)
                        if info["is_integer"]:
                            input_values[col] = st.number_input(
                                label, min_value=int(low), max_value=int(high), value=int(round(default)),
                                step=1, help=help_text, key=f"feature_{col}"
                            )
                        else:
                            input_values[col] = st.number_input(
                                label, min_value=low, max_value=high, value=float(default),
                                step=0.1, format="%.3f", help=help_text, key=f"feature_{col}"
                            )
    submitted = st.form_submit_button("Prediksi Status Mahasiswa", type="primary", use_container_width=True)

if submitted:
    missing = [c for c in feature_cols if c not in input_values]
    if missing:
        st.error("Input belum lengkap: " + ", ".join(missing))
        st.stop()
    input_df = pd.DataFrame([{c: input_values[c] for c in feature_cols}], columns=feature_cols)
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    probability_df = pd.DataFrame({"Status": model.classes_, "Probability": probabilities})
    probability_df["Probabilitas (%)"] = (probability_df["Probability"] * 100).round(2)
    probability_df = probability_df.sort_values("Probability", ascending=False)

    st.divider()
    st.subheader("Hasil Prediksi")
    st.metric("Status prediksi", str(prediction))
    if prediction == "Dropout":
        st.warning("Model menemukan pola yang paling dekat dengan kelas Dropout. Verifikasi konteks mahasiswa dan tawarkan pendampingan yang relevan; jangan ambil keputusan otomatis.")
    elif prediction == "Enrolled":
        st.info("Model memilih kelas Enrolled. Ini adalah kategori status dalam dataset, bukan jaminan hasil studi di masa depan.")
    else:
        st.success("Model memilih kelas Graduate berdasarkan pola yang dipelajari dari data historis.")
    st.bar_chart(probability_df.set_index("Status")["Probabilitas (%)"])
    st.dataframe(probability_df[["Status", "Probabilitas (%)"]], hide_index=True, use_container_width=True)
    st.caption("Probabilitas adalah output model pada data historis, bukan kepastian individual.")

with st.expander("Informasi Model"):
    st.write(f"Algoritma: **{meta['best_model_name']}**")
    st.write(f"Versi scikit-learn saat training: **{meta['sklearn_version']}**")
    st.write(f"Jumlah fitur: **{len(feature_cols)}**")
    st.write("Waktu penggunaan: setelah informasi semester kedua tersedia.")
