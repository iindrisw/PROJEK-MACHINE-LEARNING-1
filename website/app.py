# =====================================================================
# app.py - Aplikasi web prediksi dengan Streamlit + Tema Biru Muda & Bootstrap 5
# Jalankan dengan:  streamlit run app.py
# =====================================================================
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Nilai Akhir Siswa (G3)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Inject Bootstrap 5 & Custom CSS --------------------------
st.markdown(
    """
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        /* Latar belakang utama biru muda lembut */
        .stApp {
            background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 55%, #bae6fd 100%);
            color: #0f172a;
        }

        /* Styling Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0284c7 0%, #0369a1 100%);
            color: #ffffff;
        }
        [data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }
        [data-testid="stSidebar"] a {
            color: #bae6fd !important;
            text-decoration: none;
        }

        /* Kontainer Form Putih Bersih */
        [data-testid="stForm"] {
            background-color: rgba(255, 255, 255, 0.94);
            border: 1px solid #7dd3fc;
            border-radius: 14px;
            padding: 1.75rem 2rem;
            box-shadow: 0 8px 24px rgba(2, 132, 199, 0.08);
        }

        /* Label input */
        .stNumberInput label, .stSelectbox label {
            color: #0c4a6e !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        /* Styling Input Box & Selectbox */
        div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
            background-color: #f8fafc !important;
            border: 1.5px solid #bae6fd !important;
            border-radius: 8px !important;
            color: #0f172a !important;
        }
        div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within {
            border-color: #0284c7 !important;
            box-shadow: 0 0 0 0.2rem rgba(2, 132, 199, 0.16) !important;
        }

        /* Tombol Submit Utama */
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #0284c7 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.7rem 1.75rem !important;
            font-weight: 600 !important;
            font-size: 1rem !important;
            width: 100%;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25) !important;
            transition: background-color 0.2s ease, transform 0.2s ease !important;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #0369a1 !important;
            transform: translateY(-1px);
        }

        /* Styling Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #e0f2fe;
            padding: 6px;
            border-radius: 10px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #0369a1;
            font-weight: 600;
            padding: 8px 16px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0284c7 !important;
            color: #ffffff !important;
        }

        /* Card Custom Bootstrap */
        .hero-card {
            background: linear-gradient(120deg, #0284c7 0%, #0ea5e9 100%);
            color: #ffffff;
            border-radius: 14px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 22px rgba(2, 132, 199, 0.15);
        }
        .result-card {
            background: #ffffff;
            border: 1px solid #bae6fd;
            border-left: 5px solid #0284c7;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 6px 18px rgba(2, 132, 199, 0.08);
            margin-top: 1.25rem;
        }
        .sidebar-card {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_berkas():
    model = joblib.load("model_regresi.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_berkas()


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


# ------------------------- Hero Banner (Bootstrap 5) --------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <span class="badge bg-light text-primary mb-2 px-3 py-2 rounded-pill fw-semibold">
            Model Regresi Linear
        </span>
        <h1 class="fw-bold mb-2" style="font-size: 2rem;">{meta["judul_aplikasi"]}</h1>
        <p class="mb-0" style="font-size: 1rem; opacity: 0.95;">
            Estimasi <strong>{meta['label_target']}</strong> dalam satuan
            <span class="badge bg-info text-dark ms-1">{meta['satuan_target']}</span>
            berdasarkan data akademik dan latar belakang siswa.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Formulir Masukan (Dikelompokkan per Tab) --------------------------
grup_akademik = [
    "G1", "G2", "studytime", "failures", "absences",
    "schoolsup", "paid", "higher", "activities", "nursery"
]
grup_keluarga = [
    "Medu", "Fedu", "Mjob", "Fjob", "guardian",
    "famsize", "Pstatus", "famrel", "famsup"
]
grup_pribadi = [
    "school", "sex", "age", "address", "traveltime",
    "reason", "internet", "romantic", "freetime", "goout",
    "Dalc", "Walc", "health"
]


def render_input(nama, masukan_dict):
    if nama in meta["kolom_numerik"]:
        batas = meta["rentang_numerik"][nama]
        if batas.get("bulat"):
            masukan_dict[nama] = st.number_input(
                label=label(nama),
                min_value=int(batas["min"]),
                max_value=int(batas["max"]),
                value=int(batas["median"]),
                step=1,
                key=f"num_{nama}",
            )
        else:
            masukan_dict[nama] = st.number_input(
                label=label(nama),
                min_value=float(batas["min"]),
                max_value=float(batas["max"]),
                value=float(batas["median"]),
                step=0.1,
                format="%.2f",
                key=f"num_{nama}",
            )
    elif nama in meta["kolom_kategorik"]:
        masukan_dict[nama] = st.selectbox(
            label=label(nama),
            options=meta["kategori_opsi"][nama],
            key=f"kat_{nama}",
        )


with st.form("formulir_prediksi"):
    st.markdown(
        """
        <div class="d-flex align-items-center justify-content-between mb-3">
            <h4 class="fw-bold text-primary mb-0">Formulir Data Siswa</h4>
            <span class="badge bg-primary-subtle text-primary rounded-pill px-3 py-2">32 Parameter</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    masukan = {}
    tab1, tab2, tab3 = st.tabs([
        "Nilai & Akademik",
        "Latar Belakang Keluarga",
        "Profil & Gaya Hidup"
    ])

    with tab1:
        cols1 = st.columns(2)
        for idx, nama in enumerate(grup_akademik):
            with cols1[idx % 2]:
                render_input(nama, masukan)

    with tab2:
        cols2 = st.columns(2)
        for idx, nama in enumerate(grup_keluarga):
            with cols2[idx % 2]:
                render_input(nama, masukan)

    with tab3:
        cols3 = st.columns(2)
        for idx, nama in enumerate(grup_pribadi):
            with cols3[idx % 2]:
                render_input(nama, masukan)

    st.markdown("<br>", unsafe_allow_html=True)
    tombol = st.form_submit_button("Hitung Prediksi")

# ------------------------- Proses Prediksi ---------------------------
if tombol:
    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]
    baris = pd.DataFrame([masukan])[urutan]

    hasil = float(model.predict(baris)[0])
    mae = meta["metrik_uji"]["mae"]

    if hasil < 0:
        st.markdown(
            f"""
            <div class="alert alert-warning border-warning rounded-3 mt-4 p-4" role="alert">
                <h5 class="alert-heading fw-bold">Peringatan Nilai Ekstrem</h5>
                <p class="mb-2">
                    Model menghasilkan nilai negatif (<strong>{hasil:,.2f} {meta['satuan_target']}</strong>).
                    Regresi Linear tidak memiliki batas bawah, sehingga kombinasi masukan ekstrem dapat keluar dari rentang wajar.
                </p>
                <hr>
                <p class="mb-0 small">Perlakukan hasil ini sebagai <em>"mendekati nilai terendah (0)"</em>, bukan angka sahih.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        persentase = min(max((hasil / 20.0) * 100, 0), 100)
        st.markdown(
            f"""
            <div class="result-card">
                <div class="row align-items-center">
                    <div class="col-md-8">
                        <span class="badge bg-info text-dark mb-2">Hasil Prediksi</span>
                        <h3 class="fw-bold text-primary mb-1">
                            {hasil:,.2f} <span class="fs-5 text-secondary fw-normal">{meta['satuan_target']}</span>
                        </h3>
                        <p class="text-muted small mb-0">
                            Rata-rata kesalahan model (MAE): <strong>±{mae:,.2f} {meta['satuan_target']}</strong>.
                            Angka ini merupakan estimasi statistik, bukan kepastian mutlak.
                        </p>
                    </div>
                    <div class="col-md-4 mt-3 mt-md-0">
                        <div class="small fw-semibold text-secondary mb-1">Skor Relatif ({persentase:.1f}%)</div>
                        <div class="progress" style="height: 12px; border-radius: 8px;">
                            <div class="progress-bar bg-info" role="progressbar" style="width: {persentase}%;"></div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Lihat rincian data yang dikirim ke model"):
        st.dataframe(baris, use_container_width=True)

# ------------------------- Informasi Model (Sidebar) ---------------------------
with st.sidebar:
    st.markdown(
        f"""
        <h4 class="fw-bold mb-3">Informasi Model</h4>
        <div class="sidebar-card">
            <div class="small" style="opacity: 0.8;">Akurasi (R² Data Uji)</div>
            <div class="fs-4 fw-bold">{meta['metrik_uji']['r2']:.4f}</div>
        </div>
        <div class="sidebar-card">
            <div class="small" style="opacity: 0.8;">Mean Absolute Error (MAE)</div>
            <div class="fs-5 fw-bold">±{meta['metrik_uji']['mae']:,.2f} poin</div>
        </div>
        <div class="sidebar-card">
            <div class="small" style="opacity: 0.8;">Root Mean Squared Error (RMSE)</div>
            <div class="fs-5 fw-bold">{meta['metrik_uji']['rmse']:,.2f} poin</div>
        </div>
        <hr style="border-color: rgba(255,255,255,0.25);">
        <p class="small mb-1"><strong>Tanggal Latih:</strong> {meta['tanggal_latih']}</p>
        <p class="small mb-3"><strong>Library:</strong> scikit-learn {meta['versi_sklearn']}</p>
        <a href="{meta['sumber_dataset']}" target="_blank" class="btn btn-light btn-sm w-100 fw-semibold text-primary">
            Buka Dataset Kaggle
        </a>
        """,
        unsafe_allow_html=True,
    )