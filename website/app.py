# =====================================================================
# app.py - Aplikasi web prediksi dengan Streamlit
# Jalankan dengan:  streamlit run app.py
# =====================================================================
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Regresi Linear", layout="centered")

BASE_DIR = Path(__file__).resolve().parent

# Muat Bootstrap 5 serta CSS kustom bernuansa biru penuh & sidebar biru muda elegan (tanpa emoji)
st.markdown(
    """
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        :root {
            --blue-primary: #0d6efd;
            --blue-vivid: #1d70f5;
            --blue-dark: #0a58ca;
            --blue-deep: #07336b;
            --blue-mid: #dbeafe;
            --blue-card: #e7f1ff;
            --blue-sidebar-top: #e3efff;
            --blue-sidebar-bot: #cce0ff;
            --blue-border: #9ec5fe;
            --blue-border-strong: #6ea8fe;
            --text-main: #082752;
            --text-muted: #295285;
        }

        /* Latar utama biru lembut penuh, bukan putih polos */
        .stApp {
            background: linear-gradient(160deg, #cfe3ff 0%, #dfecff 48%, #cde1ff 100%);
            color: var(--text-main);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Header biru pekat bergradasi */
        .bs-hero {
            background: linear-gradient(135deg, #062a5c 0%, #0a58ca 55%, #1976d2 100%);
            color: #ffffff;
            border-radius: 16px;
            padding: 1.85rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 12px 28px rgba(7, 51, 107, 0.22);
            border: 1px solid rgba(158, 197, 254, 0.45);
        }

        .bs-hero-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            background: rgba(158, 197, 254, 0.22);
            color: #e7f1ff;
            border: 1px solid rgba(158, 197, 254, 0.4);
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }

        .bs-hero-title {
            font-size: 1.8rem;
            font-weight: 700;
            margin: 0 0 0.55rem 0;
            line-height: 1.25;
            color: #ffffff;
        }

        .bs-hero-desc {
            font-size: 0.96rem;
            margin: 0;
            color: #dcebff;
            line-height: 1.55;
        }

        .bs-section-label {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--blue-deep);
            background: linear-gradient(90deg, #c8dfff 0%, #dcebff 100%);
            border-left: 4px solid var(--blue-primary);
            border-radius: 6px;
            padding: 0.45rem 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }

        /* Kartu formulir bernuansa biru muda */
        div[data-testid="stForm"] {
            background: linear-gradient(180deg, #ebf3ff 0%, #e1eeff 100%);
            border: 1.5px solid var(--blue-border);
            border-radius: 16px;
            padding: 1.45rem 1.6rem;
            box-shadow: 0 10px 24px rgba(10, 88, 202, 0.12);
        }

        /* Input angka & selectbox bernuansa biru */
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] > div > div {
            background-color: #f4f9ff !important;
            color: var(--text-main) !important;
            border: 1px solid var(--blue-border-strong) !important;
            border-radius: 8px !important;
        }

        div[data-testid="stFormSubmitButton"] > button {
            width: 100%;
            background: linear-gradient(90deg, #0a58ca 0%, #0d6efd 100%) !important;
            color: #ffffff !important;
            border: 1px solid #084298 !important;
            border-radius: 10px !important;
            padding: 0.65rem 1.25rem !important;
            font-weight: 700 !important;
            box-shadow: 0 6px 16px rgba(13, 110, 253, 0.28);
            transition: filter 0.2s ease, transform 0.1s ease;
        }

        div[data-testid="stFormSubmitButton"] > button:hover {
            filter: brightness(1.07);
        }

        /* Kartu hasil biru cerah beraksen biru tua */
        .bs-result-card {
            background: linear-gradient(135deg, #c5ddff 0%, #dbeaff 100%);
            border: 1.5px solid var(--blue-border-strong);
            border-left: 6px solid var(--blue-dark);
            border-radius: 14px;
            padding: 1.3rem 1.55rem;
            margin-top: 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 8px 20px rgba(10, 88, 202, 0.14);
        }

        .bs-result-label {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.25rem;
        }

        .bs-result-value {
            font-size: 1.9rem;
            font-weight: 800;
            color: var(--blue-deep);
            margin: 0;
        }

        /* Kartu peringatan nilai negatif bernuansa biru-indigo elegan */
        .bs-warn-card {
            background: linear-gradient(135deg, #bfd8ff 0%, #d6e7ff 100%);
            border: 1.5px solid #4d8df7;
            border-left: 6px solid #07336b;
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            margin-top: 1.15rem;
            margin-bottom: 0.75rem;
            color: var(--text-main);
            box-shadow: 0 8px 20px rgba(7, 51, 107, 0.14);
        }

        /* Expander data masukan bernuansa biru */
        div[data-testid="stExpander"] {
            background-color: #e3efff;
            border: 1px solid var(--blue-border);
            border-radius: 12px;
        }

        /* Sidebar biru muda elegan */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--blue-sidebar-top) 0%, var(--blue-sidebar-bot) 100%);
            border-right: 1.5px solid var(--blue-border);
        }

        section[data-testid="stSidebar"] * {
            color: var(--text-main);
        }

        .bs-meta-card {
            background: linear-gradient(135deg, #f0f6ff 0%, #dbeaff 100%);
            border: 1px solid var(--blue-border-strong);
            border-radius: 11px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 4px 12px rgba(10, 88, 202, 0.08);
        }

        .bs-meta-title {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }

        .bs-meta-val {
            font-size: 1.08rem;
            font-weight: 800;
            color: var(--blue-deep);
        }

        .bs-info-box {
            background: rgba(255, 255, 255, 0.45);
            border: 1px solid var(--blue-border);
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-top: 0.4rem;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# @st.cache_resource membuat model dimuat sekali saja, bukan setiap kali
# pengguna menekan tombol.
@st.cache_resource
def muat_berkas():
    model = joblib.load(BASE_DIR / "model_regresi.joblib")
    with open(BASE_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_berkas()


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


st.markdown(
    f"""
    <div class="bs-hero">
        <div class="bs-hero-badge">Model Regresi Linear</div>
        <h1 class="bs-hero-title">{meta["judul_aplikasi"]}</h1>
        <p class="bs-hero-desc">
            Aplikasi ini memperkirakan <strong>{meta["label_target"]}</strong>
            dalam satuan {meta["satuan_target"]} menggunakan model Regresi Linear
            yang dilatih pada data publik UCI Student Performance.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Formulir masukan --------------------------
with st.form("formulir_prediksi"):
    st.markdown('<div class="bs-section-label">Masukkan data</div>', unsafe_allow_html=True)
    masukan = {}

    for nama in meta["kolom_numerik"]:
        batas = meta["rentang_numerik"][nama]
        if batas.get("bulat"):
            masukan[nama] = st.number_input(
                label=label(nama),
                min_value=int(batas["min"]),
                max_value=int(batas["max"]),
                value=int(batas["median"]),
                step=1,
            )
        else:
            masukan[nama] = st.number_input(
                label=label(nama),
                min_value=float(batas["min"]),
                max_value=float(batas["max"]),
                value=float(batas["median"]),
                step=0.1,
                format="%.2f",
            )

    for nama in meta["kolom_kategorik"]:
        masukan[nama] = st.selectbox(
            label=label(nama),
            options=meta["kategori_opsi"][nama],
        )

    tombol = st.form_submit_button("Hitung prediksi")

# ------------------------- Proses prediksi ---------------------------
if tombol:
    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]
    baris = pd.DataFrame([masukan])[urutan]

    hasil = float(model.predict(baris)[0])
    mae = meta["metrik_uji"]["mae"]

    # Regresi Linear tidak dibatasi: pada kombinasi masukan ekstrem ia dapat
    # menghasilkan nilai negatif, padahal target tidak mungkin negatif.
    # Nilai negatif ditampilkan sebagai peringatan, bukan disembunyikan.
    if hasil < 0:
        st.markdown(
            f"""
            <div class="bs-warn-card">
                <div class="fw-bold mb-1">Peringatan Nilai Negatif</div>
                <div>
                    Model menghasilkan nilai negatif ({hasil:,.2f}
                    {meta["satuan_target"]}). Regresi Linear tidak memiliki batas bawah,
                    sehingga kombinasi masukan yang ekstrem dapat keluar dari rentang
                    yang masuk akal. Perlakukan hasil ini sebagai 'mendekati nilai
                    terendah', bukan sebagai angka yang sahih.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="bs-result-card">
                <div class="bs-result-label">Perkiraan {meta["label_target"]}</div>
                <div class="bs-result-value">{hasil:,.2f} {meta["satuan_target"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        f"Rata-rata kesalahan model pada data uji adalah "
        f"±{mae:,.2f} {meta['satuan_target']} (MAE). "
        "Angka di atas adalah perkiraan model, bukan acuan penilaian resmi."
    )

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(baris, use_container_width=True)

# ------------------------- Informasi model ---------------------------
with st.sidebar:
    st.markdown('<div class="bs-section-label">Tentang model</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="bs-meta-card">
                <div class="bs-meta-title">R² Uji</div>
                <div class="bs-meta-val">{meta["metrik_uji"]["r2"]:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="bs-meta-card">
                <div class="bs-meta-title">MAE</div>
                <div class="bs-meta-val">{meta["metrik_uji"]["mae"]:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="bs-meta-card">
            <div class="bs-meta-title">RMSE</div>
            <div class="bs-meta-val">{meta["metrik_uji"]["rmse"]:,.2f} {meta["satuan_target"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="bs-info-box">
            <div><strong>Dilatih pada:</strong> {meta["tanggal_latih"]}</div>
            <div><strong>scikit-learn:</strong> {meta["versi_sklearn"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"[Sumber dataset]({meta['sumber_dataset']})")