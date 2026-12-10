
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Sistem Rekomendasi Musik",
    page_icon="🎵",
    layout="wide"
)

# ==========================================
# 2. MEMUAT MODEL DAN DATASET
# ==========================================

@st.cache_resource
def load_model():
    knn = joblib.load("models/knn_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    return knn, scaler


@st.cache_data
def load_data():
    return pd.read_csv("data/data_musik.csv")


knn, scaler = load_model()
df = load_data()

# ==========================================
# 3. KONFIGURASI FITUR AUDIO
# ==========================================

FITUR_AUDIO = [
    "energy",
    "danceability",
    "valence",
    "tempo"
]


# ==========================================
# 4. REKOMENDASI BERDASARKAN LAGU REFERENSI
# ==========================================

def rekomendasi_lagu(indeks_lagu, jumlah_rekomendasi=10):

    lagu = df.iloc[indeks_lagu]

    nama_lagu = lagu["track_name"]
    nama_artis = lagu["artists"]

    fitur_referensi = df.loc[
        indeks_lagu, FITUR_AUDIO
    ].to_numpy().reshape(1, -1)

    fitur_scaled = scaler.transform(fitur_referensi)

    jarak, indeks = knn.kneighbors(
        fitur_scaled,
        n_neighbors=50
    )

    hasil = []
    lagu_ditemukan = set()

    for dist, idx in zip(jarak[0], indeks[0]):

        kandidat = df.iloc[idx]

        identitas_lagu = (
            kandidat["track_name"].strip().lower(),
            kandidat["artists"].strip().lower()
        )

        if identitas_lagu == (
            nama_lagu.strip().lower(),
            nama_artis.strip().lower()
        ):
            continue

        if identitas_lagu in lagu_ditemukan:
            continue

        lagu_ditemukan.add(identitas_lagu)

        hasil.append({
            "track_name": kandidat["track_name"],
            "artists": kandidat["artists"],
            "track_genre": kandidat["track_genre"],
            "energy": kandidat["energy"],
            "danceability": kandidat["danceability"],
            "valence": kandidat["valence"],
            "tempo": kandidat["tempo"],
            "distance": dist
        })

        if len(hasil) == jumlah_rekomendasi:
            break

    return pd.DataFrame(hasil)

# ==========================================
# 5. REKOMENDASI BERDASARKAN PREFERENSI
# ==========================================

def rekomendasi_berdasarkan_preferensi(
    energy,
    danceability,
    valence,
    tempo,
    jumlah_rekomendasi=10
):

    preferensi = pd.DataFrame([{
        "energy": energy,
        "danceability": danceability,
        "valence": valence,
        "tempo": tempo
    }])

    preferensi_scaled = scaler.transform(preferensi)

    jarak, indeks = knn.kneighbors(
        preferensi_scaled,
        n_neighbors=50
    )

    hasil = []
    lagu_ditemukan = set()

    for dist, idx in zip(jarak[0], indeks[0]):

        kandidat = df.iloc[idx]

        identitas_lagu = (
            kandidat["track_name"].strip().lower(),
            kandidat["artists"].strip().lower()
        )

        if identitas_lagu in lagu_ditemukan:
            continue

        lagu_ditemukan.add(identitas_lagu)

        hasil.append({
            "track_name": kandidat["track_name"],
            "artists": kandidat["artists"],
            "track_genre": kandidat["track_genre"],
            "energy": kandidat["energy"],
            "danceability": kandidat["danceability"],
            "valence": kandidat["valence"],
            "tempo": kandidat["tempo"],
            "distance": dist
        })

        if len(hasil) == jumlah_rekomendasi:
            break

    return pd.DataFrame(hasil)

# ==========================================
# 6. TAMPILAN UTAMA APLIKASI
# ==========================================

st.title("🎵 Sistem Rekomendasi Musik")

st.write(
    """
    Temukan lagu yang sesuai dengan karakteristik audio
    dan preferensi musik Anda menggunakan Content-Based Filtering
    dan algoritma K-Nearest Neighbors (KNN).
    """
)

st.divider()

tab1, tab2 = st.tabs([
    "🎧 Rekomendasi Berdasarkan Lagu",
    "🎚️ Rekomendasi Berdasarkan Preferensi Audio"
])


# ==========================================
# 7. TAB REKOMENDASI LAGU REFERENSI
# ==========================================

with tab1:

    st.subheader("Rekomendasi Berdasarkan Lagu Referensi")

    st.write(
        "Masukkan judul lagu dan nama artis untuk "
        "menemukan lagu dengan karakteristik audio serupa."
    )

    daftar_lagu = (
        df["track_name"].astype(str)
        + " — "
        + df["artists"].astype(str)
    )

    pilihan_lagu = st.selectbox(
        "Pilih Lagu Referensi",
        options=df.index.tolist(),
        format_func=lambda i: daftar_lagu.iloc[i],
        index=None,
        placeholder="Cari atau pilih lagu..."
    )

    tombol_rekomendasi = st.button(
        "Cari Rekomendasi Lagu",
        key="btn_lagu",
        use_container_width=True
    )

    if tombol_rekomendasi:

        if pilihan_lagu is None:
            st.warning("Silakan pilih lagu referensi terlebih dahulu.")

        else:
            hasil = rekomendasi_lagu(
                indeks_lagu=pilihan_lagu,
                jumlah_rekomendasi=10
            )

            st.success("Rekomendasi berhasil ditemukan!")

            st.dataframe(
                hasil,
                use_container_width=True,
                hide_index=True
            )

# ==========================================
# 8. TAB REKOMENDASI PREFERENSI AUDIO
# ==========================================

with tab2:

    st.subheader("Rekomendasi Berdasarkan Preferensi Audio")

    st.write(
        "Atur karakteristik audio sesuai musik yang Anda inginkan."
    )

    col1, col2 = st.columns(2)

    with col1:

        energy = st.slider(
            "Energy",
            min_value=0.0,
            max_value=1.0,
            value=0.8,
            step=0.01
        )

        danceability = st.slider(
            "Danceability",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.01
        )

    with col2:

        valence = st.slider(
            "Valence",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.01
        )

        tempo = st.slider(
            "Tempo (BPM)",
            min_value=40,
            max_value=220,
            value=120,
            step=1
        )

    tombol_preferensi = st.button(
        "Cari Rekomendasi Musik",
        key="btn_preferensi",
        use_container_width=True
    )

    if tombol_preferensi:

        hasil = rekomendasi_berdasarkan_preferensi(
            energy=energy,
            danceability=danceability,
            valence=valence,
            tempo=tempo,
            jumlah_rekomendasi=10
        )

        st.success("Rekomendasi berhasil ditemukan!")

        st.dataframe(
            hasil,
            use_container_width=True,
            hide_index=True
        )
