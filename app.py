
import streamlit as st
import pandas as pd
import numpy as np
import requests
import folium
import plotly.express as px

from streamlit_folium import st_folium
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import re
import unicodedata


# =====================================================
# KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="K-Means Clustering Iklim Lampung",
    page_icon="🌦️",
    layout="wide"
)

st.title("Analisis Iklim dan Cuaca Kabupaten/Kota Lampung")
st.caption(
    "Aplikasi analisis data menggunakan metode K-Means Clustering"
)


# =====================================================
# DAFTAR GEOJSON KABUPATEN/KOTA LAMPUNG
# Kode wilayah Kemendagri
# =====================================================

WILAYAH_LAMPUNG = {
    "18.01": "Lampung Selatan",
    "18.02": "Lampung Tengah",
    "18.03": "Lampung Utara",
    "18.04": "Lampung Barat",
    "18.05": "Tulang Bawang",
    "18.06": "Tanggamus",
    "18.07": "Lampung Timur",
    "18.08": "Way Kanan",
    "18.09": "Pesawaran",
    "18.10": "Pringsewu",
    "18.11": "Mesuji",
    "18.12": "Tulang Bawang Barat",
    "18.13": "Pesisir Barat",
    "18.71": "Bandar Lampung",
    "18.72": "Metro"
}


# =====================================================
# FUNGSI NORMALISASI NAMA WILAYAH
# =====================================================

def normalisasi_nama(nama):
    nama = str(nama).lower().strip()

    nama = unicodedata.normalize("NFKD", nama)
    nama = "".join(
        c for c in nama
        if not unicodedata.combining(c)
    )

    nama = re.sub(r"^(kabupaten|kab\.?|kota)\s*", "", nama)
    nama = re.sub(r"[^a-z0-9]", "", nama)

    return nama


# =====================================================
# MENGAMBIL GEOJSON OTOMATIS
# =====================================================

@st.cache_data(show_spinner=False)
def ambil_geojson():

    semua_fitur = []

    for kode, nama in WILAYAH_LAMPUNG.items():

        url = (
            "https://cdn.apiindonesia.id/api/v1/"
            f"wilayah-boundary/{kode}"
        )

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        data = response.json()

        for fitur in data.get("features", []):

            properti = fitur.get("properties", {})

            properti["nama_wilayah_aplikasi"] = nama
            properti["kode_wilayah"] = kode

            semua_fitur.append(fitur)

    return {
        "type": "FeatureCollection",
        "features": semua_fitur
    }


# =====================================================
# MEMBACA FILE PENGGUNA
# =====================================================

st.sidebar.header("Pengaturan Analisis")

file_upload = st.sidebar.file_uploader(
    "Upload data CSV atau Excel",
    type=["csv", "xlsx"]
)

if file_upload is None:

    st.info(
        "Silakan unggah file CSV atau Excel untuk memulai "
        "analisis K-Means Clustering."
    )

    st.markdown("""
    **Ketentuan data:**
    - Harus memiliki kolom nama kabupaten/kota.
    - Harus memiliki minimal dua kolom numerik.
    - Setiap baris mewakili satu pengamatan.
    - Jika terdapat beberapa bulan untuk satu wilayah,
      data numerik akan dirata-ratakan per wilayah.
    """)

    st.stop()


try:

    if file_upload.name.endswith(".csv"):
        df = pd.read_csv(file_upload)
    else:
        df = pd.read_excel(file_upload)

except Exception as e:

    st.error(f"Gagal membaca file: {e}")
    st.stop()


if df.empty:
    st.error("File yang diunggah tidak memiliki data.")
    st.stop()


st.subheader("Pratinjau Data")
st.dataframe(df.head(10), use_container_width=True)

st.write(
    f"Jumlah baris: **{len(df)}** | "
    f"Jumlah kolom: **{len(df.columns)}**"
)


# =====================================================
# PEMILIHAN KOLOM
# =====================================================

st.sidebar.subheader("Pengaturan Kolom")

kolom_wilayah = st.sidebar.selectbox(
    "Pilih kolom kabupaten/kota",
    options=df.columns
)

kolom_numerik = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(kolom_numerik) < 2:

    st.error(
        "Data harus memiliki minimal dua kolom numerik "
        "untuk proses clustering."
    )
    st.stop()


fitur_default = kolom_numerik[:min(4, len(kolom_numerik))]

fitur = st.sidebar.multiselect(
    "Pilih variabel untuk K-Means",
    options=kolom_numerik,
    default=fitur_default
)

if len(fitur) < 2:

    st.warning("Pilih minimal dua variabel numerik.")
    st.stop()


jumlah_cluster = st.sidebar.slider(
    "Jumlah cluster (K)",
    min_value=2,
    max_value=8,
    value=3
)


# =====================================================
# PENGOLAHAN DATA
# =====================================================

data = df[[kolom_wilayah] + fitur].copy()

data[kolom_wilayah] = data[kolom_wilayah].astype(str).str.strip()

for kolom in fitur:
    data[kolom] = pd.to_numeric(
        data[kolom],
        errors="coerce"
    )

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=[kolom_wilayah] + fitur)

if data.empty:
    st.error("Tidak ada baris data valid setelah pembersihan.")
    st.stop()


# Satu baris hasil analisis untuk setiap kabupaten/kota.
# Jika file berisi data bulanan, nilai dirata-ratakan.

data_wilayah = (
    data.groupby(kolom_wilayah)[fitur]
    .mean()
    .reset_index()
)

data_wilayah["nama_normalisasi"] = (
    data_wilayah[kolom_wilayah].apply(normalisasi_nama)
)

if len(data_wilayah) <= jumlah_cluster:

    st.error(
        "Jumlah wilayah unik harus lebih banyak "
        "daripada jumlah cluster."
    )
    st.stop()


# =====================================================
# PROSES K-MEANS
# =====================================================

X = data_wilayah[fitur].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=jumlah_cluster,
    random_state=42,
    n_init=20
)

data_wilayah["Cluster"] = kmeans.fit_predict(X_scaled)

if len(data_wilayah) > jumlah_cluster:
    nilai_silhouette = silhouette_score(
        X_scaled,
        data_wilayah["Cluster"]
    )
else:
    nilai_silhouette = np.nan


# =====================================================
# PCA UNTUK VISUALISASI
# =====================================================

pca = PCA(n_components=2)
hasil_pca = pca.fit_transform(X_scaled)

data_wilayah["PCA 1"] = hasil_pca[:, 0]
data_wilayah["PCA 2"] = hasil_pca[:, 1]


# =====================================================
# RINGKASAN
# =====================================================

st.divider()
st.subheader("Ringkasan Hasil Clustering")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Jumlah Wilayah",
    len(data_wilayah)
)

c2.metric(
    "Jumlah Cluster",
    jumlah_cluster
)

c3.metric(
    "Silhouette Score",
    f"{nilai_silhouette:.3f}"
    if not np.isnan(nilai_silhouette)
    else "Tidak tersedia"
)


# =====================================================
# TAB HASIL
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Hasil Clustering",
    "Visualisasi",
    "Peta Geografis",
    "Data dan Metodologi"
])


# =====================================================
# TAB 1: HASIL CLUSTERING
# =====================================================


with tab1:
    st.subheader("Hasil Pengelompokan K-Means")

    hasil = data_wilayah[
        [kolom_wilayah] + fitur + ["Cluster"]
    ].copy()

    hasil["Kelompok"] = hasil["Cluster"].apply(
        lambda x: f"Cluster {x + 1}"
    )

    st.dataframe(
        hasil.drop(columns=["Cluster"]).sort_values("Kelompok"),
        use_container_width=True
    )

    st.subheader("Anggota Setiap Cluster")

    for cluster in sorted(data_wilayah["Cluster"].unique()):
        anggota = data_wilayah[
            data_wilayah["Cluster"] == cluster
        ][kolom_wilayah].tolist()

        with st.expander(
            f"Cluster {cluster + 1} — {len(anggota)} wilayah"
        ):
            st.write(", ".join(anggota))

    st.subheader("Jumlah Anggota Cluster")

    jumlah = (
        data_wilayah["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Jumlah Wilayah")
    )

    jumlah["Kelompok"] = jumlah["Cluster"].apply(
        lambda x: f"Cluster {x + 1}"
    )

    fig_jumlah = px.bar(
        jumlah,
        x="Kelompok",
        y="Jumlah Wilayah",
        text="Jumlah Wilayah",
        title="Distribusi Jumlah Wilayah pada Setiap Cluster"
    )

    st.plotly_chart(fig_jumlah, use_container_width=True)

    st.subheader("Karakteristik Setiap Cluster")

    profil = data_wilayah.groupby("Cluster")[fitur].mean()
    profil.index = [f"Cluster {i + 1}" for i in profil.index]

    st.dataframe(profil, use_container_width=True)

    st.download_button(
        "Download Hasil Clustering",
        hasil.drop(columns=["Cluster"]).to_csv(index=False),
        "hasil_clustering.csv",
        "text/csv"
    )



# =====================================================
# TAB 2: VISUALISASI
# =====================================================


with tab2:
    st.subheader("Visualisasi Hasil K-Means")

    fig_pca = px.scatter(
        data_wilayah,
        x="PCA 1",
        y="PCA 2",
        color=data_wilayah["Cluster"].apply(
            lambda x: f"Cluster {x + 1}"
        ),
        hover_name=kolom_wilayah,
        hover_data=fitur,
        title="Sebaran Kabupaten/Kota Berdasarkan Cluster",
        labels={
            "PCA 1": "Komponen Utama 1",
            "PCA 2": "Komponen Utama 2",
            "color": "Kelompok"
        }
    )

    fig_pca.update_traces(marker=dict(size=13))

    st.plotly_chart(fig_pca, use_container_width=True)

    st.subheader("Perbandingan Karakteristik Cluster")

    profil = data_wilayah.groupby("Cluster")[fitur].mean()
    profil.index = [f"Cluster {i + 1}" for i in profil.index]

    profil_long = (
        profil.reset_index()
        .melt(
            id_vars="Cluster",
            var_name="Variabel",
            value_name="Rata-rata"
        )
    )

    fig_profil = px.bar(
        profil_long,
        x="Variabel",
        y="Rata-rata",
        color="Cluster",
        barmode="group",
        title="Perbandingan Nilai Rata-rata Variabel"
    )

    st.plotly_chart(fig_profil, use_container_width=True)

    st.subheader("Interpretasi Cluster")

    rata_total = data_wilayah.groupby("Cluster")[fitur].mean()

    for cluster, nilai in rata_total.iterrows():
        st.markdown(f"**Cluster {cluster + 1}**")

        for variabel in fitur:
            st.write(
                f"- {variabel}: {nilai[variabel]:.2f}"
            )



# =====================================================
# TAB 3: PETA GEOGRAFIS
# =====================================================

with tab3:

    st.subheader("Peta Clustering Kabupaten/Kota Lampung")

    try:

        geojson = ambil_geojson()

        lookup_cluster = dict(
            zip(
                data_wilayah["nama_normalisasi"],
                data_wilayah["Cluster"]
            )
        )

        warna = [
            "#3182bd",
            "#31a354",
            "#de2d26",
            "#756bb1",
            "#fd8d3c",
            "#636363",
            "#e6550d",
            "#969696"
        ]

        wilayah_cocok = set()

        def style_function(feature):

            nama = feature["properties"].get(
                "nama_wilayah_aplikasi", ""
            )

            key = normalisasi_nama(nama)

            cluster = lookup_cluster.get(key)

            if cluster is None:
                return {
                    "fillColor": "#d9d9d9",
                    "color": "black",
                    "weight": 1,
                    "fillOpacity": 0.25
                }

            wilayah_cocok.add(key)

            return {
                "fillColor": warna[int(cluster) % len(warna)],
                "color": "black",
                "weight": 1,
                "fillOpacity": 0.7
            }


        m = folium.Map(
            location=[-5.0, 105.0],
            zoom_start=8,
            tiles="CartoDB positron"
        )

        folium.GeoJson(
            geojson,
            name="Batas Kabupaten/Kota",
            style_function=style_function,
            tooltip=folium.GeoJsonTooltip(
                fields=["nama_wilayah_aplikasi"],
                aliases=["Wilayah:"]
            )
        ).add_to(m)

        folium.LayerControl().add_to(m)

        st_folium(
            m,
            width=None,
            height=600,
            returned_objects=[]
        )

        st.caption(
            "Sumber batas wilayah: API Indonesia, "
            "data GeoJSON CC BY 4.0. Geometri untuk visualisasi."
        )

        jumlah_cocok = len(wilayah_cocok)

        st.write(
            f"Wilayah yang berhasil dicocokkan dengan data: "
            f"**{jumlah_cocok} dari 15**"
        )

        if jumlah_cocok < len(data_wilayah):

            st.warning(
                "Sebagian nama wilayah pada file belum cocok "
                "dengan nama wilayah pada peta. Periksa penulisan "
                "nama kabupaten/kota."
            )

    except Exception as e:

        st.error(
            "Peta gagal dimuat. Periksa koneksi internet "
            f"atau ketersediaan sumber GeoJSON. Detail: {e}"
        )


# =====================================================
# TAB 4: METODOLOGI
# =====================================================

with tab4:

    st.subheader("Metodologi Analisis")

    st.markdown("""
    **1. Input Data**

    Pengguna mengunggah data dalam format CSV atau Excel.

    **2. Seleksi Variabel**

    Pengguna menentukan kolom wilayah dan variabel numerik
    yang digunakan dalam proses clustering.

    **3. Preprocessing**

    Data dibersihkan dari nilai kosong dan nilai yang tidak valid.
    Jika terdapat beberapa pengamatan dalam satu wilayah,
    nilai variabel numerik dirata-ratakan.

    **4. Standardisasi**

    StandardScaler digunakan untuk menyamakan skala
    antarvariabel.

    **5. K-Means Clustering**

    Algoritma K-Means mengelompokkan wilayah berdasarkan
    kemiripan karakteristik variabel yang dipilih.

    **6. Evaluasi**

    Silhouette Score digunakan sebagai salah satu ukuran
    evaluasi kualitas pengelompokan.

    **7. Visualisasi**

    Hasil ditampilkan dalam bentuk tabel, grafik PCA,
    profil cluster, dan peta polygon.
    """)

    st.subheader("Variabel yang Digunakan")

    for kolom in fitur:
        st.write(f"- {kolom}")

    st.write(
        f"Jumlah cluster yang digunakan: **{jumlah_cluster}**"
    )

    st.write(
        "Jumlah wilayah yang dianalisis: "
        f"**{len(data_wilayah)}**"
    )


st.divider()

st.caption(
    "Aplikasi Tugas Besar Pemrograman | "
    "Analisis K-Means Clustering"
)
