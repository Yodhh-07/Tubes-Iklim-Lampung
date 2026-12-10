import json
import re
import unicodedata
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.features import GeoJsonTooltip
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from streamlit_folium import st_folium

st.set_page_config(page_title="Analisis Iklim Lampung", page_icon="🌦️", layout="wide")

# Palet konsisten untuk cluster
COLORS = {0: "#2563EB", 1: "#16A34A", 2: "#D97706"}
FEATURES = [
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
]
LABELS = {
    "Total_Curah_Hujan_mm": "Total curah hujan (mm)",
    "Rata_Rata_Curah_Hujan_Harian_mm": "Curah hujan harian (mm)",
    "Rata_Rata_Kelembapan_Persen": "Kelembapan (%)",
    "Rata_Rata_Suhu_Celcius": "Suhu (°C)",
}

def normalize_name(value):
    value = str(value).strip().lower()
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"\b(kabupaten|kab\.|kota|administrasi)\b", "", value)
    value = re.sub(r"[^a-z0-9]+", "", value)
    return value

def read_csv(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    default_path = Path(__file__).parent / "Data_Iklim_Bulanan_Lampung_2024_2025.csv"
    if default_path.exists():
        return pd.read_csv(default_path)
    return None

def explain_cluster(row, overall):
    comparisons = []
    for col in FEATURES:
        delta = row[col] - overall[col]
        pct = (delta / overall[col] * 100) if overall[col] else 0
        direction = "lebih tinggi" if delta > 0 else "lebih rendah" if delta < 0 else "hampir sama"
        comparisons.append(f"{LABELS[col]} {direction} sekitar {abs(pct):.1f}% dari rata-rata seluruh wilayah")
    return "; ".join(comparisons) + "."

st.title("Analisis Pengelompokan Iklim dan Cuaca Provinsi Lampung")
st.caption("Tugas Besar Pemrograman • Metode K-Means Clustering • Periode data 2024–2025")
st.markdown(
    "Aplikasi ini mengelompokkan kabupaten/kota berdasarkan karakteristik curah hujan, "
    "kelembapan, dan suhu. Hasil cluster dihitung dari data yang dimuat, bukan ditentukan manual."
)

with st.sidebar:
    st.header("Pengaturan data")
    uploaded_csv = st.file_uploader("Unggah dataset CSV", type=["csv"])
    st.markdown("---")
    st.subheader("Peta polygon")
    geojson_file = st.file_uploader("Unggah GeoJSON batas kabupaten/kota Lampung", type=["geojson", "json"])
    st.caption("GeoJSON diperlukan agar peta dapat mewarnai batas wilayah. Pastikan mencakup 15 kabupaten/kota di Lampung.")
    st.markdown("---")
    st.subheader("Metode")
    st.info("Jumlah cluster ditetapkan K = 3 sesuai rancangan kelompok.")
    st.caption("Fitur numerik distandardisasi dengan StandardScaler sebelum K-Means.")

df = read_csv(uploaded_csv)
if df is None:
    st.error("Dataset CSV belum ditemukan. Unggah file CSV melalui sidebar.")
    st.stop()

required = ["Kabupaten_Kota", "Tahun", "Bulan"] + FEATURES
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing))
    st.stop()

for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Kabupaten_Kota"] + FEATURES).copy()
df["Kabupaten_Kota"] = df["Kabupaten_Kota"].astype(str).str.strip()
if df.empty:
    st.error("Tidak ada baris data valid setelah pemeriksaan kolom numerik.")
    st.stop()

# Agregasi: satu baris per kabupaten/kota, rata-rata seluruh bulan dan tahun
agg = df.groupby("Kabupaten_Kota", as_index=False)[FEATURES].mean()
if len(agg) < 3:
    st.error("K-Means dengan K=3 membutuhkan sedikitnya tiga wilayah.")
    st.stop()

scaler = StandardScaler()
X = scaler.fit_transform(agg[FEATURES])
model = KMeans(n_clusters=3, random_state=42, n_init=20)
agg["Cluster"] = model.fit_predict(X)
sil = silhouette_score(X, agg["Cluster"]) if agg["Cluster"].nunique() > 1 else np.nan

# Ringkasan cluster dan profil centroid dalam satuan asli
profile = agg.groupby("Cluster")[FEATURES].mean().sort_index()
overall = agg[FEATURES].mean()
counts = agg["Cluster"].value_counts().sort_index()

# Beri nama profil berdasarkan urutan total curah hujan; nomor cluster tetap label algoritma.
rain_order = profile["Total_Curah_Hujan_mm"].sort_values().index.tolist()
profile_names = {}
name_by_rank = ["Curah hujan relatif rendah", "Curah hujan relatif sedang", "Curah hujan relatif tinggi"]
for rank, cluster_id in enumerate(rain_order):
    profile_names[int(cluster_id)] = name_by_rank[rank]
agg["Profil"] = agg["Cluster"].map(profile_names)
agg["Warna"] = agg["Cluster"].map(COLORS)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Hasil Clustering", "Peta Geografis", "Data & Metodologi"])

with tab1:
    st.subheader("Ringkasan dataset dan hasil analisis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kabupaten/kota", f"{agg['Kabupaten_Kota'].nunique()}")
    c2.metric("Data bulanan", f"{len(df)}")
    c3.metric("Jumlah cluster", "3")
    c4.metric("Silhouette Score", f"{sil:.3f}" if not np.isnan(sil) else "Tidak tersedia")
    st.caption("Silhouette Score mendekati 1 menunjukkan pemisahan cluster yang lebih baik; nilai perlu ditafsirkan bersama visualisasi dan konteks data.")
    st.markdown("### Sebaran jumlah wilayah per cluster")
    count_df = counts.rename("Jumlah wilayah").reset_index().rename(columns={"index": "Cluster"})
    count_df["Cluster"] = count_df["Cluster"].astype(str).map(lambda x: f"Cluster {x}")
    fig = px.bar(count_df, x="Cluster", y="Jumlah wilayah", color="Cluster",
                 color_discrete_sequence=[COLORS[i] for i in sorted(counts.index)],
                 text="Jumlah wilayah")
    fig.update_layout(showlegend=False, yaxis_title="Jumlah kabupaten/kota")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Rata-rata karakteristik iklim seluruh wilayah")
    metrics = st.columns(4)
    for box, col in zip(metrics, FEATURES):
        box.metric(LABELS[col], f"{overall[col]:.2f}")
    st.markdown("### Ringkasan wilayah")
    view = agg[["Kabupaten_Kota", "Cluster", "Profil"]].sort_values(["Cluster", "Kabupaten_Kota"])
    st.dataframe(view, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Hasil K-Means Clustering (K = 3)")
    st.write("Setiap wilayah direpresentasikan oleh rata-rata empat variabel iklim selama periode yang tersedia. "
             "Standardisasi dilakukan agar perbedaan skala satuan tidak mendominasi perhitungan jarak.")
    # Scatter PCA 2D untuk visualisasi multidimensi
    from sklearn.decomposition import PCA
    coords = PCA(n_components=2).fit_transform(X)
    plot_df = agg.copy()
    plot_df["Komponen 1"] = coords[:, 0]
    plot_df["Komponen 2"] = coords[:, 1]
    plot_df["Nama cluster"] = plot_df["Cluster"].map(lambda x: f"Cluster {x} — {profile_names[int(x)]}")
    fig = px.scatter(plot_df, x="Komponen 1", y="Komponen 2", color="Nama cluster",
                     color_discrete_map={f"Cluster {i} — {profile_names[i]}": COLORS[i] for i in range(3)},
                     hover_name="Kabupaten_Kota", hover_data={"Cluster": True, "Komponen 1": False, "Komponen 2": False},
                     text="Kabupaten_Kota", title="Visualisasi cluster menggunakan PCA")
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("PCA hanya memproyeksikan empat variabel ke dua dimensi untuk visualisasi; proses K-Means tetap menggunakan empat variabel yang distandardisasi.")
    st.markdown("### Profil rata-rata setiap cluster")
    prof_long = profile.reset_index().melt(id_vars="Cluster", var_name="Variabel", value_name="Rata-rata")
    prof_long["Variabel"] = prof_long["Variabel"].map(LABELS)
    prof_long["Cluster"] = prof_long["Cluster"].map(lambda x: f"Cluster {x}")
    fig2 = px.bar(prof_long, x="Variabel", y="Rata-rata", color="Cluster", barmode="group",
                  title="Perbandingan karakteristik iklim antarcluster")
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("### Interpretasi otomatis")
    for cluster_id in sorted(profile.index):
        row = profile.loc[cluster_id]
        st.markdown(f"**Cluster {cluster_id} — {profile_names[int(cluster_id)]}** ({int(counts[cluster_id])} wilayah)")
        st.write(explain_cluster(row, overall))
        names = agg.loc[agg["Cluster"] == cluster_id, "Kabupaten_Kota"].tolist()
        st.write("Wilayah: " + ", ".join(names) + ".")
    st.markdown("### Tabel hasil pengelompokan")
    st.dataframe(agg[["Kabupaten_Kota"] + FEATURES + ["Cluster", "Profil"]].sort_values("Cluster"),
                 use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Peta persebaran cluster kabupaten/kota")
    if geojson_file is None:
        st.warning("Untuk menampilkan peta polygon, unggah file GeoJSON batas administrasi kabupaten/kota Lampung melalui sidebar. "
                   "Dataset CSV hanya memiliki titik koordinat, bukan geometri batas wilayah.")
        if {"Latitude", "Longitude"}.issubset(df.columns):
            coords_df = df.groupby("Kabupaten_Kota", as_index=False)[["Latitude", "Longitude"]].first()
            coords_df = coords_df.merge(agg[["Kabupaten_Kota", "Cluster", "Profil"]], on="Kabupaten_Kota")
            m = folium.Map(location=[-4.8, 105.0], zoom_start=8, tiles="CartoDB positron")
            for _, r in coords_df.iterrows():
                folium.CircleMarker([r["Latitude"], r["Longitude"]], radius=7,
                    color=COLORS[int(r["Cluster"])], fill=True, fill_opacity=0.9,
                    tooltip=f'{r["Kabupaten_Kota"]} • Cluster {r["Cluster"]}',
                    popup=f'{r["Kabupaten_Kota"]}<br>Cluster {r["Cluster"]}<br>{r["Profil"]}').add_to(m)
            st_folium(m, use_container_width=True, height=560)
            st.caption("Tampilan sementara berupa marker koordinat dari CSV, bukan polygon batas wilayah.")
    else:
        try:
            geo = json.load(geojson_file)
            if geo.get("type") not in ["FeatureCollection", "Feature"]:
                st.error("Format GeoJSON harus berupa FeatureCollection atau Feature.")
                st.stop()
            features = geo["features"] if geo["type"] == "FeatureCollection" else [geo]
            props = sorted({k for f in features for k in (f.get("properties") or {}).keys()})
            if not props:
                st.error("GeoJSON tidak memiliki properti nama wilayah.")
                st.stop()
            name_prop = st.selectbox("Pilih properti GeoJSON yang berisi nama kabupaten/kota", props,
                                     index=next((i for i,p in enumerate(props) if p.lower() in ["kabupaten", "kab_kota", "name", "nama", "shapeName".lower()]), 0))
            lookup = {normalize_name(r["Kabupaten_Kota"]): r for _, r in agg.iterrows()}
            matched = 0
            for f in features:
                props_f = f.setdefault("properties", {})
                key = normalize_name(props_f.get(name_prop, ""))
                result = lookup.get(key)
                if result is None:
                    # Coba pencocokan nama setelah normalisasi; tidak melakukan fuzzy match agar tidak salah wilayah.
                    props_f["_cluster"] = -1
                    props_f["_tooltip"] = str(props_f.get(name_prop, "Tidak cocok"))
                else:
                    matched += 1
                    props_f["_cluster"] = int(result["Cluster"])
                    props_f["_tooltip"] = f'{result["Kabupaten_Kota"]} | Cluster {result["Cluster"]} | {result["Profil"]}'
            m = folium.Map(location=[-4.8, 105.0], zoom_start=8, tiles="CartoDB positron")
            def style_fn(feature):
                cid = feature["properties"].get("_cluster", -1)
                return {"fillColor": COLORS.get(cid, "#BDBDBD"), "color": "#374151",
                        "weight": 1, "fillOpacity": 0.68}
            folium.GeoJson(geo, name="Cluster iklim",
                style_function=style_fn,
                tooltip=GeoJsonTooltip(fields=["_tooltip"], aliases=["Hasil:"], sticky=True)).add_to(m)
            folium.LayerControl().add_to(m)
            st_folium(m, use_container_width=True, height=600)
            st.caption(f"Berhasil mencocokkan {matched} dari {len(features)} fitur GeoJSON dengan wilayah pada dataset.")
            if matched < len(agg):
                st.warning("Tidak semua wilayah berhasil dicocokkan. Periksa properti nama pada GeoJSON dan kesesuaian penamaan.")
        except Exception as e:
            st.error(f"GeoJSON tidak dapat dibaca: {e}")
    st.markdown("### Legenda cluster")
    for cid in sorted(profile.index):
        st.markdown(f'<span style="display:inline-block;width:12px;height:12px;background:{COLORS[int(cid)]};border-radius:3px;margin-right:7px"></span> '
                    f'**Cluster {cid}: {profile_names[int(cid)]}** — {int(counts[cid])} wilayah', unsafe_allow_html=True)

with tab4:
    st.subheader("Data dan metodologi")
    st.markdown("**Alur pengolahan:**")
    st.markdown("1. Membaca data CSV dan memeriksa kolom yang dibutuhkan.  \n"
                "2. Mengelompokkan data bulanan berdasarkan kabupaten/kota dan menghitung rata-rata tiap variabel selama periode data.  \n"
                "3. Melakukan standardisasi fitur menggunakan StandardScaler.  \n"
                "4. Menjalankan K-Means dengan K = 3, random_state = 42, dan n_init = 20.  \n"
                "5. Menghitung Silhouette Score sebagai salah satu ukuran evaluasi cluster.  \n"
                "6. Menampilkan hasil dalam tabel, grafik, interpretasi, dan peta.")
    st.markdown("**Variabel yang digunakan:**")
    st.dataframe(pd.DataFrame({"Variabel": [LABELS[c] for c in FEATURES],
                               "Kolom CSV": FEATURES}), use_container_width=True, hide_index=True)
    st.markdown("**Catatan interpretasi:**")
    st.info("Nomor cluster (0, 1, 2) merupakan label algoritma dan tidak memiliki urutan tingkat. Nama profil rendah/sedang/tinggi pada aplikasi ini hanya diurutkan berdasarkan rata-rata total curah hujan cluster. "
            "Karakteristik kelembapan dan suhu tetap perlu diperiksa melalui tabel centroid.")
    st.markdown("**Unduh hasil analisis**")
    csv_bytes = agg.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Unduh hasil clustering (CSV)", data=csv_bytes,
                       file_name="hasil_clustering_iklim_lampung.csv", mime="text/csv")
