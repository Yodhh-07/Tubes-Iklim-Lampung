# Aplikasi Analisis Iklim Lampung — Streamlit

## Isi folder
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: daftar dependensi Python.
- `Data_Iklim_Bulanan_Lampung_2024_2025.csv`: dataset awal.

## Menjalankan di komputer
1. Pastikan Python 3.10 atau lebih baru sudah terpasang.
2. Ekstrak ZIP ini.
3. Buka terminal pada folder hasil ekstrak.
4. Buat virtual environment (opsional tetapi disarankan):
   - Windows: `python -m venv .venv`
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
5. Instal dependensi: `pip install -r requirements.txt`
6. Jalankan: `streamlit run app.py`
7. Buka alamat lokal yang ditampilkan di terminal (biasanya http://localhost:8501).

## Peta polygon
CSV yang diberikan berisi latitude dan longitude titik lokasi, bukan bentuk batas administrasi. Karena itu, untuk peta polygon:
1. Siapkan file batas administrasi kabupaten/kota Provinsi Lampung dalam format GeoJSON.
2. Jalankan aplikasi, lalu unggah GeoJSON melalui sidebar.
3. Pilih properti GeoJSON yang memuat nama kabupaten/kota.
4. Pastikan nama wilayah di GeoJSON cocok dengan kolom `Kabupaten_Kota` pada CSV.

Jika GeoJSON belum tersedia, aplikasi menampilkan marker titik koordinat sebagai tampilan sementara dan menjelaskan bahwa itu bukan polygon.

## Metode
- Satu baris analisis per kabupaten/kota, dengan rata-rata 24 bulan (sesuai data yang tersedia).
- Fitur: total curah hujan, rata-rata curah hujan harian, kelembapan, dan suhu.
- StandardScaler lalu K-Means dengan K=3.
- PCA hanya digunakan untuk proyeksi grafik 2D, bukan sebagai input K-Means.
- Profil rendah/sedang/tinggi ditentukan dari urutan rata-rata total curah hujan antarkluster; interpretasi variabel lain ditampilkan terpisah.

## Catatan akademik
Hasil clustering adalah pengelompokan relatif berdasarkan variabel dan periode yang digunakan, bukan kategori resmi BMKG atau penilaian bahaya cuaca.
