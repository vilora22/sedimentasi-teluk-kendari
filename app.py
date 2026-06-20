from flask import json

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import ee
import geemap
from streamlit_folium import st_folium

# ==============================================================================
# 1. INISIALISASI GOOGLE EARTH ENGINE (GEE)
# ==============================================================================
@st.cache_resource
def init_gee():
    MY_PROJECT_ID = "starlit-gift-468912-v0"
    service_account_info = json.loads(st.secrets["gee_service_account"])
    credentials = ee.ServiceAccountCredentials(
        service_account_info["client_email"], 
        key_data=json.dumps(service_account_info)
    )
    ee.Initialize(credentials, project=MY_PROJECT_ID)

init_gee()

# ==============================================================================
# 2. MEMUAT MODEL RANDOM FOREST
# ==============================================================================
@st.cache_resource
def load_rf_model():
    # Memuat model Random Forest Anda yang menerima fitur [B2, B3, NDWI, B8]
    return joblib.load("model_rf_sedimen.pkl")

rf_model = load_rf_model()

# ==============================================================================
# 3. KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(page_title="Sedimentasi Teluk Kendari", layout="wide")

st.title("🛸 Dasbor Pemantauan Sedimentasi Lumpur — Teluk Kendari")
st.write(
    "Aplikasi ini mengintegrasikan **Google Earth Engine (GEE)** untuk penarikan citra Sentinel-2 "
    "secara langsung dan mengklasifikasikannya menggunakan model **Random Forest** berdasarkan referensi Jurnal UHO."
)

st.markdown("---")

# ==============================================================================
# 4. SIDEBAR INPUT PENGGUNA
# ==============================================================================
st.sidebar.header("📁 Parameter Citra Satelit")

# Input Tahun dan Bulan
tahun = st.sidebar.slider("Pilih Tahun", 2020, 2026, 2023)
bulan = st.sidebar.slider("Pilih Bulan", 1, 12, 8)

# Input Batas Maksimal Tutupan Awan
max_cloud = st.sidebar.slider("Maksimal Tutupan Awan (%)", 0, 100, 20, 
                              help="Menyaring gambar yang memiliki persentase awan di bawah nilai ini.")

btn_proses = st.sidebar.button("🚀 Proses dan Petakan Spasial")

# ==============================================================================
# 5. LOGIKA UTAMA SAAT TOMBOL DIKLIK
# ==============================================================================
if btn_proses:
    with st.spinner("Mengontak server Google Earth Engine & memproses data..."):
        
        # 5.1 Definisikan Area of Interest (AOI) Koordinat Kotak Teluk Kendari
        aoi = ee.Geometry.Polygon([[
            [122.50, -3.99],  # Kiri Bawah
            [122.62, -3.99],  # Kanan Bawah
            [122.62, -3.94],  # Kanan Atas
            [122.50, -3.94]   # Kiri Atas
        ]])
        
        # 5.2 Atur Rentang Waktu Bulanan
        start_date = f"{tahun}-{bulan:02d}-01"
        end_date = f"{tahun}-{bulan:02d}-28" if bulan == 2 else f"{tahun}-{bulan:02d}-30"
        if bulan in [1, 3, 5, 7, 8, 10, 12]:
            end_date = f"{tahun}-{bulan:02d}-31"
            
        # 5.3 Filter Koleksi Citra Sentinel-2 dari GEE
        s2_collection = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                         .filterBounds(aoi)
                         .filterDate(start_date, end_date)
                         .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', max_cloud)))
        
        # Proteksi jika tidak ada citra yang lolos filter
        if s2_collection.size().getInfo() == 0:
            st.error(f"❌ Tidak ditemukan citra Sentinel-2 yang bersih pada rentang {start_date} hingga {end_date} dengan tutupan awan < {max_cloud}%. Silakan naikkan batas tutupan awan atau ganti bulan.")
        else:
            # Menggabungkan foto bulan tersebut dengan Median untuk menghilangkan awan sisa
            citra_median = s2_collection.median().clip(aoi)
            
            # ==================================================================
            # 5.4 Ekstraksi Fitur Band & Perhitungan Indeks
            # ==================================================================
            bands = citra_median.select(['B2', 'B3', 'B4', 'B8'])
            
            # Tambahkan koordinat bujur dan lintang ke dalam citra
            lonlat = ee.Image.pixelLonLat()
            bands_with_coords = bands.addBands(lonlat)
            
            # Ekstrak seluruh area bounding box dari server GEE
            data_reduced = bands_with_coords.reduceRegion(
                reducer=ee.Reducer.toList(),
                geometry=aoi,
                scale=30,  
                maxPixels=1e6
            ).getInfo()
            
            # Susun awal DataFrame mentah (mencakup air + daratan)
            df = pd.DataFrame({
                'B2': data_reduced['B2'],
                'B3': data_reduced['B3'],
                'B4': data_reduced['B4'],
                'B8': data_reduced['B8'],
                'Bujur': data_reduced['longitude'],
                'Lintang': data_reduced['latitude']
            })
            
            # --- 1. Hitung NDWI Terlebih Dahulu ---
            df['NDWI'] = (df['B3'] - df['B8']) / (df['B3'] + df['B8'] + 1e-6)
            
            # --- 2. TERAPKAN MASKING AIR (Sama persis dengan kode Google Colab Anda) ---
            df_piksel = df[df['NDWI'] > 0].copy().reset_index(drop=True)
            
            # --- 3. Batasi Jumlah Piksel Air Menjadi Maksimal 14993 Baris ---
            if len(df_piksel) > 14993:
                df_piksel = df_piksel.sample(n=14993, random_state=42).reset_index(drop=True)
            
            # --- 4. Hitung TSS Berdasarkan Nilai B4 yang Sudah Terfilter Khusus Air ---
            df_piksel['TSS_Hitung'] = 9599.2 * (df_piksel['B4'] / 10000.0) + 57.977
            
            # ==================================================================
            # 5.5 Prediksi Menggunakan Model Random Forest
            # ==================================================================
            # Gunakan urutan fitur yang sesuai dengan fit model Anda ['B2', 'B3', 'B8', 'NDWI']
            kolom_input_model = ['B2', 'B3', 'B8', 'NDWI']
            
            # Jalankan prediksi
            prediksi_klaster = rf_model.predict(df_piksel[kolom_input_model])
            df_piksel['Label_Klaster'] = prediksi_klaster
            
            # Pemetaan nama kategori
            mapping_nama = {0: "Sedimentasi Rendah", 1: "Sedimentasi Sedang", 2: "Sedimentasi Tinggi"}
            df_piksel['Kategori'] = df_piksel['Label_Klaster'].map(mapping_nama)
            
            # ==============================================================================
            # 6. TAMPILAN OUTPUT DI DASHBOARD
            # ==============================================================================
            st.success(f"✅ Berhasil memproses data citra untuk periode {tahun}-{bulan:02d}!")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("🗺️ Peta Interaktif Sebaran Klasifikasi")

                # Menggunakan Folium langsung untuk stabilitas rendering di Streamlit
                import folium

                # Buat objek peta dasar berpusat di Teluk Kendari
                m = folium.Map(location=[-3.97, 122.56], zoom_start=13, control_scale=True)

                # Mengambil sampel kecil (500 titik) agar render peta di web ringan
                df_sampel_peta = df_piksel.sample(n=min(500, len(df_piksel)), random_state=42).reset_index(drop=True)

                # Warna representasi klaster: 0=Hijau, 1=Oranye, 2=Merah
                warna_map = {0: "green", 1: "orange", 2: "red"}

                # Gambar lingkaran koordinat satu per satu ke objek peta folium
                for _, row in df_sampel_peta.iterrows():
                    folium.CircleMarker(
                        location=[row['Lintang'], row['Bujur']],
                        radius=4,
                        color=warna_map[row['Label_Klaster']],
                        fill=True,
                        fill_color=warna_map[row['Label_Klaster']],
                        fill_opacity=0.7,
                        popup=f"Kategori: {row['Kategori']}<br>Est. TSS: {row['TSS_Hitung']:.2f} mg/L"
                    ).add_to(m)

                # Render peta menggunakan komponen streamlit-folium yang sangat stabil
                st_folium(m, width=700, height=500, returned_objects=[])
                
            with col2:
                st.subheader("📊 Distribusi Tingkat Sedimentasi")
                counts = df_piksel['Kategori'].value_counts()
                st.bar_chart(counts)
                
                st.subheader("💡 Ringkasan Nilai TSS")
                st.write(f"**Rata-rata Estimasi TSS:** {df_piksel['TSS_Hitung'].mean():.2f} mg/L")
                st.write(f"**Nilai TSS Maksimum:** {df_piksel['TSS_Hitung'].max():.2f} mg/L")
            
            st.markdown("---")
            st.subheader("📋 Sampel Tabel Hasil Data Piksel (10 Baris Pertama)")
            st.dataframe(df_piksel.head(10))