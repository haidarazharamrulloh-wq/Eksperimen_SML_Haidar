import pandas as pd
import os
import logging
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Setup Konfigurasi Logging untuk Modeling
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("modeling_system.log"), # Hasil log training disimpan di sini
        logging.StreamHandler() # Tetap muncul di terminal
    ]
)

def jalankan_training():
    logging.info("Memulai otomatisasi pelatihan model...")
    
    input_path = "preprocessing/namadataset_preprocessing/clean_iris.csv"
    
    if not os.path.exists(input_path):
        logging.error(f"Data bersih TIDAK ditemukan di {input_path}!")
        logging.warning("Silakan jalankan script preprocessing terlebih dahulu sebelum training.")
        return
        
    df = pd.read_csv(input_path)
    X = df.drop(columns=['species'])
    y = df['species']
    
    # Membagi data (80:20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Melatih model Baseline
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluasi Model
    y_pred = model.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)
    
    logging.info("--- HASIL EVALUASI AUTOMATE MODEL ---")
    logging.info(f"Akurasi Baseline Model: {akurasi * 100:.2f}%")
    
    # Mencatat laporan klasifikasi detail ke log berkas
    laporan_str = classification_report(y_test, y_pred)
    logging.info(f"\nLaporan Klasifikasi Detail:\n{laporan_str}")
    logging.info("Proses otomatisasi training dan monitoring selesai dengan sukses!")

if __name__ == "__main__":
    jalankan_training()