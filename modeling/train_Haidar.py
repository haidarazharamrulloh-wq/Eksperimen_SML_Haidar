import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def jalankan_training():
    print("Memulai otomatisasi pelatihan model...")
    
    # Jalur data hasil preprocessing (Kriteria 1)
    input_path = "preprocessing/namadataset_preprocessing/clean_iris.csv"
    
    if not os.path.exists(input_path):
        print(f"Error: Data bersih tidak ditemukan di {input_path}!")
        print("Silakan jalankan script preprocessing terlebih dahulu.")
        return
        
    # Membaca data bersih
    df = pd.read_csv(input_path)
    X = df.drop(columns=['species'])
    y = df['species']
    
    # Membagi data (80:20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Membuat dan melatih model Baseline
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluasi Model
    y_pred = model.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)
    
    print("\n--- HASIL EVALUASI AUTOMATE MODEL ---")
    print(f"Akurasi Model: {akurasi * 100:.2f}%")
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_test, y_pred))
    print("\nProses otomatisasi training selesai dengan sukses!")

if __name__ == "__main__":
    jalankan_training()