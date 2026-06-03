import pandas as pd
import os

def jalankan_preprocessing():
    # 1. Tentukan jalur input data mentah dan output data bersih
    input_path = "namadataset_raw/IRIS.csv"
    output_dir = "preprocessing/namadataset_preprocessing"
    output_file = os.path.join(output_dir, "clean_iris.csv")
    
    print("Memulai otomatisasi preprocessing data...")
    
    # 2. Memeriksa apakah file mentah ada di foldernya
    if not os.path.exists(input_path):
        print(f"Error: File mentah tidak ditemukan di {input_path}!")
        print("Pastikan file IRIS.csv sudah ada di dalam folder namadataset_raw.")
        return
        
    # 3. Membaca data mentah menggunakan pandas
    df = pd.read_csv(input_path)
    
    # 4. Proses Pembersihan Data (Preprocessing)
    # Menghapus baris yang memiliki nilai kosong (missing values) jika ada
    df_clean = df.dropna().copy()
    
    # 5. Membuat folder output jika belum ada, lalu menyimpan hasilnya ke file CSV baru
    os.makedirs(output_dir, exist_ok=True)
    df_clean.to_csv(output_file, index=False)
    
    print(f"Sukses! Data bersih berhasil disimpan di: {output_file}")
    print(f"Dimensi data hasil preprocessing: {df_clean.shape[0]} baris dan {df_clean.shape[1]} kolom.")

if __name__ == "__main__":
    jalankan_preprocessing()