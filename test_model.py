
import joblib
import pandas as pd

# Memuat model dan scaler
knn = joblib.load("models/knn_model.joblib")
scaler = joblib.load("models/scaler.joblib")

# Memuat dataset
df = pd.read_csv("data/data_musik.csv")

# Menampilkan informasi
print("Model KNN:", type(knn).__name__)
print("Scaler:", type(scaler).__name__)
print("Jumlah data:", len(df))
print("Jumlah kolom:", len(df.columns))

print("\nContoh data:")
print(df.head())

print("\nPemeriksaan selesai!")
