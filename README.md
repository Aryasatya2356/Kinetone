# Sistem Rekomendasi Musik

Aplikasi web sederhana untuk menemukan rekomendasi lagu berdasarkan lagu
referensi atau karakteristik audio yang diinginkan. Aplikasi dibuat dengan
Streamlit dan menggunakan pendekatan content-based filtering dengan algoritma
K-Nearest Neighbors (KNN).

## Fitur

- **Rekomendasi berdasarkan lagu:** pilih lagu dari dataset untuk mencari lagu
  lain dengan karakteristik audio serupa.
- **Rekomendasi berdasarkan preferensi:** atur energy, danceability, valence,
  dan tempo untuk menemukan lagu yang mendekati preferensi tersebut.
- Hasil rekomendasi menampilkan judul lagu, artis, genre, karakteristik audio,
  dan jarak kemiripan.

## Teknologi

- Python
- Streamlit
- pandas dan NumPy
- scikit-learn
- joblib

## Struktur proyek

```text
rekomendasi_music/
├── app.py
├── requirements.txt
├── test_model.py
├── data/
│   └── data_musik.csv
└── models/
    ├── knn_model.joblib
    └── scaler.joblib
```

Dataset dan kedua file model di folder `data/` dan `models/` dibutuhkan agar
aplikasi dapat berjalan. File `model_rekomendasi.zip` hanya arsip duplikat dan
tidak diperlukan untuk menjalankan aplikasi.

## Persiapan

Pastikan Python sudah terpasang, lalu buka terminal di folder proyek.

Buat dan aktifkan virtual environment (contoh untuk Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi karena kebijakan eksekusi, izinkan skrip untuk
sesi terminal saat ini, lalu aktifkan kembali:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Pasang dependensi:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Menjalankan aplikasi

Dari folder proyek, jalankan:

```powershell
streamlit run app.py
```

Streamlit akan menampilkan alamat lokal aplikasi di terminal dan biasanya
membukanya otomatis di browser. Jika tidak, buka alamat yang ditampilkan
(umumnya `http://localhost:8501`).

## Pemeriksaan model dan data

Untuk memeriksa bahwa file model dan dataset dapat dimuat:

```powershell
python test_model.py
```

Skrip ini menampilkan jenis model dan scaler, jumlah baris dan kolom dataset,
serta beberapa baris contoh.
