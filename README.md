# 🏡 MarketPulse
<h3 align="center">Prediksi Harga Rumah dan Properti Menggunakan Deep Learning dan Ensemble Learning</h3>

<p align="center">
  <strong>Mengubah data properti menjadi estimasi harga melalui kecerdasan buatan.</strong>
</p>

<p align="center">
  <a href="https://marketpulse-machinelearning-nev98c8zjiyrfriyxh4oxz.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo">
  </a>
  <a href="https://github.com/21Mydit/MarketPulse-MachineLearning">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-Deep_Learning-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/XGBoost-Ensemble_Learning-189E65?style=flat-square">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-Web_Application-FF4B4B?style=flat-square&logo=streamlit&logoColor=white">
</p>

---

## 01. 📌 Deskripsi Proyek

**MarketPulse** merupakan aplikasi berbasis Machine Learning yang dirancang untuk memprediksi harga rumah dan properti berdasarkan berbagai karakteristik hunian.

Prediksi dilakukan dengan menggabungkan dua pendekatan pembelajaran mesin, yaitu **Deep Learning menggunakan Neural Network** dan **Ensemble Learning menggunakan XGBoost**.

Melalui aplikasi berbasis web yang dikembangkan menggunakan Streamlit, pengguna dapat mengeksplorasi data properti, memahami performa model, serta memperoleh estimasi harga berdasarkan informasi properti yang dimasukkan.

### 🎯 Tujuan Pengembangan

1. Mengembangkan model Machine Learning untuk memprediksi harga rumah dan properti.
2. Menerapkan dan membandingkan metode Neural Network dan XGBoost.
3. Melakukan preprocessing dan feature engineering pada data properti.
4. Mengevaluasi performa model menggunakan metrik regresi.
5. Mengimplementasikan model ke dalam aplikasi web interaktif.

## 02. ✨ Fitur Utama

| Fitur | Deskripsi |
|:---|:---|
| 📊 Dashboard | Menampilkan ringkasan informasi dan statistik data properti. |
| 🔎 Eksplorasi Data | Menyajikan karakteristik dataset melalui visualisasi interaktif. |
| 🧠 Neural Network | Menghasilkan estimasi harga menggunakan model Deep Learning. |
| 🌳 XGBoost | Menghasilkan estimasi harga menggunakan algoritma Ensemble Learning. |
| 📈 Evaluasi Model | Menampilkan hasil pengukuran performa model regresi. |
| 🏠 Prediksi Properti | Memungkinkan pengguna memasukkan karakteristik rumah untuk mendapatkan estimasi harga. |
| ✅ Validasi Input | Memeriksa kesesuaian data sebelum proses prediksi. |

## 03. 🧠 Metode Machine Learning

MarketPulse mengimplementasikan dua model regresi utama.

### A. Neural Network

Neural Network merupakan model Deep Learning yang dibangun menggunakan TensorFlow dan Keras.

**Arsitektur model:**

```text
Input Layer
    |
Dense Layer (256 Neuron, ReLU)
    |
Dropout (0.15)
    |
Dense Layer (128 Neuron, ReLU)
    |
Dropout (0.15)
    |
Dense Layer (64 Neuron, ReLU)
    |
Dropout (0.15)
    |
Dense Layer (32 Neuron, ReLU)
    |
Output Layer (1 Neuron)
    |
Prediksi Harga Properti
```

Konfigurasi pelatihan:
- Framework: TensorFlow & Keras
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Mean Squared Error (MSE)
- Batch Size: 64
- Maximum Epochs: 200
- Early Stopping untuk mengurangi risiko overfitting.

### B. XGBoost Regressor

XGBoost merupakan algoritma Ensemble Learning berbasis Gradient Boosting Decision Trees.

Model ini digunakan untuk mempelajari hubungan antara berbagai karakteristik properti dan harga rumah.

Proses optimasi hyperparameter menggunakan:
- RandomizedSearchCV
- GroupKFold Cross Validation
- Evaluasi berdasarkan Root Mean Squared Error.

### 🔬 Perbandingan Model

| Aspek | Neural Network | XGBoost |
|:---|:---|:---|
| Pendekatan | Deep Learning | Ensemble Learning |
| Arsitektur | Feedforward Neural Network | Gradient Boosted Trees |
| Framework | TensorFlow / Keras | XGBoost |
| Jenis Masalah | Regresi | Regresi |
| Output | Estimasi harga | Estimasi harga |

## 04. ⚙️ Teknologi yang Digunakan

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,sklearn,git,github,vscode" alt="Technology Stack">
</p>

| Teknologi | Fungsi |
|:---|:---|
| Python | Bahasa pemrograman utama |
| TensorFlow & Keras | Pengembangan model Deep Learning |
| XGBoost | Pengembangan model Ensemble Learning |
| Scikit-learn | Preprocessing dan evaluasi model |
| Pandas | Pengolahan dataset |
| NumPy | Komputasi numerik |
| Plotly | Visualisasi data interaktif |
| Streamlit | Pengembangan aplikasi web |
| Joblib | Penyimpanan dan pemuatan model |

## 05. 📂 Struktur Proyek

```text
MarketPulse-MachineLearning/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── prediction.py
│   ├── evaluation.py
│   └── train_model.py
│
├── models/
│   ├── neural_network.keras
│   ├── xgboost.joblib
│   ├── preprocessor.joblib
│   ├── report.json
│   └── test_predictions.csv
│
└── dataset/
    └── housing.csv
```

*Catatan: Struktur di atas merupakan gambaran komponen utama proyek. Sesuaikan dengan file yang benar-benar tersedia di repository.*

## 06. 📊 Evaluasi Model

Untuk mengukur kemampuan model dalam memprediksi harga properti, MarketPulse menggunakan beberapa metrik evaluasi regresi:

| Metrik | Penjelasan |
|:---|:---|
| MAE | Mengukur rata-rata selisih absolut antara nilai aktual dan prediksi. |
| RMSE | Mengukur tingkat kesalahan prediksi dengan penalti lebih besar untuk kesalahan tinggi. |
| R² Score | Mengukur seberapa baik model menjelaskan variasi pada data target. |

Hasil evaluasi disimpan dalam `models/report.json` dan dapat digunakan untuk membandingkan performa Neural Network dan XGBoost.

## 07. 🛠️ Instalasi dan Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/21Mydit/MarketPulse-MachineLearning.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd MarketPulse-MachineLearning
```

### 3. Buat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan environment pada Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Instalasi Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Jalankan Aplikasi

```bash
python -m streamlit run app.py
```

Aplikasi dapat diakses melalui browser:

```text
http://localhost:8501
```

## 08. 🔄 Pelatihan Model

Untuk melakukan pelatihan ulang model, jalankan:

```bash
python -m src.train_model
```

Proses pelatihan akan menjalankan Neural Network dan XGBoost, melakukan evaluasi, serta menyimpan artefak model ke dalam direktori `models/`.

Pastikan dataset dan seluruh dependensi tersedia sebelum menjalankan proses pelatihan.

## 09. 🌐 Deployment

MarketPulse telah diimplementasikan sebagai aplikasi web menggunakan **Streamlit Community Cloud**.

<p align="center">
  <a href="https://marketpulse-machinelearning-nev98c8zjiyrfriyxh4oxz.streamlit.app/">
    <img src="https://img.shields.io/badge/BUKA_MARKETPULSE-Live_Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Buka MarketPulse">
  </a>
</p>

Pengguna dapat mengakses aplikasi secara online tanpa perlu melakukan instalasi Python maupun library Machine Learning secara lokal.

## 10. 🔮 Pengembangan Selanjutnya

Beberapa pengembangan yang berpotensi diterapkan pada MarketPulse:

- Menambahkan algoritma regresi lain sebagai model pembanding.
- Mengembangkan feature engineering untuk meningkatkan kualitas prediksi.
- Menambahkan analisis tren harga properti.
- Memperluas cakupan data berdasarkan wilayah geografis.
- Mengimplementasikan Explainable AI untuk memahami faktor yang memengaruhi hasil prediksi.

---

## 👨‍💻 Informasi Proyek

| Keterangan | Detail |
|:---|:---|
| Nama Proyek | MarketPulse |
| Kategori | Machine Learning & Deep Learning |
| Fokus | Prediksi Harga Rumah dan Properti |
| Bahasa Pemrograman | Python |
| Model | Neural Network & XGBoost |
| Framework Web | Streamlit |
| Deployment | Streamlit Community Cloud |
| Repository | [21Mydit/MarketPulse-MachineLearning](https://github.com/21Mydit/MarketPulse-MachineLearning) |

---

<p align="center">
  <h3>🏡 MarketPulse</h3>
  <strong>Turning Property Data into Smarter Price Predictions.</strong>
  <br>
  <sub>Dikembangkan sebagai proyek Ujian Akhir Praktikum Machine Learning.</sub>
</p>
