# MarketPulse: Housing and Property Price Prediction Using Deep Learning and Ensemble Models

## Latar belakang dan tujuan
Harga rumah dipengaruhi banyak faktor sehingga penilaian manual mudah subjektif. MarketPulse menganalisis pasar properti, memprediksi harga, dan membandingkan dua model.

## Dataset
[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction): 21.613 baris, 21 kolom, target `price` (USD). Tanpa missing value dan baris duplikat; 177 baris memiliki `id` berulang (penjualan ulang).

## Teknologi
Python 3.12, Streamlit, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, XGBoost, Plotly, Matplotlib, Seaborn, Joblib, PDM.

## Instalasi dan menjalankan
Windows (PowerShell):
```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
macOS/Linux: ganti dua baris pertama dengan `python3.12 -m venv .venv` dan `source .venv/bin/activate`.

Alternatif PDM: `pdm install` lalu `pdm run streamlit run app.py`.

Training ulang (opsional): `python -m src.train_model`. Notebook: `notebooks/marketpulse.ipynb` (perlu `pip install ipykernel`).

## Preprocessing
- Split per `id`: train 14,699, validation 2,590, test 4,324.
- Fitur turunan: `is_renovated`, `last_update`, `has_basement`, `living_vs_neighbor`.
- `id` dan `date` tidak dipakai. StandardScaler dan one-hot `zipcode` di-fit hanya pada train (90 fitur).
- Target memakai log harga. Outlier dipertahankan.

## Model
- **Feedforward Neural Network:** Dense 256-128-64-32, ReLU, Dropout 0,15, Adam, EarlyStopping (61 epoch).
- **XGBoost:** RandomizedSearchCV 8 kombinasi, GroupKFold 3. Parameter terbaik: `{'subsample': 0.85, 'n_estimators': 1100, 'min_child_weight': 6, 'max_depth': 7, 'learning_rate': 0.03, 'colsample_bytree': 0.6}`.

## Hasil evaluasi (data test)
| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Neural Network | $73,359 | 20,235,143,168 | $142,250 | 0.8551 |
| XGBoost | $62,736 | 13,016,424,448 | $114,090 | 0.9068 |

XGBoost lebih unggul pada keempat metrik: RMSE 19.8% lebih rendah. Ini wajar pada data tabular, karena model berbasis pohon pandai menangkap pola tidak mulus seperti efek lokasi.

## Screenshot
Simpan gambar di `assets/` lalu tautkan di sini.

## Link deployment
Isi setelah aplikasi online di Streamlit Community Cloud.
