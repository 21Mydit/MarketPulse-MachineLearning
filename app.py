"""MarketPulse: dashboard analisis dan prediksi harga properti."""
from datetime import datetime
import pandas as pd
import streamlit as st

from src import visualization as viz
from src.prediction import load_artifacts, predict_price, validate
from src.preprocessing import ROOT, load_data, outlier_summary

st.set_page_config(page_title="MarketPulse", page_icon="🏙️", layout="wide")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text()}</style>", unsafe_allow_html=True)
data = st.cache_data(load_data)
artifacts = st.cache_resource(load_artifacts)
df = data()


def header(title, sub):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{sub}</p></div>", unsafe_allow_html=True)


def cards(items):
    html = "".join(f"<div class='card'><span>{k}</span><b>{v}</b></div>" for k, v in items)
    st.markdown(f"<div class='grid'>{html}</div>", unsafe_allow_html=True)


def chart(fig):
    st.plotly_chart(fig, width="stretch", theme=None)


def overview():
    header("Overview Dashboard", "Ringkasan pasar properti King County, Washington (2014–2015)")
    cards([("Total transaksi", f"{len(df):,}"), ("Rata-rata harga", f"${df.price.mean():,.0f}"),
           ("Harga tertinggi", f"${df.price.max():,.0f}"),
           ("Harga terendah", f"${df.price.min():,.0f}")])
    a, b = st.columns(2)
    with a:
        chart(viz.price_hist(df))
    with b:
        chart(viz.area_scatter(df))
    st.subheader("Karakteristik properti (median)")
    cards([("Kamar tidur", f"{df.bedrooms.median():.0f}"),
           ("Kamar mandi", f"{df.bathrooms.median():.2f}"),
           ("Luas bangunan", f"{df.sqft_living.median():,.0f} sqft"),
           ("Tahun dibangun", f"{df.yr_built.median():.0f}")])
    st.info(f"Dataset: kc_house_data.csv · {df.shape[0]:,} baris · {df.shape[1]} kolom · "
            f"{int(df.isna().sum().sum())} missing value · {int(df.duplicated().sum())} duplikat")


def reset_form():
    for key in [k for k in st.session_state if k.startswith("f_")]:
        del st.session_state[key]


def prediction():
    header("AI Price Prediction", "Estimasi nilai properti dengan dua model AI")
    art = artifacts()
    model = st.radio("Model utama", ["XGBoost", "Neural Network"], horizontal=True)
    m = art["report"]["metrics"][model]
    st.caption(f"Model aktif: {model} · R² test {m['R2']:.3f} · MAE ${m['MAE']:,.0f}")
    a, b, c = st.columns(3)

    def num(col, label, name, step=1, tip=None):
        s = df[name]
        cast = float if step != 1 else int
        return col.number_input(label, cast(s.min()), cast(s.max()), cast(s.median()),
                                cast(step), key=f"f_{name}", help=tip)

    f = {
        "bedrooms": num(a, "Kamar tidur", "bedrooms"),
        "bathrooms": num(a, "Kamar mandi", "bathrooms", 0.25, "0.5 = toilet tanpa shower"),
        "floors": num(a, "Jumlah lantai", "floors", 0.5),
        "sqft_living": num(a, "Luas bangunan (sqft)", "sqft_living", tip="1 m² ≈ 10,76 sqft"),
        "sqft_lot": num(a, "Luas tanah (sqft)", "sqft_lot"),
        "sqft_basement": num(a, "Luas basement (sqft)", "sqft_basement"),
        "condition": b.slider("Kondisi rumah", 1, 5, 3, key="f_condition", help="5 = sangat baik"),
        "grade": b.slider("Grade", 1, 13, 7, key="f_grade", help="Mutu konstruksi dan desain"),
        "view": b.slider("Kualitas pemandangan", 0, 4, 0, key="f_view"),
        "waterfront": int(b.toggle("Menghadap perairan", key="f_waterfront")),
        "yr_built": num(b, "Tahun pembangunan", "yr_built"),
        "yr_renovated": b.number_input("Tahun renovasi (0 = belum)", 0, 2015, 0, key="f_ren"),
    }
    zips = sorted(df.zipcode.unique())
    f["zipcode"] = c.selectbox("Kode pos (lokasi)", zips, key="f_zip")
    area = df[df.zipcode == f["zipcode"]].median(numeric_only=True)
    for name in ["lat", "long", "sqft_living15", "sqft_lot15"]:
        f[name] = float(area[name])
    f["sqft_above"] = f["sqft_living"] - f["sqft_basement"]
    c.caption("Koordinat dan luas rumah tetangga diisi dari median kode pos terpilih.")

    go = c.button("Predict Price", type="primary", width="stretch")
    c.button("Reset input", on_click=reset_form, width="stretch")
    if go:
        errors = validate(f)
        for e in errors:
            st.error(e)
        if not errors:
            with st.spinner("Model sedang menghitung..."):
                result = predict_price(art, f)
            st.session_state.last = (f, result)
            st.session_state.setdefault("history", []).append(
                {"waktu": datetime.now().strftime("%H:%M:%S"),
                 **{k: round(v) for k, v in result.items()}, **f})
            st.toast("Prediksi berhasil", icon="✅")
    if "last" in st.session_state:
        spec, result = st.session_state.last
        st.markdown(f"<div class='price'><span>Estimasi {model}</span>"
                    f"<b>${result[model]:,.0f}</b></div>", unsafe_allow_html=True)
        diff = abs(result["XGBoost"] - result["Neural Network"])
        cards([(k, f"${v:,.0f}") for k, v in result.items()] + [("Selisih model", f"${diff:,.0f}")])
        with st.expander("Spesifikasi properti pada prediksi terakhir"):
            st.dataframe(pd.DataFrame([spec]).T.rename(columns={0: "nilai"}), width="stretch")
    if st.session_state.get("history"):
        st.subheader("Riwayat prediksi")
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width="stretch", hide_index=True)
        st.download_button("Download hasil prediksi (CSV)", hist.to_csv(index=False),
                           "prediksi_marketpulse.csv", "text/csv")


def analytics():
    header("Market Analytics", "Pola harga berdasarkan data transaksi asli")
    zips = st.multiselect("Filter kode pos", sorted(df.zipcode.unique()))
    d = df[df.zipcode.isin(zips)] if zips else df
    tabs = st.tabs(["Harga & luas", "Kamar", "Kondisi & grade", "Lokasi"])
    with tabs[0]:
        chart(viz.price_hist(d))
        chart(viz.area_scatter(d))
    with tabs[1]:
        chart(viz.median_bar(d, "bedrooms", "Median harga per jumlah kamar tidur"))
        chart(viz.median_bar(d, "bathrooms", "Median harga per jumlah kamar mandi"))
    with tabs[2]:
        chart(viz.median_bar(d, "condition", "Median harga per kondisi"))
        chart(viz.median_bar(d, "grade", "Median harga per grade"))
    with tabs[3]:
        chart(viz.location_map(d))
        chart(viz.median_bar(d.astype({"zipcode": str}), "zipcode", "Median harga per kode pos"))


def performance():
    header("Model Performance", "Evaluasi pada data test yang sama untuk kedua model")
    r = artifacts()["report"]
    metrics = r["metrics"]
    pred = pd.read_csv(ROOT / "models" / "test_predictions.csv")
    st.dataframe(pd.DataFrame(metrics).T.style.format(
        {"MAE": "${:,.0f}", "MSE": "{:,.0f}", "RMSE": "${:,.0f}", "R2": "{:.4f}"}), width="stretch")
    for col, name in zip(st.columns(4), ["MAE", "MSE", "RMSE", "R2"]):
        with col:
            chart(viz.metric_bar(metrics, name))
    best = min(metrics, key=lambda k: metrics[k]["RMSE"])
    other = next(k for k in metrics if k != best)
    gain = 100 * (1 - metrics[best]["RMSE"] / metrics[other]["RMSE"])
    st.success(f"Model terbaik menurut RMSE: {best} (R² {metrics[best]['R2']:.4f}), "
               f"RMSE {gain:.1f}% lebih rendah daripada {other}.")
    chart(viz.loss_curve(r["history"]))
    model = st.selectbox("Analisis prediksi untuk", list(metrics))
    chart(viz.actual_vs_pred(pred, model))
    scatter, hist = viz.residuals(pred, model)
    a, b = st.columns(2)
    with a:
        chart(scatter)
    with b:
        chart(hist)
    st.caption(f"Data: {r['split']} · fitur setelah encoding: {r['n_features']}")


def explorer():
    header("Dataset Explorer", "Jelajahi, saring, dan unduh data")
    query = st.text_input("Cari (semua kolom)")
    cols = st.multiselect("Kolom ditampilkan", list(df.columns), list(df.columns))
    low, high = st.slider("Rentang harga (USD)", int(df.price.min()), int(df.price.max()),
                          (int(df.price.min()), int(df.price.max())))
    d = df[df.price.between(low, high)]
    if query:
        text = d.astype(str)
        d = d[text.apply(lambda s: s.str.contains(query, case=False, regex=False)).any(axis=1)]
    d = d[cols or list(df.columns)]
    st.caption(f"{len(d):,} baris")
    st.dataframe(d, width="stretch", hide_index=True)
    st.download_button("Download CSV", d.to_csv(index=False), "marketpulse_data.csv", "text/csv")
    st.subheader("Statistik deskriptif")
    st.dataframe(df.describe().T, width="stretch")
    a, b = st.columns(2)
    a.subheader("Tipe data")
    a.dataframe(pd.DataFrame({"tipe": df.dtypes.astype(str), "missing": df.isna().sum()}),
                width="stretch")
    b.subheader("Outlier (IQR)")
    b.dataframe(outlier_summary(df), width="stretch", hide_index=True)


def about():
    header("About Project", "MarketPulse: Housing and Property Price Prediction Using "
           "Deep Learning and Ensemble Models")
    st.markdown("""
**Latar belakang.** Harga rumah dipengaruhi banyak faktor sekaligus, sehingga penilaian manual
mudah subjektif.

**Tujuan.** Menganalisis pasar properti, memprediksi harga, dan membandingkan dua pendekatan model.

**Dataset.** House Sales in King County, USA (Kaggle): 21.613 transaksi, 21 kolom, harga dalam USD.

**Model.** Feedforward Neural Network (lapisan Dense 256-128-64-32, ReLU, Dropout, Adam,
EarlyStopping) dan XGBoost Regressor (gradient boosting dengan RandomizedSearchCV).
Keduanya memprediksi log harga.

**Teknologi.** Python, Streamlit, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, XGBoost, Plotly,
Matplotlib, Seaborn, Joblib.

**Pengembangan.** Proyek UAP Pembelajaran Mesin, Laboratorium Informatika, Universitas
Muhammadiyah Malang.

**Batasan.** Estimasi hanya berlaku untuk pasar King County periode 2014–2015.""")


PAGES = {"◧ Overview Dashboard": overview, "✦ AI Price Prediction": prediction,
         "◔ Market Analytics": analytics, "◎ Model Performance": performance,
         "▤ Dataset Explorer": explorer, "ⓘ About Project": about}
st.sidebar.markdown("<div class='brand'>Market<em>Pulse</em></div>", unsafe_allow_html=True)
PAGES[st.sidebar.radio("Navigasi", list(PAGES), label_visibility="collapsed")]()
