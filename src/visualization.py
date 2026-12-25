"""Grafik Plotly dengan tema MarketPulse."""
import plotly.express as px
import plotly.graph_objects as go

COLORS = {"Neural Network": "#22D3EE", "XGBoost": "#3B82F6"}


def style(fig, title):
    fig.update_layout(title=title, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_family="Plus Jakarta Sans",
                      margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


def price_hist(df):
    fig = px.histogram(df, x="price", nbins=80, color_discrete_sequence=["#3B82F6"])
    return style(fig, "Distribusi harga (USD)")


def area_scatter(df):
    fig = px.scatter(df, x="sqft_living", y="price", color="grade", opacity=0.5,
                     color_continuous_scale="ice", render_mode="webgl")
    return style(fig, "Luas bangunan (sqft) vs harga")


def median_bar(df, col, title):
    g = df.groupby(col, as_index=False).agg(median=("price", "median"), jumlah=("price", "size"))
    fig = px.bar(g, x=col, y="median", hover_data=["jumlah"], color_discrete_sequence=["#22D3EE"])
    return style(fig, title)


def location_map(df):
    fig = px.scatter_map(df, lat="lat", lon="long", color="price", zoom=8.5, height=520,
                         range_color=(df.price.quantile(0.02), df.price.quantile(0.95)),
                         color_continuous_scale="turbo", map_style="carto-darkmatter")
    return style(fig, "Sebaran lokasi dan harga")


def metric_bar(metrics, name):
    fig = go.Figure(go.Bar(x=list(metrics), y=[m[name] for m in metrics.values()],
                           marker_color=[COLORS[k] for k in metrics]))
    return style(fig, name)


def loss_curve(history):
    fig = go.Figure([go.Scatter(y=history["loss"], name="Training loss"),
                     go.Scatter(y=history["val_loss"], name="Validation loss")])
    return style(fig, "Training history Neural Network (MSE)")


def actual_vs_pred(pred, model):
    fig = px.scatter(pred, x="actual", y=model, opacity=0.4, render_mode="webgl",
                     color_discrete_sequence=[COLORS[model]])
    top = pred[["actual", model]].max().max()
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dash", color="white"))
    return style(fig, f"Actual vs Predicted: {model}")


def residuals(pred, model):
    res = pred["actual"] - pred[model]
    scatter = px.scatter(x=pred[model], y=res, opacity=0.4, render_mode="webgl",
                         labels={"x": "Prediksi", "y": "Residual"},
                         color_discrete_sequence=[COLORS[model]])
    scatter.add_hline(y=0, line_dash="dash")
    hist = px.histogram(x=res, nbins=80, labels={"x": "Residual"},
                        color_discrete_sequence=[COLORS[model]])
    return style(scatter, f"Residual: {model}"), style(hist, "Distribusi residual")
