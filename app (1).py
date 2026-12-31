import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Turbofan RUL Predictor", layout="wide")

class RULRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2, cell="lstm"):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)

@st.cache_resource
def load_model(path="best_lstm_rul.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = RULRegressor(ckpt["input_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt

st.title("Remaining Useful Life (RUL) Predictor — NASA C-MAPSS FD001")
st.write("PyTorch LSTM trained with asymmetric loss to penalize risky late failure predictions.")

# Headline metrics from evaluation
c1, c2, c3, c4 = st.columns(4)
c1.metric("LSTM Test RMSE", "14.69 cycles", "-0.07 vs Ridge")
c2.metric("LSTM NASA Score", "337.3", "-38.7 vs Ridge")
c3.metric("Ridge Test RMSE", "14.76 cycles")
c4.metric("Ridge NASA Score", "376.0")

try:
    st.image("rul_comparison.png", caption="True RUL vs. Ridge Baseline vs. LSTM (FD001 Test Set)")
except Exception:
    pass

model, ckpt = load_model()
feature_cols = ckpt["feature_cols"]
seq_len = ckpt["seq_len"]
rul_cap = ckpt["rul_cap"]

st.subheader("Run Inference on Uploaded Telemetry")
uploaded_test = st.file_uploader("Upload test_FD001.txt (space-separated, 26 columns)", type=["txt"])
uploaded_rul = st.file_uploader("Optional: Upload RUL_FD001.txt for accuracy check", type=["txt"])
drop_rate = st.slider("Simulate Sensor Dropout Rate (%)", 0, 30, 0, step=5) / 100.0

if uploaded_test is not None:
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(uploaded_test, sep=r"\s+", header=None, names=cols)

    sc = StandardScaler()
    df[feature_cols] = sc.fit_transform(df[feature_cols])

    X, units = [], []
    for unit, g in df.groupby("unit"):
        arr = g[feature_cols].to_numpy(dtype=np.float32)
        if len(arr) >= seq_len:
            X.append(arr[-seq_len:])
        else:
            pad = np.repeat(arr[:1], seq_len - len(arr), axis=0)
            X.append(np.vstack([pad, arr]))
        units.append(unit)
    X = np.array(X, dtype=np.float32)

    if drop_rate > 0:
        rng = np.random.default_rng(42)
        mask = (rng.random(X.shape) >= drop_rate).astype(np.float32)
        X = X * mask

    with torch.no_grad():
        preds = np.clip(model(torch.tensor(X)).numpy(), 0, rul_cap)

    res = pd.DataFrame({"Engine Unit": units, "Predicted RUL (cycles)": np.round(preds, 1)})
    if uploaded_rul is not None:
        true_rul = pd.read_csv(uploaded_rul, sep=r"\s+", header=None, names=["True RUL"]).iloc[:len(res)]
        res["True RUL (capped)"] = np.minimum(true_rul["True RUL"].values, rul_cap)
        rmse = float(np.sqrt(np.mean((res["True RUL (capped)"] - preds) ** 2)))
        st.info(f"Uploaded file RMSE (at {int(drop_rate*100)}% dropout): **{rmse:.2f} cycles**")

    st.dataframe(res, use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(res["Engine Unit"], res["Predicted RUL (cycles)"], label="Predicted RUL")
    if "True RUL (capped)" in res.columns:
        ax.plot(res["Engine Unit"], res["True RUL (capped)"], color="orange", linewidth=2, label="True RUL")
    ax.set_xlabel("Engine Unit")
    ax.set_ylabel("Cycles Remaining")
    ax.legend()
    st.pyplot(fig)
