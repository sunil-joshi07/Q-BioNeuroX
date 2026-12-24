import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.benchmarks import train_and_benchmark
from src.quantum_core import execute_firing_prob, get_backends, run_zne_mitigation

st.set_page_config(page_title="Q-BioNeuroX | Hardware-Aware Lab", page_icon="⚛️", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background-color: #070b14; color: #e2e8f0; }
      .card {
        background: linear-gradient(135deg, #0f172a 0%, #172554 100%);
        border: 1px solid #38bdf855;
        border-radius: 12px;
        padding: 14px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_backends():
    return get_backends()


@st.cache_data
def cached_benchmark(_backends):
    return train_and_benchmark(_backends)


backends = cached_backends()
bench = cached_benchmark(backends)
weights = bench["opt_weights"]

st.title("⚛️ Q-BioNeuroX: Hardware-Aware Quantum Neuromorphic Lab")
st.caption("Modular architecture • FakeManilaV2 noise • Zero-Noise Extrapolation (ZNE) • Honest ML vs Quantum benchmarks")

with st.sidebar:
    st.header("Dendritic Biomarker Inputs")
    stimuli = [st.slider(name, 0.0, 1.0, 0.70, 0.02) for name in bench["feature_names"]]
    shots = st.select_slider("Shots", options=[512, 1024, 2048], value=1024)

ideal_p, _ = execute_firing_prob(stimuli, weights, backends, mode="ideal", shots=shots)
noisy_p, t_qc = execute_firing_prob(stimuli, weights, backends, mode="noisy", shots=shots)
scales, raw_zne, zne_p, slope = run_zne_mitigation(stimuli, weights, backends, shots=shots)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ideal P(|1⟩)", f"{ideal_p:.1%}")
c2.metric("Noisy HW P(|1⟩)", f"{noisy_p:.1%}")
c3.metric("ZNE Mitigated", f"{zne_p:.1%}")
c4.metric("Transpiled Depth", t_qc.depth())
c5.metric("ZNE Slope", f"{slope:.3f}")

tab1, tab2, tab3 = st.tabs(["📉 ZNE & Gate Overhead", "📊 Honest Benchmarks", "⚠️ Limitations & Engineering Notes"])

with tab1:
    col1, col2 = st.columns([1.4, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=scales, y=raw_zne, mode="lines+markers", name="Folded Noisy Samples"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[zne_p, raw_zne[0]], mode="lines", name="Linear Extrapolation"))
        fig.add_trace(go.Scatter(x=[0], y=[ideal_p], mode="markers", name="Ideal Target"))
        fig.update_layout(template="plotly_dark", height=400, xaxis_title="Noise Scale λ", yaxis_title="P(|1⟩)")
        st.plotly_chart(fig, width="stretch")
    with col2:
        ops = dict(t_qc.count_ops())
        df_ops = pd.DataFrame({"Gate": list(ops.keys()), "Count": list(ops.values())})
        st.dataframe(df_ops, width="stretch")
        st.metric("Noisy MAE vs Ideal", f"{bench['noisy_mae']:.3f}")
        st.metric("ZNE MAE vs Ideal", f"{bench['zne_mae']:.3f}")

with tab2:
    df_bench = pd.DataFrame(
        {
            "Model": [
                "Random Forest (Classical)",
                "Logistic Regression (Classical)",
                "Quantum Neuron (Ideal)",
                "Quantum Neuron (ZNE Mitigated)",
                "Quantum Neuron (Noisy HW)",
            ],
            "Accuracy": [
                bench["rf_acc"],
                bench["lr_acc"],
                bench["q_ideal_acc"],
                bench["q_zne_acc"],
                bench["q_noisy_acc"],
            ],
        }
    )
    fig_b = go.Figure(
        go.Bar(
            x=df_bench["Model"],
            y=df_bench["Accuracy"] * 100,
            text=[f"{v:.1%}" for v in df_bench["Accuracy"]],
            textposition="auto",
        )
    )
    fig_b.update_layout(template="plotly_dark", height=400, yaxis_title="Accuracy (%)")
    st.plotly_chart(fig_b, width="stretch")
    st.dataframe(df_bench, width="stretch")

with tab3:
    st.markdown(
        """
        - **Why classical baselines still win on small tabular data:** NISQ shot noise + limited qubit count restrict expressivity compared to mature tree/linear models.
        - **Cost of ZNE:** Gate folding multiplies circuit depth (`λ = 1, 3, 5`), which increases decoherence risk and can amplify variance if shots are too low.
        - **Next real engineering step:** Replace `FakeManilaV2` with live IBM Quantum Runtime calibration snapshots and run cross-validation across multiple seeds.
        """
    )
