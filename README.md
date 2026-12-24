# Q-BioNeuroX (Modular Hardware-Aware Quantum Lab)

- Core Modules: src/quantum_core.py (circuit + FakeManilaV2 + ZNE), src/benchmarks.py (classical vs quantum + MAE recovery).
- Testing & CI: tests/test_quantum_core.py + .github/workflows/ci.yml (pytest).
- Honest Evaluation: Tracks both accuracy and noise-recovery MAE (noisy_mae vs zne_mae), plus circuit-depth cost.

## Run
pip install -r requirements.txt
pytest -q
streamlit run app.py
