import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2


def get_backends():
    ideal_sim = AerSimulator()
    hw_backend = FakeManilaV2()
    noisy_sim = AerSimulator.from_backend(hw_backend)
    return ideal_sim, hw_backend, noisy_sim


def build_quantum_neuron(features, weights, scale_factor=1):
    if scale_factor not in (1, 3, 5):
        raise ValueError("scale_factor must be 1, 3, or 5")

    n_qubits = 4
    qc = QuantumCircuit(n_qubits, 1)

    def apply_layer(circuit):
        for i in range(n_qubits):
            circuit.ry(float(features[i]) * np.pi, i)
        for i in range(n_qubits):
            circuit.rz(float(weights[i]) * np.pi, i)
        for i in range(n_qubits - 1):
            circuit.cx(i, i + 1)
        circuit.ry(float(weights[-1]) * np.pi, n_qubits - 1)

    def apply_inverse(circuit):
        circuit.ry(-float(weights[-1]) * np.pi, n_qubits - 1)
        for i in reversed(range(n_qubits - 1)):
            circuit.cx(i, i + 1)
        for i in range(n_qubits):
            circuit.rz(-float(weights[i]) * np.pi, i)
        for i in range(n_qubits):
            circuit.ry(-float(features[i]) * np.pi, i)

    apply_layer(qc)
    folds = (scale_factor - 1) // 2
    for _ in range(folds):
        qc.barrier()
        apply_inverse(qc)
        qc.barrier()
        apply_layer(qc)

    qc.measure(n_qubits - 1, 0)
    return qc


def execute_firing_prob(features, weights, backends, mode="ideal", scale_factor=1, shots=1024):
    ideal_sim, hw_backend, noisy_sim = backends
    qc = build_quantum_neuron(features, weights, scale_factor=scale_factor)

    if mode == "ideal":
        t_qc = transpile(qc, ideal_sim)
        counts = ideal_sim.run(t_qc, shots=shots).result().get_counts()
    elif mode == "noisy":
        t_qc = transpile(qc, hw_backend, optimization_level=2)
        counts = noisy_sim.run(t_qc, shots=shots).result().get_counts()
    else:
        raise ValueError("mode must be 'ideal' or 'noisy'")

    return counts.get("1", 0) / shots, t_qc


def run_zne_mitigation(features, weights, backends, shots=1024):
    scales = [1, 3, 5]
    noisy_probs = []
    for s in scales:
        p, _ = execute_firing_prob(features, weights, backends, mode="noisy", scale_factor=s, shots=shots)
        noisy_probs.append(p)
    slope, intercept = np.polyfit(scales, noisy_probs, 1)
    zne_prob = float(np.clip(intercept, 0.0, 1.0))
    return scales, noisy_probs, zne_prob, float(slope)
