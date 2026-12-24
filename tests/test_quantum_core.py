from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.quantum_core import build_quantum_neuron


def test_folding_increases_depth():
    features = [0.2, 0.5, 0.7, 0.9]
    weights = [0.1, -0.3, 0.4, -0.2, 0.6]

    qc1 = build_quantum_neuron(features, weights, scale_factor=1)
    qc3 = build_quantum_neuron(features, weights, scale_factor=3)
    qc5 = build_quantum_neuron(features, weights, scale_factor=5)

    assert qc1.depth() < qc3.depth() < qc5.depth()
