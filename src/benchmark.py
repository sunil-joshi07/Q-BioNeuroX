import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from src.quantum_core import execute_firing_prob, run_zne_mitigation


def train_and_benchmark(backends):
    data = load_breast_cancer()
    feature_names = list(data.feature_names[:4])
    X = MinMaxScaler().fit_transform(data.data[:, :4])
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    lr = LogisticRegression(max_iter=500, random_state=42).fit(X_train, y_train)

    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    lr_acc = accuracy_score(y_test, lr.predict(X_test))

    sub_X, sub_y = X_train[:36], y_train[:36]

    def loss_fn(params):
        preds = [
            execute_firing_prob(x_i, params, backends, mode="ideal", shots=256)[0]
            for x_i in sub_X
        ]
        preds = np.clip(preds, 1e-6, 1 - 1e-6)
        return -np.mean(sub_y * np.log(preds) + (1 - sub_y) * np.log(1 - preds))

    init_weights = np.array([0.5, -0.4, 0.7, -0.3, 0.2])
    res = minimize(loss_fn, init_weights, method="COBYLA", options={"maxiter": 30})
    opt_weights = res.x

    eval_X = X_test[:30]
    eval_y = y_test[:30]

    q_ideal_preds, q_noisy_preds, q_zne_preds = [], [], []
    ideal_probs, noisy_probs, zne_probs = [], [], []

    for x_i in eval_X:
        p_id, _ = execute_firing_prob(x_i, opt_weights, backends, mode="ideal", shots=512)
        p_ns, _ = execute_firing_prob(x_i, opt_weights, backends, mode="noisy", shots=512)
        _, _, p_zne, _ = run_zne_mitigation(x_i, opt_weights, backends, shots=256)

        ideal_probs.append(p_id)
        noisy_probs.append(p_ns)
        zne_probs.append(p_zne)

        q_ideal_preds.append(1 if p_id >= 0.5 else 0)
        q_noisy_preds.append(1 if p_ns >= 0.5 else 0)
        q_zne_preds.append(1 if p_zne >= 0.5 else 0)

    noisy_mae = float(np.mean(np.abs(np.array(ideal_probs) - np.array(noisy_probs))))
    zne_mae = float(np.mean(np.abs(np.array(ideal_probs) - np.array(zne_probs))))

    return {
        "feature_names": feature_names,
        "opt_weights": opt_weights,
        "rf_acc": rf_acc,
        "lr_acc": lr_acc,
        "q_ideal_acc": accuracy_score(eval_y, q_ideal_preds),
        "q_noisy_acc": accuracy_score(eval_y, q_noisy_preds),
        "q_zne_acc": accuracy_score(eval_y, q_zne_preds),
        "noisy_mae": noisy_mae,
        "zne_mae": zne_mae,
    }
