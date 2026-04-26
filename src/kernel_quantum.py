# src/kernel_quantum.py

from qiskit.circuit.library import ZZFeatureMap
from qiskit_aer import Aer
from qiskit_machine_learning.kernels import FidelityQuantumKernel


def compute_quantum_kernel(X_train, X_test):

    num_features = X_train.shape[1]

    # Feature map
    feature_map = ZZFeatureMap(feature_dimension=num_features, reps=3)

    # Backend (simulator)
    backend = Aer.get_backend("statevector_simulator")

    # New kernel (no QuantumInstance needed)
    qkernel = FidelityQuantumKernel(feature_map=feature_map)

    # Compute kernel matrices
    K_train = qkernel.evaluate(x_vec=X_train)
    K_test = qkernel.evaluate(x_vec=X_test, y_vec=X_train)

    return K_train, K_test