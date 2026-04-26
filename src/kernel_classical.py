from sklearn.metrics.pairwise import rbf_kernel
import numpy as np

def compute_classical_kernel(X_train, X_test):

    gamma = 1 / (X_train.shape[1] * (np.var(X_train) + 1e-8))

    K_train = rbf_kernel(X_train, X_train, gamma=gamma)
    K_test  = rbf_kernel(X_test, X_train, gamma=gamma)

    return K_train, K_test