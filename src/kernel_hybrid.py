def compute_hybrid_kernel(Kc_train, Kc_test, Kq_train, Kq_test, alpha):

    K_train = alpha * Kq_train + (1 - alpha) * Kc_train
    K_test  = alpha * Kq_test  + (1 - alpha) * Kc_test

    return K_train, K_test