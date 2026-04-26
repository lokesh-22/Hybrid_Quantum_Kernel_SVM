import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from pymoo.core.problem import Problem


class HybridKernelOptimization(Problem):

    def __init__(self, Kc_train, Kc_val, Kq_train, Kq_val, y_train, y_val):
        super().__init__(n_var=1, n_obj=2, xl=0.0, xu=1.0)

        self.Kc_train = Kc_train
        self.Kc_val = Kc_val
        self.Kq_train = Kq_train
        self.Kq_val = Kq_val
        self.y_train = y_train
        self.y_val = y_val

    def _evaluate(self, X, out, *args, **kwargs):

        f1 = []
        f2 = []

        for alpha in X:

            alpha = alpha[0]

            K_train = alpha * self.Kq_train + (1 - alpha) * self.Kc_train
            K_val   = alpha * self.Kq_val   + (1 - alpha) * self.Kc_val

            model = SVC(kernel='precomputed', C=10)
            model.fit(K_train, self.y_train)

            y_pred = model.predict(K_val)
            acc = accuracy_score(self.y_val, y_pred)
            
            print(f"Alpha: {alpha:.4f}, Validation Accuracy: {acc:.4f}")

            f1.append(1 - acc)

            complexity = np.sum(model.n_support_) / len(self.y_train)
            f2.append(complexity)

        out["F"] = np.column_stack([f1, f2])