# src/model_classical.py

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


def train_classical_svm(X_train, y_train):
    model = SVC(kernel='rbf')
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("\n✅ Classical SVM Accuracy:", acc)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return acc