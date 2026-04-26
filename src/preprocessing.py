import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA


def preprocess_data(df, config):

    drop_cols = ["Samples", "BM.PB", "Gender", "Source", "tissue.mf", "cancer"]

    X = df.drop(columns=drop_cols)
    y = df["cancer"]

    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(0)

    le = LabelEncoder()
    y = le.fit_transform(y)

    # ----------- SPLIT (TRAIN + TEST) -----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    # ----------- SCALING -----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ----------- PCA -----------
    pca = PCA(n_components=config.PCA_COMPONENTS)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # ----------- QUANTUM SCALING -----------
    X_min = X_train_pca.min()
    X_max = X_train_pca.max()

    X_train_q = np.pi * (X_train_pca - X_min) / (X_max - X_min + 1e-8)
    X_test_q  = np.pi * (X_test_pca - X_min) / (X_max - X_min + 1e-8)

    return X_train_pca, X_test_pca, X_train_q, X_test_q, y_train, y_test