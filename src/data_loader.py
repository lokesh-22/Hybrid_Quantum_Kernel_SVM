# src/data_loader.py

import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    
    print("Shape:", df.shape)
    print("Columns:", df.columns[:5], "...")
    
    return df