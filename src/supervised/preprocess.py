"""Leitura da base e divisao treino/teste, usadas pelas Partes 1 e 2."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CSV = Path(__file__).resolve().parents[2] / "data" / "raw" / "Crop_recommendation.csv"
TARGET = "label"
SEED = 42


def load_split():
    """Devolve X_train, X_test, y_train, y_test (80/20, estratificado)."""
    df = pd.read_csv(CSV)
    return train_test_split(
        df.drop(columns=TARGET), df[TARGET],
        test_size=0.2, stratify=df[TARGET], random_state=SEED,
    )
