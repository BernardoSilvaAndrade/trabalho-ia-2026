"""Parte 1: metricas (acuracia, precisao, revocacao e F1 macro) e matriz de confusao."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# Mesmas metricas na validacao cruzada (nomes do scikit-learn) e no teste
SCORING = {
    "acuracia": "accuracy",
    "precisao_macro": "precision_macro",
    "revocacao_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def evaluate(model, X_test, y_test):
    """Devolve as quatro metricas de um modelo ja ajustado em um conjunto de dados."""
    y_pred = model.predict(X_test)
    return {
        "acuracia": accuracy_score(y_test, y_pred),
        "precisao_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "revocacao_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }


def plot_confusion(model, X_test, y_test, title, path):
    """Salva a matriz de confusao (contagens absolutas) de um modelo ajustado."""
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, ax=ax, cmap="Blues", colorbar=False,
        xticks_rotation=90, text_kw={"fontsize": 7},
    )
    ax.set_title(title)
    ax.set_xlabel("Cultura prevista")
    ax.set_ylabel("Cultura verdadeira")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
