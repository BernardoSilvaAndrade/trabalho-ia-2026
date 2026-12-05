"""Parte 1: ajusta os cinco modelos com GridSearchCV (5 folds, so no treino).

Protocolo comum a todos os modelos:
- divisao treino/teste 80/20 estratificada com semente 42 (preprocess.load_split);
- busca em grade com StratifiedKFold(5, shuffle=True, random_state=42) so no treino;
- escalonamento dentro do Pipeline, ajustado apenas nos folds de treino;
- o melhor modelo de cada grade (maior F1 macro na validacao cruzada) e
  reajustado no treino inteiro e avaliado uma unica vez no teste.

Saidas em results/tables (parte1_*.csv, arvore_regras.txt) e results/figures (parte1_*.png).
"""
import time
import unicodedata
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.supervised.evaluate import SCORING, evaluate, plot_confusion
from src.supervised.preprocess import SEED, load_split

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SCALERS = {"nenhum": "passthrough", "padronizacao": StandardScaler(), "minmax": MinMaxScaler()}


def models():
    """Pipeline e grade de cada modelo. A etapa 'scaler' e parte da busca no KNN e no SVM."""
    return {
        # Arvores dividem por limiares de um atributo por vez: escala nao muda nada
        "Árvore de Decisão": (
            Pipeline([("model", DecisionTreeClassifier(random_state=SEED))]),
            {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [3, 5, 8, 12, None],
                "model__min_samples_leaf": [1, 5, 10],
            },
        ),
        # Distancia euclidiana: sem escala, chuva (ate ~300 mm) domina pH (3,5 a 10)
        "KNN": (
            Pipeline([("scaler", "passthrough"), ("model", KNeighborsClassifier())]),
            {
                "scaler": list(SCALERS.values()),
                "model__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31],
                "model__weights": ["uniform", "distance"],
            },
        ),
        # Kernel RBF tambem usa distancias; o linear depende da escala na margem
        "SVM": (
            Pipeline([("scaler", "passthrough"), ("model", SVC(random_state=SEED))]),
            [
                {
                    "scaler": [SCALERS["nenhum"], SCALERS["padronizacao"]],
                    "model__kernel": ["linear"],
                    "model__C": [0.1, 1, 10, 100],
                },
                {
                    "scaler": [SCALERS["nenhum"], SCALERS["padronizacao"]],
                    "model__kernel": ["rbf"],
                    "model__C": [0.1, 1, 10, 100],
                    "model__gamma": ["scale", 0.01, 0.1, 1],
                },
            ],
        ),
        "Random Forest": (
            Pipeline([("model", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
            {
                "model__n_estimators": [25, 50, 100, 300],
                "model__max_depth": [3, 6, None],
                "model__max_features": ["sqrt", None],
            },
        ),
        # Base fraca = arvore rasa; testamos tocos (profundidade 1) e arvores de profundidade 3
        "AdaBoost": (
            Pipeline([("model", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED))]),
            {
                "model__estimator__max_depth": [1, 3],
                "model__n_estimators": [25, 50, 100, 200],
                "model__learning_rate": [0.1, 0.5, 1.0],
            },
        ),
    }


def slug(name):
    """'Árvore de Decisão' -> 'arvore_de_decisao' (nome de arquivo sem acentos)."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return ascii_name.lower().replace(" ", "_")


def plot_importances(tree, forest, features):
    """Importancia (reducao media de impureza) dos atributos na arvore e na floresta."""
    table = pd.DataFrame({
        "Árvore de Decisão": tree.feature_importances_,
        "Random Forest": forest.feature_importances_,
    }, index=features).sort_values("Random Forest")
    table.to_csv(TABLES / "parte1_importancias.csv", index_label="atributo")
    ax = table.plot.barh(figsize=(7, 4.5))
    ax.set_title("Importância dos atributos (redução média da impureza de Gini)")
    ax.set_xlabel("Importância relativa (soma = 1)")
    ax.set_ylabel("Atributo")
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / "parte1_importancias.png", dpi=150)
    plt.close(ax.figure)


def scaler_name(step):
    if isinstance(step, StandardScaler):
        return "padronizacao"
    if isinstance(step, MinMaxScaler):
        return "minmax"
    return "nenhum"


def describe(params):
    """Texto curto com os hiperparametros escolhidos."""
    out = []
    for key, value in params.items():
        name = key.replace("model__estimator__", "base_").replace("model__", "")
        out.append(f"{name}={scaler_name(value) if key == 'scaler' else value}")
    return "; ".join(out)


def grid_table(name, search):
    """Resultados de todas as combinacoes da grade (media e desvio nos 5 folds)."""
    cv = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({
        # None vira o texto "None" (sem limite); celula vazia = parametro nao se aplica
        c.removeprefix("param_").removeprefix("model__"):
            ["None" if v is None else (None if v is np.ma.masked else v) for v in cv[c]]
        for c in cv.columns if c.startswith("param_")
    })
    if "scaler" in table:
        table["scaler"] = table["scaler"].map(scaler_name)
    for metric in SCORING:
        table[f"{metric}_media"] = cv[f"mean_test_{metric}"]
        table[f"{metric}_dp"] = cv[f"std_test_{metric}"]
    table["tempo_ajuste_s"] = cv["mean_fit_time"]
    table.insert(0, "modelo", name)
    return table.sort_values("f1_macro_media", ascending=False)


def plot_curves(grids):
    """Graficos de sensibilidade aos hiperparametros (so validacao cruzada no treino)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    knn = grids["KNN"]
    ax = axes[0, 0]
    for scaler, part in knn[knn["weights"] == "uniform"].groupby("scaler"):
        part = part.sort_values("n_neighbors")
        ax.errorbar(part["n_neighbors"].astype(int), part["f1_macro_media"],
                    yerr=part["f1_macro_dp"], marker="o", capsize=3, label=scaler)
    ax.set_title("KNN (pesos uniformes): k e escalonamento")
    ax.set_xlabel("Número de vizinhos k")
    ax.set_ylabel("F1 macro (VC 5 folds)")
    ax.legend(title="Escalonamento")

    svm = grids["SVM"]
    ax = axes[0, 1]
    rbf = svm[(svm["kernel"] == "rbf") & (svm["gamma"] == "scale")]
    for scaler, part in rbf.groupby("scaler"):
        part = part.sort_values("C")
        ax.plot(part["C"].astype(float), part["f1_macro_media"], marker="o", label=f"RBF, {scaler}")
    lin = svm[svm["kernel"] == "linear"]
    for scaler, part in lin.groupby("scaler"):
        part = part.sort_values("C")
        ax.plot(part["C"].astype(float), part["f1_macro_media"], marker="s", linestyle="--",
                label=f"linear, {scaler}")
    ax.set_xscale("log")
    ax.set_title("SVM: C, kernel e escalonamento (gamma='scale')")
    ax.set_xlabel("C (escala log)")
    ax.set_ylabel("F1 macro (VC 5 folds)")
    ax.legend(fontsize=8)

    rf = grids["Random Forest"]
    ax = axes[1, 0]
    rf = rf[rf["max_features"] == "sqrt"].copy()
    rf["max_depth"] = rf["max_depth"].replace("None", "sem limite").astype(str)
    for depth, part in rf.groupby("max_depth"):
        part = part.sort_values("n_estimators")
        ax.plot(part["n_estimators"].astype(int), part["f1_macro_media"], marker="o",
                label=f"profundidade {depth}")
    ax.set_title("Random Forest (max_features='sqrt')")
    ax.set_xlabel("Número de árvores")
    ax.set_ylabel("F1 macro (VC 5 folds)")
    ax.legend()

    ada = grids["AdaBoost"]
    ax = axes[1, 1]
    for (depth, rate), part in ada.groupby(["estimator__max_depth", "learning_rate"]):
        part = part.sort_values("n_estimators")
        ax.plot(part["n_estimators"].astype(int), part["f1_macro_media"], marker="o",
                linestyle="-" if depth == 3 else ":", label=f"base prof. {depth}, taxa {rate}")
    ax.set_title("AdaBoost: estimadores, taxa e árvore base")
    ax.set_xlabel("Número de estimadores")
    ax.set_ylabel("F1 macro (VC 5 folds)")
    ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURES / "parte1_hiperparametros.png", dpi=150)
    plt.close(fig)


def scaling_table(grids):
    """Melhor F1 de VC de KNN e SVM para cada escalonamento: responde a pergunta (c)."""
    rows = []
    for name in ("KNN", "SVM"):
        for scaler, part in grids[name].groupby("scaler"):
            best = part.iloc[0]  # grids ja estao ordenadas por F1
            rows.append({
                "modelo": name, "escalonamento": scaler,
                "f1_macro_media": best["f1_macro_media"], "f1_macro_dp": best["f1_macro_dp"],
                "acuracia_media": best["acuracia_media"],
                "tempo_ajuste_s": best["tempo_ajuste_s"],
            })
    return pd.DataFrame(rows)


def save_tree(tree, features):
    """Regras e figura dos primeiros niveis da melhor arvore (para interpretacao)."""
    (TABLES / "arvore_regras.txt").write_text(
        export_text(tree, feature_names=list(features), max_depth=4, decimals=1))
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(tree, feature_names=list(features), class_names=list(tree.classes_), max_depth=2,
              filled=True, impurity=False, proportion=True, fontsize=8, ax=ax)
    ax.set_title("Árvore de Decisão escolhida: três primeiros níveis "
                 "(proporções das amostras de treino em cada nó)")
    fig.tight_layout()
    fig.savefig(FIGURES / "parte1_arvore.png", dpi=150)
    plt.close(fig)


def main():
    # Configuracoes fracas (ex.: AdaBoost com tocos) deixam classes sem previsao; a precisao
    # dessas classes vale 0, que e o valor correto. O aviso so polui a saida.
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    grids, cv_rows, test_rows, best_models = {}, [], [], {}
    for name, (pipeline, grid) in models().items():
        start = time.perf_counter()
        search = GridSearchCV(pipeline, grid, scoring=SCORING, refit="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)  # so treino: escolha de hiperparametros
        elapsed = time.perf_counter() - start
        grids[name] = grid_table(name, search)
        best_models[name] = search.best_estimator_

        best = search.best_index_
        cv_rows.append({
            "modelo": name,
            "hiperparametros": describe(search.best_params_),
            **{f"{m}_media": search.cv_results_[f"mean_test_{m}"][best] for m in SCORING},
            **{f"{m}_dp": search.cv_results_[f"std_test_{m}"][best] for m in SCORING},
            "combinacoes": len(search.cv_results_["params"]),
            "tempo_busca_s": elapsed,
        })
        # Teste usado uma unica vez, com o modelo ja escolhido
        test_rows.append({"modelo": name, **evaluate(search.best_estimator_, X_test, y_test)})
        plot_confusion(search.best_estimator_, X_test, y_test,
                       f"{name}: matriz de confusão no conjunto de teste (n = {len(y_test)})",
                       FIGURES / f"parte1_confusao_{slug(name)}.png")
        if name == "Árvore de Decisão":
            save_tree(search.best_estimator_[-1], X_train.columns)
        print(f"{name}: {describe(search.best_params_)} | F1 VC = "
              f"{search.best_score_:.4f} | F1 teste = {test_rows[-1]['f1_macro']:.4f} "
              f"| {elapsed:.1f} s")

    pd.DataFrame(cv_rows).to_csv(TABLES / "parte1_validacao_cruzada.csv", index=False)
    pd.DataFrame(test_rows).to_csv(TABLES / "parte1_teste.csv", index=False)
    pd.concat(grids.values()).to_csv(TABLES / "parte1_grades.csv", index=False)
    scaling_table(grids).to_csv(TABLES / "parte1_escalonamento.csv", index=False)
    plot_curves(grids)
    plot_importances(best_models["Árvore de Decisão"][-1], best_models["Random Forest"][-1],
                     X_train.columns)


if __name__ == "__main__":
    main()
