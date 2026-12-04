"""Problema 11: hiperparametros de um SVM (C, gamma, kernel).

Avaliador unico usado por AG, PSO e CLONALG. Um candidato e um vetor real
[log10(C), log10(gamma), k], em que a parte inteira de k escolhe o kernel.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.supervised.preprocess import SEED, load_split

KERNELS = ("linear", "rbf", "sigmoid")
LOWER = np.array([-2.0, -4.0, 0.0])
UPPER = np.array([3.0, 1.0, len(KERNELS) - 1e-9])
MAX_SV = 0.50  # fracao maxima do treino usada como vetores de suporte

INSTANCES = {
    "completa": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
    "clima": ["temperature", "humidity", "rainfall"],
}


@dataclass
class Result:
    f1: float         # objetivo original (maximizar)
    sv_ratio: float   # fracao de vetores de suporte
    violation: float  # quanto passou de MAX_SV (0 = viavel)

    @property
    def feasible(self):
        return self.violation == 0

    @property
    def fitness(self):
        """Valor que os tres metodos maximizam: F1 menos a violacao."""
        return self.f1 - self.violation


def repair(x):
    """Traz o candidato de volta para os limites das variaveis."""
    return np.clip(x, LOWER, UPPER)


def decode(x):
    """Converte o vetor real nos hiperparametros do SVC."""
    log_c, log_gamma, k = repair(x)
    return {"C": 10**log_c, "gamma": 10**log_gamma, "kernel": KERNELS[int(k)]}


class SVMProblem:
    """Avalia candidatos em uma instancia e conta as avaliacoes feitas."""

    def __init__(self, instance):
        X_train, _, self.y, _ = load_split()  # o teste nunca entra aqui
        self.X = X_train[INSTANCES[instance]]
        self.cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        self.evaluations = 0

    def evaluate(self, x):
        self.evaluations += 1
        scores = cross_validate(
            make_pipeline(StandardScaler(), SVC(**decode(x))),
            self.X, self.y, cv=self.cv, scoring="f1_macro", return_estimator=True,
        )
        sv_ratio = np.mean([
            m[-1].n_support_.sum() / len(train)
            for m, (train, _) in zip(scores["estimator"], self.cv.split(self.X, self.y))
        ])
        return Result(scores["test_score"].mean(), sv_ratio, max(0.0, sv_ratio - MAX_SV))
