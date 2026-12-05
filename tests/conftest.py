import numpy as np
import pytest

from src.optimization.problem import LOWER, UPPER, Result


class FakeProblem:
    """Problema falso e rapido (sem SVM nem CSV): fitness suave com maximo em ALVO."""

    ALVO = np.array([1.0, -1.0, 1.5])

    def __init__(self):
        self.evaluations = 0
        self.avaliados = []

    def evaluate(self, x):
        self.evaluations += 1
        self.avaliados.append(np.array(x, dtype=float))
        d = (np.asarray(x) - self.ALVO) / (UPPER - LOWER)
        return Result(f1=float(1.0 - np.sqrt(np.sum(d**2))), sv_ratio=0.0, violation=0.0)


@pytest.fixture
def fake_problem():
    """Devolve a classe; cada teste cria uma instancia nova."""
    return FakeProblem
