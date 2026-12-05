import numpy as np

from src.optimization import immune
from src.optimization.problem import LOWER, UPPER, Result, SVMProblem


class Quadratic:
    """Problema controlado: otimo conhecido em log10(C)=1, log10(gamma)=-2, kernel rbf."""

    def __init__(self):
        self.evaluations = 0

    def evaluate(self, x):
        self.evaluations += 1
        f1 = 1 - 0.01 * ((x[0] - 1) ** 2 + (x[1] + 2) ** 2) - 0.1 * (int(x[2]) != 1)
        violation = max(0.0, x[0] - 2.5)  # regiao inviavel conhecida
        return Result(f1, 0.0, violation)


def test_orcamento_e_historico():
    problem = Quadratic()
    x, result, history = immune.run(problem, budget=73, seed=1)
    assert problem.evaluations == 73 and len(history) == 73
    assert all(a <= b for a, b in zip(history, history[1:]))  # melhor so melhora
    assert history[-1] == result.fitness == problem.evaluate(x).fitness
    assert np.all((LOWER <= x) & (x <= UPPER))


def test_mesma_semente_mesmo_resultado():
    a = immune.run(Quadratic(), budget=60, seed=7)
    b = immune.run(Quadratic(), budget=60, seed=7)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_aproxima_o_otimo_conhecido():
    x, result, _ = immune.run(Quadratic(), budget=200, seed=3)
    assert result.feasible and int(x[2]) == 1
    assert abs(x[0] - 1) < 0.5 and abs(x[1] + 2) < 0.5


def test_afinidade_por_ranking():
    assert immune.affinity(np.array([0.5, 0.9, -3.0])).tolist() == [0.5, 1.0, 0.0]


def test_hipermutacao_respeita_limites():
    rng = np.random.default_rng(0)
    for _ in range(500):
        y = immune.hypermutate(np.array([2.9, 0.9, 2.5]), alpha=1.0, rng=rng)
        assert np.all((LOWER <= y) & (y <= UPPER))


def test_execucao_curta_no_svm():
    x, result, history = immune.run(SVMProblem("clima"), budget=12, seed=1)
    assert len(history) == 12 and 0 < result.f1 <= 1
