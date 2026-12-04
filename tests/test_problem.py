import numpy as np
import pytest

from src.optimization.problem import LOWER, UPPER, SVMProblem, decode, repair


@pytest.fixture
def problem():
    return SVMProblem("completa")


def test_solucao_viavel(problem):
    r = problem.evaluate(np.array([1.0, -1.0, 0.0]))  # linear, C=10
    assert r.feasible and r.f1 > 0.95 and r.fitness == r.f1


def test_solucao_inviavel(problem):
    r = problem.evaluate(np.array([-2.0, -4.0, 1.5]))  # rbf, C e gamma minimos
    assert not r.feasible and r.fitness < r.f1


def test_reparo_e_decodificacao():
    x = repair(np.array([99.0, -99.0, 99.0]))
    assert np.all((LOWER <= x) & (x <= UPPER))
    assert decode(x) == {"C": 1000.0, "gamma": 1e-4, "kernel": "sigmoid"}


def test_reexecucao_e_contagem(problem):
    x = np.array([0.5, -1.0, 1.2])
    assert problem.evaluate(x) == problem.evaluate(x)
    assert problem.evaluations == 2
