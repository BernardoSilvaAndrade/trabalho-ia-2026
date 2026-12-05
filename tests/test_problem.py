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


def test_limites_do_kernel():
    assert decode(LOWER)["kernel"] == "linear"
    assert decode(UPPER)["kernel"] == "sigmoid"  # UPPER[2] = 3 - 1e-9 ainda cai no ultimo kernel


def test_kernel_linear_ignora_gamma(problem):
    a = problem.evaluate(np.array([0.0, -4.0, 0.5]))
    b = problem.evaluate(np.array([0.0, 1.0, 0.5]))
    assert a == b


def test_avaliador_independente(problem):
    """Recalcula F1 e fracao de vetores de suporte sem usar SVMProblem (instancia controlada)."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    from src.supervised.preprocess import SEED

    x = np.array([0.5, -1.0, 1.2])  # rbf, C ~ 3,2, gamma = 0,1
    f1s, svs = [], []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(problem.X, problem.y):
        m = make_pipeline(StandardScaler(), SVC(**decode(x)))
        m.fit(problem.X.iloc[tr], problem.y.iloc[tr])
        f1s.append(f1_score(problem.y.iloc[va], m.predict(problem.X.iloc[va]), average="macro"))
        svs.append(m[-1].n_support_.sum() / len(tr))
    r = problem.evaluate(x)
    assert r.f1 == pytest.approx(np.mean(f1s)) and r.sv_ratio == pytest.approx(np.mean(svs))
    assert r.violation == max(0.0, r.sv_ratio - 0.50)
