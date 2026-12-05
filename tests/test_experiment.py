import numpy as np
import pandas as pd

from src.optimization import experiment
from src.optimization.problem import LOWER, UPPER


def _df():
    linhas = []
    for metodo, base in (("AG", 0.90), ("PSO", 0.80), ("busca_aleatoria", 0.70)):
        for s in range(10):
            linhas.append({"metodo": metodo, "semente": s, "fitness": base + 0.001 * s,
                           "f1": base, "sv_ratio": 0.4, "viavel": s < 8, "avaliacoes": 200,
                           "tempo_s": 1.0, "f1_teste": base})
    return pd.DataFrame(linhas)


def test_resumo():
    r = experiment.resumir(_df()).set_index("metodo")
    assert r.loc["AG", "fitness_melhor"] == 0.909
    assert abs(r.loc["AG", "fitness_media"] - 0.9045) < 1e-9
    assert r.loc["AG", "viaveis"] == "8/10"
    assert r.loc["AG", "avaliacoes"] == 200


def test_estatistica_detecta_diferenca_e_igualdade():
    e = experiment.estatistica(_df())
    assert len(e) == 3 and (e["p_holm"] >= e["p"]).all()
    assert e["diferenca_a_5pct"].all()  # grupos totalmente separados
    iguais = _df()
    iguais["fitness"] = 0.9
    assert (experiment.estatistica(iguais)["p"] == 1.0).all()


def test_holm():
    assert np.allclose(experiment._holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_busca_aleatoria_segue_contrato(fake_problem):
    p = fake_problem()
    x, r, hist = experiment.busca_aleatoria(p, 50, seed=1)
    assert p.evaluations == 50 and len(hist) == 50
    assert all(b >= a for a, b in zip(hist, hist[1:])) and hist[-1] == r.fitness
    assert np.all(x >= LOWER) and np.all(x <= UPPER)
    assert hist == experiment.busca_aleatoria(fake_problem(), 50, seed=1)[2]


def test_checkpoint_nao_reexecuta(tmp_path, monkeypatch, fake_problem):
    chamadas = []

    def run_falso(problem, budget, seed):
        chamadas.append(seed)
        return experiment.busca_aleatoria(problem, budget, seed)

    monkeypatch.setitem(experiment.METODOS, "AG", run_falso)
    monkeypatch.setattr(experiment, "SVMProblem", lambda inst: fake_problem())
    monkeypatch.setattr(experiment, "f1_no_teste", lambda x, inst: 0.5)
    a = experiment.executar("clima", "AG", 1, 10, tmp_path)
    b = experiment.executar("clima", "AG", 1, 10, tmp_path)
    assert chamadas == [1] and a == b
    experiment.executar("clima", "AG", 1, 10, tmp_path, refazer=True)
    assert chamadas == [1, 1]


def test_checkpoint_com_outro_orcamento_e_refeito(tmp_path, monkeypatch, fake_problem):
    monkeypatch.setattr(experiment, "SVMProblem", lambda inst: fake_problem())
    monkeypatch.setattr(experiment, "f1_no_teste", lambda x, inst: 0.5)
    experiment.executar("clima", "busca_aleatoria", 1, 10, tmp_path)
    novo = experiment.executar("clima", "busca_aleatoria", 1, 15, tmp_path)
    assert novo["avaliacoes"] == 15 and len(novo["historico"]) == 15
