import numpy as np
import pytest

from src.optimization import genetic
from src.optimization.problem import LOWER, UPPER


@pytest.mark.parametrize("budget", [7, 20, 25, 200])
def test_orcamento_exato_e_historico(fake_problem, budget):
    p = fake_problem()
    x, r, hist = genetic.run(p, budget, seed=1)
    assert p.evaluations == budget
    assert len(hist) == budget
    assert all(b >= a for a, b in zip(hist, hist[1:]))
    assert hist[-1] == r.fitness
    assert p.evaluate(x) == r  # o best_result corresponde ao best_x


def test_reprodutivel_por_semente(fake_problem):
    a = genetic.run(fake_problem(), 60, seed=3)
    b = genetic.run(fake_problem(), 60, seed=3)
    c = genetic.run(fake_problem(), 60, seed=4)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    assert a[2] != c[2]


def test_candidatos_dentro_dos_limites(fake_problem):
    p = fake_problem()
    genetic.run(p, 200, seed=2)
    xs = np.array(p.avaliados)
    assert np.all(xs >= LOWER) and np.all(xs <= UPPER)


def test_melhora_sobre_busca_aleatoria(fake_problem):
    rng = np.random.default_rng(0)
    ref = fake_problem()
    media = np.mean([ref.evaluate(rng.uniform(LOWER, UPPER)).fitness for _ in range(200)])
    _, r, _ = genetic.run(fake_problem(), 200, seed=1)
    assert r.fitness > media
