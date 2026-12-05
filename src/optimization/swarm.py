"""PSO: posicao, velocidade, limites, melhor individual e global.

A posicao e o proprio candidato [log10(C), log10(gamma), k]. As tres coordenadas sao
continuas; o kernel so e decodificado (parte inteira de k) dentro de problem.decode.
"""
import math

import numpy as np

from src.optimization.problem import LOWER, UPPER, repair


def run(problem, budget, seed, n_particulas=20, w_ini=0.9, w_fim=0.4, c1=1.5,
        c2=1.5, vmax_frac=0.2):
    """Devolve (melhor_x, melhor_result, historico) usando exatamente `budget` avaliacoes."""
    rng = np.random.default_rng(seed)
    n = n_particulas
    vmax = vmax_frac * (UPPER - LOWER)
    n_iter = math.ceil(budget / n)  # a iteracao 0 e a avaliacao inicial

    pos = rng.uniform(LOWER, UPPER, size=(n, 3))
    vel = rng.uniform(-vmax, vmax, size=(n, 3))
    pbest = pos.copy()
    pbest_fit = np.full(n, -np.inf)
    gbest = [None, None]  # x e Result do melhor global
    historico = []

    def avaliar(i):
        r = problem.evaluate(pos[i])
        if r.fitness > pbest_fit[i]:
            pbest_fit[i], pbest[i] = r.fitness, pos[i]
        if gbest[1] is None or r.fitness > gbest[1].fitness:
            gbest[0], gbest[1] = pos[i].copy(), r
        historico.append(gbest[1].fitness)

    for i in range(min(n, budget)):
        avaliar(i)

    for it in range(1, n_iter):
        w = w_ini + (w_fim - w_ini) * (it - 1) / max(1, n_iter - 2)
        r1, r2 = rng.random((n, 3)), rng.random((n, 3))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest[0] - pos)
        vel = np.clip(vel, -vmax, vmax)
        nova = pos + vel
        pos = repair(nova)
        vel[pos != nova] = 0.0  # bateu no limite: zera a velocidade nessa coordenada
        for i in range(min(n, budget - len(historico))):
            avaliar(i)

    return gbest[0], gbest[1], historico
