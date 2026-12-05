"""AG: selecao, cruzamento, mutacao e elitismo.

Candidato: vetor real [log10(C), log10(gamma), k]. O kernel (posicao 2) e herdado
inteiro de um dos pais no cruzamento e so muda pela mutacao de troca de kernel.
"""
import numpy as np

from src.optimization.problem import KERNELS, LOWER, UPPER, repair

AMPLITUDE = UPPER - LOWER
N_CONTINUAS = 2  # posicoes 0 e 1 (log C e log gamma); a posicao 2 e o kernel


def _torneio(populacao, tamanho, rng):
    """Sorteia `tamanho` individuos e devolve o de maior fitness."""
    idx = rng.integers(len(populacao), size=tamanho)
    return max((populacao[i] for i in idx), key=lambda ind: ind[1].fitness)


def _cruzar(pai_a, pai_b, p_cruz, alpha, rng):
    """BLX-alfa em log C e log gamma; kernel herdado de um dos pais."""
    if rng.random() >= p_cruz:
        return pai_a.copy()
    filho = np.empty_like(pai_a)
    baixo = np.minimum(pai_a, pai_b)[:N_CONTINUAS]
    alto = np.maximum(pai_a, pai_b)[:N_CONTINUAS]
    d = alto - baixo
    filho[:N_CONTINUAS] = rng.uniform(baixo - alpha * d, alto + alpha * d)
    filho[N_CONTINUAS] = (pai_a if rng.random() < 0.5 else pai_b)[N_CONTINUAS]
    return filho


def _mutar(x, p_mut, p_kernel, rng):
    """Mutacao gaussiana por gene (10% da amplitude) e troca de kernel."""
    x = x.copy()
    for i in range(N_CONTINUAS):
        if rng.random() < p_mut:
            x[i] += rng.normal(0.0, 0.1 * AMPLITUDE[i])
    if rng.random() < p_kernel:
        outros = [k for k in range(len(KERNELS)) if k != int(x[N_CONTINUAS])]
        x[N_CONTINUAS] = rng.choice(outros) + rng.uniform(0.1, 0.9)
    return x


def run(problem, budget, seed, pop=20, n_elite=2, p_cruz=0.9, alpha=0.5,
        p_mut=0.3, p_kernel=0.15, torneio=3):
    """Devolve (melhor_x, melhor_result, historico) usando exatamente `budget` avaliacoes."""
    assert 0 <= n_elite < pop, "n_elite deve ser menor que pop"
    rng = np.random.default_rng(seed)
    historico = []
    melhor = [None, None]  # x e Result do melhor ate agora

    def avaliar(x):
        x = repair(x)
        r = problem.evaluate(x)
        if melhor[1] is None or r.fitness > melhor[1].fitness:
            melhor[0], melhor[1] = x, r
        historico.append(melhor[1].fitness)
        return (x, r)

    # populacao inicial uniforme (truncada se o orcamento for menor que pop)
    n0 = min(pop, budget)
    populacao = [avaliar(rng.uniform(LOWER, UPPER)) for _ in range(n0)]

    while len(historico) < budget:
        populacao.sort(key=lambda ind: ind[1].fitness, reverse=True)
        elite = populacao[:n_elite]  # passa direto, sem reavaliar
        n_filhos = min(pop - n_elite, budget - len(historico))
        filhos = []
        for _ in range(n_filhos):
            pai_a = _torneio(populacao, torneio, rng)[0]
            pai_b = _torneio(populacao, torneio, rng)[0]
            filho = _cruzar(pai_a, pai_b, p_cruz, alpha, rng)
            filhos.append(avaliar(_mutar(filho, p_mut, p_kernel, rng)))
        populacao = elite + filhos

    return melhor[0], melhor[1], historico
