"""CLONALG: clonagem, hipermutacao e renovacao dos piores anticorpos.

Adaptacao do CLONALG de otimizacao (de Castro e Von Zuben, 2002) ao problema 11.

- Anticorpo: o mesmo vetor real [log10(C), log10(gamma), k] dos outros metodos.
  A terceira posicao e mantida no centro do intervalo do kernel (0,5; 1,5 ou 2,5),
  entao o kernel e tratado como variavel discreta, sem arredondamento ambiguo.
- Afinidade: o fitness comum F1 - violacao (maximizar). Para dosar a hipermutacao
  ela vira a posicao no ranking, escalada em [0, 1] (1 = melhor, 0 = pior), que e uma
  transformacao monotona; o resultado final e relatado na escala original. O ranking
  substituiu a normalizacao min-max nos testes preliminares: com min-max, um unico
  anticorpo muito penalizado fazia todos os outros parecerem quase otimos e
  receberem mutacoes minusculas.
- Selecao: os N_SELECT anticorpos de maior afinidade.
- Clonagem: o anticorpo de posicao i (1 = melhor) gera round(BETA * POP_SIZE / i) clones.
- Hipermutacao: taxa alpha = exp(-RHO * afinidade por ranking). O passo gaussiano em
  log10(C) e log10(gamma) e alpha * SIGMA * largura do intervalo, e o kernel e trocado
  por outro com probabilidade alpha * P_KERNEL. Melhor anticorpo -> mutacao pequena.
  Ao trocar o kernel, log10(gamma) e sorteado de novo: o kernel linear ignora gamma,
  entao o valor herdado nunca foi selecionado e prendia o algoritmo no kernel linear.
- Viabilidade dos limites: todo clone passa por repair() de problem.py (volta ao limite mais
  proximo), entao C, gamma e kernel sempre sao validos. A restricao de vetores de
  suporte e tratada pela penalizacao comum do avaliador, igual nos tres metodos.
- Atualizacao: a nova populacao sao os POP_SIZE melhores entre anticorpos e clones;
  em seguida os N_RANDOM piores sao trocados por anticorpos aleatorios (diversidade).
- Parada: orcamento de avaliacoes. Todas as avaliacoes contam (populacao inicial,
  clones e anticorpos novos), e o algoritmo para no meio da geracao se preciso.
  Com 200 avaliacoes: 10 iniciais + 24 por geracao (22 clones e 2 novos), ou seja,
  7 geracoes completas e 22 avaliacoes da oitava.
"""
import numpy as np

from src.optimization.problem import KERNELS, LOWER, UPPER, repair

POP_SIZE = 10   # anticorpos na populacao
N_SELECT = 5    # anticorpos selecionados para clonagem
BETA = 1.0      # fator de clonagem: 10, 5, 3, 2 e 2 clones -> 22 por geracao
RHO = 2.0       # decaimento da taxa de mutacao com a afinidade
SIGMA = 0.25    # passo maximo em fracao da largura do intervalo (1,25 decada)
P_KERNEL = 0.5  # probabilidade maxima de trocar o kernel
N_RANDOM = 2    # piores anticorpos trocados por aleatorios a cada geracao

WIDTH = UPPER[:2] - LOWER[:2]


class _Budget(Exception):
    """Orcamento de avaliacoes esgotado."""


def random_antibody(rng):
    """Anticorpo aleatorio uniforme: C e gamma em escala log, kernel sorteado."""
    return np.array([*rng.uniform(LOWER[:2], UPPER[:2]), rng.integers(len(KERNELS)) + 0.5])


def hypermutate(x, alpha, rng):
    """Clone mutado: passo gaussiano proporcional a alpha e possivel troca de kernel."""
    y = x.copy()
    y[:2] += alpha * SIGMA * WIDTH * rng.standard_normal(2)
    if rng.random() < alpha * P_KERNEL:
        others = [k for k in range(len(KERNELS)) if k != int(x[2])]
        y[2] = rng.choice(others) + 0.5
        y[1] = rng.uniform(LOWER[1], UPPER[1])  # gamma novo para o novo kernel
    return repair(y)


def n_clones(rank):
    """Numero de clones do anticorpo na posicao rank (1 = melhor)."""
    return max(1, round(BETA * POP_SIZE / rank))


def affinity(fitness):
    """Afinidade por ranking em [0, 1]: 1 para o melhor da populacao, 0 para o pior."""
    rank = np.argsort(np.argsort(-fitness))  # 0 = melhor
    return 1 - rank / (len(fitness) - 1)


def run(problem, budget, seed):
    """Executa o CLONALG. Devolve (melhor vetor, Result dele, melhor fitness a cada avaliacao)."""
    rng = np.random.default_rng(seed)
    history, best = [], {"x": None, "result": None}

    def evaluate(x):
        if len(history) >= budget:
            raise _Budget
        result = problem.evaluate(x)
        if best["result"] is None or result.fitness > best["result"].fitness:
            best["x"], best["result"] = x.copy(), result
        history.append(best["result"].fitness)
        return result.fitness

    try:
        pop = [random_antibody(rng) for _ in range(POP_SIZE)]
        fit = np.array([evaluate(x) for x in pop])
        while True:
            order = np.argsort(-fit)
            pop, fit = [pop[i] for i in order], fit[order]
            aff = affinity(fit)

            clones, clone_fit = [], []
            for rank in range(1, N_SELECT + 1):
                alpha = np.exp(-RHO * aff[rank - 1])
                for _ in range(n_clones(rank)):
                    clone = hypermutate(pop[rank - 1], alpha, rng)
                    clone_fit.append(evaluate(clone))
                    clones.append(clone)

            # Selecao dos melhores entre pais e clones (o melhor nunca se perde)
            merged = pop + clones
            merged_fit = np.concatenate([fit, clone_fit])
            keep = np.argsort(-merged_fit)[:POP_SIZE]
            pop, fit = [merged[i] for i in keep], merged_fit[keep]

            # Renovacao: os piores dao lugar a anticorpos aleatorios
            for i in range(POP_SIZE - N_RANDOM, POP_SIZE):
                pop[i] = random_antibody(rng)
                fit[i] = evaluate(pop[i])
    except _Budget:
        pass

    return best["x"], best["result"], history
